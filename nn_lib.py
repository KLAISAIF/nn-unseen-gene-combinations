"""Shared library for the neural-network course project: data loading, models, losses, evaluation.

Five models, two datasets:
  1 PCA + logistic regression   linear baseline
  2 MLP classifier              discriminative
  3 VAE                         generative
  4 Conditional VAE (NB loss)   conditional generative
  5 CVAE + adversarial head     domain-adversarial generative
"""
import json, os, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA = r"C:\study\Thesis\audit\data\nn"
OBS = r"C:\study\Thesis\audit\data\obs"
SEED = 0

MSC_LIB = {"-0-0": "B0_pooled_Young", "-1-0": "B0_pooled_Aged",
           "-0-1": "B1_arrayed_Young", "-1-1": "B1_arrayed_Young_CTRL",
           "-2-1": "B1_arrayed_Aged", "-3-1": "B1_arrayed_Aged_CTRL"}
FACTORS = ["S", "O", "K", "M"]


def seed_all(s=SEED):
    np.random.seed(s)
    torch.manual_seed(s)


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
class Dataset:
    """counts (N,G) float32, size factors (N,), and a metadata frame."""

    def __init__(self, name, counts, meta, cond, cond_name):
        self.name, self.counts, self.meta = name, counts, meta
        self.cond, self.cond_name = cond, cond_name
        self.size = np.maximum(counts.sum(1), 1).astype(np.float32)
        self.lognorm = np.log1p(counts / self.size[:, None] * 1e4).astype(np.float32)

    def __len__(self):
        return len(self.counts)

    def __repr__(self):
        return (f"<{self.name}: {self.counts.shape[0]} cells x {self.counts.shape[1]} genes, "
                f"cond={self.cond_name} dim={self.cond.shape[1]}>")


def load_yamanaka(tag="msc_screen"):
    counts = np.load(os.path.join(DATA, f"{tag}__X_counts_hvg.npy")).astype(np.float32)
    obs = pd.read_parquet(os.path.join(OBS, f"{tag}__obs.parquet"))
    idx = "barcode" if "barcode" in obs.columns else "_index"
    obs = obs.rename(columns={idx: "cell"}).reset_index(drop=True)
    if tag == "msc_screen":
        sfx = obs["cell"].str.replace(r"^[ACGT]+", "", regex=True)
        obs["library"] = sfx.map(MSC_LIB)
    else:
        obs["library"] = obs["sample"].astype(str)
    obs["comb"] = obs["combination_short"].astype(str)
    obs["age"] = obs["age"].astype(str)
    # condition = 4 binary factor flags
    cond = np.stack([(obs["comb"].str.contains(f)).to_numpy().astype(np.float32)
                     for f in FACTORS], 1)
    return Dataset(tag, counts, obs, cond, "factor_flags")


def parse_norman(guide):
    """'CEBPE_RUNX1T1__CEBPE_RUNX1T1' -> frozenset({'CEBPE','RUNX1T1'}); NegCtrl dropped."""
    g = str(guide).split("__")[0]
    parts = [p for p in g.split("_") if p and not p.startswith("NegCtrl")]
    return frozenset(parts)


def load_norman(max_cells=None):
    # Stay in int16 until the very last step: converting the full 111k x 2000 matrix
    # to float32 up front would peak near 1.3 GB, which an 8 GB laptop cannot spare.
    counts = np.load(os.path.join(DATA, "norman__X_counts_hvg.npy"), mmap_mode="r")
    meta = pd.read_parquet(os.path.join(DATA, "norman__meta.parquet"))
    meta = meta.reset_index(drop=True)
    keep = meta["guide_identity"].notna().to_numpy()
    if "good_coverage" in meta.columns:
        keep &= meta["good_coverage"].fillna(False).infer_objects(copy=False).to_numpy().astype(bool)
    rows = np.where(keep)[0]
    meta = meta.iloc[rows].reset_index(drop=True)
    meta["pert"] = meta["guide_identity"].map(parse_norman)
    meta["n_pert"] = meta["pert"].map(len)
    meta["pert_name"] = meta["pert"].map(lambda s: "+".join(sorted(s)) if s else "CTRL")
    meta["library"] = meta["gemgroup"].astype(str) if "gemgroup" in meta.columns else "0"
    if max_cells and len(meta) > max_cells:
        rng = np.random.RandomState(SEED)
        sel = np.sort(rng.choice(len(meta), max_cells, replace=False))
        rows = rows[sel]
        meta = meta.iloc[sel].reset_index(drop=True)
    counts = np.ascontiguousarray(counts[rows]).astype(np.float32)
    # condition = multi-hot over the perturbed gene vocabulary
    vocab = sorted({g for s in meta["pert"] for g in s})
    vi = {g: i for i, g in enumerate(vocab)}
    cond = np.zeros((len(meta), len(vocab)), dtype=np.float32)
    for r, s in enumerate(meta["pert"]):
        for g in s:
            cond[r, vi[g]] = 1.0
    d = Dataset("norman", counts, meta, cond, "gene_multihot")
    d.vocab = vocab
    return d


# --------------------------------------------------------------------------
# models
# --------------------------------------------------------------------------
class MLP(nn.Module):
    def __init__(self, g, n_class, h=(512, 128), p=0.2):
        super().__init__()
        layers, prev = [], g
        for u in h:
            layers += [nn.Linear(prev, u), nn.BatchNorm1d(u), nn.ReLU(), nn.Dropout(p)]
            prev = u
        layers += [nn.Linear(prev, n_class)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


def grad_reverse(x, lam=1.0):
    return GradReverse.apply(x, lam)


class CVAE(nn.Module):
    """Conditional VAE with a negative-binomial decoder (scVI style).

    cond_dim = 0        -> plain VAE (model 3)
    n_batch  > 0        -> adversarial batch head attached (model 5)
    """

    def __init__(self, g, cond_dim=0, latent=64, h=(512, 256), n_batch=0):
        super().__init__()
        self.cond_dim, self.n_batch, self.latent = cond_dim, n_batch, latent
        self.enc = nn.Sequential(
            nn.Linear(g, h[0]), nn.BatchNorm1d(h[0]), nn.ReLU(),
            nn.Linear(h[0], h[1]), nn.BatchNorm1d(h[1]), nn.ReLU())
        self.mu = nn.Linear(h[1], latent)
        self.lv = nn.Linear(h[1], latent)
        # The DECODER is given the batch one-hot (scVI style). Without this the latent
        # is forced to carry batch in order to reconstruct, and no adversary can remove
        # it. Handing batch to the decoder frees the latent to drop it.
        self.dec = nn.Sequential(
            nn.Linear(latent + cond_dim + n_batch, h[1]), nn.BatchNorm1d(h[1]), nn.ReLU(),
            nn.Linear(h[1], h[0]), nn.BatchNorm1d(h[0]), nn.ReLU(),
            nn.Linear(h[0], g))
        self.log_theta = nn.Parameter(torch.zeros(g))
        self.disc = (nn.Sequential(nn.Linear(latent, 128), nn.ReLU(),
                                   nn.Linear(128, 64), nn.ReLU(),
                                   nn.Linear(64, n_batch))
                     if n_batch > 0 else None)

    def encode(self, x):
        h = self.enc(x)
        return self.mu(h), self.lv(h)

    def decode_scale(self, z, c, b=None):
        """Depth-independent expression profile (sums to 1 over genes)."""
        parts = [z]
        if self.cond_dim:
            parts.append(c)
        if self.n_batch:
            parts.append(torch.zeros(z.shape[0], self.n_batch, device=z.device)
                         if b is None else b)
        return F.softmax(self.dec(torch.cat(parts, 1) if len(parts) > 1 else z), dim=-1)

    def decode(self, z, c, size, b=None):
        return self.decode_scale(z, c, b) * size[:, None]       # NB mean

    def forward(self, x, c, size, lam=0.0, b=None):
        mu, lv = self.encode(x)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)
        rate = self.decode(z, c, size, b)
        dlog = self.disc(grad_reverse(z, lam)) if self.disc is not None else None
        return rate, mu, lv, z, dlog


def nb_loss(x, rate, log_theta):
    """Negative binomial negative log-likelihood, summed over genes."""
    theta = torch.exp(log_theta).clamp(1e-4, 1e4)
    eps = 1e-8
    t1 = torch.lgamma(x + theta) - torch.lgamma(theta) - torch.lgamma(x + 1.0)
    t2 = theta * (torch.log(theta + eps) - torch.log(theta + rate + eps))
    t3 = x * (torch.log(rate + eps) - torch.log(theta + rate + eps))
    return -(t1 + t2 + t3).sum(-1).mean()


def kl_normal(mu, lv):
    return (-0.5 * (1 + lv - mu.pow(2) - lv.exp()).sum(-1)).mean()


# --------------------------------------------------------------------------
# splits
# --------------------------------------------------------------------------
def random_split(n, frac=0.2, seed=SEED):
    rng = np.random.RandomState(seed)
    idx = rng.permutation(n)
    k = int(n * frac)
    return idx[k:], idx[:k]


def grouped_split(groups, holdout):
    g = np.asarray(groups)
    te = np.where(g == holdout)[0]
    tr = np.where(g != holdout)[0]
    return tr, te


# --------------------------------------------------------------------------
# results log
# --------------------------------------------------------------------------
class Results:
    def __init__(self, path):
        self.path = path
        self.rows = []
        if os.path.exists(path):
            try:
                self.rows = json.load(open(path))
            except Exception:
                self.rows = []

    def add(self, **kw):
        kw["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
        self.rows.append(kw)
        json.dump(self.rows, open(self.path, "w"), indent=1, default=str)
        pd.DataFrame(self.rows).to_csv(self.path.replace(".json", ".csv"), index=False)
        print("  [saved] " + " | ".join(f"{k}={v}" for k, v in kw.items()
                                        if k not in ("timestamp",)), flush=True)

    def done(self, name):
        return any(r.get("experiment") == name for r in self.rows)


def load_state(path):
    """Return a plain state_dict from either checkpoint format.

    models/*.pt are self-describing blobs {state_dict, arch, meta}; the older
    checkpoints/*.pt are bare state_dicts. Scripts should read from models/, which is
    what ships in the repository, but either file works here.
    """
    import torch
    blob = torch.load(path, map_location="cpu", weights_only=False)
    return blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
