"""Qualitative output examples for the submission.

A correlation number says how well the model did on average. It does not show what the
model actually produced. This draws the raw output: for one held-out gene pair the model
predicts well and one it predicts badly, the predicted change in expression for all 2,000
genes against the real change, gene by gene.

Memory-light: loads only the control cells and the two pairs, not all 45,000 cells.
"""
import os
import sys
import json

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nn_lib import DEVICE, CVAE, DATA, SEED, parse_norman

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)
MAX_CELLS = 45000
GOOD, BAD = "CEBPE+SET", "ELMSAN1+LHX1"

plt.rcParams.update({
    "font.family": "serif", "font.size": 9,
    "axes.edgecolor": "black", "axes.labelcolor": "black", "axes.linewidth": 0.8,
    "text.color": "black", "xtick.color": "black", "ytick.color": "black",
    "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white", "legend.frameon": False,
})

# ---- rebuild the exact subsample used in the real run -------------------
meta = pd.read_parquet(os.path.join(DATA, "norman__meta.parquet")).reset_index(drop=True)
keep = meta["guide_identity"].notna().to_numpy()
keep &= meta["good_coverage"].fillna(False).infer_objects(copy=False).to_numpy().astype(bool)
rows = np.where(keep)[0]
meta = meta.iloc[rows].reset_index(drop=True)
rng = np.random.RandomState(SEED)
sel = np.sort(rng.choice(len(meta), MAX_CELLS, replace=False))
rows = rows[sel]
meta = meta.iloc[sel].reset_index(drop=True)
meta["pert"] = meta["guide_identity"].map(parse_norman)
meta["pert_name"] = meta["pert"].map(lambda s: "+".join(sorted(s)) if s else "CTRL")
vocab = sorted({g for s in meta["pert"] for g in s})
vi = {g: i for i, g in enumerate(vocab)}
nd = len(vocab)
pname = meta["pert_name"].to_numpy()

need = ["CTRL", GOOD, BAD]
loc = np.where(np.isin(pname, need))[0]
glob = rows[loc]
order = np.argsort(glob)
big = np.load(os.path.join(DATA, "norman__X_counts_hvg.npy"), mmap_mode="r")
counts = np.ascontiguousarray(big[glob[order]]).astype(np.float32)
inv = np.empty(len(order), dtype=np.int64); inv[order] = np.arange(len(order))
counts = counts[inv]
del big
size = np.maximum(counts.sum(1), 1).astype(np.float32)
lognorm = np.log1p(counts / size[:, None] * 1e4).astype(np.float32)
sub = pname[loc]
ctrl = np.where(sub == "CTRL")[0]
print(f"loaded {len(counts)} cells ({counts.nbytes/1e6:.0f} MB), {len(ctrl)} controls")

# ---- load the model that was trained without these pairs ----------------
blob = torch.load(os.path.join(HERE, "models", "nor_cvae_loco.pt"),
                  map_location="cpu", weights_only=False)
model = CVAE(2000, cond_dim=nd, n_batch=0)
model.load_state_dict(blob["state_dict"])
model.eval().to(DEVICE)


@torch.no_grad()
def predicted(pair):
    v = np.zeros(nd, dtype=np.float32)
    for g in pair.split("+"):
        if g in vi:
            v[vi[g]] = 1.0
    Xl = torch.from_numpy(lognorm[ctrl])
    c = torch.from_numpy(np.tile(v, (len(ctrl), 1)))
    out = []
    for i in range(0, len(ctrl), 512):
        mu, _ = model.encode(Xl[i:i + 512].to(DEVICE))
        out.append((model.decode_scale(mu, c[i:i + 512].to(DEVICE)) * 1e4).cpu().numpy())
    return np.concatenate(out).mean(0)


def cp10k(ix):
    return (counts[ix] / size[ix][:, None] * 1e4).mean(0)


ctrl_mean = cp10k(ctrl)
gpath = os.path.join(DATA, "norman__hvg_genes.csv")
genes = pd.read_csv(gpath)["symbol"].to_numpy() if os.path.exists(gpath) else None
if genes is not None:
    assert len(genes) == 2000, f"expected 2000 gene names, got {len(genes)}"

fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.8))
summary = {}
for ax, pair, tag in ((axes[0], GOOD, "predicted well"), (axes[1], BAD, "predicted badly")):
    ti = np.where(sub == pair)[0]
    ps = predicted(pair) - ctrl_mean
    ts = cp10k(ti) - ctrl_mean
    r = float(np.corrcoef(ps, ts)[0, 1])
    summary[pair] = dict(r=round(r, 4), n_cells=int(len(ti)))
    ax.axhline(0, color="0.7", lw=0.7); ax.axvline(0, color="0.7", lw=0.7)
    ax.scatter(ts, ps, s=5, facecolor="0.45", edgecolor="none", alpha=0.55)
    lim = float(np.percentile(np.abs(np.concatenate([ts, ps])), 99.5)) * 1.15
    ax.plot([-lim, lim], [-lim, lim], color="black", lw=1.0, ls="--")
    # label the genes that move most in reality, among those actually inside the axes
    if genes is not None:
        inside = np.where((np.abs(ts) < lim * 0.97) & (np.abs(ps) < lim * 0.97))[0]
        for k in inside[np.argsort(-np.abs(ts[inside]))[:6]]:
            ax.annotate(str(genes[k]), (ts[k], ps[k]), fontsize=6.5,
                        xytext=(3, 3), textcoords="offset points")
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_xlabel("real change in expression (CP10K)")
    ax.set_title(f"{pair}  -  {tag}\nr = {r:+.3f}   ({len(ti)} real cells)", fontsize=9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0].set_ylabel("predicted change (CP10K)")
fig.suptitle("Qualitative output: what the network actually predicts for a pair it never saw\n"
             "dashed line = perfect prediction", fontsize=10, y=1.04)
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(FIG, f"f9_qualitative.{ext}"), dpi=200, bbox_inches="tight")
plt.close(fig)
json.dump(summary, open(os.path.join(HERE, "results", "qualitative.json"), "w"), indent=1)
print("wrote figures/f9_qualitative.png / .pdf")
print(json.dumps(summary, indent=1))
