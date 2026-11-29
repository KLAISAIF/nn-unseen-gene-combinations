"""Run every ATDM experiment, in order of importance.

Resumable: results are appended to results.json after each experiment, and an
experiment that is already recorded is skipped. If anything crashes, the rest
still runs. Launch once and leave it.

    python run_all.py              # everything
    python run_all.py --quick      # short run, to check it works (~10 min)
"""
import argparse, os, sys, time, traceback
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nn_lib import (DEVICE, CVAE, MLP, Results, Dataset, load_yamanaka, load_norman,
                      nb_loss, kl_normal, random_split, grouped_split, seed_all, FACTORS)

HERE = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(HERE, "results")
CKPT = os.path.join(HERE, "checkpoints")
os.makedirs(OUTDIR, exist_ok=True)
os.makedirs(CKPT, exist_ok=True)
NORMAN_MAX = 45000          # keeps peak RAM near 800 MB on an 8 GB laptop

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
ap.add_argument("--skip-norman", action="store_true")
ap.add_argument("--norman-cells", type=int, default=None,
                help="fewer Norman cells if memory is tight (default 45000)")
args = ap.parse_args()
E = (lambda n: max(3, n // 20)) if args.quick else (lambda n: n)

# --quick writes to a separate file, so a smoke test never makes the real run skip work
R = Results(os.path.join(OUTDIR, "results_quick.json" if args.quick else "results.json"))


def bar(msg):
    print("\n" + "=" * 78 + f"\n{msg}\n" + "=" * 78, flush=True)


def run(name, fn):
    if R.done(name):
        print(f"[skip] {name} (already in results.json)", flush=True)
        return
    bar(name)
    t0 = time.time()
    try:
        out = fn()
        out["experiment"] = name
        out["minutes"] = round((time.time() - t0) / 60, 2)
        R.add(**out)
    except Exception:
        traceback.print_exc()
        R.add(experiment=name, status="FAILED",
              minutes=round((time.time() - t0) / 60, 2))


# --------------------------------------------------------------------------
# generic training helpers
# --------------------------------------------------------------------------
def train_mlp(X, y, tr, te, epochs=100, bs=128, lr=1e-3):
    seed_all()
    sc = StandardScaler().fit(X[tr])
    # scale in float32: sklearn's transform() would return float64 and double the RAM
    mu32 = sc.mean_.astype(np.float32)
    sd32 = np.maximum(sc.scale_, 1e-8).astype(np.float32)
    Xt = torch.from_numpy((X - mu32) / sd32)
    yt = torch.tensor(y, dtype=torch.long)
    m = MLP(X.shape[1], int(y.max()) + 1).to(DEVICE)
    opt = torch.optim.Adam(m.parameters(), lr)
    for ep in range(epochs):
        m.train()
        perm = np.random.permutation(tr)
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            if len(b) < 2:
                continue
            loss = F.cross_entropy(m(Xt[b].to(DEVICE)), yt[b].to(DEVICE))
            opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    with torch.no_grad():
        pred = m(Xt[te].to(DEVICE)).argmax(1).cpu().numpy()
    return balanced_accuracy_score(y[te], pred), m


def train_cvae(ds, idx, cond_dim, epochs=300, bs=128, lr=1e-3,
               n_batch=0, batch_lab=None, adv_lam=0.0, kl_w=1.0, adv_w=200.0):
    seed_all()
    g = ds.counts.shape[1]
    model = CVAE(g, cond_dim=cond_dim, n_batch=n_batch).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr)
    # from_numpy shares memory with the arrays instead of copying them
    Xc = torch.from_numpy(ds.counts)
    Xl = torch.from_numpy(ds.lognorm)
    C = torch.from_numpy(ds.cond)
    S = torch.from_numpy(ds.size)
    B = torch.tensor(batch_lab, dtype=torch.long) if batch_lab is not None else None
    for ep in range(epochs):
        model.train()
        warm = min(1.0, (ep + 1) / 50) * kl_w
        lam = adv_lam * min(1.0, ep / max(1, epochs * 0.3))
        perm = np.random.permutation(idx)
        tot = 0.0
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            if len(b) < 2:
                continue
            xl, xc = Xl[b].to(DEVICE), Xc[b].to(DEVICE)
            c = C[b].to(DEVICE) if cond_dim else torch.zeros(len(b), 0, device=DEVICE)
            bo = (F.one_hot(B[b].to(DEVICE), n_batch).float() if n_batch else None)
            rate, mu, lv, z, dlog = model(xl, c, S[b].to(DEVICE), lam, bo)
            loss = nb_loss(xc, rate, model.log_theta) + warm * kl_normal(mu, lv)
            if dlog is not None:
                # the NB term is summed over 2000 genes (~5000); cross-entropy is ~1.8,
                # so the adversary needs an explicit weight or it is simply ignored
                loss = loss + adv_w * F.cross_entropy(dlog, B[b].to(DEVICE))
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item()
        if (ep + 1) % max(1, epochs // 6) == 0:
            print(f"    epoch {ep+1}/{epochs}  loss {tot/max(1,len(perm)//bs):.1f}", flush=True)
    return model


@torch.no_grad()
def latent_of(model, ds, idx, cond_dim):
    model.eval()
    Xl = torch.from_numpy(np.ascontiguousarray(ds.lognorm[idx]))
    out = []
    for i in range(0, len(idx), 512):
        mu, _ = model.encode(Xl[i:i + 512].to(DEVICE))
        out.append(mu.cpu().numpy())
    return np.concatenate(out)


def probe(z, lab, seed=0):
    """How well can a linear probe recover `lab` from the latent? (balanced acc)"""
    tr, te = random_split(len(z), seed=seed)
    clf = LogisticRegression(max_iter=2000)
    clf.fit(StandardScaler().fit_transform(z)[tr], lab[tr])
    p = clf.predict(StandardScaler().fit_transform(z)[te])
    return float(balanced_accuracy_score(lab[te], p))


@torch.no_grad()
def explained_variance(model, ds, idx, cond_dim):
    model.eval()
    Xl = torch.from_numpy(np.ascontiguousarray(ds.lognorm[idx]))
    C = torch.from_numpy(np.ascontiguousarray(ds.cond[idx]))
    S = torch.from_numpy(np.ascontiguousarray(ds.size[idx]))
    rec = []
    for i in range(0, len(idx), 512):
        c = C[i:i + 512].to(DEVICE) if cond_dim else torch.zeros(min(512, len(idx) - i), 0, device=DEVICE)
        rate, mu, lv, z, _ = model(Xl[i:i + 512].to(DEVICE), c, S[i:i + 512].to(DEVICE))
        rec.append(rate.cpu().numpy())
    rec = np.concatenate(rec)
    obs = ds.counts[idx]
    ss_res = ((obs - rec) ** 2).sum()
    ss_tot = ((obs - obs.mean(0)) ** 2).sum()
    return float(1 - ss_res / ss_tot)


@torch.no_grad()
def counterfactual_corr(model, ds, ctrl_idx, target_idx, target_cond, cond_dim):
    """Encode control cells, swap the condition to the held-out one, decode, then
    correlate the predicted mean shift with the real one.

    Everything is compared on DEPTH-NORMALISED expression (counts per 10k). Raw counts
    would make the result depend on sequencing depth, and depth is confounded with the
    number of detected factors (Spearman 0.41) — so a raw-count comparison measures
    depth, not biology.
    """
    model.eval()
    Xl = torch.from_numpy(np.ascontiguousarray(ds.lognorm[ctrl_idx]))
    c = torch.tensor(np.tile(target_cond, (len(ctrl_idx), 1)), dtype=torch.float32)
    pred = []
    for i in range(0, len(ctrl_idx), 512):
        mu, _ = model.encode(Xl[i:i + 512].to(DEVICE))
        cc = c[i:i + 512].to(DEVICE) if cond_dim else torch.zeros(mu.shape[0], 0, device=DEVICE)
        pred.append((model.decode_scale(mu, cc) * 1e4).cpu().numpy())
    pred = np.concatenate(pred)

    def norm(ix):
        return ds.counts[ix] / np.maximum(ds.size[ix], 1)[:, None] * 1e4

    ctrl_mean = norm(ctrl_idx).mean(0)
    pred_shift = pred.mean(0) - ctrl_mean
    true_shift = norm(target_idx).mean(0) - ctrl_mean
    if pred_shift.std() < 1e-12 or true_shift.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(pred_shift, true_shift)[0, 1])


# ==========================================================================
#  YAMANAKA
# ==========================================================================
bar("loading Yamanaka (msc_screen)")
yam = load_yamanaka("msc_screen")
print(yam, flush=True)
y_age = (yam.meta["age"] == "Aged").to_numpy().astype(int)
y_lib = yam.meta["library"].to_numpy()
lib_codes = pd.Categorical(y_lib).codes
combs = sorted(yam.meta["comb"].unique())
y_comb = pd.Categorical(yam.meta["comb"], categories=combs).codes
tr, te = random_split(len(yam))


def ex_pca_random():
    p = PCA(50, random_state=0).fit(yam.lognorm[tr])
    clf = LogisticRegression(max_iter=3000).fit(p.transform(yam.lognorm[tr]), y_age[tr])
    return dict(model="1_PCA_LogReg", dataset="yamanaka", task="age", split="random",
                metric="balanced_accuracy",
                value=round(float(balanced_accuracy_score(y_age[te], clf.predict(p.transform(yam.lognorm[te])))), 4))


def ex_mlp_random():
    acc, m = train_mlp(yam.lognorm, y_age, tr, te, epochs=E(100))
    torch.save(m.state_dict(), os.path.join(CKPT, "yam_mlp_age.pt"))
    return dict(model="2_MLP", dataset="yamanaka", task="age", split="random",
                metric="balanced_accuracy", value=round(float(acc), 4))


def ex_mlp_grouped():
    """Leave-one-EXPERIMENT-out.

    Each library holds only one age, so a single-library test set has one class and
    balanced accuracy degenerates to recall. The experiment (arrayed vs pooled) does
    contain both ages, so it is the smallest group that gives a meaningful split.
    Per-library recall is kept alongside as a diagnostic.
    """
    y_exp = yam.meta["batch"].astype(str).to_numpy()
    folds = {}
    for ex in np.unique(y_exp):
        a, b = grouped_split(y_exp, ex)
        if len(b) < 50 or len(np.unique(y_age[b])) < 2:
            continue
        acc, _ = train_mlp(yam.lognorm, y_age, a, b, epochs=E(100))
        folds[f"holdout_experiment_{ex}"] = round(float(acc), 4)
    recall = {}
    for lib in np.unique(y_lib):
        a, b = grouped_split(y_lib, lib)
        if len(b) < 50:
            continue
        _, m = train_mlp(yam.lognorm, y_age, a, b, epochs=E(100))
        sc = StandardScaler().fit(yam.lognorm[a])
        mu32 = sc.mean_.astype(np.float32); sd32 = np.maximum(sc.scale_, 1e-8).astype(np.float32)
        with torch.no_grad():
            m.eval()
            xb = torch.from_numpy((yam.lognorm[b] - mu32) / sd32).to(DEVICE)
            p = m(xb).argmax(1).cpu().numpy()
        recall[lib] = round(float((p == y_age[b]).mean()), 4)
    return dict(model="2_MLP", dataset="yamanaka", task="age",
                split="leave_one_experiment_out", metric="balanced_accuracy",
                value=round(float(np.mean(list(folds.values()))), 4),
                per_experiment=folds, per_library_recall=recall)


def ex_mlp_comb():
    acc, _ = train_mlp(yam.lognorm, y_comb, tr, te, epochs=E(100))
    return dict(model="2_MLP", dataset="yamanaka", task="combination_16class",
                split="random", metric="balanced_accuracy",
                value=round(float(acc), 4), chance=round(1 / len(combs), 4))


def ex_vae():
    m = train_cvae(yam, tr, cond_dim=0, epochs=E(300))
    torch.save(m.state_dict(), os.path.join(CKPT, "yam_vae.pt"))
    return dict(model="3_VAE", dataset="yamanaka", task="reconstruction", split="random",
                metric="explained_variance", value=round(explained_variance(m, yam, te, 0), 4))


def ex_cvae():
    m = train_cvae(yam, tr, cond_dim=len(FACTORS), epochs=E(300))
    torch.save(m.state_dict(), os.path.join(CKPT, "yam_cvae.pt"))
    z = latent_of(m, yam, np.arange(len(yam)), len(FACTORS))
    return dict(model="4_CVAE_NB", dataset="yamanaka", task="reconstruction", split="random",
                metric="explained_variance", value=round(explained_variance(m, yam, te, len(FACTORS)), 4),
                batch_probe=round(probe(z, lib_codes), 4),
                age_probe=round(probe(z, y_age), 4))


def ex_cvae_adv():
    m = train_cvae(yam, tr, cond_dim=len(FACTORS), epochs=E(400),
                   n_batch=int(lib_codes.max()) + 1, batch_lab=lib_codes, adv_lam=5.0)
    torch.save(m.state_dict(), os.path.join(CKPT, "yam_cvae_adv.pt"))
    z = latent_of(m, yam, np.arange(len(yam)), len(FACTORS))
    return dict(model="5_CVAE_adversarial", dataset="yamanaka", task="batch_removal",
                split="random", metric="batch_probe_balanced_accuracy",
                value=round(probe(z, lib_codes), 4),
                age_probe=round(probe(z, y_age), 4),
                chance=round(1 / (int(lib_codes.max()) + 1), 4))


def ex_cvae_loco_yam():
    held = ["SOKM", "SOK", "OM", "SK", "M"]
    keep = ~yam.meta["comb"].isin(held).to_numpy()
    m = train_cvae(yam, np.where(keep)[0], cond_dim=len(FACTORS), epochs=E(300))
    ctrl = np.where(yam.meta["comb"].to_numpy() == "NT")[0]
    out = {}
    for h in held:
        ti = np.where(yam.meta["comb"].to_numpy() == h)[0]
        if len(ti) < 20:
            continue
        cond = np.array([1.0 if f in h else 0.0 for f in FACTORS], dtype=np.float32)
        out[h] = round(counterfactual_corr(m, yam, ctrl, ti, cond, len(FACTORS)), 4)
    return dict(model="4_CVAE_NB", dataset="yamanaka", task="held_out_combination",
                split="leave_combinations_out", metric="pearson_r_mean_shift",
                value=round(float(np.mean(list(out.values()))), 4), per_combination=out)


run("yam_1_pca_logreg_age_random", ex_pca_random)
run("yam_2_mlp_age_random", ex_mlp_random)
run("yam_2_mlp_age_grouped", ex_mlp_grouped)
run("yam_2_mlp_combination", ex_mlp_comb)
run("yam_3_vae", ex_vae)
run("yam_4_cvae", ex_cvae)
run("yam_5_cvae_adversarial", ex_cvae_adv)
run("yam_4_cvae_heldout_combination", ex_cvae_loco_yam)

# ==========================================================================
#  NORMAN
# ==========================================================================
if not args.skip_norman:
    bar("loading Norman")
    nor = load_norman(max_cells=args.norman_cells or NORMAN_MAX)
    print(nor, flush=True)
    perts = sorted(nor.meta["pert_name"].unique())
    y_pert = pd.Categorical(nor.meta["pert_name"], categories=perts).codes
    ntr, nte = random_split(len(nor))
    nd = nor.cond.shape[1]

    def ex_n_pca():
        p = PCA(50, random_state=0).fit(nor.lognorm[ntr])
        clf = LogisticRegression(max_iter=3000).fit(p.transform(nor.lognorm[ntr]), y_pert[ntr])
        return dict(model="1_PCA_LogReg", dataset="norman", task="perturbation",
                    split="random", metric="balanced_accuracy",
                    value=round(float(balanced_accuracy_score(y_pert[nte], clf.predict(p.transform(nor.lognorm[nte])))), 4),
                    n_classes=len(perts), chance=round(1 / len(perts), 5))

    def ex_n_mlp():
        acc, _ = train_mlp(nor.lognorm, y_pert, ntr, nte, epochs=E(60))
        return dict(model="2_MLP", dataset="norman", task="perturbation", split="random",
                    metric="balanced_accuracy", value=round(float(acc), 4),
                    n_classes=len(perts), chance=round(1 / len(perts), 5))

    def ex_n_cvae():
        m = train_cvae(nor, ntr, cond_dim=nd, epochs=E(150))
        torch.save(m.state_dict(), os.path.join(CKPT, "nor_cvae.pt"))
        return dict(model="4_CVAE_NB", dataset="norman", task="reconstruction",
                    split="random", metric="explained_variance",
                    value=round(explained_variance(m, nor, nte, nd), 4))

    def ex_n_loco():
        pairs = (nor.meta[nor.meta["n_pert"] == 2]["pert_name"]
                 .value_counts().head(10).index.tolist())
        keep = ~nor.meta["pert_name"].isin(pairs).to_numpy()
        m = train_cvae(nor, np.where(keep)[0], cond_dim=nd, epochs=E(150))
        torch.save(m.state_dict(), os.path.join(CKPT, "nor_cvae_loco.pt"))
        ctrl = np.where(nor.meta["pert_name"].to_numpy() == "CTRL")[0]
        vi = {g: i for i, g in enumerate(nor.vocab)}
        out = {}
        for p in pairs:
            ti = np.where(nor.meta["pert_name"].to_numpy() == p)[0]
            if len(ti) < 20:
                continue
            cond = np.zeros(nd, dtype=np.float32)
            for g in p.split("+"):
                if g in vi:
                    cond[vi[g]] = 1.0
            out[p] = round(counterfactual_corr(m, nor, ctrl, ti, cond, nd), 4)
        return dict(model="4_CVAE_NB", dataset="norman", task="held_out_combination",
                    split="leave_combinations_out", metric="pearson_r_mean_shift",
                    value=round(float(np.mean(list(out.values()))), 4), per_combination=out)

    run("nor_1_pca_logreg_perturbation", ex_n_pca)
    run("nor_2_mlp_perturbation", ex_n_mlp)
    run("nor_4_cvae", ex_n_cvae)
    run("nor_4_cvae_heldout_combination", ex_n_loco)

bar("ALL DONE")
print(pd.DataFrame(R.rows)[["experiment", "model", "dataset", "task", "metric",
                            "value", "minutes"]].to_string(index=False), flush=True)
print(f"\nresults: {os.path.join(OUTDIR, 'results.csv')}", flush=True)
