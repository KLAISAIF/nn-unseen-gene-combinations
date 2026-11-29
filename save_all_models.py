"""Train and save EVERY model in the project, so nothing ever needs retraining.

Six of the thirteen experiments never saved their network, and one that did
(yam_mlp_age.pt) saved only a bare state_dict - useless on its own, because train_mlp
standardises its input and the mean/scale were thrown away. This script fixes both.

Every model is written to models/ as a self-describing blob:

    {"state_dict": ..., "arch": {...}, "scaler_mean": ..., "scaler_scale": ..., "meta": {...}}

so load_models.py can rebuild it without knowing anything in advance. A MANIFEST.json
lists every model with its architecture, what it predicts and the score it achieved.

Resumable: anything already in models/ is skipped. Run it again after an interruption.

Self-contained on purpose - importing run_all would re-execute every experiment.
"""
import os
import sys
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import joblib
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nn_lib import (DEVICE, CVAE, MLP, load_yamanaka, load_norman, nb_loss, kl_normal,
                    random_split, grouped_split, seed_all, FACTORS)

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "models")
CKPT = os.path.join(HERE, "checkpoints")
os.makedirs(MODELS, exist_ok=True)
MANIFEST = os.path.join(MODELS, "MANIFEST.json")

manifest = json.load(open(MANIFEST)) if os.path.exists(MANIFEST) else {}
RESULTS = {r["experiment"]: r for r in json.load(open(os.path.join(HERE, "results", "results.json")))}
SWEEP = {r["experiment"]: r for r in json.load(open(os.path.join(HERE, "results", "adv_sweep.json")))}


def record(name, **entry):
    manifest[name] = entry
    json.dump(manifest, open(MANIFEST, "w"), indent=1, default=str)


def have(name):
    p = os.path.join(MODELS, name)
    if os.path.exists(p):
        print(f"[skip] {name} already saved", flush=True)
        return True
    return False


def save_torch(fname, model, arch, scaler=None, **meta):
    blob = {"state_dict": model.state_dict(), "arch": arch, "meta": meta}
    if scaler is not None:
        blob["scaler_mean"], blob["scaler_scale"] = scaler
    torch.save(blob, os.path.join(MODELS, fname))


# --------------------------------------------------------------------------
# training helpers - byte-identical to run_all.py so the scores reproduce
# --------------------------------------------------------------------------
def fit_mlp(X, y, tr, te, epochs=100, bs=128, lr=1e-3):
    seed_all()
    sc = StandardScaler().fit(X[tr])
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
    return balanced_accuracy_score(y[te], pred), m, (mu32, sd32)


def fit_cvae(ds, idx, cond_dim, epochs, n_batch=0, batch_lab=None,
             adv_lam=0.0, adv_w=200.0, bs=128, lr=1e-3):
    seed_all()
    model = CVAE(ds.counts.shape[1], cond_dim=cond_dim, n_batch=n_batch).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr)
    Xc, Xl = torch.from_numpy(ds.counts), torch.from_numpy(ds.lognorm)
    C, S = torch.from_numpy(ds.cond), torch.from_numpy(ds.size)
    B = torch.tensor(batch_lab, dtype=torch.long) if batch_lab is not None else None
    for ep in range(epochs):
        model.train()
        warm = min(1.0, (ep + 1) / 50)
        lam = adv_lam * min(1.0, ep / max(1, epochs * 0.3))
        perm = np.random.permutation(idx)
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            if len(b) < 2:
                continue
            bo = F.one_hot(B[b].to(DEVICE), n_batch).float() if n_batch else None
            c = C[b].to(DEVICE) if cond_dim else torch.zeros(len(b), 0, device=DEVICE)
            rate, mu, lv, z, dlog = model(Xl[b].to(DEVICE), c, S[b].to(DEVICE), lam, bo)
            loss = nb_loss(Xc[b].to(DEVICE), rate, model.log_theta) + warm * kl_normal(mu, lv)
            if dlog is not None and adv_w > 0:
                loss = loss + adv_w * F.cross_entropy(dlog, B[b].to(DEVICE))
            opt.zero_grad(); loss.backward(); opt.step()
        if (ep + 1) % max(1, epochs // 4) == 0:
            print(f"      epoch {ep+1}/{epochs}", flush=True)
    return model


t_start = time.time()

# ==========================================================================
#  the seven models already on disk - just describe them in the manifest
# ==========================================================================
EXISTING = [
    ("yam_vae.pt", dict(g=2000, cond_dim=0, n_batch=0), "3_VAE",
     "rebuilds a Yamanaka cell from a 64-number latent code", "yam_3_vae"),
    ("yam_cvae.pt", dict(g=2000, cond_dim=4, n_batch=0), "4_CVAE_NB",
     "rebuilds a Yamanaka cell given its 4 factor flags", "yam_4_cvae"),
    ("yam_cvae_loco.pt", dict(g=2000, cond_dim=4, n_batch=0), "4_CVAE_NB",
     "same, trained with SOKM/SOK/OM/SK/M held out entirely",
     "yam_4_cvae_heldout_combination"),
    ("yam_cvae_adv.pt", dict(g=2000, cond_dim=4, n_batch=6), "5_CVAE_adversarial",
     "Yamanaka CVAE with a gradient-reversal batch discriminator",
     "yam_5_cvae_adversarial"),
    ("nor_cvae.pt", dict(g=2000, cond_dim=105, n_batch=0), "4_CVAE_NB",
     "rebuilds a Norman cell given its perturbed-gene flags", "nor_4_cvae"),
    ("nor_cvae_loco.pt", dict(g=2000, cond_dim=105, n_batch=0), "4_CVAE_NB",
     "same, trained with the 10 commonest gene pairs held out entirely",
     "nor_4_cvae_heldout_combination"),
]
print("=" * 78)
print("describing the checkpoints that already exist")
print("=" * 78)
for fname, arch, model_name, what, exp in EXISTING:
    src = os.path.join(CKPT, fname)
    if not os.path.exists(src):
        print(f"  [missing] {fname}")
        continue
    dst = os.path.join(MODELS, fname)
    if not os.path.exists(dst):
        # re-wrap the bare state_dict in the self-describing format
        sd = torch.load(src, map_location="cpu")
        torch.save({"state_dict": sd, "arch": arch, "meta": {"experiment": exp}}, dst)
    r = RESULTS.get(exp, {})
    record(fname, file=fname, kind="torch", cls="CVAE", arch=arch, model=model_name,
           predicts=what, needs_scaler=False, experiment=exp,
           metric=r.get("metric"), value=r.get("value"))
    print(f"  {fname:22s} {model_name:20s} {r.get('metric','')}={r.get('value','')}")

# ==========================================================================
#  YAMANAKA - the models that were never saved
# ==========================================================================
print("\n" + "=" * 78)
print("YAMANAKA")
print("=" * 78)
yam = load_yamanaka("msc_screen")
y_age = (yam.meta["age"] == "Aged").to_numpy().astype(int)
combs = sorted(yam.meta["comb"].unique())
y_comb = pd.Categorical(yam.meta["comb"], categories=combs).codes
lib_codes = np.asarray(pd.Categorical(yam.meta["library"]).codes)
n_lib = int(lib_codes.max()) + 1
tr, te = random_split(len(yam))
print(yam, flush=True)

# ---- 1. PCA + logistic regression, age (the non-neural baseline) ----------
if not have("yam_pca_logreg_age.joblib"):
    print("\n  [1/7] PCA + LogReg, age", flush=True)
    t0 = time.time()
    p = PCA(50, random_state=0).fit(yam.lognorm[tr])
    clf = LogisticRegression(max_iter=3000).fit(p.transform(yam.lognorm[tr]), y_age[tr])
    acc = balanced_accuracy_score(y_age[te], clf.predict(p.transform(yam.lognorm[te])))
    joblib.dump({"pca": p, "clf": clf, "classes": ["Young", "Aged"]},
                os.path.join(MODELS, "yam_pca_logreg_age.joblib"))
    record("yam_pca_logreg_age.joblib", file="yam_pca_logreg_age.joblib", kind="sklearn",
           cls="PCA+LogisticRegression", model="1_PCA_LogReg",
           predicts="young vs aged from 2000 log-normalised genes",
           needs_scaler=False, experiment="yam_1_pca_logreg_age_random",
           metric="balanced_accuracy", value=round(float(acc), 4),
           note="input is lognorm, NOT standardised")
    print(f"        balanced accuracy {acc:.4f}  ({(time.time()-t0)/60:.1f} min)")

# ---- 2. MLP, age, random split (re-saved WITH its scaler) -----------------
if not have("yam_mlp_age_random.pt"):
    print("\n  [2/7] MLP, age, random split", flush=True)
    t0 = time.time()
    acc, m, sc = fit_mlp(yam.lognorm, y_age, tr, te, epochs=100)
    save_torch("yam_mlp_age_random.pt", m, dict(g=2000, n_class=2), scaler=sc,
               experiment="yam_2_mlp_age_random")
    record("yam_mlp_age_random.pt", file="yam_mlp_age_random.pt", kind="torch", cls="MLP",
           arch=dict(g=2000, n_class=2), model="2_MLP",
           predicts="young vs aged", needs_scaler=True,
           experiment="yam_2_mlp_age_random", metric="balanced_accuracy",
           value=round(float(acc), 4), classes=["Young", "Aged"])
    print(f"        balanced accuracy {acc:.4f}  ({(time.time()-t0)/60:.1f} min)")

# ---- 3. MLP, age, leave-one-experiment-out --------------------------------
y_exp = yam.meta["batch"].astype(str).to_numpy()
for ex in np.unique(y_exp):
    a, b = grouped_split(y_exp, ex)
    if len(b) < 50 or len(np.unique(y_age[b])) < 2:
        continue
    fname = f"yam_mlp_age_holdout_experiment_{ex}.pt"
    if have(fname):
        continue
    print(f"\n  [3/7] MLP, age, holding out experiment {ex}", flush=True)
    t0 = time.time()
    acc, m, sc = fit_mlp(yam.lognorm, y_age, a, b, epochs=100)
    save_torch(fname, m, dict(g=2000, n_class=2), scaler=sc,
               experiment="yam_2_mlp_age_grouped", holdout_experiment=str(ex))
    record(fname, file=fname, kind="torch", cls="MLP", arch=dict(g=2000, n_class=2),
           model="2_MLP", predicts=f"young vs aged, never saw experiment {ex}",
           needs_scaler=True, experiment="yam_2_mlp_age_grouped",
           metric="balanced_accuracy", value=round(float(acc), 4),
           classes=["Young", "Aged"])
    print(f"        balanced accuracy {acc:.4f}  ({(time.time()-t0)/60:.1f} min)")

# ---- 4. MLP, 16 combinations ---------------------------------------------
if not have("yam_mlp_combination.pt"):
    print("\n  [4/7] MLP, 16 combinations", flush=True)
    t0 = time.time()
    acc, m, sc = fit_mlp(yam.lognorm, y_comb, tr, te, epochs=100)
    save_torch("yam_mlp_combination.pt", m, dict(g=2000, n_class=len(combs)), scaler=sc,
               experiment="yam_2_mlp_combination")
    record("yam_mlp_combination.pt", file="yam_mlp_combination.pt", kind="torch", cls="MLP",
           arch=dict(g=2000, n_class=len(combs)), model="2_MLP",
           predicts=f"which of {len(combs)} factor combinations a cell received",
           needs_scaler=True, experiment="yam_2_mlp_combination",
           metric="balanced_accuracy", value=round(float(acc), 4),
           classes=list(combs), chance=round(1 / len(combs), 4))
    print(f"        balanced accuracy {acc:.4f}  ({(time.time()-t0)/60:.1f} min)")

# ---- 5. the adversarial sweep: 5 weights + the plain control --------------
print("\n  [5/7] adversarial sweep models", flush=True)
for w in [0.0, 50.0, 200.0, 1000.0, 5000.0]:
    fname = f"yam_cvae_adv_w{int(w)}.pt"
    if have(fname):
        continue
    print(f"    --- adversarial weight {w} ---", flush=True)
    t0 = time.time()
    m = fit_cvae(yam, tr, len(FACTORS), 150, n_batch=n_lib, batch_lab=lib_codes,
                 adv_lam=(1.0 if w > 0 else 0.0), adv_w=w)
    save_torch(fname, m, dict(g=2000, cond_dim=4, n_batch=n_lib), adv_weight=w,
               experiment=f"adv_w_{int(w)}")
    r = SWEEP.get(f"adv_w_{int(w)}", {})
    record(fname, file=fname, kind="torch", cls="CVAE",
           arch=dict(g=2000, cond_dim=4, n_batch=n_lib),
           model=("5_CVAE_batch_aware_decoder" if w == 0 else "5_CVAE_adversarial"),
           predicts=("batch-aware decoder, no adversary - the setting that actually "
                     "removes batch" if w == 0 else
                     f"batch-aware decoder plus adversary at weight {w:g}"),
           needs_scaler=False, experiment=f"adv_w_{int(w)}",
           metric="batch_probe_balanced_accuracy", value=r.get("batch_probe"),
           age_probe=r.get("age_probe"))
    print(f"        saved  ({(time.time()-t0)/60:.1f} min)")

if not have("yam_cvae_plain_no_batch_decoder.pt"):
    print("    --- plain CVAE control (no batch anywhere) ---", flush=True)
    t0 = time.time()
    m = fit_cvae(yam, tr, len(FACTORS), 150, n_batch=0)
    save_torch("yam_cvae_plain_no_batch_decoder.pt", m,
               dict(g=2000, cond_dim=4, n_batch=0),
               experiment="plain_cvae_no_batch_decoder")
    r = SWEEP.get("plain_cvae_no_batch_decoder", {})
    record("yam_cvae_plain_no_batch_decoder.pt",
           file="yam_cvae_plain_no_batch_decoder.pt", kind="torch", cls="CVAE",
           arch=dict(g=2000, cond_dim=4, n_batch=0), model="4_CVAE_NB",
           predicts="matched control for the sweep: 150 epochs, no batch information",
           needs_scaler=False, experiment="plain_cvae_no_batch_decoder",
           metric="batch_probe_balanced_accuracy", value=r.get("batch_probe"),
           age_probe=r.get("age_probe"))
    print(f"        saved  ({(time.time()-t0)/60:.1f} min)")

del yam
import gc
gc.collect()

# ==========================================================================
#  NORMAN
# ==========================================================================
need_norman = not (have("nor_pca_logreg_perturbation.joblib")
                   and have("nor_mlp_perturbation.pt"))
if need_norman:
    print("\n" + "=" * 78)
    print("NORMAN")
    print("=" * 78)
    nor = load_norman(max_cells=45000)
    perts = sorted(nor.meta["pert_name"].unique())
    y_pert = pd.Categorical(nor.meta["pert_name"], categories=perts).codes
    ntr, nte = random_split(len(nor))
    print(nor, flush=True)

    if not os.path.exists(os.path.join(MODELS, "nor_pca_logreg_perturbation.joblib")):
        print("\n  [6/7] PCA + LogReg, 237 perturbations", flush=True)
        t0 = time.time()
        p = PCA(50, random_state=0).fit(nor.lognorm[ntr])
        clf = LogisticRegression(max_iter=3000).fit(p.transform(nor.lognorm[ntr]), y_pert[ntr])
        acc = balanced_accuracy_score(y_pert[nte], clf.predict(p.transform(nor.lognorm[nte])))
        joblib.dump({"pca": p, "clf": clf, "classes": list(perts)},
                    os.path.join(MODELS, "nor_pca_logreg_perturbation.joblib"))
        record("nor_pca_logreg_perturbation.joblib",
               file="nor_pca_logreg_perturbation.joblib", kind="sklearn",
               cls="PCA+LogisticRegression", model="1_PCA_LogReg",
               predicts=f"which of {len(perts)} perturbations a cell received",
               needs_scaler=False, experiment="nor_1_pca_logreg_perturbation",
               metric="balanced_accuracy", value=round(float(acc), 4),
               chance=round(1 / len(perts), 5), note="input is lognorm, NOT standardised")
        print(f"        balanced accuracy {acc:.4f}  ({(time.time()-t0)/60:.1f} min)")

    if not os.path.exists(os.path.join(MODELS, "nor_mlp_perturbation.pt")):
        print("\n  [7/7] MLP, 237 perturbations", flush=True)
        t0 = time.time()
        acc, m, sc = fit_mlp(nor.lognorm, y_pert, ntr, nte, epochs=60)
        save_torch("nor_mlp_perturbation.pt", m, dict(g=2000, n_class=len(perts)),
                   scaler=sc, experiment="nor_2_mlp_perturbation")
        record("nor_mlp_perturbation.pt", file="nor_mlp_perturbation.pt", kind="torch",
               cls="MLP", arch=dict(g=2000, n_class=len(perts)), model="2_MLP",
               predicts=f"which of {len(perts)} perturbations a cell received",
               needs_scaler=True, experiment="nor_2_mlp_perturbation",
               metric="balanced_accuracy", value=round(float(acc), 4),
               classes=list(perts), chance=round(1 / len(perts), 5))
        print(f"        balanced accuracy {acc:.4f}  ({(time.time()-t0)/60:.1f} min)")

# ==========================================================================
print("\n" + "=" * 78)
print(f"DONE - {len(manifest)} models in models/   total {(time.time()-t_start)/60:.1f} min")
print("=" * 78)
tot = sum(os.path.getsize(os.path.join(MODELS, f)) for f in os.listdir(MODELS))
for k in sorted(manifest):
    e = manifest[k]
    print(f"  {k:42s} {str(e.get('model','')):30s} {e.get('metric','')}={e.get('value','')}")
print(f"\n  total size {tot/1e6:.0f} MB")
print(f"  manifest: {MANIFEST}")
