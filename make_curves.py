"""Record proper per-epoch training curves.

The original runs printed the loss only every 25-50 epochs, and the classifiers logged no
loss at all, so there is not enough to draw a training curve. The submission asks for one.

This re-runs three models with the SAME seed and SAME settings as the saved versions, but
logging every epoch. Because the seed is fixed, the trajectory recorded here is the one the
already-saved model actually followed - no model is replaced, only its history is recovered.

Validation is recorded alongside training loss, so the curves show whether the models
overfit, which is the point of showing a curve at all.

Writes results/curves.json. Resumable: a curve already present is skipped.
"""
import os
import sys
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nn_lib import (DEVICE, CVAE, MLP, load_yamanaka, load_norman, nb_loss, kl_normal,
                    random_split, seed_all, FACTORS)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "curves.json")
curves = json.load(open(OUT)) if os.path.exists(OUT) else {}


def store(name, **kw):
    curves[name] = kw
    json.dump(curves, open(OUT, "w"), indent=1)
    print(f"  [saved curve] {name}", flush=True)


@torch.no_grad()
def expl_var(model, ds, idx, cond_dim):
    model.eval()
    Xl = torch.from_numpy(np.ascontiguousarray(ds.lognorm[idx]))
    C = torch.from_numpy(np.ascontiguousarray(ds.cond[idx]))
    S = torch.from_numpy(np.ascontiguousarray(ds.size[idx]))
    pred = []
    for i in range(0, len(idx), 512):
        mu, _ = model.encode(Xl[i:i + 512].to(DEVICE))
        c = C[i:i + 512].to(DEVICE) if cond_dim else torch.zeros(mu.shape[0], 0, device=DEVICE)
        pred.append(model.decode(mu, c, S[i:i + 512].to(DEVICE)).cpu().numpy())
    pred = np.concatenate(pred)
    true = ds.counts[idx]
    return float(1 - np.var(true - pred) / max(np.var(true), 1e-12))


# ---------------------------------------------------------------- 1. MLP
if "mlp_age_yamanaka" not in curves:
    print("[1/3] MLP, Yamanaka age, 100 epochs - logging every epoch", flush=True)
    yam = load_yamanaka("msc_screen")
    y = (yam.meta["age"] == "Aged").to_numpy().astype(int)
    tr, te = random_split(len(yam))
    seed_all()
    sc = StandardScaler().fit(yam.lognorm[tr])
    mu32 = sc.mean_.astype(np.float32)
    sd32 = np.maximum(sc.scale_, 1e-8).astype(np.float32)
    Xt = torch.from_numpy((yam.lognorm - mu32) / sd32)
    yt = torch.tensor(y, dtype=torch.long)
    m = MLP(2000, 2).to(DEVICE)
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    tr_loss, te_loss, te_acc = [], [], []
    t0 = time.time()
    for ep in range(100):
        m.train()
        perm = np.random.permutation(tr)
        tot = n = 0.0
        for i in range(0, len(perm), 128):
            b = perm[i:i + 128]
            if len(b) < 2:
                continue
            loss = F.cross_entropy(m(Xt[b].to(DEVICE)), yt[b].to(DEVICE))
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss) * len(b); n += len(b)
        m.eval()
        with torch.no_grad():
            lo = m(Xt[te].to(DEVICE))
            te_loss.append(float(F.cross_entropy(lo, yt[te].to(DEVICE))))
            te_acc.append(float(balanced_accuracy_score(y[te], lo.argmax(1).cpu().numpy())))
        tr_loss.append(tot / max(n, 1))
        if (ep + 1) % 20 == 0:
            print(f"    epoch {ep+1}/100  train {tr_loss[-1]:.4f}  "
                  f"test {te_loss[-1]:.4f}  acc {te_acc[-1]:.4f}", flush=True)
    store("mlp_age_yamanaka", model="2_MLP", dataset="yamanaka", epochs=100,
          train_loss=tr_loss, test_loss=te_loss, test_balanced_accuracy=te_acc,
          final=te_acc[-1], minutes=round((time.time() - t0) / 60, 2),
          loss_name="cross-entropy")
    del yam, Xt
    import gc; gc.collect()

# ---------------------------------------------------------------- 2. CVAE yamanaka
if "cvae_yamanaka" not in curves:
    print("\n[2/3] CVAE, Yamanaka, 300 epochs - logging every epoch", flush=True)
    yam = load_yamanaka("msc_screen")
    tr, te = random_split(len(yam))
    seed_all()
    m = CVAE(2000, cond_dim=len(FACTORS), n_batch=0).to(DEVICE)
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    Xc, Xl = torch.from_numpy(yam.counts), torch.from_numpy(yam.lognorm)
    C, S = torch.from_numpy(yam.cond), torch.from_numpy(yam.size)
    nb_hist, kl_hist, ev_ep, ev_val = [], [], [], []
    t0 = time.time()
    for ep in range(300):
        m.train()
        warm = min(1.0, (ep + 1) / 50)
        perm = np.random.permutation(tr)
        snb = skl = n = 0.0
        for i in range(0, len(perm), 128):
            b = perm[i:i + 128]
            if len(b) < 2:
                continue
            rate, mu, lv, z, _ = m(Xl[b].to(DEVICE), C[b].to(DEVICE), S[b].to(DEVICE))
            L_nb = nb_loss(Xc[b].to(DEVICE), rate, m.log_theta)
            L_kl = kl_normal(mu, lv)
            loss = L_nb + warm * L_kl
            opt.zero_grad(); loss.backward(); opt.step()
            snb += float(L_nb) * len(b); skl += float(L_kl) * len(b); n += len(b)
        nb_hist.append(snb / max(n, 1)); kl_hist.append(skl / max(n, 1))
        if (ep + 1) % 10 == 0:
            ev_ep.append(ep + 1); ev_val.append(expl_var(m, yam, te, len(FACTORS)))
            if (ep + 1) % 60 == 0:
                print(f"    epoch {ep+1}/300  NB {nb_hist[-1]:.1f}  KL {kl_hist[-1]:.1f}  "
                      f"heldout EV {ev_val[-1]:.4f}", flush=True)
    store("cvae_yamanaka", model="4_CVAE_NB", dataset="yamanaka", epochs=300,
          nb_loss=nb_hist, kl=kl_hist, val_epochs=ev_ep, val_explained_variance=ev_val,
          final=ev_val[-1], minutes=round((time.time() - t0) / 60, 2),
          loss_name="negative binomial NLL")
    del yam, Xc, Xl
    import gc; gc.collect()

# ---------------------------------------------------------------- 3. CVAE norman
if "cvae_norman" not in curves:
    print("\n[3/3] CVAE, Norman, 150 epochs - logging every epoch", flush=True)
    nor = load_norman(max_cells=45000)
    tr, te = random_split(len(nor))
    nd = nor.cond.shape[1]
    seed_all()
    m = CVAE(2000, cond_dim=nd, n_batch=0).to(DEVICE)
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    Xc, Xl = torch.from_numpy(nor.counts), torch.from_numpy(nor.lognorm)
    C, S = torch.from_numpy(nor.cond), torch.from_numpy(nor.size)
    nb_hist, kl_hist, ev_ep, ev_val = [], [], [], []
    t0 = time.time()
    for ep in range(150):
        m.train()
        warm = min(1.0, (ep + 1) / 50)
        perm = np.random.permutation(tr)
        snb = skl = n = 0.0
        for i in range(0, len(perm), 128):
            b = perm[i:i + 128]
            if len(b) < 2:
                continue
            rate, mu, lv, z, _ = m(Xl[b].to(DEVICE), C[b].to(DEVICE), S[b].to(DEVICE))
            L_nb = nb_loss(Xc[b].to(DEVICE), rate, m.log_theta)
            L_kl = kl_normal(mu, lv)
            loss = L_nb + warm * L_kl
            opt.zero_grad(); loss.backward(); opt.step()
            snb += float(L_nb) * len(b); skl += float(L_kl) * len(b); n += len(b)
        nb_hist.append(snb / max(n, 1)); kl_hist.append(skl / max(n, 1))
        if (ep + 1) % 10 == 0:
            ev_ep.append(ep + 1); ev_val.append(expl_var(m, nor, te[:6000], nd))
            if (ep + 1) % 30 == 0:
                print(f"    epoch {ep+1}/150  NB {nb_hist[-1]:.1f}  KL {kl_hist[-1]:.1f}  "
                      f"heldout EV {ev_val[-1]:.4f}", flush=True)
    store("cvae_norman", model="4_CVAE_NB", dataset="norman", epochs=150,
          nb_loss=nb_hist, kl=kl_hist, val_epochs=ev_ep, val_explained_variance=ev_val,
          final=ev_val[-1], minutes=round((time.time() - t0) / 60, 2),
          loss_name="negative binomial NLL")

print("\nDONE - curves in results/curves.json")
for k, v in curves.items():
    print(f"  {k:20s} {v['epochs']:4d} epochs  {v['minutes']:5.1f} min  final={v['final']:.4f}")
