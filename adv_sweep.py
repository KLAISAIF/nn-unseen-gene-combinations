"""Adversarial strength sweep: can batch be removed without losing age?

In this dataset every library contains only one age group, so batch and age are
confounded. This sweep measures the trade-off directly: across a range of adversarial
weights, how far does the batch probe fall, and how much age goes with it?

  batch falls while age holds  -> a tuning problem
  batch and age fall together  -> they are the same information (confounded)

Self-contained on purpose: importing run_all would re-execute every experiment.
"""
import os, sys, time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nn_lib import (DEVICE, CVAE, Results, load_yamanaka, nb_loss, kl_normal,
                      random_split, seed_all, FACTORS)

HERE = os.path.dirname(os.path.abspath(__file__))
R = Results(os.path.join(HERE, "results", "adv_sweep.json"))
EPOCHS = 150


def train(ds, idx, cond_dim, epochs, n_batch, batch_lab, adv_lam, adv_w, bs=128, lr=1e-3):
    seed_all()
    model = CVAE(ds.counts.shape[1], cond_dim=cond_dim, n_batch=n_batch).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr)
    Xc, Xl = torch.from_numpy(ds.counts), torch.from_numpy(ds.lognorm)
    C, S = torch.from_numpy(ds.cond), torch.from_numpy(ds.size)
    B = torch.tensor(batch_lab, dtype=torch.long)
    for ep in range(epochs):
        model.train()
        warm = min(1.0, (ep + 1) / 50)
        lam = adv_lam * min(1.0, ep / max(1, epochs * 0.3))
        perm = np.random.permutation(idx)
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            if len(b) < 2:
                continue
            bo = F.one_hot(B[b].to(DEVICE), n_batch).float()
            rate, mu, lv, z, dlog = model(Xl[b].to(DEVICE), C[b].to(DEVICE),
                                          S[b].to(DEVICE), lam, bo)
            loss = nb_loss(Xc[b].to(DEVICE), rate, model.log_theta) + warm * kl_normal(mu, lv)
            if adv_w > 0:
                loss = loss + adv_w * F.cross_entropy(dlog, B[b].to(DEVICE))
            opt.zero_grad(); loss.backward(); opt.step()
        if (ep + 1) % 50 == 0:
            print(f"    epoch {ep+1}/{epochs}", flush=True)
    return model


@torch.no_grad()
def latent(model, ds):
    model.eval()
    Xl = torch.from_numpy(ds.lognorm)
    return np.concatenate([model.encode(Xl[i:i + 512].to(DEVICE))[0].cpu().numpy()
                           for i in range(0, len(ds.lognorm), 512)])


def probe(z, lab):
    tr, te = random_split(len(z))
    zs = StandardScaler().fit_transform(z)
    clf = LogisticRegression(max_iter=2000).fit(zs[tr], lab[tr])
    return float(balanced_accuracy_score(lab[te], clf.predict(zs[te])))


yam = load_yamanaka("msc_screen")
y_age = (yam.meta["age"] == "Aged").to_numpy().astype(int)
lib_codes = np.asarray(pd.Categorical(yam.meta["library"]).codes)
nb = int(lib_codes.max()) + 1
tr, _ = random_split(len(yam))
print(f"libraries={nb}  chance batch probe={1/nb:.3f}  cells={len(yam)}", flush=True)

for w in [0.0, 50.0, 200.0, 1000.0, 5000.0]:
    name = f"adv_w_{int(w)}"
    if R.done(name):
        print(f"[skip] {name}", flush=True); continue
    print(f"\n--- adversarial weight {w} ---", flush=True)
    t0 = time.time()
    m = train(yam, tr, len(FACTORS), EPOCHS, nb, lib_codes,
              adv_lam=(1.0 if w > 0 else 0.0), adv_w=w)
    z = latent(m, yam)
    R.add(experiment=name, adv_weight=w, epochs=EPOCHS,
          batch_probe=round(probe(z, lib_codes), 4),
          age_probe=round(probe(z, y_age), 4),
          chance_batch=round(1 / nb, 4), chance_age=0.5,
          minutes=round((time.time() - t0) / 60, 2))

d = pd.DataFrame(R.rows).sort_values("adv_weight")
print("\n" + "=" * 72)
print("TRADE-OFF: batch removal vs age retention")
print("=" * 72)
print(d[["adv_weight", "batch_probe", "age_probe", "minutes"]].to_string(index=False))
base = d[d.adv_weight == 0]
if len(base):
    b0, a0 = float(base.batch_probe.iloc[0]), float(base.age_probe.iloc[0])
    d["batch_removed"] = (b0 - d.batch_probe).round(4)
    d["age_lost"] = (a0 - d.age_probe).round(4)
    d["age_lost_per_batch_removed"] = (d.age_lost / d.batch_removed.replace(0, np.nan)).round(2)
    print("\n" + d[["adv_weight", "batch_removed", "age_lost",
                    "age_lost_per_batch_removed"]].to_string(index=False))
    print("\nnear 0  -> batch removed cheaply: it was a tuning problem")
    print("near 1  -> age is lost as fast as batch: they are the same information")
d.to_csv(os.path.join(HERE, "results", "adv_sweep.csv"), index=False)
print(f"\nwrote {os.path.join(HERE, 'results', 'adv_sweep.csv')}")
