"""Control for the sweep: same 150 epochs, but WITHOUT the batch-aware decoder.

The sweep's adv_weight=0 row already has the batch one-hot fed to the decoder, so it
cannot show how much that architectural change did on its own. This runs the plain
CVAE at the same epoch count so the three settings are directly comparable:

  A  plain CVAE                      (no batch anywhere)
  B  batch-aware decoder             (sweep row adv_weight=0)
  C  batch-aware decoder + adversary (sweep rows adv_weight>0)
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

yam = load_yamanaka("msc_screen")
y_age = (yam.meta["age"] == "Aged").to_numpy().astype(int)
lib_codes = np.asarray(pd.Categorical(yam.meta["library"]).codes)
nb = int(lib_codes.max()) + 1
tr, _ = random_split(len(yam))


def probe(z, lab):
    a, b = random_split(len(z))
    zs = StandardScaler().fit_transform(z)
    return float(balanced_accuracy_score(
        lab[b], LogisticRegression(max_iter=2000).fit(zs[a], lab[a]).predict(zs[b])))


if not R.done("plain_cvae_no_batch_decoder"):
    seed_all()
    m = CVAE(yam.counts.shape[1], cond_dim=len(FACTORS), n_batch=0).to(DEVICE)
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    Xc, Xl = torch.from_numpy(yam.counts), torch.from_numpy(yam.lognorm)
    C, S = torch.from_numpy(yam.cond), torch.from_numpy(yam.size)
    t0 = time.time()
    for ep in range(EPOCHS):
        m.train()
        warm = min(1.0, (ep + 1) / 50)
        perm = np.random.permutation(tr)
        for i in range(0, len(perm), 128):
            b = perm[i:i + 128]
            if len(b) < 2:
                continue
            rate, mu, lv, z, _ = m(Xl[b].to(DEVICE), C[b].to(DEVICE), S[b].to(DEVICE))
            loss = nb_loss(Xc[b].to(DEVICE), rate, m.log_theta) + warm * kl_normal(mu, lv)
            opt.zero_grad(); loss.backward(); opt.step()
        if (ep + 1) % 50 == 0:
            print(f"  epoch {ep+1}/{EPOCHS}", flush=True)
    m.eval()
    with torch.no_grad():
        z = np.concatenate([m.encode(Xl[i:i + 512].to(DEVICE))[0].cpu().numpy()
                            for i in range(0, len(Xl), 512)])
    R.add(experiment="plain_cvae_no_batch_decoder", adv_weight=-1, epochs=EPOCHS,
          batch_probe=round(probe(z, lib_codes), 4),
          age_probe=round(probe(z, y_age), 4),
          chance_batch=round(1 / nb, 4), chance_age=0.5,
          minutes=round((time.time() - t0) / 60, 2))

d = pd.DataFrame(R.rows).sort_values("adv_weight")
plain = d[d.adv_weight == -1]
print("\n" + "=" * 78)
print("CONTROLLED COMPARISON — all at 150 epochs")
print("=" * 78)
print(d[["experiment", "batch_probe", "age_probe"]].to_string(index=False))
if len(plain):
    b0, a0 = float(plain.batch_probe.iloc[0]), float(plain.age_probe.iloc[0])
    d2 = d[d.adv_weight >= 0].copy()
    d2["batch_removed"] = (b0 - d2.batch_probe).round(4)
    d2["age_lost"] = (a0 - d2.age_probe).round(4)
    d2["age_lost_per_batch_removed"] = (d2.age_lost / d2.batch_removed.replace(0, np.nan)).round(2)
    print(f"\nbaseline (plain CVAE): batch {b0:.4f}  age {a0:.4f}")
    print(d2[["adv_weight", "batch_probe", "age_probe", "batch_removed",
              "age_lost", "age_lost_per_batch_removed"]].to_string(index=False))
    print("\nratio near 0 -> batch removed cheaply (tuning problem)")
    print("ratio near 1 -> age lost as fast as batch (confounded)")
d.to_csv(os.path.join(HERE, "results", "adv_sweep.csv"), index=False)
