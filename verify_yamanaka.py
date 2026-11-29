"""The same three verification tests, applied to the Yamanaka side of the comparison.

The headline of this project is a COMPARISON: r = 0.435 on Norman against r = 0.074 on
Yamanaka. Verifying only the Norman number is half a verification. If the Yamanaka number
also beats its own condition-blind baseline by a similar margin, the two datasets are not
as different as claimed.

The Yamanaka held-out model was not checkpointed during the main run, so this retrains it
with the identical settings (seed 0, 300 epochs, hold out SOKM/SOK/OM/SK/M) and then runs:

  1  REPRODUCE   does it give back 0.0741?
  2  MISMATCH    5x5 predicted-combination vs true-combination matrix.
  3  GENERIC     an 'average perturbation' condition that ignores which one was asked for.

Takes about 13 minutes on CPU.
"""
import os
import sys
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nn_lib import (DEVICE, CVAE, load_yamanaka, nb_loss, kl_normal, seed_all,
                    FACTORS, load_state)

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT = os.path.join(HERE, "models", "yam_cvae_loco.pt")
HELD = ["SOKM", "SOK", "OM", "SK", "M"]
EPOCHS = 300
REPORTED = 0.0741

yam = load_yamanaka("msc_screen")
comb = yam.meta["comb"].to_numpy()
keep = ~yam.meta["comb"].isin(HELD).to_numpy()
tr = np.where(keep)[0]

print(f"cells={len(yam)}  training={len(tr)}  held-out={len(yam) - len(tr)}")
bad = int(np.sum(np.isin(comb[tr], HELD)))
print(f"[leakage] held-out-combination cells in training set: {bad}  "
      f"({'PASS' if bad == 0 else 'FAIL'})")
for h in HELD:
    print(f"  {h:6s} {int((comb == h).sum()):5d} cells")

# ---------------------------------------------------------------------------
# train (or reuse) with exactly the settings run_all.py used
# ---------------------------------------------------------------------------
g = yam.counts.shape[1]
model = CVAE(g, cond_dim=len(FACTORS), n_batch=0).to(DEVICE)

if os.path.exists(CKPT):
    model.load_state_dict(load_state(CKPT))
    print(f"\nreusing {CKPT}")
else:
    print(f"\ntraining {EPOCHS} epochs (same seed and settings as the main run)...")
    seed_all()
    model = CVAE(g, cond_dim=len(FACTORS), n_batch=0).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    Xc, Xl = torch.from_numpy(yam.counts), torch.from_numpy(yam.lognorm)
    C, S = torch.from_numpy(yam.cond), torch.from_numpy(yam.size)
    for ep in range(EPOCHS):
        model.train()
        warm = min(1.0, (ep + 1) / 50)
        perm = np.random.permutation(tr)
        tot = 0.0
        for i in range(0, len(perm), 128):
            b = perm[i:i + 128]
            if len(b) < 2:
                continue
            rate, mu, lv, z, _ = model(Xl[b].to(DEVICE), C[b].to(DEVICE), S[b].to(DEVICE))
            loss = nb_loss(Xc[b].to(DEVICE), rate, model.log_theta) + warm * kl_normal(mu, lv)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item()
        if (ep + 1) % 50 == 0:
            print(f"    epoch {ep+1}/{EPOCHS}  loss {tot/max(1,len(perm)//128):.1f}", flush=True)
    torch.save(model.state_dict(), CKPT)
model.eval()

# ---------------------------------------------------------------------------
ctrl = np.where(comb == "NT")[0]
print(f"\ncontrol ('NT') cells = {len(ctrl)}")


@torch.no_grad()
def predicted_profile(cond_vec):
    Xl = torch.from_numpy(np.ascontiguousarray(yam.lognorm[ctrl]))
    c = torch.from_numpy(np.tile(cond_vec, (len(ctrl), 1)).astype(np.float32))
    out = []
    for i in range(0, len(ctrl), 512):
        mu, _ = model.encode(Xl[i:i + 512].to(DEVICE))
        out.append((model.decode_scale(mu, c[i:i + 512].to(DEVICE)) * 1e4).cpu().numpy())
    return np.concatenate(out).mean(0)


def cp10k_mean(ix):
    return (yam.counts[ix] / np.maximum(yam.size[ix], 1)[:, None] * 1e4).mean(0)


def r(a, b):
    if a.std() < 1e-12 or b.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


ctrl_mean = cp10k_mean(ctrl)
pred_shift, true_shift, used = {}, {}, []
for h in HELD:
    ti = np.where(comb == h)[0]
    if len(ti) < 20:
        print(f"  [skip] {h}: {len(ti)} cells")
        continue
    used.append(h)
    cond = np.array([1.0 if f in h else 0.0 for f in FACTORS], dtype=np.float32)
    pred_shift[h] = predicted_profile(cond) - ctrl_mean
    true_shift[h] = cp10k_mean(ti) - ctrl_mean

matched = {h: r(pred_shift[h], true_shift[h]) for h in used}
mean_matched = float(np.mean(list(matched.values())))

print("\n" + "=" * 74)
print("TEST 1 - REPRODUCE")
print("=" * 74)
for h in used:
    print(f"  {h:8s} {matched[h]:+.4f}")
print(f"\n  mean = {mean_matched:+.4f}   reported = {REPORTED:+.4f}   "
      f"diff = {abs(mean_matched - REPORTED):.4f}")

M = np.array([[r(pred_shift[a], true_shift[b]) for b in used] for a in used])
diag = np.diag(M)
off = M[~np.eye(len(used), dtype=bool)]

print("\n" + "=" * 74)
print("TEST 2 - SPECIFICITY: predicted (rows) vs TRUE (columns)")
print("=" * 74)
print(f"{'predicted':>10s}" + "".join(f"{b:>9s}" for b in used))
for i, a in enumerate(used):
    print(f"{a:>10s}" + "".join(f"{M[i, j]:+9.3f}" for j in range(len(used))))
print(f"\n  matched    mean {diag.mean():+.4f}")
print(f"  mismatched mean {off.mean():+.4f}   max {off.max():+.4f}")
print(f"  margin          {diag.mean() - off.mean():+.4f}")

rank = [int((M[i] > M[i, i]).sum()) + 1 for i in range(len(used))]
print(f"  best-match hits: {sum(1 for x in rank if x == 1)}/{len(used)}  "
      f"(ranks {rank})")

rs = np.random.RandomState(0)
obs = diag.mean() - off.mean()
null = []
for _ in range(5000):
    pm = rs.permutation(len(used))
    d = np.array([M[i, pm[i]] for i in range(len(used))])
    null.append(d.mean() - off.mean())
pval = (np.sum(np.array(null) >= obs) + 1) / (len(null) + 1)
print(f"  permutation p = {pval:.4f}")

tr_comb = yam.cond[tr]
gen = tr_comb.mean(0).astype(np.float32)
gen_shift = predicted_profile(gen) - ctrl_mean
mean_gen = float(np.mean([r(gen_shift, true_shift[h]) for h in used]))
zero_shift = predicted_profile(np.zeros(len(FACTORS), dtype=np.float32)) - ctrl_mean
zero_r = float(np.mean([r(zero_shift, true_shift[h]) for h in used]))

print("\n" + "=" * 74)
print("TEST 3 - CONDITION-BLIND CONTROLS")
print("=" * 74)
print(f"  'average perturbation' condition  mean r = {mean_gen:+.4f}")
print(f"  all-zero (control) condition      mean r = {zero_r:+.4f}")
print(f"  asking for the RIGHT combination  mean r = {mean_matched:+.4f}")
print(f"\n  gain from naming the correct combination: {mean_matched - mean_gen:+.4f}")

print("\n" + "=" * 74)
print("SIDE BY SIDE WITH NORMAN")
print("=" * 74)
print(f"{'':36s}{'Norman':>10s}{'Yamanaka':>11s}")
print(f"{'matched r':36s}{0.4348:>10.4f}{mean_matched:>11.4f}")
print(f"{'condition-blind baseline':36s}{0.2407:>10.4f}{mean_gen:>11.4f}")
print(f"{'gain from the correct label':36s}{0.1941:>10.4f}{mean_matched - mean_gen:>11.4f}")
print(f"{'specificity margin':36s}{0.4215:>10.4f}{obs:>11.4f}")
print(f"{'permutation p':36s}{0.0002:>10.4f}{pval:>11.4f}")

pd.DataFrame(M, index=used, columns=used).to_csv(
    os.path.join(HERE, "results", "yamanaka_specificity_matrix.csv"))
pd.DataFrame({"combination": used,
              "matched_r": [matched[h] for h in used],
              "generic_cond_r": [r(gen_shift, true_shift[h]) for h in used],
              "rank_of_own_truth": rank}).to_csv(
    os.path.join(HERE, "results", "yamanaka_verification.csv"), index=False)
print("\nwrote results/yamanaka_verification.csv and results/yamanaka_specificity_matrix.csv")
