"""Independent verification of nor_4_cvae_heldout_combination (reported r = 0.4348).

The worry this script answers: the metric correlates a PREDICTED expression shift with a
TRUE expression shift. Most perturbations push cells in a broadly similar direction
(stress / proliferation programmes), so a model that ignores its condition input and
always predicts "some generic perturbation" could still score a positive correlation.
If that is what happened, 0.4348 means nothing.

Three tests:

  1  REPRODUCE   recompute the matched correlations from the saved checkpoint.
  2  MISMATCH    the full 10x10 matrix of predicted-pair vs true-pair correlations.
                 matched = diagonal, mismatched = off-diagonal.
                 If diagonal is not clearly higher, the result is NOT specific.
  3  GENERIC     a "mean perturbation" condition vector, i.e. deliberately ignoring
                 which pair was asked for. Its score is the real floor for test 1.

Also re-checks that the 10 held-out pairs were genuinely absent from training.

Written to load ONLY the control cells and the 10 held-out pairs, not all 45,000 cells,
so it runs in a few hundred MB.
"""
import os
import sys
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nn_lib import DEVICE, CVAE, DATA, SEED, parse_norman, load_state

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT = os.path.join(HERE, "models", "nor_cvae_loco.pt")
MAX_CELLS = 45000           # must match NORMAN_MAX in run_all.py
REPORTED = 0.4348


# ---------------------------------------------------------------------------
# 1. rebuild the exact metadata / vocabulary / subsample used in the real run
# ---------------------------------------------------------------------------
meta = pd.read_parquet(os.path.join(DATA, "norman__meta.parquet")).reset_index(drop=True)
keep = meta["guide_identity"].notna().to_numpy()
if "good_coverage" in meta.columns:
    keep &= meta["good_coverage"].fillna(False).infer_objects(copy=False).to_numpy().astype(bool)
rows = np.where(keep)[0]
meta = meta.iloc[rows].reset_index(drop=True)

if len(meta) > MAX_CELLS:
    rng = np.random.RandomState(SEED)
    sel = np.sort(rng.choice(len(meta), MAX_CELLS, replace=False))
    rows = rows[sel]
    meta = meta.iloc[sel].reset_index(drop=True)

meta["pert"] = meta["guide_identity"].map(parse_norman)
meta["n_pert"] = meta["pert"].map(len)
meta["pert_name"] = meta["pert"].map(lambda s: "+".join(sorted(s)) if s else "CTRL")
vocab = sorted({g for s in meta["pert"] for g in s})
vi = {g: i for i, g in enumerate(vocab)}
nd = len(vocab)
print(f"cells={len(meta)}  genes_in_vocab={nd}  (run_all reported dim=105)")

pairs = meta[meta["n_pert"] == 2]["pert_name"].value_counts().head(10).index.tolist()
train_mask = ~meta["pert_name"].isin(pairs).to_numpy()
pname = meta["pert_name"].to_numpy()

print("\n--- held-out pairs and their cell counts ---")
for p in pairs:
    print(f"  {p:22s} {int((pname == p).sum()):5d} cells")
print(f"training cells  = {int(train_mask.sum())}")
print(f"held-out cells  = {int((~train_mask).sum())}")

# leakage check: not one cell of a held-out pair may be in the training set
bad = int(np.sum(train_mask & np.isin(pname, pairs)))
print(f"\n[leakage] held-out-pair cells present in training set: {bad}  "
      f"({'PASS' if bad == 0 else 'FAIL'})")

# the single genes DO appear in training - that is the point of the task
singles = {g for s in meta.loc[train_mask, "pert"] for g in s}
for p in pairs[:3]:
    a, b = p.split("+")
    print(f"  {p:22s} -> {a} seen alone/elsewhere: {a in singles}, "
          f"{b} seen alone/elsewhere: {b in singles}")


# ---------------------------------------------------------------------------
# 2. load expression for ONLY the cells we need
# ---------------------------------------------------------------------------
need_names = ["CTRL"] + pairs
need_local = np.where(np.isin(pname, need_names))[0]
need_global = rows[need_local]
order = np.argsort(need_global)

big = np.load(os.path.join(DATA, "norman__X_counts_hvg.npy"), mmap_mode="r")
counts = np.ascontiguousarray(big[need_global[order]]).astype(np.float32)
inv = np.empty(len(order), dtype=np.int64)
inv[order] = np.arange(len(order))
counts = counts[inv]                      # back to the order of need_local
del big

size = np.maximum(counts.sum(1), 1).astype(np.float32)
lognorm = np.log1p(counts / size[:, None] * 1e4).astype(np.float32)
sub_name = pname[need_local]
print(f"\nloaded {counts.shape[0]} cells x {counts.shape[1]} genes "
      f"({counts.nbytes / 1e6:.0f} MB) instead of all {len(meta)}")

ctrl = np.where(sub_name == "CTRL")[0]
print(f"control cells = {len(ctrl)}")
if len(ctrl) == 0:
    sys.exit("no control cells - cannot verify")


# ---------------------------------------------------------------------------
# 3. load the trained model
# ---------------------------------------------------------------------------
sd = load_state(CKPT)
g = sd["dec.6.bias"].shape[0]          # decoder is Linear,BN,ReLU,Linear,BN,ReLU,Linear
in_dim = sd["dec.0.weight"].shape[1]
latent = sd["mu.bias"].shape[0]
print(f"\ncheckpoint: genes={g} latent={latent} decoder_input={in_dim} "
      f"-> cond_dim={in_dim - latent}")
assert in_dim - latent == nd, "condition width does not match the rebuilt vocabulary"

model = CVAE(g, cond_dim=nd, n_batch=0).to(DEVICE)
model.load_state_dict(sd)
model.eval()


@torch.no_grad()
def predicted_profile(cond_vec):
    """Encode every control cell, force the condition, decode. Returns CP10K mean."""
    Xl = torch.from_numpy(lognorm[ctrl])
    c = torch.from_numpy(np.tile(cond_vec, (len(ctrl), 1)).astype(np.float32))
    out = []
    for i in range(0, len(ctrl), 512):
        mu, _ = model.encode(Xl[i:i + 512].to(DEVICE))
        out.append((model.decode_scale(mu, c[i:i + 512].to(DEVICE)) * 1e4).cpu().numpy())
    return np.concatenate(out).mean(0)


def cp10k_mean(ix):
    return (counts[ix] / size[ix][:, None] * 1e4).mean(0)


ctrl_mean = cp10k_mean(ctrl)


def cond_of(pair):
    v = np.zeros(nd, dtype=np.float32)
    for gene in pair.split("+"):
        if gene in vi:
            v[vi[gene]] = 1.0
    return v


pred_shift, true_shift, used = {}, {}, []
for p in pairs:
    ti = np.where(sub_name == p)[0]
    if len(ti) < 20:
        print(f"  [skip] {p}: only {len(ti)} cells")
        continue
    used.append(p)
    pred_shift[p] = predicted_profile(cond_of(p)) - ctrl_mean
    true_shift[p] = cp10k_mean(ti) - ctrl_mean


def r(a, b):
    if a.std() < 1e-12 or b.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


# ---------------------------------------------------------------------------
# TEST 1 - reproduce
# ---------------------------------------------------------------------------
matched = {p: r(pred_shift[p], true_shift[p]) for p in used}
mean_matched = float(np.mean(list(matched.values())))
print("\n" + "=" * 74)
print("TEST 1 - REPRODUCE THE REPORTED NUMBER")
print("=" * 74)
for p in used:
    print(f"  {p:22s} {matched[p]:+.4f}")
print(f"\n  mean matched r = {mean_matched:+.4f}   reported = {REPORTED:+.4f}   "
      f"diff = {abs(mean_matched - REPORTED):.4f}")
print(f"  {'PASS - reproduced' if abs(mean_matched - REPORTED) < 0.02 else 'MISMATCH - investigate'}")


# ---------------------------------------------------------------------------
# TEST 2 - mismatch matrix
# ---------------------------------------------------------------------------
M = np.array([[r(pred_shift[a], true_shift[b]) for b in used] for a in used])
diag = np.diag(M)
off = M[~np.eye(len(used), dtype=bool)]

print("\n" + "=" * 74)
print("TEST 2 - SPECIFICITY: predicted pair (rows) vs TRUE pair (columns)")
print("=" * 74)
hdr = "".join(f"{b.split('+')[0][:6]:>8s}" for b in used)
print(f"{'predicted':>22s}{hdr}")
for i, a in enumerate(used):
    print(f"{a:>22s}" + "".join(f"{M[i, j]:+8.3f}" for j in range(len(used))))

print(f"\n  matched   (diagonal)      mean {diag.mean():+.4f}   min {diag.min():+.4f}")
print(f"  mismatched (off-diagonal) mean {off.mean():+.4f}   max {off.max():+.4f}")
print(f"  margin                         {diag.mean() - off.mean():+.4f}")

rank = [int((M[i] > M[i, i]).sum()) + 1 for i in range(len(used))]
best = sum(1 for x in rank if x == 1)
print(f"\n  for each predicted pair, rank of its OWN true shift among all {len(used)}:")
for p, k in zip(used, rank):
    print(f"    {p:22s} rank {k}")
print(f"  best-match hits: {best}/{len(used)}   (chance {len(used) * 1.0 / len(used) ** 2:.2f} -> ~1)")

# permutation test on the margin
rs = np.random.RandomState(0)
obs = diag.mean() - off.mean()
null = []
for _ in range(5000):
    pm = rs.permutation(len(used))
    d = np.array([M[i, pm[i]] for i in range(len(used))])
    o = M[~np.eye(len(used), dtype=bool)]
    null.append(d.mean() - o.mean())
pval = (np.sum(np.array(null) >= obs) + 1) / (len(null) + 1)
print(f"\n  permutation test (5000 shuffles of which truth goes with which prediction):")
print(f"    observed margin {obs:+.4f}   p = {pval:.4f}")


# ---------------------------------------------------------------------------
# TEST 3 - generic perturbation control
# ---------------------------------------------------------------------------
tr_perts = meta.loc[train_mask, "pert"]
gen = np.zeros(nd, dtype=np.float32)
for s in tr_perts:
    for gene in s:
        gen[vi[gene]] += 1
gen = (gen / max(1, len(tr_perts))).astype(np.float32)
gen_shift = predicted_profile(gen) - ctrl_mean
gen_r = {p: r(gen_shift, true_shift[p]) for p in used}
mean_gen = float(np.mean(list(gen_r.values())))

zero_shift = predicted_profile(np.zeros(nd, dtype=np.float32)) - ctrl_mean
zero_r = float(np.mean([r(zero_shift, true_shift[p]) for p in used]))

print("\n" + "=" * 74)
print("TEST 3 - CONTROLS THAT IGNORE THE REQUESTED PAIR")
print("=" * 74)
print(f"  'average perturbation' condition  mean r = {mean_gen:+.4f}")
print(f"  all-zero (control) condition      mean r = {zero_r:+.4f}")
print(f"  asking for the RIGHT pair         mean r = {mean_matched:+.4f}")
print(f"\n  gain from naming the correct pair: {mean_matched - mean_gen:+.4f}")

print("\n" + "=" * 74)
print("VERDICT")
print("=" * 74)
ok1 = abs(mean_matched - REPORTED) < 0.02
ok2 = (diag.mean() - off.mean()) > 0.05 and pval < 0.05
ok3 = (mean_matched - mean_gen) > 0.05
print(f"  reproduces reported value     {'PASS' if ok1 else 'FAIL'}")
print(f"  specific to the asked pair    {'PASS' if ok2 else 'FAIL'}")
print(f"  beats a condition-blind model {'PASS' if ok3 else 'FAIL'}")
print(f"\n  {'The 0.4348 is real and specific.' if (ok1 and ok2 and ok3) else 'The result does NOT survive verification as stated.'}")

pd.DataFrame(M, index=used, columns=used).to_csv(
    os.path.join(HERE, "results", "norman_specificity_matrix.csv"))
pd.DataFrame({"pair": used,
              "matched_r": [matched[p] for p in used],
              "best_mismatch_r": [max(M[i, j] for j in range(len(used)) if j != i)
                                  for i in range(len(used))],
              "generic_cond_r": [gen_r[p] for p in used],
              "rank_of_own_truth": rank}).to_csv(
    os.path.join(HERE, "results", "norman_verification.csv"), index=False)
print(f"\nwrote results/norman_specificity_matrix.csv and results/norman_verification.csv")
