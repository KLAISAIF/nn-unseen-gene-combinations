"""Error analysis: explain the failure cases in terms of dataset characteristics.

The held-out results are uneven - some combinations are predicted well, others not at
all. Saying "the data is harder" is not an analysis. This measures, for every held-out
combination on both datasets:

    n_cells          how many real cells carry that label
    effect_size      how far the real perturbed mean sits from the control mean (L2, CP10K)
    snr              effect size divided by the standard error of the mean over cells
    r                the correlation the model achieved

and then tests which of these explains the per-combination success. The hypothesis is
that failures are concentrated on combinations whose real effect is small relative to
measurement noise, i.e. the label exists but the biology it names barely moved the cell.

Writes results/error_analysis.json and figures/f11_error_analysis.{png,pdf}.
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
from scipy.stats import spearmanr, pearsonr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nn_lib import DEVICE, CVAE, DATA, OBS, SEED, parse_norman, load_yamanaka, FACTORS

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
RES = os.path.join(HERE, "results")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif", "font.size": 9,
    "axes.edgecolor": "black", "axes.labelcolor": "black", "axes.linewidth": 0.8,
    "text.color": "black", "xtick.color": "black", "ytick.color": "black",
    "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white", "legend.frameon": False,
})

R = {r["experiment"]: r for r in json.load(open(os.path.join(RES, "results.json")))}


def per_comb(d):
    v = d["per_combination"]
    return json.loads(v.replace("'", '"')) if isinstance(v, str) else v


out = {}

# =====================================================================
# NORMAN
# =====================================================================
print("=== NORMAN ===")
meta = pd.read_parquet(os.path.join(DATA, "norman__meta.parquet")).reset_index(drop=True)
keep = meta["guide_identity"].notna().to_numpy()
keep &= meta["good_coverage"].fillna(False).infer_objects(copy=False).to_numpy().astype(bool)
rows = np.where(keep)[0]
meta = meta.iloc[rows].reset_index(drop=True)
rng = np.random.RandomState(SEED)
sel = np.sort(rng.choice(len(meta), 45000, replace=False))
rows = rows[sel]
meta = meta.iloc[sel].reset_index(drop=True)
meta["pert"] = meta["guide_identity"].map(parse_norman)
meta["pert_name"] = meta["pert"].map(lambda s: "+".join(sorted(s)) if s else "CTRL")
pname = meta["pert_name"].to_numpy()

nor_r = per_comb(R["nor_4_cvae_heldout_combination"])
pairs = list(nor_r)

need = ["CTRL"] + pairs
loc = np.where(np.isin(pname, need))[0]
glob = rows[loc]
order = np.argsort(glob)
big = np.load(os.path.join(DATA, "norman__X_counts_hvg.npy"), mmap_mode="r")
counts = np.ascontiguousarray(big[glob[order]]).astype(np.float32)
inv = np.empty(len(order), dtype=np.int64); inv[order] = np.arange(len(order))
counts = counts[inv]
del big
size = np.maximum(counts.sum(1), 1).astype(np.float32)
cp10k = counts / size[:, None] * 1e4
sub = pname[loc]
ctrl = np.where(sub == "CTRL")[0]
ctrl_mean = cp10k[ctrl].mean(0)

rowsout = []
for p in pairs:
    ti = np.where(sub == p)[0]
    X = cp10k[ti]
    shift = X.mean(0) - ctrl_mean
    # standard error of the per-gene mean, pooled over genes
    sem = np.sqrt((X.var(0, ddof=1) / len(ti)).sum())
    eff = float(np.linalg.norm(shift))
    rowsout.append(dict(combination=p, dataset="norman", n_cells=int(len(ti)),
                        effect_size=round(eff, 3), sem=round(float(sem), 3),
                        snr=round(eff / max(sem, 1e-9), 3), r=float(nor_r[p])))
    print(f"  {p:22s} n={len(ti):4d}  effect={eff:8.2f}  snr={eff/max(sem,1e-9):6.2f}  r={nor_r[p]:+.3f}")
del counts, cp10k

# =====================================================================
# YAMANAKA
# =====================================================================
print("\n=== YAMANAKA ===")
yam = load_yamanaka("msc_screen")
comb = yam.meta["comb"].to_numpy()
ycp = yam.counts / np.maximum(yam.size, 1)[:, None] * 1e4
yctrl = np.where(comb == "NT")[0]
yctrl_mean = ycp[yctrl].mean(0)
yam_r = per_comb(R["yam_4_cvae_heldout_combination"])

for h, rv in yam_r.items():
    ti = np.where(comb == h)[0]
    X = ycp[ti]
    shift = X.mean(0) - yctrl_mean
    sem = np.sqrt((X.var(0, ddof=1) / len(ti)).sum())
    eff = float(np.linalg.norm(shift))
    rowsout.append(dict(combination=h, dataset="yamanaka", n_cells=int(len(ti)),
                        effect_size=round(eff, 3), sem=round(float(sem), 3),
                        snr=round(eff / max(sem, 1e-9), 3), r=float(rv),
                        n_factors=len(h) if h != "NT" else 0))
    print(f"  {h:8s} n={len(ti):4d}  effect={eff:8.2f}  snr={eff/max(sem,1e-9):6.2f}  r={rv:+.3f}")

df = pd.DataFrame(rowsout)
df.to_csv(os.path.join(RES, "error_analysis.csv"), index=False)

# =====================================================================
# which characteristic explains success?
# =====================================================================
print("\n=== what explains the per-combination score? ===")
tests = {}
for ds in ("norman", "yamanaka", "both"):
    d = df if ds == "both" else df[df.dataset == ds]
    if len(d) < 4:
        continue
    e = {}
    for col in ("snr", "effect_size", "n_cells"):
        rho, p = spearmanr(d[col], d["r"])
        e[col] = dict(spearman_rho=round(float(rho), 3), p=round(float(p), 4), n=int(len(d)))
        print(f"  {ds:9s} r vs {col:12s} rho={rho:+.3f}  p={p:.4f}  (n={len(d)})")
    tests[ds] = e

# yamanaka only: does the number of factors explain it?
dy = df[df.dataset == "yamanaka"]
rho, p = spearmanr(dy["n_factors"], dy["r"])
tests["yamanaka_n_factors"] = dict(spearman_rho=round(float(rho), 3), p=round(float(p), 4),
                                   n=int(len(dy)))
print(f"  yamanaka  r vs n_factors   rho={rho:+.3f}  p={p:.4f}  (n={len(dy)})")

json.dump({"per_combination": rowsout, "tests": tests},
          open(os.path.join(RES, "error_analysis.json"), "w"), indent=1,
          default=float)   # numpy scalars are not JSON types

# =====================================================================
# figure
# =====================================================================
fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.6))
for ax, ds, title in ((axes[0], "norman", "Norman: failures are low signal-to-noise"),
                      (axes[1], "yamanaka", "Yamanaka: failures follow factor count")):
    d = df[df.dataset == ds]
    x = d["snr"] if ds == "norman" else d["n_factors"]
    ax.axhline(0, color="0.7", lw=0.8)
    ax.scatter(x, d["r"], s=34, facecolor="0.55", edgecolor="black", linewidth=0.7, zorder=3)
    # Labels are placed by walking the points in order and alternating the offset, so
    # neighbouring points (several share almost the same coordinates) do not collide.
    xs, ys = np.asarray(x, dtype=float), d["r"].to_numpy(dtype=float)
    span_x = max(xs.max() - xs.min(), 1e-9)
    # strict up/down alternation: points adjacent in rank often share almost the same r
    offsets = [(6, 8), (6, -12), (-6, 8), (-6, -12)]
    for k, (_, row) in enumerate(sorted(d.iterrows(), key=lambda t: (-t[1]["r"]))):
        px, py = float(x.loc[row.name]), float(row["r"])
        dx, dy = offsets[k % len(offsets)]
        right_half = (px - xs.min()) / span_x > 0.62
        if right_half and dx > 0:
            dx = -dx
        ax.annotate(row["combination"], (px, py), fontsize=6.2,
                    xytext=(dx, dy), textcoords="offset points",
                    ha="right" if dx < 0 else "left", va="center",
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.5), zorder=4)
    # generous margins so the longest labels stay inside the axes
    ax.margins(x=0.26 if ds == "norman" else 0.16, y=0.20)
    rho, p = spearmanr(x, d["r"])
    ax.set_xlabel("signal-to-noise of the real effect" if ds == "norman"
                  else "number of factors in the combination")
    ax.set_title(f"{title}\nSpearman rho = {rho:+.2f}, p = {p:.3f}", fontsize=8.8)
    if ds == "yamanaka":
        ax.set_xticks([1, 2, 3, 4])
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0].set_ylabel("correlation achieved (higher is better)")
fig.suptitle("Error analysis: which combinations fail, and why", fontsize=10.5, y=1.03)
fig.tight_layout(w_pad=2.5)
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(FIG, f"f11_error_analysis.{ext}"), dpi=200, bbox_inches="tight")
plt.close(fig)
print("\nwrote figures/f11_error_analysis.png and results/error_analysis.{csv,json}")
