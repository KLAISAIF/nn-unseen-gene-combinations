"""Ablation study: which design choices actually matter, and by how much.

Four groups are ablated. Every row states the metric and whether higher or lower is
better, because the groups do not share a direction.

  A  conditioning input         does giving the decoder the treatment help at all?
  B  batch one-hot to decoder   architectural alignment (scVI's answer)
  C  adversarial loss term      the modified loss term, which is NOT in scVI or CPA
  D  condition at inference     is the score specific, or a generic perturbation direction?
  E  depth normalisation        preprocessing choice in the evaluation metric

Group C is the one the assignment asks about directly: an auxiliary loss term added on
top of the model we start from. Groups A, B, D are read from results already computed;
group E is measured here from the saved checkpoint, because the number previously quoted
came from an earlier run under different settings and should not be reused.

Not applicable in this project, stated for completeness:
  - data augmentation: none used (augmenting counts would distort the NB likelihood)
  - distillation / teacher-student: not used
  - meta-labels for adaptation: not used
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
from nn_lib import DEVICE, CVAE, load_yamanaka, FACTORS

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures")

plt.rcParams.update({
    "font.family": "serif", "font.size": 9,
    "axes.edgecolor": "black", "axes.labelcolor": "black", "axes.linewidth": 0.8,
    "text.color": "black", "xtick.color": "black", "ytick.color": "black",
    "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white", "legend.frameon": False,
})

R = {r["experiment"]: r for r in json.load(open(os.path.join(RES, "results.json")))}
SW = {r["experiment"]: r for r in json.load(open(os.path.join(RES, "adv_sweep.json")))}

HELD = ["SOKM", "SOK", "OM", "SK", "M"]

# =====================================================================
# E. depth normalisation - measured here, not quoted
# =====================================================================
print("=== E. depth normalisation ablation (measured now) ===")
yam = load_yamanaka("msc_screen")
comb = yam.meta["comb"].to_numpy()
blob = torch.load(os.path.join(HERE, "models", "yam_cvae_loco.pt"),
                  map_location="cpu", weights_only=False)
m = CVAE(2000, cond_dim=len(FACTORS), n_batch=0)
m.load_state_dict(blob["state_dict"] if "state_dict" in blob else blob)
m.eval().to(DEVICE)
ctrl = np.where(comb == "NT")[0]


@torch.no_grad()
def predict(cond, normalise):
    """Mean predicted profile over the control cells, with or without depth scaling."""
    Xl = torch.from_numpy(np.ascontiguousarray(yam.lognorm[ctrl]))
    S = torch.from_numpy(np.ascontiguousarray(yam.size[ctrl]))
    c = torch.from_numpy(np.tile(cond, (len(ctrl), 1)).astype(np.float32))
    out = []
    for i in range(0, len(ctrl), 512):
        mu, _ = m.encode(Xl[i:i + 512].to(DEVICE))
        cc = c[i:i + 512].to(DEVICE)
        if normalise:                     # depth-independent: CP10K
            out.append((m.decode_scale(mu, cc) * 1e4).cpu().numpy())
        else:                             # raw NB rate, carries each cell's own depth
            out.append(m.decode(mu, cc, S[i:i + 512].to(DEVICE)).cpu().numpy())
    return np.concatenate(out).mean(0)


def real_mean(ix, normalise):
    if normalise:
        return (yam.counts[ix] / np.maximum(yam.size[ix], 1)[:, None] * 1e4).mean(0)
    return yam.counts[ix].mean(0)


def corr(a, b):
    return 0.0 if a.std() < 1e-12 or b.std() < 1e-12 else float(np.corrcoef(a, b)[0, 1])


depth_rows = {}
for normalise in (True, False):
    vals = []
    base = real_mean(ctrl, normalise)
    for h in HELD:
        ti = np.where(comb == h)[0]
        cond = np.array([1.0 if f in h else 0.0 for f in FACTORS], dtype=np.float32)
        vals.append(corr(predict(cond, normalise) - base, real_mean(ti, normalise) - base))
    tag = "depth-normalised (CP10K)" if normalise else "raw counts"
    depth_rows[tag] = round(float(np.mean(vals)), 4)
    print(f"  {tag:26s} mean r = {np.mean(vals):+.4f}   per-combination "
          f"{[round(v,3) for v in vals]}")

# =====================================================================
# assemble the ablation table
# =====================================================================
rows = []


def add(group, setting, metric, direction, value, note=""):
    rows.append(dict(group=group, setting=setting, metric=metric,
                     direction=direction, value=value, note=note))


add("A. conditioning input", "no condition (plain VAE)", "explained variance",
    "higher is better", R["yam_3_vae"]["value"], "model 3")
add("A. conditioning input", "treatment given to decoder", "explained variance",
    "higher is better", R["yam_4_cvae"]["value"], "model 4")

add("B. batch one-hot to decoder", "off (plain CVAE)", "batch probe accuracy",
    "LOWER is better", SW["plain_cvae_no_batch_decoder"]["batch_probe"], "chance 0.167")
add("B. batch one-hot to decoder", "on (scVI style)", "batch probe accuracy",
    "LOWER is better", SW["adv_w_0"]["batch_probe"], "chance 0.167")

for w in (0, 50, 200, 1000, 5000):
    k = f"adv_w_{w}"
    add("C. adversarial loss weight", f"lambda = {w}", "batch probe accuracy",
        "LOWER is better", SW[k]["batch_probe"], "")
for w in (0, 50, 200, 1000, 5000):
    k = f"adv_w_{w}"
    add("C. adversarial loss weight", f"lambda = {w}", "age probe accuracy",
        "higher is better", SW[k]["age_probe"], "signal that must survive")

add("D. condition at inference", "correct combination", "Pearson r (Norman)",
    "higher is better", 0.4348, "")
add("D. condition at inference", "averaged over training", "Pearson r (Norman)",
    "higher is better", 0.2407, "condition-blind control")
add("D. condition at inference", "all zeros (control)", "Pearson r (Norman)",
    "higher is better", 0.0389, "")

for tag, v in depth_rows.items():
    add("E. depth normalisation", tag, "Pearson r (Yamanaka)", "higher is better", v, "")

df = pd.DataFrame(rows)
df.to_csv(os.path.join(RES, "ablation.csv"), index=False)
json.dump(rows, open(os.path.join(RES, "ablation.json"), "w"), indent=1, default=float)

print("\n=== ABLATION TABLE ===")
for g in df.group.unique():
    d = df[df.group == g]
    print(f"\n{g}   [{d.direction.iloc[0]}]")
    for _, r_ in d.iterrows():
        print(f"    {r_.setting:28s} {r_.metric:24s} {r_.value:>8}   {r_.note}")

# =====================================================================
# figure: the two ablations that carry the argument
# =====================================================================
fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.6))

# C - adversarial weight
ax = axes[0]
ws = [0, 50, 200, 1000, 5000]
bp = [SW[f"adv_w_{w}"]["batch_probe"] for w in ws]
ap = [SW[f"adv_w_{w}"]["age_probe"] for w in ws]
plain_b = SW["plain_cvae_no_batch_decoder"]["batch_probe"]
x = np.arange(len(ws))
ax.bar(x - 0.2, bp, 0.4, facecolor="0.35", edgecolor="black", lw=0.8,
       label="batch probe (lower is better)")
ax.bar(x + 0.2, ap, 0.4, facecolor="white", edgecolor="black", lw=0.8, hatch="///",
       label="age probe (higher is better)")
box = dict(facecolor="white", edgecolor="none", pad=0.6)   # keeps the reference
for i in range(len(ws)):                                   # lines from cutting the text
    ax.text(x[i] - 0.2, bp[i] + 0.015, f"{bp[i]:.2f}", ha="center", fontsize=6.8,
            bbox=box, zorder=5)
    ax.text(x[i] + 0.2, ap[i] + 0.015, f"{ap[i]:.2f}", ha="center", fontsize=6.8,
            bbox=box, zorder=5)
# Reference lines are labelled in a reserved right margin rather than over the plot:
# any in-plot position collides with a bar or a value label at some lambda.
ax.set_xlim(-0.55, len(ws) - 0.2 + 1.55)
ax.axhline(plain_b, color="black", lw=1.0, ls="--", xmax=0.78)
ax.text(len(ws) - 0.08, plain_b, f"no batch in\ndecoder ({plain_b:.2f})",
        ha="left", va="center", fontsize=6.6, style="italic")
ax.axhline(1 / 6, color="black", lw=0.9, ls=":", xmax=0.78)
ax.text(len(ws) - 0.08, 1 / 6, "chance\n0.167", ha="left", va="center", fontsize=6.6,
        style="italic")
ax.set_xticks(x); ax.set_xticklabels([str(w) for w in ws], fontsize=8.5)
ax.set_xlabel("adversarial loss weight $\\lambda$")
ax.set_ylabel("probe balanced accuracy")
ax.set_ylim(0, 1.34)               # headroom so the legend never sits on a bar
ax.set_title("C. Adversarial loss term\nno setting beats $\\lambda$ = 0", fontsize=8.8)
ax.legend(fontsize=6.8, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0),
          handlelength=1.4, columnspacing=1.0)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)

# D - condition at inference
ax = axes[1]
labs = ["correct\ncombination", "averaged over\ntraining", "all zeros\n(control)"]
vals = [0.4348, 0.2407, 0.0389]
ax.bar(np.arange(3), vals, 0.55, facecolor=["0.35", "0.68", "white"],
       edgecolor="black", lw=0.9, hatch=["", "", "xxx"])
for i, v in enumerate(vals):
    ax.text(i, v + 0.015, f"{v:+.3f}", ha="center", fontsize=8.5)
# the gap annotation sits to the RIGHT of the arrow, clear of both bars
ax.annotate("", xy=(0.18, 0.4348), xytext=(0.82, 0.2407),
            arrowprops=dict(arrowstyle="<->", lw=1.0))
ax.text(1.35, 0.40, "+0.194 is what\nnaming the correct\npair actually buys",
        ha="left", va="top", fontsize=7.4, style="italic")
ax.set_xticks(np.arange(3)); ax.set_xticklabels(labs, fontsize=8)
ax.set_ylabel("Pearson r (higher is better)")
ax.set_ylim(0, 0.60)
ax.set_xlim(-0.6, 2.9)
ax.set_title("D. Condition at inference, Norman\nmost of the score is generic", fontsize=8.8)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)

fig.suptitle("Ablation: the loss term that was added, and what the condition contributes",
             fontsize=10, y=1.02)
fig.tight_layout(w_pad=3.0)
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(FIG, f"f12_ablation.{ext}"), dpi=200, bbox_inches="tight")
plt.close(fig)
print("\nwrote figures/f12_ablation.png and results/ablation.{csv,json}")
