"""Training-curve figures from results/curves.json (written by make_curves.py)."""
import os
import sys
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
C = json.load(open(os.path.join(HERE, "results", "curves.json")))

plt.rcParams.update({
    "font.family": "serif", "font.size": 9,
    "axes.edgecolor": "black", "axes.labelcolor": "black", "axes.linewidth": 0.8,
    "text.color": "black", "xtick.color": "black", "ytick.color": "black",
    "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white", "legend.frameon": False,
})


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote figures/{name}.png and .pdf")


panels = []
if "mlp_age_yamanaka" in C:
    panels.append("mlp")
gen = [k for k in ("cvae_yamanaka", "cvae_norman") if k in C]
n = len(panels) + len(gen)
if n == 0:
    sys.exit("no curves yet - run make_curves.py first")

fig, axes = plt.subplots(1, n, figsize=(4.15 * n, 3.4))
if n == 1:
    axes = [axes]
i = 0

if "mlp" in panels:
    d = C["mlp_age_yamanaka"]
    ax = axes[i]; i += 1
    e = np.arange(1, d["epochs"] + 1)
    ax.plot(e, d["train_loss"], color="black", lw=1.2, label="train loss")
    ax.plot(e, d["test_loss"], color="0.45", lw=1.2, ls="--", label="test loss")
    ax.set_xlabel("epoch"); ax.set_ylabel("cross-entropy")
    ax.set_title("MLP classifier, Yamanaka age\ntrain loss reaches zero; test loss "
                 "stops improving", fontsize=8.5)
    ax2 = ax.twinx()
    ax2.plot(e, d["test_balanced_accuracy"], color="black", lw=1.0, ls=":",
             label="test accuracy")
    ax2.set_ylabel("test balanced accuracy"); ax2.set_ylim(0.5, 1.02)
    ax2.spines["top"].set_visible(False)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="center right")
    ax.spines["top"].set_visible(False)

for k in gen:
    # Only the two TRAINING terms are plotted here. The validation score recorded during
    # this run used a deterministic encoding and a global variance denominator, which is
    # not the same estimator as the explained_variance reported in the results table
    # (that one samples the latent and normalises per gene). Showing both under one name
    # would put two different numbers for the same quantity in one document, so the
    # held-out figures are left to the results table where they are computed consistently.
    d = C[k]
    ax = axes[i]; i += 1
    e = np.arange(1, d["epochs"] + 1)
    ax.plot(e, d["nb_loss"], color="black", lw=1.3, label="negative binomial NLL")
    ax.set_xlabel("epoch"); ax.set_ylabel("NB negative log-likelihood")
    nice = "Yamanaka" if "yamanaka" in k else "Norman"
    ax.set_title(f"Conditional VAE, {nice}\n{d['epochs']} epochs, "
                 f"{d['minutes']:.0f} min on CPU", fontsize=8.5)
    ax.spines["top"].set_visible(False)
    ax2 = ax.twinx()
    ax2.plot(e, d["kl"], color="0.5", lw=1.1, ls="--", label="KL term")
    ax2.set_ylabel("KL divergence")
    ax2.spines["top"].set_visible(False)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="upper right")
    # mark the end of KL warm-up, which is why the curves bend at epoch 50
    ax.axvline(50, color="0.75", lw=0.8, ls=":")
    lo, hi = ax.get_ylim()
    ax.annotate("KL warm-up ends", xy=(50, lo + (hi - lo) * 0.03), fontsize=6.5,
                xytext=(5, 0), textcoords="offset points", color="0.3")

fig.suptitle("Training curves recorded every epoch", fontsize=10.5, y=1.03)
fig.tight_layout(w_pad=3.2)
save(fig, "f10_training_curves")
print("\ncurves available:", list(C))
