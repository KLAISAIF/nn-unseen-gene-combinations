"""Build every figure for the report and the presentation.

Black on white, greyscale only, every value printed on the figure. No colour is used:
the sign of a correlation is carried by the printed number and by hatching, not by hue,
so the figures survive black-and-white printing and a projector that washes colour out.

Writes PNG (for slides) and PDF (vector, for the report) of each figure into figures/.
"""
import os
import sys
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
RES = os.path.join(HERE, "results")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.edgecolor": "black",
    "axes.labelcolor": "black",
    "axes.linewidth": 0.8,
    "axes.grid": False,
    "text.color": "black",
    "xtick.color": "black",
    "ytick.color": "black",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "legend.frameon": False,
})

R = {r["experiment"]: r for r in json.load(open(os.path.join(RES, "results.json")))}
SW = {r["experiment"]: r for r in json.load(open(os.path.join(RES, "adv_sweep.json")))}


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote figures/{name}.png and .pdf")


# ===========================================================================
# F1  every experiment, one bar each
# ===========================================================================
def f1():
    rows = [
        ("PCA+LogReg - age", R["yam_1_pca_logreg_age_random"]["value"], None, "Yamanaka"),
        ("MLP - age, random split", R["yam_2_mlp_age_random"]["value"], None, "Yamanaka"),
        ("MLP - age, grouped split", R["yam_2_mlp_age_grouped"]["value"], None, "Yamanaka"),
        ("MLP - 16 combinations", R["yam_2_mlp_combination"]["value"], 0.0625, "Yamanaka"),
        ("VAE - reconstruction", R["yam_3_vae"]["value"], None, "Yamanaka"),
        ("CVAE - reconstruction", R["yam_4_cvae"]["value"], None, "Yamanaka"),
        ("PCA+LogReg - 237 perturbations", R["nor_1_pca_logreg_perturbation"]["value"], 0.00422, "Norman"),
        ("MLP - 237 perturbations", R["nor_2_mlp_perturbation"]["value"], 0.00422, "Norman"),
        ("CVAE - reconstruction", R["nor_4_cvae"]["value"], None, "Norman"),
    ]
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    y = np.arange(len(rows))[::-1]
    for i, (lab, v, ch, ds) in enumerate(rows):
        hatch = "" if ds == "Yamanaka" else "///"
        ax.barh(y[i], v, height=0.62, facecolor="0.75" if ds == "Yamanaka" else "white",
                edgecolor="black", linewidth=0.8, hatch=hatch)
        ax.text(v + 0.012, y[i], f"{v:.3f}", va="center", fontsize=8.5)
        if ch is not None:
            ax.plot([ch, ch], [y[i] - 0.33, y[i] + 0.33], color="black", lw=1.6)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.5)
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("balanced accuracy  /  explained variance")
    ax.set_title("Every model, every task\n"
                 "vertical bar = chance level for that task", fontsize=9.5)
    ax.legend(handles=[Patch(facecolor="0.75", edgecolor="black", label="Yamanaka"),
                       Patch(facecolor="white", edgecolor="black", hatch="///", label="Norman")],
              loc="lower right", fontsize=8.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    save(fig, "f1_all_models")


# ===========================================================================
# F2  the headline - held-out combination, both datasets
# ===========================================================================
def f2():
    nor = R["nor_4_cvae_heldout_combination"]["per_combination"]
    yam = R["yam_4_cvae_heldout_combination"]["per_combination"]
    if isinstance(nor, str):
        nor = json.loads(nor.replace("'", '"'))
    if isinstance(yam, str):
        yam = json.loads(yam.replace("'", '"'))

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.6),
                             gridspec_kw={"width_ratios": [1.5, 1]})
    for ax, d, title, mean in (
            (axes[0], nor, "Norman  (clean labels, 290 combinations)", 0.4348),
            (axes[1], yam, "Yamanaka  (15 combinations)", 0.0741)):
        keys = sorted(d, key=lambda k: -d[k])
        v = [d[k] for k in keys]
        x = np.arange(len(keys))
        ax.bar(x, v, color=["0.65" if t > 0 else "white" for t in v],
               edgecolor="black", linewidth=0.8,
               hatch=["" if t > 0 else "xxx" for t in v])
        # stagger the labels so neighbouring bars of similar height do not collide
        for i, t in enumerate(v):
            off = 0.04 + (0.075 if (i % 2 and t >= 0) else 0.0)
            ax.text(i, t + (off if t >= 0 else -off - 0.05), f"{t:+.2f}",
                    ha="center", fontsize=7.5)
        ax.axhline(0, color="black", lw=0.9)
        ax.axhline(mean, color="black", lw=1.2, ls="--")
        ax.text(-0.45, mean + 0.04, f"mean {mean:+.3f}",
                ha="left", fontsize=8.5, style="italic")
        ax.set_xticks(x)
        ax.set_xticklabels(keys, rotation=45, ha="right", fontsize=7.5)
        ax.set_ylim(-0.55, 1.0)
        ax.set_title(title, fontsize=9)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("correlation of predicted vs real effect")
    fig.suptitle("Predicting a combination the network never saw", fontsize=10.5, y=1.02)
    save(fig, "f2_headline_heldout")


# ===========================================================================
# F3 / F4  specificity matrices
# ===========================================================================
def heatmap(csv, name, title, note):
    d = pd.read_csv(os.path.join(RES, csv), index_col=0)
    M = d.to_numpy()
    n = len(d)
    fig, ax = plt.subplots(figsize=(1.05 * n + 2.2, 1.0 * n + 1.9))
    # greyscale by MAGNITUDE; the sign is printed, so no colour is needed
    ax.imshow(np.abs(M), cmap="Greys", vmin=0, vmax=max(0.9, np.abs(M).max()))
    for i in range(n):
        for j in range(n):
            strong = abs(M[i, j]) > 0.55
            ax.text(j, i, f"{M[i, j]:+.2f}", ha="center", va="center", fontsize=8,
                    color="white" if strong else "black",
                    fontweight="bold" if i == j else "normal")
    for i in range(n):
        ax.add_patch(plt.Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False,
                                   edgecolor="black", lw=2.2))
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(d.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(d.index, fontsize=8)
    ax.set_xlabel("the REAL combination", fontsize=9)
    ax.set_ylabel("the combination the network was ASKED for", fontsize=9)
    ax.set_title(title + "\n" + note, fontsize=9.5)
    save(fig, name)


# ===========================================================================
# F5  batch removal vs age retention
# ===========================================================================
def f5():
    order = ["plain_cvae_no_batch_decoder", "adv_w_0", "adv_w_50",
             "adv_w_200", "adv_w_1000", "adv_w_5000"]
    labels = ["plain CVAE\n(no batch info)", "batch-aware\ndecoder",
              "+ adversary\nw=50", "+ adversary\nw=200",
              "+ adversary\nw=1000", "+ adversary\nw=5000"]
    b = [SW[k]["batch_probe"] for k in order]
    a = [SW[k]["age_probe"] for k in order]
    x = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(7.2, 3.5))
    ax.bar(x - 0.2, b, 0.4, facecolor="0.35", edgecolor="black", lw=0.8,
           label="batch leakage (want LOW)")
    ax.bar(x + 0.2, a, 0.4, facecolor="white", edgecolor="black", lw=0.8,
           hatch="///", label="age signal kept (want HIGH)")
    for i in range(len(order)):
        ax.text(x[i] - 0.2, b[i] + 0.02, f"{b[i]:.2f}", ha="center", fontsize=7.5)
        ax.text(x[i] + 0.2, a[i] + 0.02, f"{a[i]:.2f}", ha="center", fontsize=7.5)
    ax.axhline(1 / 6, color="black", lw=1.0, ls=":")
    ax.text(len(order) - 0.6, 1 / 6 + 0.02, "chance for batch (0.167)",
            ha="right", fontsize=7.5, style="italic")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("probe balanced accuracy")
    ax.set_title("Only the decoder fix removes batch - the adversary never helps\n"
                 "and age falls almost as fast as batch, because each library holds one age",
                 fontsize=9.5)
    ax.legend(loc="upper center", ncol=2, fontsize=8.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    save(fig, "f5_batch_removal")


# ===========================================================================
# F6  random split vs grouped split
# ===========================================================================
def f6():
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    v = [R["yam_1_pca_logreg_age_random"]["value"],
         R["yam_2_mlp_age_random"]["value"],
         R["yam_2_mlp_age_grouped"]["value"]]
    lab = ["PCA+LogReg\nrandom split", "MLP\nrandom split",
           "MLP\nleave-one-experiment-out"]
    ax.bar([0, 1, 2], v, 0.55, facecolor=["0.75", "0.75", "white"],
           edgecolor="black", lw=0.9, hatch=["", "", "xxx"])
    for i, t in enumerate(v):
        ax.text(i, t + 0.02, f"{t:.3f}", ha="center", fontsize=9)
    ax.annotate("", xy=(2, v[2] + 0.01), xytext=(1, v[1] - 0.01),
                arrowprops=dict(arrowstyle="->", lw=1.2, color="black"))
    ax.text(1.5, (v[1] + v[2]) / 2 + 0.04, f"-{v[1]-v[2]:.3f}", fontsize=9,
            ha="center", style="italic")
    ax.axhline(0.5, color="black", lw=1.0, ls=":")
    ax.text(2.4, 0.52, "chance", ha="right", fontsize=7.5, style="italic")
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(lab, fontsize=8)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("balanced accuracy")
    ax.set_title("The same network, two ways of splitting the data\n"
                 "the honest number is the lower one", fontsize=9.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    save(fig, "f6_split_honesty")


# ===========================================================================
# F7  how much of the score is generic
# ===========================================================================
def f7():
    fig, ax = plt.subplots(figsize=(5.4, 3.3))
    groups = ["Norman", "Yamanaka"]
    matched = [0.4348, 0.0741]
    mismatched = [0.0133, 0.0673]
    x = np.arange(2)
    ax.bar(x - 0.2, matched, 0.4, facecolor="0.35", edgecolor="black", lw=0.8,
           label="asked for the RIGHT combination")
    ax.bar(x + 0.2, mismatched, 0.4, facecolor="white", edgecolor="black", lw=0.8,
           hatch="///", label="asked for a DIFFERENT one")
    for i in range(2):
        ax.text(x[i] - 0.2, matched[i] + 0.012, f"{matched[i]:+.3f}", ha="center", fontsize=8.5)
        ax.text(x[i] + 0.2, mismatched[i] + 0.012, f"{mismatched[i]:+.3f}", ha="center", fontsize=8.5)
    ax.annotate(f"gap +0.422\np = 0.0002", xy=(0.1, 0.30), fontsize=8.5, ha="center")
    ax.annotate(f"gap +0.007\np = 0.36", xy=(1.1, 0.16), fontsize=8.5, ha="center")
    ax.axhline(0, color="black", lw=0.9)
    ax.set_xticks(x); ax.set_xticklabels(groups, fontsize=10)
    ax.set_ylim(0, 0.52)
    ax.set_ylabel("correlation with the real effect")
    ax.set_title("Can the network tell the combinations apart?\n"
                 "Norman yes, Yamanaka no", fontsize=9.5)
    ax.legend(loc="upper right", fontsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    save(fig, "f7_specificity_summary")


# ===========================================================================
# F8  latent space of the CVAE
# ===========================================================================
def f8():
    import torch
    from sklearn.decomposition import PCA
    from nn_lib import CVAE, load_yamanaka, DEVICE
    ck = os.path.join(HERE, "models", "yam_cvae.pt")
    if not os.path.exists(ck):
        print("  [skip] f8: yam_cvae.pt not found")
        return
    yam = load_yamanaka("msc_screen")
    sd = torch.load(ck, map_location="cpu")
    if "state_dict" in sd:
        sd = sd["state_dict"]
    m = CVAE(2000, cond_dim=4, n_batch=0)
    m.load_state_dict(sd)
    m.eval()
    Xl = torch.from_numpy(yam.lognorm)
    with torch.no_grad():
        z = np.concatenate([m.encode(Xl[i:i + 512].to(DEVICE))[0].cpu().numpy()
                            for i in range(0, len(Xl), 512)])
    p = PCA(2, random_state=0).fit_transform(z)
    age = yam.meta["age"].to_numpy()
    nfac = yam.meta["comb"].map(lambda c: 0 if c == "NT" else len(str(c))).to_numpy()

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.5))
    for grp, mk, fc in (("Young", "o", "white"), ("Aged", "^", "0.35")):
        s = age == grp
        axes[0].scatter(p[s, 0], p[s, 1], s=3, marker=mk, facecolor=fc,
                        edgecolor="black", linewidth=0.25, label=f"{grp} (n={s.sum()})")
    axes[0].legend(fontsize=8, markerscale=3)
    axes[0].set_title("coloured by age\nthe two groups separate almost completely", fontsize=9)

    sc = axes[1].scatter(p[:, 0], p[:, 1], s=3, c=nfac, cmap="Greys",
                         edgecolor="black", linewidth=0.15, vmin=-0.5, vmax=4)
    cb = fig.colorbar(sc, ax=axes[1], ticks=[0, 1, 2, 3, 4])
    cb.set_label("number of factors detected", fontsize=8)
    cb.outline.set_edgecolor("black")
    axes[1].set_title("coloured by how many factors\nno clean separation by combination", fontsize=9)
    for ax in axes:
        ax.set_xlabel("latent PC1"); ax.set_ylabel("latent PC2")
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
    fig.suptitle("The 64-number latent space of the conditional VAE, projected to 2D",
                 fontsize=10.5, y=1.03)
    save(fig, "f8_latent_space")


print("building figures ...")
f1()
f2()
heatmap("norman_specificity_matrix.csv", "f3_norman_specificity",
        "Norman: the network knows WHICH pair it was asked for",
        "boxed diagonal = matched. diagonal mean +0.435, off-diagonal mean +0.013")
heatmap("yamanaka_specificity_matrix.csv", "f4_yamanaka_specificity",
        "Yamanaka: the network CANNOT tell the combinations apart",
        "values follow the row (how many factors), not the column (the truth)")
f5()
f6()
f7()
f8()
print("\ndone - figures/ contains:")
for f in sorted(os.listdir(FIG)):
    print("  ", f)
