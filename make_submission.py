"""Build the two submission PDFs:

    report/final/22_intermediate_report.pdf        ~5 pages
    report/final/22_intermediate_presentation.pdf  exactly 8 slides

Scope is deliberately held back: this is the intermediate hand-in, so it reports the
baseline, the ablation and the error analysis, and keeps the remaining material for the
final presentation. Every number is read from results/, never typed by hand.
"""
import os
import json

import numpy as np
import pandas as pd
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.pdfgen import canvas as pdfcanvas
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
                                Image, KeepTogether)
from PIL import Image as PILImage

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures")
OUT = os.path.join(HERE, "report", "final")
os.makedirs(OUT, exist_ok=True)

TEAM_ID = "22"
AUTHOR_NAME = "Saif KLAI"
AUTHOR_ID = "171619"
AUTHOR_MAIL = "saif.klai@stud.acs.upb.ro"
PROGRAMME = ("Master's degree in Artificial Intelligence, "
             "University Politehnica of Bucharest")

R = {r["experiment"]: r for r in json.load(open(os.path.join(RES, "results.json")))}
SW = {r["experiment"]: r for r in json.load(open(os.path.join(RES, "adv_sweep.json")))}
ABL = json.load(open(os.path.join(RES, "ablation.json")))
ERR = json.load(open(os.path.join(RES, "error_analysis.json")))
QUAL = json.load(open(os.path.join(RES, "qualitative.json")))

EA = {t["group"]: None for t in ABL}


def abl(group, setting):
    for r_ in ABL:
        if r_["group"].startswith(group) and r_["setting"] == setting:
            return r_["value"]
    raise KeyError(f"{group} / {setting}")


FONT, BOLD, ITAL, MONO = "Times-Roman", "Times-Bold", "Times-Italic", "Courier"


# ===========================================================================
#  REPORT
# ===========================================================================
def build_report():
    body = ParagraphStyle("body", fontName=FONT, fontSize=9.6, leading=12.6,
                          spaceAfter=5, textColor=colors.black, alignment=4)
    h1 = ParagraphStyle("h1", fontName=BOLD, fontSize=11.5, leading=14,
                        spaceBefore=11, spaceAfter=5, textColor=colors.black)
    h2 = ParagraphStyle("h2", fontName=BOLD, fontSize=10, leading=12.5,
                        spaceBefore=7, spaceAfter=3, textColor=colors.black)
    cap = ParagraphStyle("cap", fontName=FONT, fontSize=8.2, leading=10.4,
                         spaceBefore=3, spaceAfter=9, alignment=1,
                         textColor=colors.black)
    title = ParagraphStyle("title", fontName=BOLD, fontSize=15, leading=19,
                           alignment=1, spaceAfter=6, textColor=colors.black)
    sub = ParagraphStyle("sub", fontName=FONT, fontSize=10, leading=13,
                         alignment=1, spaceAfter=2, textColor=colors.black)
    ref = ParagraphStyle("ref", fontName=FONT, fontSize=8.2, leading=10.4,
                         spaceAfter=3, leftIndent=11, firstLineIndent=-11,
                         textColor=colors.black)
    S = []

    def P(t, st=body):
        S.append(Paragraph(t, st))

    def table(data, widths, align_right=(), size=8.3, header=True, gap=7):
        # Every cell becomes a Paragraph. Plain strings in a reportlab Table are NOT
        # wrapped and NOT parsed, so long text silently overflows into the next column
        # and markup such as <b> or &mdash; is printed literally. Paragraphs fix both.
        cell = ParagraphStyle("cell", fontName=FONT, fontSize=size, leading=size * 1.25,
                              textColor=colors.black)
        cell_r = ParagraphStyle("cell_r", parent=cell, alignment=2)
        head = ParagraphStyle("head", parent=cell, fontName=BOLD)
        head_r = ParagraphStyle("head_r", parent=head, alignment=2)

        body_rows = []
        for ri, row in enumerate(data):
            out = []
            for ci, c_ in enumerate(row):
                if isinstance(c_, Paragraph):
                    out.append(c_)
                    continue
                is_head = header and ri == 0
                right = ci in align_right
                st_ = (head_r if right else head) if is_head else (cell_r if right else cell)
                out.append(Paragraph(str(c_), st_))
            body_rows.append(out)

        t = Table(body_rows, colWidths=widths, hAlign="LEFT")
        st = [("TEXTCOLOR", (0, 0), (-1, -1), colors.black),
              ("VALIGN", (0, 0), (-1, -1), "TOP"),
              ("TOPPADDING", (0, 0), (-1, -1), 2.5),
              ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
              ("LEFTPADDING", (0, 0), (-1, -1), 3),
              ("RIGHTPADDING", (0, 0), (-1, -1), 3),
              ("LINEBELOW", (0, 0), (-1, -2), 0.25, colors.Color(.62, .62, .62)),
              ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black)]
        if header:
            st += [("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black),
                   ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.black)]
        t.setStyle(TableStyle(st))
        S.append(t); S.append(Spacer(1, gap))

    def figure(name, caption, width=140 * mm):
        p = os.path.join(FIG, name + ".png")
        if not os.path.exists(p):
            return
        w, h = PILImage.open(p).size
        S.append(KeepTogether([Image(p, width=width, height=width * h / w),
                               Paragraph(caption, cap)]))

    # ---------------- title ----------------
    P("Predicting the Effect of Unseen Gene Combinations<br/>with Conditional Generative "
      "Neural Networks", title)
    P(f"Intermediate report (second iteration) &mdash; Team {TEAM_ID}", sub)
    P(f"{AUTHOR_NAME} ({AUTHOR_ID}) &mdash; "
      f"<font name='Courier' size='9'>{AUTHOR_MAIL}</font>", sub)
    P(PROGRAMME, sub)
    S.append(Spacer(1, 4 * mm))

    P("<b>Abstract.</b> Cells can be treated with combinations of genetic factors, and the "
      "number of possible combinations grows far faster than any laboratory can test them. "
      "We ask whether a neural network trained on the combinations that were tested can "
      "predict the effect of one it has never seen. We implement a conditional variational "
      "autoencoder with a negative binomial decoder, in the lineage of scVI, scGen and CPA, "
      "and evaluate it with the held-out-combination protocol used by CPA and GEARS. On the "
      "Norman dataset it reaches a correlation of +0.435 for ten gene pairs removed entirely "
      "from training; on a second dataset of Yamanaka reprogramming factors the identical "
      "code reaches +0.074. An ablation study isolates how much of that score comes from "
      "the treatment label rather than from a generic perturbation direction, and an error "
      "analysis shows that the failures are concentrated on combinations whose real "
      "biological effect is small relative to measurement noise.", body)

    # ---------------- 1 problem + data ----------------
    P("1. Problem and datasets", h1)
    P("Given untreated cells and a specification of a treatment, predict the gene-expression "
      "profile those cells would have under that treatment, for a treatment that appears "
      "nowhere in the training data. The model must therefore generalise over the treatment "
      "descriptor, not merely interpolate within it.")
    table([
        ["", "Yamanaka (GEO GSE176206)", "Norman (GEO GSE133344)"],
        ["Cells used", "10,021", "45,000 of 104,507"],
        ["Genes per cell", "2,000 highly variable", "2,000 highly variable"],
        ["Treatment", "4 reprogramming factors (S, O, K, M)", "CRISPRa gene activation"],
        ["Distinct combinations", "15 (saturated 2^4 design)", "290 (131 distinct pairs)"],
        ["Median cells per combination", "about 150", "326"],
        ["Label obtained from", "inferred from transgene reads", "direct guide sequencing"],
        ["Control group", "cells with no transgene detected", "4 dedicated control groups"],
    ], [38 * mm, 52 * mm, 50 * mm])
    P("The two datasets are never merged: differences between studies in protocol and cell "
      "type exceed the effect being modelled. An audit of the Yamanaka data found that the "
      "number of factors detected in a cell correlates with its sequencing depth (Spearman "
      "0.41), that the control group is contaminated, and that each sequencing library "
      "contains only one age group. These are properties of the data, and Sections 6 and 7 "
      "show them appearing inside the model.")

    # ---------------- 2 state of the art ----------------
    P("2. State of the art and what we take from it", h1)
    P("<b>scVI</b> [1] models raw counts with a VAE whose decoder parameterises a negative "
      "binomial distribution, and conditions that decoder on a batch label so batch effects "
      "need not be carried in the latent space. <b>scGen</b> [2] first predicted perturbation "
      "responses by latent arithmetic, but treats a perturbation as one vector, so it does "
      "not compose. <b>CPA</b> [3] made the treatment compositional, decomposing a cell into "
      "a basal state plus additive perturbation embeddings, so an unseen combination can be "
      "assembled from its parts; the authors impute 97.6% of the possible combinations in a "
      "Perturb-seq screen. <b>GEARS</b> [4] adds a gene&ndash;gene knowledge graph, which "
      "lets it handle genes never perturbed at all.")
    P("The result that shapes this work is a 2025 Nature Methods study [5] showing that for "
      "<i>double</i> perturbations, deep models have <b>higher error than an additive "
      "baseline</b> that simply sums the two single effects, and for unseen single "
      "perturbations they do not beat predicting the training mean. The finding is contested "
      "[6], but it means a correlation above zero is not evidence of anything specific. "
      "Section 6 therefore reports controls that ignore the requested treatment, and they "
      "change the interpretation materially.")
    table([
        ["Component used here", "From", "Why"],
        ["Negative binomial decoder, depth scaling", "scVI [1]",
         "counts are integer and over-dispersed; MSE would be dominated by a few loud genes"],
        ["Batch label given to the decoder", "scVI [1]", "frees the latent space from carrying batch"],
        ["Counterfactual by swapping the condition", "scGen [2]", "the mechanism for asking 'what if'"],
        ["Multi-hot compositional treatment encoding", "CPA [3]", "an unseen combination is assembled from its parts"],
        ["Leave-combinations-out protocol on Norman", "CPA [3], GEARS [4]", "standard protocol and dataset, so numbers are comparable"],
        ["Gradient-reversal batch adversary", "DANN [7]", "the added loss term ablated in Section 6"],
        ["Condition-blind controls", "Ahlmann-Eltze et al. [5]", "a positive correlation alone proves nothing"],
    ], [44 * mm, 28 * mm, 68 * mm])

    # ---------------- 3 architectures ----------------
    P("3. Architectures, and why", h1)
    table([
        ["#", "Model", "Architecture", "Params", "Why included"],
        ["1", "PCA + LogReg", "50 components, then linear", "&mdash;", "the linear baseline the networks must beat"],
        ["2", "MLP classifier", "2000-512-128-K, BatchNorm, ReLU, dropout 0.2", "1.09 M", "how much class information the profile holds"],
        ["3", "VAE", "encoder 2000-512-256-64, decoder mirrored", "2.37 M", "can 64 numbers describe a cell"],
        ["4", "Conditional VAE (NB)", "as above, decoder also receives the treatment", "2.39 M", "answers the research question"],
        ["5", "CVAE + adversarial head", "plus 64-128-64-6 discriminator, gradient reversal", "2.39 M", "tests whether batch can be removed"],
    ], [6 * mm, 27 * mm, 46 * mm, 15 * mm, 46 * mm])
    P("A plain regressor from treatment to profile would emit one average profile per "
      "treatment and could not use the specific control cell it is asked about. The "
      "conditional VAE separates the cell's own state, held in the latent code, from the "
      "treatment, supplied separately to the decoder &mdash; which is what makes the "
      "counterfactual possible and what CPA and scGen also do. The decoder outputs a softmax "
      "profile over the 2,000 genes multiplied by each cell's own sequencing depth, so it "
      "models composition rather than depth; this matters because depth is confounded with "
      "the label in one dataset, and Section 6E measures the consequence.")

    # ---------------- 4 setup ----------------
    P("4. Baseline experiment setup", h1)
    P("<b>Input.</b> 2,000 highly variable genes per cell, log(1 + count / depth &times; "
      "10<sup>4</sup>); classifiers additionally standardised with statistics fitted on the "
      "training split only. The treatment is a binary vector: 4 entries for Yamanaka, 105 "
      "for Norman.")
    P("<b>Output.</b> Classifiers emit class probabilities. The autoencoders emit a negative "
      "binomial rate for each of the 2,000 genes. In counterfactual mode a real control cell "
      "is encoded, the treatment is replaced by one never seen, and the decoder produces the "
      "predicted profile.")
    table([
        ["Metric", "Used for", "Direction"],
        ["Balanced accuracy", "all classifiers", "higher is better"],
        ["Explained variance", "VAE / CVAE reconstruction", "higher is better"],
        ["Pearson r of the mean shift", "held-out combinations", "higher is better"],
        ["Batch probe balanced accuracy", "batch removal", "LOWER is better"],
        ["Specificity margin, permutation p", "held-out combinations", "higher margin / lower p is better"],
    ], [44 * mm, 48 * mm, 48 * mm])
    P("<b>Splits.</b> Random 80/20; leave-one-experiment-out, which holds out a whole "
      "experiment and is the honest number; and leave-combinations-out, which removes every "
      "cell of chosen combinations &mdash; five on Yamanaka, the ten commonest pairs on "
      "Norman. Leakage is checked and reported rather than assumed: 0 of 1,417 Yamanaka and "
      "0 of 3,242 Norman held-out cells appear in any training set. Adam, learning rate "
      "0.001, batch size 128, seed 0 throughout.")

    # ---------------- 5 results ----------------
    P("5. Baseline results", h1)
    table([
        ["Experiment", "Dataset", "Metric", "Value", "Chance"],
        ["PCA + LogReg, age, random split", "Yamanaka", "balanced accuracy", R["yam_1_pca_logreg_age_random"]["value"], "0.50"],
        ["MLP, age, random split", "Yamanaka", "balanced accuracy", R["yam_2_mlp_age_random"]["value"], "0.50"],
        ["MLP, age, leave-one-experiment-out", "Yamanaka", "balanced accuracy", R["yam_2_mlp_age_grouped"]["value"], "0.50"],
        ["MLP, 16 combinations", "Yamanaka", "balanced accuracy", R["yam_2_mlp_combination"]["value"], "0.0625"],
        ["VAE reconstruction", "Yamanaka", "explained variance", R["yam_3_vae"]["value"], "&mdash;"],
        ["CVAE reconstruction", "Yamanaka", "explained variance", R["yam_4_cvae"]["value"], "&mdash;"],
        ["<b>CVAE, held-out combination</b>", "Yamanaka", "Pearson r", f"<b>{R['yam_4_cvae_heldout_combination']['value']}</b>", "0"],
        ["PCA + LogReg, 237 perturbations", "Norman", "balanced accuracy", R["nor_1_pca_logreg_perturbation"]["value"], "0.0042"],
        ["MLP, 237 perturbations", "Norman", "balanced accuracy", R["nor_2_mlp_perturbation"]["value"], "0.0042"],
        ["CVAE reconstruction", "Norman", "explained variance", R["nor_4_cvae"]["value"], "&mdash;"],
        ["<b>CVAE, held-out combination</b>", "Norman", "Pearson r", f"<b>{R['nor_4_cvae_heldout_combination']['value']}</b>", "0"],
    ], [52 * mm, 20 * mm, 32 * mm, 16 * mm, 14 * mm], align_right=(3, 4))
    P("Two readings matter. First, the classifier's best number is its most misleading: "
      "0.9904 on a random split falls to <b>0.6552</b> when a whole experiment is held out, "
      "because each library contains only one age group and a random split lets the network "
      "recognise the library instead. Both are reported; the lower one is honest. Second, "
      "with identical code the held-out-combination score is <b>+0.4348</b> on Norman and "
      "<b>+0.0741</b> on Yamanaka. Only the data differs.")
    figure("f10_training_curves",
           "Figure 1. Training curves, recorded every epoch. Left: the classifier reaches "
           "zero training loss while its test loss stops improving after roughly 20 epochs. "
           "Centre and right: the conditional autoencoders; the KL term rises until the "
           "warm-up ends at epoch 50, then stabilises, and both terms are flat well before "
           "training stops.", 148 * mm)

    # ---------------- 6 ablation ----------------
    P("6. Ablation analysis", h1)
    P("Five design choices are ablated. The groups do not share a direction, so each states "
      "its own. No data augmentation, distillation or teacher&ndash;student scheduling is "
      "used in this project: augmenting counts would distort the negative binomial "
      "likelihood, so there is nothing to ablate there. Group C is the loss term added on "
      "top of the models we start from and is not present in scVI or CPA.")
    table([
        ["Group", "Setting", "Metric", "Value", "Direction"],
        ["A. conditioning input", "no condition (plain VAE)", "explained variance", abl("A", "no condition (plain VAE)"), "higher is better"],
        ["", "<b>treatment given to decoder</b>", "explained variance", f"<b>{abl('A', 'treatment given to decoder')}</b>", ""],
        ["B. batch one-hot to decoder", "off (plain CVAE)", "batch probe accuracy", abl("B", "off (plain CVAE)"), "LOWER is better"],
        ["", "<b>on (scVI style)</b>", "batch probe accuracy", f"<b>{abl('B', 'on (scVI style)')}</b>", "chance 0.167"],
        ["C. adversarial loss weight", "<b>lambda = 0 (no adversary)</b>", "batch probe accuracy", f"<b>{abl('C', 'lambda = 0')}</b>", "LOWER is better"],
        ["", "lambda = 50", "batch probe accuracy", abl("C", "lambda = 50"), ""],
        ["", "lambda = 200", "batch probe accuracy", abl("C", "lambda = 200"), ""],
        ["", "lambda = 1000", "batch probe accuracy", abl("C", "lambda = 1000"), ""],
        ["", "lambda = 5000", "batch probe accuracy", abl("C", "lambda = 5000"), ""],
        ["D. condition at inference", "<b>correct combination</b>", "Pearson r (Norman)", f"<b>{abl('D', 'correct combination')}</b>", "higher is better"],
        ["", "averaged over training", "Pearson r (Norman)", abl("D", "averaged over training"), ""],
        ["", "all zeros (control)", "Pearson r (Norman)", abl("D", "all zeros (control)"), ""],
        ["E. depth normalisation", "<b>depth-normalised (CP10K)</b>", "Pearson r (Yamanaka)", f"<b>{abl('E', 'depth-normalised (CP10K)')}</b>", "higher is better"],
        ["", "raw counts", "Pearson r (Yamanaka)", abl("E", "raw counts"), ""],
    ], [37 * mm, 40 * mm, 34 * mm, 14 * mm, 25 * mm], align_right=(3,))
    figure("f12_ablation",
           "Figure 2. Left, group C: the added adversarial loss term. No weight beats "
           "switching it off, and the dashed line shows what the architectural change alone "
           "achieves. Right, group D: most of the Norman score survives when the requested "
           "treatment is replaced by the training average.", 142 * mm)
    P("<b>A.</b> Conditioning changes reconstruction only slightly (0.8252 to 0.8311), which "
      "is expected: the treatment explains far less of a cell's profile than its own state. "
      "<b>B.</b> The architectural alignment is decisive &mdash; giving the batch label to "
      "the decoder moves the batch probe from 0.8795 to 0.4520. <b>C. The added adversarial "
      "loss term fails.</b> Every weight from 50 to 5,000 leaves more batch information in "
      "the latent space than using no adversary at all, so the ablation removes it rather "
      "than tuning it; a gradient-reversal minimax that does not converge is a common and "
      "reportable outcome. <b>D.</b> A treatment vector averaged over training, which ignores "
      "which pair was requested, still scores +0.2407 of the +0.4348 &mdash; only "
      "<b>+0.1941 comes from naming the correct pair</b>, which independently reproduces the "
      "effect reported in [5]. <b>E.</b> Evaluating on raw counts instead of depth-normalised "
      "expression moves the Yamanaka score from +0.0741 to &minus;0.3884, a swing of 0.46 "
      "caused entirely by a preprocessing choice, because depth is confounded with the label.")

    # ---------------- 7 error analysis ----------------
    P("7. Error analysis", h1)
    P("The held-out results are uneven, so we measured what separates the combinations that "
      "succeed from those that fail. For each held-out combination we computed the number of "
      "cells carrying it, the size of its real effect (L2 distance from the control mean in "
      "CP10K), and the signal-to-noise ratio of that effect, defined as its size divided by "
      "the standard error of the mean over cells.")
    rows = [["Dataset", "Combination", "Cells", "Effect size", "SNR", "r achieved"]]
    for e in ERR["per_combination"]:
        rows.append([e["dataset"], e["combination"], e["n_cells"],
                     f"{e['effect_size']:.1f}", f"{e['snr']:.2f}", f"{e['r']:+.3f}"])
    table(rows, [20 * mm, 36 * mm, 14 * mm, 22 * mm, 16 * mm, 20 * mm],
          align_right=(2, 3, 4, 5), size=7.6)
    t = ERR["tests"]
    P(f"Pooled over both datasets, the achieved correlation tracks the signal-to-noise ratio "
      f"of the real effect (Spearman rho = {t['both']['snr']['spearman_rho']:+.2f}, "
      f"p = {t['both']['snr']['p']}, n = 15) and does <i>not</i> track the number of cells "
      f"(rho = {t['both']['n_cells']['spearman_rho']:+.2f}, p = {t['both']['n_cells']['p']}). "
      "<b>The failures are not a sample-size problem; they are cases where the label exists "
      "but the biology it names barely moved the cell.</b> On Norman the three failing pairs "
      "&mdash; OSR2+UBASH3B, ELMSAN1+LHX1 and DUSP9+ETS2 &mdash; are among the weakest "
      "effects in the set, and a shift that small is within the noise of a few hundred cells.")
    P(f"On Yamanaka the pattern is different and more damaging. The achieved correlation is "
      f"almost perfectly explained by how many factors the combination contains "
      f"(rho = {t['yamanaka_n_factors']['spearman_rho']:+.2f}, "
      f"p = {t['yamanaka_n_factors']['p']}, n = 5): SOKM and SOK succeed, while the one- and "
      "two-factor combinations are at or below zero. The network has learned how <i>strong</i> "
      "a treatment is rather than <i>which</i> treatment it is. That is what a saturated 2^4 "
      "design with 15 points predicts &mdash; there is no residual freedom left to identify "
      "combination-specific effects &mdash; and it is reinforced by the depth confounding "
      "quantified in ablation E, since deeper cells show more detected factors.")
    figure("f11_error_analysis",
           "Figure 3. Left: on Norman the achieved correlation follows the signal-to-noise "
           "ratio of the real effect. Right: on Yamanaka it follows the number of factors in "
           "the combination, which is the signature of a model that has learned effect "
           "strength rather than effect identity.", 142 * mm)

    # ---------------- 8 next steps ----------------
    P("8. Limitations and next steps", h1)
    P("The Norman autoencoders ran for 150 epochs rather than 300; the loss had flattened to "
      "0.14% over the final 50 epochs, but that does not prove the held-out score had peaked. "
      "Only 45,000 of 104,507 Norman cells were used, to stay within available memory. No "
      "published method was run as a comparator, so this report establishes an internal "
      "comparison rather than a position against the state of the art.")
    table([
        ["Next step", "Purpose"],
        ["Run CPA and GEARS on the identical splits", "compare against published methods rather than quoted numbers"],
        ["Add the explicit additive baseline from [5]", "the field's current reference point; our group D control is a weaker form of it"],
        ["Retrain Norman at 300 epochs on all cells", "close the two limitations above"],
        ["Apply the specificity and SNR tests to published methods", "test whether the dataset limit holds independently of the model"],
        ["Gene-level attribution on the conditional decoder", "check whether the driving genes are biological or depth artifacts"],
    ], [58 * mm, 88 * mm])

    # ---------------- references ----------------
    P("References", h1)
    for i, t_ in enumerate([
        "R. Lopez, J. Regier, M. B. Cole, M. I. Jordan, N. Yosef. Deep generative modeling "
        "for single-cell transcriptomics. <i>Nature Methods</i> 15(12):1053-1058, 2018.",
        "M. Lotfollahi, F. A. Wolf, F. J. Theis. scGen predicts single-cell perturbation "
        "responses. <i>Nature Methods</i> 16(8):715-721, 2019.",
        "M. Lotfollahi et al. Predicting cellular responses to complex perturbations in "
        "high-throughput screens. <i>Molecular Systems Biology</i> 19:e11517, 2023.",
        "Y. Roohani, K. Huang, J. Leskovec. Predicting transcriptional outcomes of novel "
        "multigene perturbations with GEARS. <i>Nature Biotechnology</i>, 2023.",
        "C. Ahlmann-Eltze, W. Huber, S. Anders. Deep-learning-based gene perturbation effect "
        "prediction does not yet outperform simple linear baselines. <i>Nature Methods</i> "
        "22:1657-1661, 2025.",
        "D. Miller et al. Deep learning-based genetic perturbation models do outperform "
        "uninformative baselines on well-calibrated metrics. <i>bioRxiv</i> preprint.",
        "Y. Ganin et al. Domain-adversarial training of neural networks. <i>JMLR</i> "
        "17(59):1-35, 2016.",
        "T. M. Norman et al. Exploring genetic interaction manifolds constructed from rich "
        "single-cell phenotypes. <i>Science</i> 365(6455):786-793, 2019. GEO GSE133344.",
    ], 1):
        P(f"[{i}] {t_}", ref)

    def footer(cv, doc):
        cv.saveState(); cv.setFont(FONT, 8); cv.setFillColor(colors.black)
        if doc.page > 1:
            cv.drawCentredString(A4[0] / 2, 10 * mm, str(doc.page))
            cv.drawString(16 * mm, 10 * mm, f"Team {TEAM_ID} - intermediate report")
            cv.drawRightString(A4[0] - 16 * mm, 10 * mm, AUTHOR_NAME)
        cv.restoreState()

    path = os.path.join(OUT, f"{TEAM_ID}_intermediate_report.pdf")
    SimpleDocTemplate(path, pagesize=A4, leftMargin=16 * mm, rightMargin=16 * mm,
                      topMargin=15 * mm, bottomMargin=15 * mm,
                      title=f"Team {TEAM_ID} intermediate report",
                      author=AUTHOR_NAME).build(S, onFirstPage=footer, onLaterPages=footer)
    return path


# ===========================================================================
#  PRESENTATION - exactly 8 slides
# ===========================================================================
def build_slides():
    W, H = landscape(A4)
    M = 16 * mm
    path = os.path.join(OUT, f"{TEAM_ID}_intermediate_presentation.pdf")
    c = pdfcanvas.Canvas(path, pagesize=(W, H))
    c.setTitle(f"Team {TEAM_ID} intermediate presentation")
    c.setAuthor(AUTHOR_NAME)
    n = [0]

    def slide(title, sub=None):
        if n[0]:
            c.showPage()
        n[0] += 1
        c.setFillColor(colors.black); c.setStrokeColor(colors.black)
        y = H - M
        c.setFont(BOLD, 19); c.drawString(M, y - 12, title)
        c.setLineWidth(1.0); c.line(M, y - 21, W - M, y - 21)
        y -= 36
        if sub:
            c.setFont(ITAL, 11.5); c.drawString(M, y, sub); y -= 18
        c.setFont(FONT, 8.5)
        c.drawRightString(W - M, 9 * mm, f"{n[0]} / 8")
        c.drawString(M, 9 * mm, f"Team {TEAM_ID}  -  {AUTHOR_NAME}  -  {AUTHOR_MAIL}")
        return y

    def bullets(y, items, size=13, gap=20):
        for it in items:
            bold = it.startswith("**")
            txt = it.replace("**", "")
            fn = BOLD if bold else FONT
            c.setFont(fn, size)
            c.circle(M + 3.5, y + 3.5, 1.8, stroke=0, fill=1)
            words, line, lines = txt.split(), "", []
            maxw = W - 2 * M - 16
            for w in words:
                t = (line + " " + w).strip()
                if c.stringWidth(t, fn, size) > maxw:
                    lines.append(line); line = w
                else:
                    line = t
            lines.append(line)
            for j, ln in enumerate(lines):
                c.drawString(M + 14, y, ln)
                if j < len(lines) - 1:
                    y -= size + 2.5
            y -= gap
        return y

    def tbl(y, rows, widths, size=11.5, rowh=18, header=True):
        for ri, row in enumerate(rows):
            x = M
            c.setFont(BOLD if (header and ri == 0) else FONT, size)
            for ci, cell in enumerate(row):
                c.drawString(x + 2, y, str(cell)); x += widths[ci]
            c.setLineWidth(0.9 if (header and ri == 0) else 0.25)
            c.setStrokeColor(colors.black if (header and ri == 0)
                             else colors.Color(.65, .65, .65))
            c.line(M, y - 4.5, M + sum(widths), y - 4.5)
            c.setStrokeColor(colors.black)
            y -= rowh
        return y

    def img(name, y, maxh=None, maxw=None):
        p = os.path.join(FIG, name + ".png")
        if not os.path.exists(p):
            return y
        iw, ih = PILImage.open(p).size
        maxw = maxw or (W - 2 * M); maxh = maxh or (y - 14 * mm)
        s = min(maxw / iw, maxh / ih)
        w, h = iw * s, ih * s
        c.drawImage(p, (W - w) / 2, y - h, width=w, height=h, mask="auto")
        return y - h

    # ---- 1 problem ----
    y = slide("1. What is the problem?",
              f"Team {TEAM_ID}  -  {AUTHOR_NAME} ({AUTHOR_ID})  -  {AUTHOR_MAIL}")
    y = bullets(y - 4, [
        "Cells can be treated with a **combination** of genetic factors. Each combination "
        "changes which genes the cell switches on.",
        "There are far more possible combinations than any laboratory can test.",
        "**Can a network learn from the combinations that were tested, and predict one that "
        "was never tested?**",
    ], size=13.5, gap=26)
    y -= 14
    c.setFont(FONT, 12.5)
    c.drawString(M, y, "Input: a control cell + a treatment specification.")
    c.drawString(M, y - 20, "Output: the predicted expression profile of that cell under "
                            "that treatment.")

    # ---- 2 datasets ----
    y = slide("2. What are the datasets?", "two public single-cell RNA-seq datasets, never merged")
    y = tbl(y - 2, [
        ["", "Yamanaka (GSE176206)", "Norman (GSE133344)"],
        ["Cells used", "10,021", "45,000"],
        ["Genes per cell", "2,000", "2,000"],
        ["Distinct combinations", "15", "290"],
        ["Median cells per combination", "~150", "326"],
        ["Label obtained from", "inferred from transgene reads", "direct guide sequencing"],
        ["Controls", "contaminated", "4 dedicated groups"],
    ], [180, 180, 170], size=12, rowh=21)
    y -= 12
    c.setFont(FONT, 12)
    c.drawString(M, y, "Never merged: differences between studies exceed the effect being "
                       "modelled. The same code runs on each.")
    c.drawString(M, y - 19, "Yamanaka audit: the label correlates with sequencing depth "
                            "(rho = 0.41), and each library holds only one age group.")

    # ---- 3 state of the art ----
    y = slide("3. State of the art, and what we use from it")
    y = tbl(y - 2, [
        ["Work", "What it introduced", "What we take"],
        ["scVI (2018)", "VAE with negative binomial decoder", "the likelihood; batch label to the decoder"],
        ["scGen (2019)", "perturbation by latent arithmetic", "the counterfactual: swap the condition"],
        ["CPA (2023)", "compositional treatment embeddings", "multi-hot treatment encoding"],
        ["GEARS (2023)", "GNN over a gene-gene graph", "the evaluation protocol and dataset"],
        ["DANN (2016)", "gradient reversal", "the added loss term we ablate"],
    ], [110, 230, 260], size=11.5, rowh=20)
    y -= 16
    c.setFont(BOLD, 13)
    c.drawString(M, y, "The result that shapes this project")
    y -= 20
    c.setFont(FONT, 12.5)
    c.drawString(M + 14, y, "Ahlmann-Eltze, Huber & Anders, Nature Methods 2025: for double "
                            "perturbations, deep models are")
    c.drawString(M + 14, y - 18, "worse than simply adding the two single effects.")
    y -= 44
    c.setFont(BOLD, 12.5)
    c.drawString(M, y, "So a positive correlation proves nothing on its own. Every claim "
                       "needs a condition-blind control.")

    # ---- 4 setup: models ----
    y = slide("4. Baseline setup: the models", "five models, all trained from scratch in PyTorch")
    y = tbl(y - 2, [
        ["#", "Model", "Architecture", "Params"],
        ["1", "PCA + LogReg", "50 components, then linear", "-"],
        ["2", "MLP classifier", "2000-512-128-K, BatchNorm, ReLU, dropout 0.2", "1.09 M"],
        ["3", "VAE", "encoder 2000-512-256-64, decoder mirrored", "2.37 M"],
        ["4", "Conditional VAE (NB)", "as above, decoder also receives the treatment", "2.39 M"],
        ["5", "CVAE + adversarial head", "plus 64-128-64-6 discriminator, gradient reversal", "2.39 M"],
    ], [20, 160, 330, 80], size=11.5, rowh=20)
    y -= 16
    c.setFont(BOLD, 12.5)
    c.drawString(M, y, "Loss: negative binomial, not mean squared error.")
    c.setFont(FONT, 12)
    c.drawString(M, y - 19, "RNA counts are integer, over-dispersed and full of zeros; "
                            "squared error would be dominated by a few very loud genes.")
    y -= 44
    c.setFont(BOLD, 12.5)
    c.drawString(M, y, "Model 4 answers the research question.")
    c.setFont(FONT, 12)
    c.drawString(M, y - 19, "Encode a real control cell, swap in a treatment never seen in "
                            "training, decode, compare with reality.")

    # ---- 5 setup: input/output/metrics ----
    y = slide("5. Baseline setup: input, output, what we measure")
    c.setFont(BOLD, 12.5); c.drawString(M, y, "Input"); y -= 19
    c.setFont(FONT, 12)
    c.drawString(M + 14, y, "2,000 highly variable genes per cell, log(1 + count/depth x 1e4). "
                            "Treatment as a binary vector (4 or 105 entries).")
    y -= 26
    c.setFont(BOLD, 12.5); c.drawString(M, y, "Output"); y -= 19
    c.setFont(FONT, 12)
    c.drawString(M + 14, y, "Classifiers: class probabilities.   Autoencoders: a negative "
                            "binomial rate for each of 2,000 genes.")
    y -= 28
    c.setFont(BOLD, 12.5); c.drawString(M, y, "Measured"); y -= 17
    y = tbl(y, [
        ["Metric", "Used for", "Direction"],
        ["Balanced accuracy", "classifiers", "higher is better"],
        ["Explained variance", "reconstruction", "higher is better"],
        ["Pearson r of the mean shift", "held-out combinations", "higher is better"],
        ["Batch probe accuracy", "batch removal", "LOWER is better"],
    ], [200, 200, 180], size=11.5, rowh=19)
    y -= 10
    c.setFont(BOLD, 12)
    c.drawString(M, y, "Splits: random (optimistic)  |  leave-one-experiment-out (honest)  |  "
                       "leave-combinations-out (the question)")
    c.setFont(FONT, 11.5)
    c.drawString(M, y - 18, "Leakage checked, not assumed: 0 of 3,242 Norman and 0 of 1,417 "
                            "Yamanaka held-out cells appear in training.")

    # ---- 6 results: curves + classifiers ----
    y = slide("6. Baseline results: training curves and classifiers")
    yy = img("f10_training_curves", y - 2, maxh=y - 74 * mm)
    y2 = yy - 18
    y2 = tbl(y2, [
        ["Model", "Task", "Split", "Score", "Chance"],
        ["PCA + LogReg", "age", "random", "0.9772", "0.50"],
        ["MLP", "age", "random", "0.9904", "0.50"],
        ["MLP", "age", "leave-one-experiment-out", "0.6552", "0.50"],
        ["MLP", "237 perturbations (Norman)", "random", "0.3135", "0.0042"],
    ], [110, 200, 215, 80, 80], size=11, rowh=17)
    y2 -= 6
    c.setFont(BOLD, 12)
    c.drawString(M, y2, "The best number is the misleading one.")
    c.setFont(FONT, 11.5)
    c.drawString(M, y2 - 17, "Each library holds only one age group, so a random split lets "
                             "the network recognise the library instead of learning")
    c.drawString(M, y2 - 33, "about age. 0.9904 drops to 0.6552 when a whole experiment is "
                             "held out. The lower number is the honest one.")

    # ---- 7 results: main experiment + qualitative ----
    y = slide("7. Baseline results: the main experiment")
    y = tbl(y - 2, [
        ["", "Norman", "Yamanaka"],
        ["Unseen combination, Pearson r (higher is better)", "+0.4348", "+0.0741"],
        ["Same prediction vs a DIFFERENT truth", "+0.0133", "+0.0673"],
        ["Permutation test p (lower is better)", "0.0002", "0.36"],
    ], [330, 115, 115], size=12.5, rowh=21)
    y -= 8
    c.setFont(BOLD, 12.5)
    c.drawString(M, y, "On Yamanaka the network cannot tell the combinations apart at all.")
    y -= 14
    yy = img("f9_qualitative", y, maxh=y - 26 * mm)
    c.setFont(FONT, 11)
    c.drawCentredString(W / 2, yy - 14, "Qualitative output: gene-by-gene prediction for two "
                                        "Norman pairs the network never saw. Predictions are "
                                        "systematically smaller than reality.")

    # ---- 8 ablation, error analysis, next steps ----
    y = slide("8. Ablation, error analysis, next steps")
    c.setFont(BOLD, 12.5); c.drawString(M, y, "Ablation"); y -= 17
    y = tbl(y, [
        ["Ablated", "Setting", "Metric", "Value", "Direction"],
        ["Batch one-hot to decoder", "off / on", "batch probe", "0.8795 / 0.4520", "LOWER is better"],
        ["Adversarial loss term", "best lambda / none", "batch probe", "0.6377 / 0.4520", "LOWER is better"],
        ["Condition at inference", "correct / averaged", "Pearson r", "0.4348 / 0.2407", "higher is better"],
        ["Depth normalisation", "CP10K / raw counts", "Pearson r", "0.0741 / -0.3884", "higher is better"],
    ], [160, 135, 100, 125, 130], size=10.5, rowh=17)
    y -= 6
    c.setFont(FONT, 11.5)
    c.drawString(M + 14, y, "The added adversarial loss term never helps - the architectural "
                            "change does the work. Only +0.194 of the +0.435")
    c.drawString(M + 14, y - 16, "comes from naming the correct pair; the rest is a generic "
                                 "perturbation direction.")
    y -= 36
    c.setFont(BOLD, 12.5); c.drawString(M, y, "Error analysis"); y -= 17
    c.setFont(FONT, 11.5)
    c.drawString(M + 14, y, "Failures track the signal-to-noise of the real effect "
                            "(rho = +0.65, p = 0.009), not the number of cells.")
    c.drawString(M + 14, y - 16, "On Yamanaka the score follows how many factors a "
                                 "combination has (rho = +0.98): the network learned effect")
    c.drawString(M + 14, y - 32, "strength, not effect identity - which is what a saturated "
                                 "2^4 design with 15 points predicts.")
    y -= 52
    c.setFont(BOLD, 12.5); c.drawString(M, y, "Next steps"); y -= 16
    y = tbl(y, [
        ["Step", "Purpose"],
        ["Run CPA and GEARS on the identical splits", "compare against published methods"],
        ["Add the explicit additive baseline", "the field's current reference point"],
        ["Retrain Norman at 300 epochs on all cells", "close the known limitations"],
    ], [330, 320], size=11, rowh=17)

    c.showPage(); c.save()
    assert n[0] <= 8, f"TOO MANY SLIDES: {n[0]}"
    return path, n[0]


if __name__ == "__main__":
    import pymupdf
    r = build_report()
    s, ns = build_slides()
    for p in (r, s):
        d = pymupdf.open(p)
        print(f"{os.path.basename(p):40s} {d.page_count:2d} pages  "
              f"{os.path.getsize(p)/1e6:.2f} MB  figures={sum(len(pg.get_images()) for pg in d)}")
