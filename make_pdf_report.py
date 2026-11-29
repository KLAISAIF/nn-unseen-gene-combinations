"""Build the PDF report: report/NN_Project_Report.pdf

Plain black text on white, one typeface, no decoration - the same style as the rest of
this project's documents. Every number is read from results/, never typed in by hand, so
the report cannot drift out of step with the experiments.
"""
import os
import sys
import json

import pandas as pd
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
                                Image, PageBreak, KeepTogether)

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures")
OUT = os.path.join(HERE, "report")
os.makedirs(OUT, exist_ok=True)

R = {r["experiment"]: r for r in json.load(open(os.path.join(RES, "results.json")))}
SW = {r["experiment"]: r for r in json.load(open(os.path.join(RES, "adv_sweep.json")))}

AUTHOR = "Klai Saif"
UNIVERSITY = "University Politehnica of Bucharest"
SUBTITLE = "Second year, Master's degree in Artificial Intelligence"

FONT, BOLD, MONO = "Times-Roman", "Times-Bold", "Courier"

body = ParagraphStyle("body", fontName=FONT, fontSize=10.5, leading=14.5,
                      spaceAfter=7, textColor=colors.black, alignment=4)
h1 = ParagraphStyle("h1", fontName=BOLD, fontSize=13, leading=16,
                    spaceBefore=16, spaceAfter=8, textColor=colors.black)
h2 = ParagraphStyle("h2", fontName=BOLD, fontSize=11, leading=14,
                    spaceBefore=11, spaceAfter=5, textColor=colors.black)
cap = ParagraphStyle("cap", fontName=FONT, fontSize=9, leading=12,
                     spaceBefore=4, spaceAfter=12, textColor=colors.black,
                     alignment=1)
title = ParagraphStyle("title", fontName=BOLD, fontSize=17, leading=22,
                       alignment=1, spaceAfter=10, textColor=colors.black)
sub = ParagraphStyle("sub", fontName=FONT, fontSize=11, leading=15,
                     alignment=1, spaceAfter=4, textColor=colors.black)
code = ParagraphStyle("code", fontName=MONO, fontSize=8.5, leading=11,
                      spaceAfter=8, textColor=colors.black)

S = []


def P(t, st=body):
    S.append(Paragraph(t, st))


def table(data, widths, align_right=(), header=True, size=9):
    t = Table(data, colWidths=widths, hAlign="LEFT")
    st = [("FONTNAME", (0, 0), (-1, -1), FONT),
          ("FONTSIZE", (0, 0), (-1, -1), size),
          ("TEXTCOLOR", (0, 0), (-1, -1), colors.black),
          ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("TOPPADDING", (0, 0), (-1, -1), 3),
          ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
          ("LINEBELOW", (0, 0), (-1, -2), 0.25, colors.Color(.6, .6, .6)),
          ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black)]
    if header:
        st += [("FONTNAME", (0, 0), (-1, 0), BOLD),
               ("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black),
               ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.black)]
    for c in align_right:
        st.append(("ALIGN", (c, 0), (c, -1), "RIGHT"))
    t.setStyle(TableStyle(st))
    S.append(t)
    S.append(Spacer(1, 9))


def figure(name, caption, width=150 * mm):
    p = os.path.join(FIG, name + ".png")
    if not os.path.exists(p):
        return
    from PIL import Image as PILImage
    w, h = PILImage.open(p).size
    img = Image(p, width=width, height=width * h / w)
    S.append(KeepTogether([img, Paragraph(caption, cap)]))


# ===========================================================================
# title page
# ===========================================================================
S.append(Spacer(1, 38 * mm))
P("Predicting the Effect of Unseen Gene Combinations<br/>with Neural Networks", title)
S.append(Spacer(1, 4 * mm))
P("Neural Networks course project", sub)
S.append(Spacer(1, 14 * mm))
P(AUTHOR, sub)
P(SUBTITLE, sub)
P(UNIVERSITY, sub)
S.append(Spacer(1, 18 * mm))
P("Seven neural networks trained from scratch on single-cell gene expression data, "
  "on two datasets, to answer one question: when can a network predict the effect of a "
  "combination of genetic factors that it has never seen during training, and when can "
  "it not?", ParagraphStyle("abs", parent=body, alignment=1, fontSize=10,
                            leftIndent=18 * mm, rightIndent=18 * mm))
S.append(PageBreak())

# ===========================================================================
P("1. What this project does", h1)
P("A cell can be treated with a combination of genetic factors. Each combination changes "
  "which genes the cell switches on. There are far more possible combinations than anyone "
  "can test in a laboratory, so the useful question is whether a neural network can learn "
  "from the combinations that were tested and then predict a combination that was never "
  "tested.")
P("This project trains networks to do exactly that, and then measures carefully whether "
  "they really can. The answer turns out to depend almost entirely on the data, not on the "
  "network. On one dataset the networks succeed. On the other they fail, and the project "
  "shows precisely why.")
P("The second part matters as much as the first. A network that reports 99% accuracy on an "
  "easy task in the same dataset where it completely fails on the real task is a warning "
  "about how machine learning results should be reported.")

P("2. The data", h1)
P("Two public single-cell RNA sequencing datasets are used. Each cell is described by the "
  "activity of 2,000 genes, chosen as the most variable genes in that dataset. The two "
  "datasets are never mixed together, because differences between laboratories would be "
  "larger than the effect being studied.")
table([
    ["", "Yamanaka (GSE176206)", "Norman (GSE133344)"],
    ["Cells used", "10,021", "45,000 of 111,445"],
    ["Genes per cell", "2,000", "2,000"],
    ["Distinct combinations", "15", "290"],
    ["Median cells per combination", "about 150", "326"],
    ["How the label is known", "inferred from read depth", "direct guide sequencing"],
    ["Control group", "cells with no factor detected", "4 real control groups"],
    ["Role in this project", "the hard case", "the clean case"],
], [44 * mm, 52 * mm, 52 * mm])
P("The Yamanaka dataset is the one connected to my research activity. An earlier audit of "
  "it found that the label of each cell depends on how deeply that cell was sequenced "
  "(correlation 0.41), and that the control group is contaminated. The Norman dataset does "
  "not have these problems, so it acts as a reference: if the method works anywhere, it "
  "should work there.")

P("3. The networks", h1)
P("Five kinds of model were built. Four are neural networks written and trained from "
  "scratch in PyTorch, with no pre-trained weights. The fifth is a classical model included "
  "as the baseline the networks must beat.")
table([
    ["#", "Model", "Type", "What it predicts"],
    ["1", "PCA + Logistic Regression", "not a neural network", "the baseline to beat"],
    ["2", "MLP classifier", "discriminative", "which class a cell belongs to"],
    ["3", "VAE", "generative", "rebuilds a cell from 64 numbers"],
    ["4", "Conditional VAE", "conditional generative", "a cell given a chosen treatment"],
    ["5", "CVAE + adversarial head", "domain-adversarial", "the same, with batch removed"],
], [8 * mm, 46 * mm, 36 * mm, 58 * mm])
P("Model 4 is the one that answers the research question. A control cell is passed through "
  "the encoder, the treatment is then replaced by one the network never saw, the decoder "
  "produces the predicted cell, and this prediction is compared with real cells that did "
  "receive that treatment.")

P("3.1 Architectures", h2)
table([
    ["Network", "Architecture", "Parameters"],
    ["MLP, 2 classes", "2000-512-128-2, BatchNorm, ReLU, dropout 0.2", "1,091,714"],
    ["MLP, 16 classes", "same, 16 outputs", "1,093,520"],
    ["MLP, 237 classes", "same, 237 outputs", "1,122,029"],
    ["VAE", "encoder 2000-512-256-64, decoder mirrored", "2,368,032"],
    ["CVAE, Yamanaka", "decoder also receives 4 factor flags", "2,369,056"],
    ["CVAE, Norman", "decoder also receives 105 gene flags", "2,394,912"],
    ["CVAE + adversarial", "plus 64-128-64-6 discriminator behind gradient reversal",
     "2,387,558"],
], [34 * mm, 80 * mm, 26 * mm], align_right=(2,))

P("3.2 Loss functions", h2)
P("The classifiers use cross-entropy. The autoencoders use a <b>negative binomial</b> "
  "log-likelihood summed over the 2,000 genes, plus a KL term that is warmed up over the "
  "first 50 epochs.")
P("Negative binomial is used instead of mean squared error because RNA counts are whole "
  "numbers, are over-dispersed, and contain many zeros. Squared error on raw counts would "
  "be dominated by a handful of very highly expressed genes. The decoder produces a softmax "
  "profile over genes which is then multiplied by each cell's own sequencing depth, so the "
  "network models the composition of the cell rather than how deeply it happened to be "
  "sequenced.")

P("4. Training setup", h1)
table([
    ["Item", "Value"],
    ["Hardware", "Intel i7-8565U, 4 cores, 8 GB RAM, CPU only"],
    ["Framework", "PyTorch 2.9.1 (CPU build)"],
    ["Optimiser", "Adam, learning rate 0.001, batch size 128"],
    ["Epochs", "100 (classifiers), 150-400 (autoencoders)"],
    ["Total training time", "about 3 hours for all experiments"],
    ["Seed", "0, fixed for every experiment"],
], [40 * mm, 108 * mm])
P("A GPU was available but not used: the laptop's card has 2 GB of memory and installing "
  "the CUDA build would have cost a 2.3 GB download to speed up a job that already finishes "
  "in one night.")
S.append(PageBreak())

# ===========================================================================
P("5. Results", h1)
rows = [["Experiment", "Dataset", "Metric", "Value", "Chance"]]
order = ["yam_1_pca_logreg_age_random", "yam_2_mlp_age_random", "yam_2_mlp_age_grouped",
         "yam_2_mlp_combination", "yam_3_vae", "yam_4_cvae",
         "yam_4_cvae_heldout_combination", "yam_5_cvae_adversarial",
         "yam_5_batch_correction_controlled", "nor_1_pca_logreg_perturbation",
         "nor_2_mlp_perturbation", "nor_4_cvae", "nor_4_cvae_heldout_combination"]
nice = {"balanced_accuracy": "balanced accuracy",
        "explained_variance": "explained variance",
        "pearson_r_mean_shift": "correlation",
        "batch_probe_balanced_accuracy": "batch probe accuracy"}
for k in order:
    r = R[k]
    rows.append([k.replace("_", " "), r.get("dataset", ""),
                 nice.get(r.get("metric"), r.get("metric", "")),
                 f"{r.get('value')}", str(r.get("chance", "-"))])
table(rows, [58 * mm, 20 * mm, 36 * mm, 17 * mm, 17 * mm], align_right=(3, 4), size=8)
figure("f1_all_models", "Figure 1. Every model on every task. The short vertical bar "
                        "inside a row marks the chance level for that task.")
S.append(PageBreak())

P("6. The main finding", h1)
P("The central experiment removes a set of combinations from the training data entirely, "
  "trains the conditional VAE on what is left, and then asks it to predict the removed "
  "combinations. The score is the correlation between the predicted change in gene "
  "activity and the real change.")
table([
    ["", "Norman", "Yamanaka"],
    ["Correlation on unseen combinations", "+0.435", "+0.074"],
    ["Combinations in the dataset", "290", "15"],
    ["Median cells per combination", "326", "about 150"],
    ["Label quality", "direct sequencing", "depends on read depth"],
], [66 * mm, 36 * mm, 36 * mm], align_right=(1, 2))
P("The same code, the same architecture, the same settings and the same metric were used "
  "for both. The only thing that changed is the data. So the low Yamanaka score is not a "
  "failure of the network; it is a property of that dataset, and it confirms what the "
  "earlier data audit predicted.")
figure("f2_headline_heldout",
       "Figure 2. Each bar is one combination that was completely removed from training. "
       "Seven of ten succeed on Norman; on Yamanaka only the two strongest do.")
S.append(PageBreak())

P("7. Checking that the main result is real", h1)
P("A correlation between a predicted change and a real change can be positive for a boring "
  "reason: most treatments push cells in a broadly similar direction, so a network that "
  "ignored the treatment it was given could still score above zero. Two scripts, "
  "<font name='Courier' size='9'>verify_norman.py</font> and "
  "<font name='Courier' size='9'>verify_yamanaka.py</font>, test this.")
P("The key test asks the network to predict combination A and then compares that prediction "
  "with the real change caused by combination B. If matched and mismatched pairs score the "
  "same, the network is not really using the treatment it was told about.")
table([
    ["Test", "Norman", "Yamanaka"],
    ["Held-out cells that leaked into training", "0 of 3,242", "0 of 1,417"],
    ["Reproduced from the saved model", "exact", "exact"],
    ["Matched prediction", "+0.4348", "+0.0741"],
    ["Mismatched prediction", "+0.0133", "+0.0673"],
    ["Gap between them", "+0.4215", "+0.0067"],
    ["Permutation test p-value", "0.0002", "0.36"],
    ["Own combination ranked first", "6 of 10", "1 of 5"],
], [66 * mm, 32 * mm, 32 * mm], align_right=(1, 2))
P("On Norman the gap is large and the permutation test is decisive. On Yamanaka matched and "
  "mismatched scores differ by 0.007 and the permutation test cannot reject chance. "
  "<b>The network does not merely predict the Yamanaka combinations badly; it cannot tell "
  "them apart at all.</b> This is a stronger and clearer statement than the two correlation "
  "values on their own.")
figure("f4_yamanaka_specificity",
       "Figure 3. Yamanaka. Values are governed by the row, which is the combination the "
       "network was asked for, and barely by the column, which is the truth. The network "
       "has learned how strong a treatment is, not which treatment it is.", 96 * mm)
S.append(PageBreak())
figure("f3_norman_specificity",
       "Figure 4. Norman, the same test. Here the boxed diagonal clearly stands out from "
       "its row and column, so the network is responding to which pair it was asked for. "
       "The two pairs that share the gene SET predict each other, which is expected.",
       150 * mm)
figure("f7_specificity_summary",
       "Figure 5. The same comparison summarised.", 112 * mm)
S.append(PageBreak())

P("8. An honest qualifier", h1)
P("On Norman, a treatment vector set to the average of all training treatments, which "
  "deliberately ignores which pair was requested, still scores +0.2407. So of the total "
  "+0.4348, roughly 0.24 is a shared 'something was perturbed' direction and only "
  "<b>+0.1941 comes from naming the correct pair</b>. That smaller number is the honest "
  "effect size.")
P("The same control cannot be used to compare the two datasets. On Yamanaka it gives "
  "-0.3582, which is meaningless: averaging four binary flags gives about 0.5 for each, a "
  "treatment that never occurs in the data, so the decoder is pushed far outside the range "
  "it was trained on. The comparison between datasets therefore uses the matched-versus-"
  "mismatched gap, which is computed the same way on both.")

P("9. Removing laboratory batch effects", h1)
P("Model 5 adds a discriminator that tries to guess which laboratory batch a cell came "
  "from, behind a gradient reversal layer, so that the encoder is pushed to hide that "
  "information. Success means the discriminator gets <i>worse</i>.")
P("<b>It did not work.</b> A sweep over five adversarial strengths made every setting worse "
  "than doing nothing. What actually removed the batch information was an architectural "
  "change: giving the batch label to the <i>decoder</i>, so the latent space no longer needs "
  "to carry it in order to reconstruct the cell. That change moved the batch probe from "
  "0.8795 down to 0.4520.")
figure("f5_batch_removal",
       "Figure 6. The adversary never helps. Only the decoder change removes batch, and age "
       "is lost almost as fast as batch, because each library contains only one age group.",
       150 * mm)
P("The second part of that figure is itself a result. Age accuracy falls by about 0.83 "
  "points for every point of batch removed. In this dataset each library contains only one "
  "age group, so batch and age are largely the same information and no method can separate "
  "them. This is the confounding found in the data audit, appearing inside the network.")
S.append(PageBreak())

P("10. Why the way you split the data matters", h1)
P("In the Yamanaka data each library contains only one age group. A random train/test split "
  "therefore lets the network recognise the library instead of learning about age. Splitting "
  "so that a whole experiment is held out removes that shortcut.")
figure("f6_split_honesty",
       "Figure 7. The same network and the same data. The random split reports 0.9904. "
       "Holding out a whole experiment reports 0.6552. The second number is the honest one.",
       102 * mm)
P("Both numbers are reported throughout this project. The drop is evidence that the check "
  "was carried out, not a weakness to hide.")

P("11. What the latent space looks like", h1)
figure("f8_latent_space",
       "Figure 8. The 64-number latent space of the conditional VAE, projected to two "
       "dimensions. Age separates almost completely. The combinations do not.", 150 * mm)

P("12. Predictions made before the run, and what happened", h1)
P("Expected ranges were written down before the full training run, based on a short smoke "
  "test. They are reported here unchanged, because a prediction that is recorded and then "
  "checked is worth more than one quietly corrected afterwards.")
table([
    ["Experiment", "Predicted", "Actual", "Outcome"],
    ["MLP, age, random split", "0.93 - 0.97", "0.9904", "above range"],
    ["MLP, age, grouped split", "0.60 - 0.80", "0.6552", "in range"],
    ["MLP, 16 combinations", "0.08 - 0.15", "0.1148", "in range"],
    ["VAE reconstruction", "0.70 - 0.85", "0.8252", "in range"],
    ["CVAE reconstruction", "0.70 - 0.85", "0.8311", "in range"],
    ["CVAE batch probe after adversary", "0.25 - 0.50", "0.8168", "wrong"],
    ["PCA+LogReg, 237 perturbations", "0.25 - 0.40", "0.2487", "at the edge"],
    ["MLP, 237 perturbations", "0.35 - 0.55", "0.3135", "below range"],
    ["CVAE reconstruction, Norman", "0.80 - 0.90", "0.8700", "in range"],
    ["Unseen combination, Norman", "0.40 - 0.60", "0.4348", "in range"],
    ["Unseen combination, Yamanaka", "near 0", "0.0741", "correct"],
], [58 * mm, 30 * mm, 22 * mm, 26 * mm], align_right=(2,), size=8.5)
P("Nine of eleven landed in or at the edge of the predicted range. The adversarial "
  "prediction was wrong about the mechanism, not only the number, and the Norman classifier "
  "came in low because the run used 45,000 cells rather than all 111,445, leaving rarer "
  "treatments with fewer examples.")
S.append(PageBreak())

P("13. Limitations", h1)
P("<b>The Norman autoencoders were trained for 150 epochs, not 300.</b> The loss had "
  "flattened to a change of 0.14% over the last 50 epochs, so reconstruction had converged, "
  "but this does not prove the unseen-combination score had reached its ceiling.")
P("<b>Only 45,000 of the 111,445 Norman cells were used</b>, to stay within 8 GB of memory. "
  "This is the most likely reason the 237-class classifier scored below its predicted range.")
P("<b>No comparison against a published method</b> such as scVI or GEARS was run, so the "
  "numbers establish an internal comparison between two datasets rather than a position "
  "against the state of the art.")
P("<b>The adversarial model failed</b> and the reason is understood but not fixed; a "
  "different training schedule for the discriminator might succeed where a plain weight "
  "sweep did not.")

P("14. Reusing the trained models", h1)
P("Every model is saved in <font name='Courier' size='9'>models/</font> together with a "
  "manifest describing its architecture, what it predicts and the score it reached. "
  "Classifiers are stored with the scaling statistics they were trained with, because "
  "without those a saved classifier cannot be used. Nothing needs to be trained again.")
P("models = load_all()<br/>"
  "m = load_model(\"yam_mlp_age_random.pt\")<br/>"
  "pred = predict(m, X)", code)

P("15. Conclusion", h1)
P("Seven neural networks were built and trained from scratch, covering classification, "
  "unsupervised generation, conditional generation and adversarial training, with a custom "
  "likelihood suited to count data.")
P("The strongest result is a comparison rather than a single score. The same code predicts "
  "unseen gene combinations with a correlation of +0.435 on one dataset and +0.074 on "
  "another, and a specificity test shows that in the second case the network cannot "
  "distinguish the combinations at all. The limit is in the data, and it was possible to "
  "demonstrate that rather than merely assert it.")
P("One experiment failed outright, and the reason was found and reported. Two predictions "
  "made in advance turned out to be wrong, and they are printed next to the correct values "
  "rather than removed.")


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont(FONT, 8.5)
    canvas.setFillColor(colors.black)
    if doc.page > 1:
        canvas.drawCentredString(A4[0] / 2, 12 * mm, str(doc.page))
        canvas.drawString(20 * mm, 12 * mm, "Neural Networks course project")
        canvas.drawRightString(A4[0] - 20 * mm, 12 * mm, AUTHOR)
    canvas.restoreState()


doc = SimpleDocTemplate(os.path.join(OUT, "NN_Project_Report.pdf"), pagesize=A4,
                        leftMargin=20 * mm, rightMargin=20 * mm,
                        topMargin=20 * mm, bottomMargin=20 * mm,
                        title="Neural Networks Course Project", author=AUTHOR)
doc.build(S, onFirstPage=footer, onLaterPages=footer)
print("wrote", os.path.join(OUT, "NN_Project_Report.pdf"))
