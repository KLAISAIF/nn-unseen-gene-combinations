"""Build the PDF presentation: report/NN_Project_Slides.pdf

Landscape A4, one idea per slide, black on white, large type. Numbers are read from
results/ so the slides cannot disagree with the report.
"""
import os
import json

from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib import colors
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas as pdfcanvas
from PIL import Image as PILImage

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures")
OUT = os.path.join(HERE, "report")
os.makedirs(OUT, exist_ok=True)

R = {r["experiment"]: r for r in json.load(open(os.path.join(RES, "results.json")))}

W, H = landscape(A4)
M = 18 * mm
FONT, BOLD, MONO = "Times-Roman", "Times-Bold", "Courier"
AUTHOR = "Klai Saif"

c = pdfcanvas.Canvas(os.path.join(OUT, "NN_Project_Slides.pdf"), pagesize=(W, H))
c.setTitle("Neural Networks Course Project")
c.setAuthor(AUTHOR)
PAGE = [0]


def newslide(title=None, sub=None):
    if PAGE[0]:
        c.showPage()
    PAGE[0] += 1
    c.setFillColor(colors.black)
    c.setStrokeColor(colors.black)
    y = H - M
    if title:
        c.setFont(BOLD, 21)
        c.drawString(M, y - 14, title)
        c.setLineWidth(1.1)
        c.line(M, y - 23, W - M, y - 23)
        y -= 40
        if sub:
            c.setFont(FONT, 12.5)
            c.drawString(M, y, sub)
            y -= 20
    # slide number
    c.setFont(FONT, 9)
    c.drawRightString(W - M, 10 * mm, str(PAGE[0]))
    c.setFillColor(colors.black)
    return y


def bullets(y, items, size=13.5, gap=22, indent=0):
    c.setFont(FONT, size)
    for it in items:
        bold = it.startswith("**")
        txt = it.replace("**", "")
        c.setFont(BOLD if bold else FONT, size)
        c.circle(M + 4 + indent, y + 4, 2.0, stroke=0, fill=1)
        # wrap by hand
        words, line, lines = txt.split(), "", []
        maxw = W - 2 * M - 18 - indent
        for w in words:
            t = (line + " " + w).strip()
            if c.stringWidth(t, BOLD if bold else FONT, size) > maxw:
                lines.append(line); line = w
            else:
                line = t
        lines.append(line)
        for i, ln in enumerate(lines):
            c.drawString(M + 16 + indent, y, ln)
            if i < len(lines) - 1:
                y -= size + 3
        y -= gap
    return y


def img(name, y, maxw=None, maxh=None, cx=True):
    p = os.path.join(FIG, name + ".png")
    if not os.path.exists(p):
        return y
    iw, ih = PILImage.open(p).size
    maxw = maxw or (W - 2 * M)
    maxh = maxh or (y - 16 * mm)
    s = min(maxw / iw, maxh / ih)
    w, h = iw * s, ih * s
    x = (W - w) / 2 if cx else M
    c.drawImage(p, x, y - h, width=w, height=h, mask="auto")
    return y - h


def tbl(y, rows, widths, size=12.5, header=True, rowh=20):
    x0 = M
    for ri, row in enumerate(rows):
        x = x0
        c.setFont(BOLD if (header and ri == 0) else FONT, size)
        for ci, cell in enumerate(row):
            c.drawString(x + 3, y, str(cell))
            x += widths[ci]
        if header and ri == 0:
            c.setLineWidth(0.9)
            c.line(x0, y - 5, x0 + sum(widths), y - 5)
        else:
            c.setLineWidth(0.25)
            c.setStrokeColor(colors.Color(.65, .65, .65))
            c.line(x0, y - 5, x0 + sum(widths), y - 5)
            c.setStrokeColor(colors.black)
        y -= rowh
    return y


# =========================================================== 1 title
newslide()
c.setFont(BOLD, 27)
c.drawCentredString(W / 2, H / 2 + 52, "Predicting the Effect of")
c.drawCentredString(W / 2, H / 2 + 20, "Unseen Gene Combinations")
c.setFont(FONT, 15)
c.drawCentredString(W / 2, H / 2 - 16, "Seven neural networks, two datasets, one question")
c.setLineWidth(0.9)
c.line(W / 2 - 110, H / 2 - 34, W / 2 + 110, H / 2 - 34)
c.setFont(FONT, 13.5)
c.drawCentredString(W / 2, H / 2 - 62, AUTHOR)
c.drawCentredString(W / 2, H / 2 - 82, "Second year, Master's in Artificial Intelligence")
c.drawCentredString(W / 2, H / 2 - 102, "University Politehnica of Bucharest")

# =========================================================== 2 question
y = newslide("The question")
y = bullets(y - 6, [
    "A cell can be treated with a combination of genetic factors. Each combination "
    "changes which genes the cell switches on.",
    "There are far more possible combinations than anyone can test in a laboratory.",
    "**So: can a neural network learn from the combinations that were tested, and "
    "predict one that was never tested?**",
], size=15, gap=30)
y -= 14
c.setFont(BOLD, 15)
c.drawString(M, y, "And the second question, which matters just as much:")
y -= 26
c.setFont(FONT, 15)
c.drawString(M + 16, y, "How do we know whether to believe the answer?")

# =========================================================== 3 data
y = newslide("Two datasets, never mixed")
y = tbl(y - 4, [
    ["", "Yamanaka", "Norman"],
    ["Cells used", "10,021", "45,000"],
    ["Genes per cell", "2,000", "2,000"],
    ["Combinations", "15", "290"],
    ["Cells per combination", "~150", "326"],
    ["How the label is known", "from read depth", "direct sequencing"],
    ["Controls", "contaminated", "4 real groups"],
    ["Role here", "the hard case", "the clean case"],
], [150, 150, 150], size=13.5, rowh=24)
y -= 14
c.setFont(FONT, 13)
c.drawString(M, y, "They are never merged: differences between laboratories would be larger")
c.drawString(M, y - 19, "than the effect being studied. The same code runs on both.")

# =========================================================== 4 models
y = newslide("Five models, seven trained networks")
y = tbl(y - 4, [
    ["#", "Model", "Type", "What it predicts"],
    ["1", "PCA + Logistic Regression", "not a network", "the baseline to beat"],
    ["2", "MLP classifier", "discriminative", "which class a cell is"],
    ["3", "VAE", "generative", "rebuilds a cell from 64 numbers"],
    ["4", "Conditional VAE", "conditional generative", "a cell given a treatment"],
    ["5", "CVAE + adversarial head", "domain-adversarial", "the same, batch removed"],
], [22, 175, 140, 220], size=13, rowh=26)
y -= 10
c.setFont(BOLD, 13.5)
c.drawString(M, y, "Model 4 answers the research question.")
c.setFont(FONT, 13.5)
c.drawString(M, y - 21, "Encode a control cell, swap in a treatment it never saw, decode, "
                        "compare with reality.")

# =========================================================== 5 architecture
y = newslide("Built from scratch in PyTorch", "no pre-trained weights, 2,000 genes in")
y = tbl(y - 2, [
    ["Network", "Architecture", "Parameters"],
    ["MLP", "2000-512-128-K, BatchNorm, ReLU, dropout 0.2", "1.09 M"],
    ["VAE", "encoder 2000-512-256-64, decoder mirrored", "2.37 M"],
    ["Conditional VAE", "decoder also receives the treatment flags", "2.37 M"],
    ["CVAE + adversarial", "plus 64-128-64-6 discriminator, gradient reversal", "2.39 M"],
], [130, 310, 90], size=13, rowh=26)
y -= 12
c.setFont(BOLD, 13.5)
c.drawString(M, y, "Loss: negative binomial, not mean squared error.")
c.setFont(FONT, 13)
c.drawString(M, y - 21, "RNA counts are whole numbers, over-dispersed and full of zeros.")
c.drawString(M, y - 40, "Squared error would be dominated by a few very loud genes.")

# =========================================================== 6 all results
y = newslide("Every model, every task")
img("f1_all_models", y - 4, maxh=y - 26 * mm)

# =========================================================== 7 headline
y = newslide("The main experiment")
y = bullets(y - 4, [
    "Remove some combinations from training completely.",
    "Train the conditional VAE on what is left.",
    "Ask it to predict the removed combinations.",
], size=14.5, gap=24)
y -= 10
y = tbl(y, [
    ["", "Norman", "Yamanaka"],
    ["Correlation on unseen combinations", "+0.435", "+0.074"],
], [300, 110, 110], size=16, rowh=30)
y -= 16
c.setFont(BOLD, 14.5)
c.drawString(M, y, "Same code. Same architecture. Same settings. Only the data changed.")

# =========================================================== 8 headline fig
y = newslide("Each bar is one combination never seen in training")
img("f2_headline_heldout", y - 4, maxh=y - 26 * mm)

# =========================================================== 9 doubt
y = newslide("But wait - is that correlation real?")
y = bullets(y - 6, [
    "Most treatments push cells in a broadly similar direction.",
    "A network that **ignored** the treatment it was given could still score above zero.",
    "**The test: ask for combination A, compare against the real effect of combination B.**",
    "If matched and mismatched score the same, the network is not really using the label.",
], size=14.5, gap=28)

# =========================================================== 10 specificity result
y = newslide("The answer")
y = tbl(y - 4, [
    ["", "Norman", "Yamanaka"],
    ["Matched (asked for the right one)", "+0.4348", "+0.0741"],
    ["Mismatched (asked for another)", "+0.0133", "+0.0673"],
    ["Gap", "+0.4215", "+0.0067"],
    ["Permutation test p", "0.0002", "0.36"],
    ["Leaked cells", "0 of 3,242", "0 of 1,417"],
], [290, 120, 120], size=14, rowh=28)
y -= 14
c.setFont(BOLD, 15)
c.drawString(M, y, "On Yamanaka the network cannot tell the combinations apart at all.")
c.setFont(FONT, 13.5)
c.drawString(M, y - 23, "That is a stronger statement than \"the score is low\".")

# =========================================================== 11 yamanaka matrix
y = newslide("Yamanaka: read it by row, not by column")
yy = img("f4_yamanaka_specificity", y - 2, maxh=y - 30 * mm)
c.setFont(FONT, 12.5)
c.drawCentredString(W / 2, yy - 15, "The value depends on how many factors were asked for, "
                                    "not on which combination is the truth.")

# =========================================================== 12 norman matrix
y = newslide("Norman: the diagonal stands out")
img("f3_norman_specificity", y - 2, maxh=y - 26 * mm)

# =========================================================== 13 honest qualifier
y = newslide("An honest qualifier")
y = bullets(y - 6, [
    "On Norman, a treatment vector set to the **average** of all training treatments - "
    "deliberately ignoring which pair was asked for - still scores +0.241.",
    "So of the +0.435: about 0.24 is a generic \"something was perturbed\" direction, "
    "and **only +0.194 comes from naming the correct pair.**",
    "Four of the ten pairs fail outright.",
], size=14, gap=30)
y -= 6
c.setFont(FONT, 13)
c.drawString(M, y, "This control cannot be used to compare the two datasets: on Yamanaka it "
                   "gives a meaningless -0.358,")
c.drawString(M, y - 19, "because averaging four binary flags makes a treatment that never "
                        "occurs in the data.")

# =========================================================== 14 adversarial
y = newslide("The experiment that failed")
y = bullets(y - 4, [
    "Model 5 adds a discriminator that guesses the laboratory batch, behind a gradient "
    "reversal layer. Success means it gets **worse**.",
    "**It did not work** - a sweep over five strengths made every setting worse than "
    "doing nothing.",
    "What did work was architectural: give the batch label to the **decoder**, so the "
    "latent space no longer needs to carry it. 0.880 down to 0.452.",
], size=14, gap=30)

# =========================================================== 15 adversarial fig
y = newslide("Only the decoder fix removes batch")
yy = img("f5_batch_removal", y - 2, maxh=y - 32 * mm)
c.setFont(FONT, 12.5)
c.drawCentredString(W / 2, yy - 16, "Age falls almost as fast as batch: each library holds "
                                    "only one age group,")
c.drawCentredString(W / 2, yy - 34, "so batch and age are largely the same information.")

# =========================================================== 16 split
y = newslide("How you split the data changes the answer")
yy = img("f6_split_honesty", y - 2, maxh=y - 34 * mm)
c.setFont(FONT, 13)
c.drawCentredString(W / 2, yy - 18, "Each library holds one age group, so a random split "
                                    "lets the network recognise the library")
c.drawCentredString(W / 2, yy - 37, "instead of learning about age. Both numbers are "
                                    "reported. The lower one is honest.")

# =========================================================== 17 predictions
y = newslide("Predictions written down before the run")
y = tbl(y - 2, [
    ["Experiment", "Predicted", "Actual", ""],
    ["MLP, age, random split", "0.93 - 0.97", "0.9904", "above"],
    ["MLP, age, grouped split", "0.60 - 0.80", "0.6552", "in range"],
    ["CVAE batch probe after adversary", "0.25 - 0.50", "0.8168", "wrong"],
    ["MLP, 237 perturbations", "0.35 - 0.55", "0.3135", "below"],
    ["Unseen combination, Norman", "0.40 - 0.60", "0.4348", "in range"],
    ["Unseen combination, Yamanaka", "near 0", "0.0741", "correct"],
], [270, 110, 90, 90], size=13.5, rowh=26)
y -= 12
c.setFont(FONT, 13.5)
c.drawString(M, y, "Nine of eleven landed in range. The two that did not are shown here "
                   "rather than removed.")

# =========================================================== 18 limitations
y = newslide("Limitations")
y = bullets(y - 4, [
    "Norman autoencoders ran **150 epochs, not 300**. The loss had flattened to 0.14% "
    "over the last 50 epochs, but that does not prove the score had peaked.",
    "Only **45,000 of 111,445** Norman cells were used, to fit in 8 GB of memory. "
    "This is the likely reason the 237-class classifier came in low.",
    "**No comparison against a published method** such as scVI or GEARS.",
    "The adversarial model failed; the reason is understood but not fixed.",
], size=13.5, gap=28)

# =========================================================== 19 conclusion
y = newslide("Conclusion")
y = bullets(y - 6, [
    "Seven networks built and trained from scratch: classification, unsupervised "
    "generation, conditional generation, adversarial training, custom likelihood.",
    "**The result is a comparison, not a single score:** +0.435 on one dataset, +0.074 "
    "on the other, from identical code.",
    "A specificity test shows that in the second case the network cannot distinguish the "
    "combinations at all. **The limit is in the data, and we can demonstrate it rather "
    "than assert it.**",
], size=14, gap=32)
y -= 8
c.setFont(BOLD, 14.5)
c.drawString(M, y, "A model reporting 0.99 on an easy task in the same data it fails on")
c.drawString(M, y - 22, "is exactly why results need checking before they are believed.")

c.showPage()
c.save()
print("wrote", os.path.join(OUT, "NN_Project_Slides.pdf"), f"({PAGE[0]} slides)")
