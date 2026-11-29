# Neural Network course project — predicting the effect of unseen gene combinations

Five neural networks trained from scratch on single-cell gene-expression data, on two
datasets, answering one question: **when can a network predict the effect of a factor
combination it has never seen, and when can it not?**

The networks are built and trained in PyTorch with no pre-trained weights: a multi-layer
perceptron classifier, a variational autoencoder, a conditional VAE with a negative-binomial
likelihood, and a domain-adversarial variant with a gradient-reversal layer. A PCA +
logistic-regression model is included as the non-neural baseline they have to beat.

Input is 2,000 genes per cell; the largest network has 2.37M parameters. Everything was
trained on a laptop CPU (i7-8565U, 8 GB RAM) in about 3 hours total.

> This work reuses the dataset from my Research Activity / thesis on Yamanaka factors, with
> the course lecturer's permission. The ATDM (federated learning) project is separate and
> will live elsewhere in `C:\study\ATDM`.

---

## Start here if you have just joined

```bash
git clone <this repo>
cd nn_project
pip install torch numpy pandas scikit-learn scipy matplotlib joblib flask reportlab pymupdf pillow
python app.py          # then open http://127.0.0.1:5000
```

**The trained models are in the repository, the raw data is not.** That means the app,
every saved model and every number in the report work straight after cloning. You only
need the raw data to retrain — see [DATA.md](DATA.md).

### Read these first, in this order

| file | what it gives you |
|---|---|
| `report/final/UNDERSTAND_THE_PROJECT.pdf` | the data, the metrics, every graph explained in plain language |
| `report/final/HOW_EVERY_MODEL_WORKS.pdf` | each model step by step, settings, losses, why it worked or failed |
| `report/final/22_intermediate_report.pdf` | the submitted report |
| `APP_README.md` | how the demo app works |
| `DATA.md` | how to get the raw data if you need to retrain |

### Where everything lives

```
nn_lib.py            data loading, the five model classes, NB loss, splits
run_all.py           the 13 experiments, resumable
save_all_models.py   trains anything missing and saves it properly
load_models.py       load any saved model and predict, no retraining
app.py               the interactive demo
ablation.py          the ablation study
error_analysis.py    why specific combinations fail
verify_norman.py     leakage / reproduce / specificity checks
verify_yamanaka.py   the same checks on the other dataset
make_figures.py      figures 1-8
make_curve_figures.py training curves
make_qualitative.py  the gene-by-gene prediction figure
make_submission.py   builds the report and slide PDFs
make_speech_pdf.py   renders any Markdown file in this repo to PDF
models/              19 trained models + MANIFEST.json
results/             every result as JSON and CSV, plus the training logs
figures/             all figures as PNG and PDF
report/final/        the PDFs that get submitted
```

### Two house rules

**1. Always save a trained model.** Save the weights, the constructor arguments and any
scaler fitted on the training split, plus a line in `models/MANIFEST.json`. A classifier
saved without its scaler cannot be reloaded. This already cost us an hour of retraining
once — `save_all_models.py` shows the pattern to copy.

**2. Never commit the raw data or `checkpoints/`.** Both are in `.gitignore`.
`checkpoints/` is an older duplicate of `models/`; read from `models/`.

### Current state and what is open

The intermediate hand-in is done. Open work, roughly in priority order:

1. Run **CPA** and **GEARS** on the identical splits, so we compare against published
   methods instead of quoting their papers
2. Add the explicit **additive baseline** from Ahlmann-Eltze et al. 2025
3. Retrain Norman at **300 epochs on all 104,507 cells** (we used 150 epochs, 45,000 cells)
4. Add **early stopping** to the MLP — its test accuracy peaked at epoch 20 and got
   slightly worse by epoch 100
5. Gene-level attribution on the conditional decoder: are the driving genes biology or
   sequencing-depth artifacts?

Pick one, open a branch, and say which one you took so we do not collide.

---

## Run it

Open a terminal in this folder and run:

```bash
python run_all.py
```

That is all. It takes roughly **6–8 hours on CPU** — start it before bed.

To check everything works first (about 10 minutes):

```bash
python run_all.py --quick
```

To run only the fast Yamanaka half (about 1 hour):

```bash
python run_all.py --skip-norman
```

### If it stops

It is **resumable**. Results are written to `results/results.json` after every
experiment, and anything already recorded is skipped. Just run the same command again
and it continues where it stopped. A single experiment crashing does not stop the rest.

## What comes out

| file | contents |
|---|---|
| `results/results.json` | every experiment, with its metric and value |
| `results/results.csv` | the same, for Excel |
| `checkpoints/*.pt` | trained model weights |

Then:

```bash
python make_report.py
```

prints the presentation table and writes `results/summary.md`.

## The five models

| # | Model | Type | What it predicts |
|---|---|---|---|
| 1 | PCA + Logistic Regression | linear baseline | young vs old — the number you must beat |
| 2 | MLP classifier | discriminative | young vs old |
| 3 | VAE | generative | rebuilds the cell from 64 numbers |
| 4 | Conditional VAE (NB loss) | conditional generative | the cell **given a chosen treatment** |
| 5 | CVAE + adversarial head | domain-adversarial | the same, with batch effects erased |

### Architectures and sizes

All inputs are 2,000 genes. All networks were trained from random initialisation.

| network | architecture | parameters |
|---|---|---|
| MLP, age (2 classes) | 2000 → 512 → 128 → 2, BatchNorm + ReLU + dropout 0.2 | 1,091,714 |
| MLP, 16 combinations | same, 16 outputs | 1,093,520 |
| MLP, 237 perturbations | same, 237 outputs | 1,122,029 |
| VAE | encoder 2000 → 512 → 256 → 64, decoder mirrored | 2,368,032 |
| CVAE, Yamanaka | as above, decoder also takes 4 factor flags | 2,369,056 |
| CVAE, Norman | as above, decoder also takes 105 gene flags | 2,394,912 |
| CVAE + adversarial | plus a 64 → 128 → 64 → 6 discriminator behind a gradient-reversal layer | 2,387,558 |

Loss functions: cross-entropy for the classifiers; for the autoencoders a **negative
binomial** log-likelihood summed over genes plus a KL term warmed up over the first 50
epochs. Negative binomial rather than MSE because RNA counts are integer, overdispersed and
zero-inflated — squared error on raw counts would be driven by a handful of highly expressed
genes. The decoder outputs a softmax profile over genes multiplied by each cell's own
sequencing depth, so the network models composition rather than absolute depth.

Model 4 is the one that answers the research question: encode a control cell, change
the treatment to one the model never saw, decode, and compare with reality.

Model 5 adds a discriminator that tries to guess the laboratory batch from the latent
space, with a gradient reversal layer so the encoder learns to hide it. Success is the
discriminator getting **worse**.

## The two datasets

| | Yamanaka (GSE176206) | Norman (GSE133344) |
|---|---|---|
| Cells | 10,021 | 111,445 (45,000 used) |
| Combinations | 15 | 290 |
| Median cells per combination | ~150 | 326 |
| Controls | "no transgene detected" | 4 real control groups |
| Label reliability | depends on read depth (ρ = 0.41) | direct guide sequencing + confidence flag |

They are **not merged**. Each answers a different question:

- **Norman** shows the method works — the thermometer reads 100 °C in boiling water.
- **Yamanaka** shows where it fails, and the audit explains why.

The same code runs on both, so any difference comes from the data, not the model.

## Actual Yamanaka results (full run, completed)

| Experiment | Result |
|---|---|
| PCA + LogReg, age, random split | 0.9772 |
| **MLP, age, random split** | **0.9904** |
| **MLP, age, leave-one-experiment-out** | **0.6552** |
| MLP, 16 combinations | 0.1148 *(chance 0.0625)* |
| VAE reconstruction | 0.8252 |
| CVAE reconstruction | 0.8311 |
| **CVAE batch correction** (controlled, 150 epochs) | **0.8795 → 0.4520** |
| CVAE + adversarial head | 0.8168 — **no improvement** |
| **CVAE, held-out combination** | **0.0741** |

### Two results that came out differently from the prediction

**1. Batch removal works, but the adversarial head is not what does it.**
A controlled sweep (`adv_sweep.py`, `adv_control.py`, all at 150 epochs) gives:

| setting | batch probe | age probe |
|---|---|---|
| plain CVAE | 0.8795 | 0.9715 |
| **batch-aware decoder, no adversary** | **0.4520** | 0.6172 |
| + adversary, weight 50 | 0.7844 | 0.8529 |
| + adversary, weight 200 | 0.7881 | 0.9146 |
| + adversary, weight 1000 | 0.8302 | 0.8737 |
| + adversary, weight 5000 | 0.6377 | 0.7402 |

Feeding the batch label to the **decoder** (as scVI does) frees the latent to stop
encoding batch: 0.880 → 0.452. The adversarial head makes every setting **worse**.
Report this honestly — a gradient-reversal minimax that fails to converge is a real
and common outcome.

**2. Removing batch costs age almost 1:1.** Age falls 0.9715 → 0.6172 while batch falls
0.8795 → 0.4520: **0.83 points of age lost per point of batch removed**. Each library
holds only one age group, so batch and age are largely the same information and no
method can separate them. This is the audit's confounding appearing inside the network.

**3. Held-out combination is near zero overall, but not uniformly:**
SOKM +0.536, SOK +0.370, OM −0.107, SK −0.076, M −0.354. The model predicts strong
(3–4 factor) perturbations and fails on weak ones.

## Actual Norman results (full run, completed)

| Experiment | Result | Chance |
|---|---|---|
| PCA + LogReg, 237 perturbations | 0.2487 | 0.0042 |
| MLP, 237 perturbations | 0.3135 | 0.0042 |
| CVAE reconstruction | 0.8700 | — |
| **CVAE, held-out combination** | **+0.4348** | 0 |

Per held-out pair: CEBPE+SET 0.842, KLF1+SET 0.781, TBX2+TBX3 0.767, IER5L+LYL1 0.627,
ELMSAN1+MAP2K3 0.515, CEBPE+RUNX1T1 0.514, CNN1+ETS2 0.379, OSR2+UBASH3B 0.027,
DUSP9+ETS2 −0.026, ELMSAN1+LHX1 −0.077.

**Seven of ten pairs are clearly positive.** On Yamanaka only two of five were.

## The finding

| | Norman | Yamanaka |
|---|---|---|
| Held-out combination (Pearson r of the predicted shift) | **+0.435** | **+0.074** |
| Can it tell the combinations apart? (specificity margin) | **+0.422**, p = 0.0002 | **+0.007**, p = 0.36 |
| Combinations | 290 | 15 |
| Median cells per label | 326 | ~150 |
| Label source | direct guide sequencing + confidence flag | read-depth dependent (ρ = 0.41) |
| Controls | 4 real control groups | "no transgene detected", contaminated |

**Same model, same code, same hyper-parameters, same metric.** The only thing that
changed is the data. So the near-zero Yamanaka number is not a modelling failure — it is
what the audit predicted, measured by a neural network.

That is the trustworthiness argument for the course: a model that reports 0.99 accuracy on
the Yamanaka age task is, on the question that actually matters, no better than guessing.
Reporting only the first number would be untrustworthy.

## Verification of the headline result

The Norman number was challenged on two grounds: the run finished in 1 hour rather than the
5–6 that had been estimated, and the metric is a correlation between a predicted shift and a
real one — which a model that ignored its condition input could still score positive on.
`verify_norman.py` tests this from the saved checkpoint, loading only the cells it needs.

### Why one hour and not six

Throughput is identical across every generative run, on both datasets:

| run | epochs | training cells | minutes | µs per cell per epoch |
|---|---|---|---|---|
| yam_3_vae | 300 | 8,017 | 11.87 | 296 |
| yam_4_cvae | 300 | 8,017 | 12.12 | 302 |
| nor_4_cvae | 150 | 36,000 | 25.81 | **287** |
| nor_4_cvae_heldout | 150 | 41,758 | 29.90 | **286** |

Same cost per unit of work everywhere, so no step was skipped or shortened at run time.
**The 5–6 hour estimate was simply wrong.** The code runs Norman at `E(150)` epochs, not the
300–400 used for Yamanaka, and on 45,000 cells rather than 60,000. The estimate was made
against the larger figures and padded on top. The run did what the code says; the prediction
did not match the code.

Was 150 epochs enough? The loss over the last 50 epochs moves 3225.5 → 3221.0, which is
0.14%. Reconstruction had converged. That does not by itself prove the counterfactual metric
had reached its ceiling — only a 300-epoch rerun would settle that.

### Does the result survive the controls

| test | result | |
|---|---|---|
| held-out-pair cells present in training | **0 of 3,242** | PASS |
| reproduces the reported value from the checkpoint | 0.4348 vs 0.4348, diff 0.0000 | PASS |
| matched vs mismatched margin | **+0.4215**, permutation p = **0.0002** | PASS |
| its own truth ranked best, per pair | **6 of 10** (chance ~1) | PASS |
| beats a condition-blind model | +0.4348 vs +0.2407 | PASS |

The specificity matrix (`results/norman_specificity_matrix.csv`) is the important one:
predicting pair A and comparing against pair B's real shift gives **+0.013 on average**,
against **+0.435** when the pairs match. The model is not emitting one generic perturbation
profile.

### The honest qualifier

A condition vector set to the *average* training perturbation — deliberately ignoring which
pair was requested — still scores **+0.2407**. So of the 0.4348:

- about **0.24 is a shared "something was perturbed" direction** common to most perturbations
- only **+0.1941 comes from naming the correct pair**

Four of the ten pairs fail outright (OSR2+UBASH3B +0.027, DUSP9+ETS2 −0.026, ELMSAN1+LHX1
−0.077), and the two SET-containing pairs cross-predict each other at 0.72 — which is
expected, since they share a gene, not a defect.

### The same tests on Yamanaka (`verify_yamanaka.py`)

Verifying only Norman would be half a verification, because the headline is a *comparison*.
The Yamanaka held-out model was not checkpointed during the main run, so it was retrained
with identical settings (seed 0, 300 epochs) and put through the same three tests.

| | Norman | Yamanaka |
|---|---|---|
| held-out cells in training | 0 of 3,242 | 0 of 1,417 |
| reproduces reported value | 0.4348 (exact) | 0.0741 (exact) |
| matched r | **+0.4348** | **+0.0741** |
| mismatched r | +0.0133 | +0.0673 |
| **specificity margin** | **+0.4215** | **+0.0067** |
| **permutation p** | **0.0002** | **0.3629** |
| own truth ranked best | 6 of 10 | 1 of 5 (chance 1) |

**This is a much stronger statement of the finding than the two correlations alone.** On
Yamanaka the matched and mismatched correlations are the same to within 0.007, and the
permutation test cannot reject chance (p = 0.36). The network is not merely inaccurate about
the held-out combinations — it **cannot tell them apart at all**.

The Yamanaka matrix shows why. Read it by row:

```
 predicted     SOKM      SOK       OM       SK        M
      SOKM   +0.536   +0.543   +0.199   +0.336   +0.336
       SOK   +0.360   +0.370   -0.028   +0.123   +0.132
        OM   +0.246   +0.244   -0.107   +0.010   +0.002
        SK   +0.085   +0.064   -0.173   -0.076   -0.107
         M   -0.185   -0.239   -0.311   -0.291   -0.354
```

Values are governed by the **row** (how many factors were requested) and barely by the
**column** (which combination is the truth). The network has learned *how strong* a
perturbation is, not *which* one — exactly the identifiability limit the data audit
predicted from a saturated 2⁴ design with 15 points.

### One of my metrics does not transfer — do not quote it

The "gain over a condition-blind model" reads +0.1941 for Norman and **+0.4322** for
Yamanaka, which would wrongly suggest Yamanaka does better. It does not. The Yamanaka
condition-blind baseline is **−0.3582**, a meaningless number: averaging four binary factor
flags gives ≈0.5 each, a condition that never occurs in the data, so the decoder is pushed
far out of distribution and produces an anti-correlated profile. A gain measured against a
pathological baseline is not a gain.

**Use the specificity margin and its permutation p-value for the comparison** — those are
computed the same way on both datasets and do not depend on an out-of-distribution baseline.
The condition-blind control is still worth reporting for Norman, where the baseline is a
sensible profile, as the share of the score that is generic.

## Predicted before the run vs what actually happened

The ranges below were written down **before** the full run, from a `--quick` smoke test at
1/20 of the epochs. They are kept here unedited, because a prediction that is recorded and
then checked is worth more than one quietly corrected afterwards.

| Experiment | Predicted | Actual | |
|---|---|---|---|
| MLP, age, random split | 0.93 – 0.97 | **0.9904** | above range |
| MLP, age, leave-one-experiment-out | 0.60 – 0.80 | 0.6552 | in range |
| MLP, 16 combinations (Yamanaka) | 0.08 – 0.15 | 0.1148 | in range |
| VAE reconstruction | 0.70 – 0.85 | 0.8252 | in range |
| CVAE reconstruction | 0.70 – 0.85 | 0.8311 | in range |
| CVAE batch probe, after adversarial | 0.25 – 0.50 | 0.8168 | **wrong — see below** |
| PCA+LogReg, 237 perturbations (Norman) | 0.25 – 0.40 | 0.2487 | at the edge |
| MLP, 237 perturbations (Norman) | 0.35 – 0.55 | 0.3135 | **below range** |
| CVAE reconstruction (Norman) | 0.80 – 0.90 | 0.8700 | in range |
| **CVAE held-out combination, Norman** | 0.40 – 0.60 | **+0.4348** | in range — **works** |
| **CVAE held-out combination, Yamanaka** | near 0 | **+0.0741** | correct — **the finding** |

Nine of eleven landed in or at the edge of the predicted range. Two did not:

- **The adversarial probe (predicted 0.25 – 0.50, got 0.8168).** The prediction assumed the
  gradient-reversal head would do the batch removal with more epochs. It never did, at any
  weight from 50 to 5000. What actually removes batch is feeding the batch label to the
  **decoder** (0.8795 → 0.4520). The prediction was wrong about the mechanism, not just the
  number.
- **MLP on 237 Norman perturbations (predicted 0.35 – 0.55, got 0.3135).** The smoke test
  reached 0.356 on a different subsample; the full run uses 45,000 cells rather than the
  whole 111,445, so rare perturbations have fewer cells each. Still 74× chance.

Also worth stating: an earlier version of the Yamanaka held-out test gave **−0.54**, which
was partly a depth artifact — deeper cells show more detected factors (Spearman 0.41), so a
raw-count comparison measures sequencing depth, not biology. The number reported here is on
depth-normalised expression (counts per 10k), which is the honest version.

## Why the grouped split matters

In the Yamanaka data **each library contains only one age group**. So "predict the age"
and "predict the library" are nearly the same task, and a random split lets the model
cheat by recognising the batch. The leave-one-library-out number is the honest one.

Report both. The drop is evidence that you checked, not a weakness.

## Files

```
nn_lib.py            data loading, the networks, NB loss, evaluation helpers
run_all.py           runs every experiment, resumable
adv_sweep.py         adversarial-strength sweep (5 settings)
adv_control.py       matched plain-CVAE control for that sweep
verify_norman.py     leakage / reproduce / specificity / blind-baseline tests, Norman
verify_yamanaka.py   the same three tests on Yamanaka (retrains the held-out model)
make_report.py       turns results.json into the presentation table
results/             output, including both specificity matrices
checkpoints/         trained weights for all seven networks
```

Data is read from `C:\study\Thesis\audit\data\nn`. To move it, edit `DATA` at the
top of `nn_lib.py`.

## Hardware

Runs on CPU. The code uses CUDA automatically if a GPU build of PyTorch is installed,
but it is not needed — the whole thing fits in one night on the laptop CPU.
