# Model explorer — how to run it

```bash
cd C:\study\ATDM\nn_project
python app.py
```

Then open **http://127.0.0.1:5000** in any browser. Press `Ctrl+C` in the terminal to stop.

The first click on a tab takes a few seconds, because the models are read from disk at
that moment. After that it is instant.

## What each tab does

**1. Predict a treatment.** Tick the factors yourself (S, O, K, M) or pick genes for
Norman, then press Predict. You get the genes the network thinks go up and down, and —
when real cells with that treatment exist — the correlation with reality and a scatter
plot. A black badge tells you whether this model ever saw that combination in training.

The radio buttons below the factors are the interesting part: the same combination can be
sent to the model that **held it out** and to the model that **saw everything**, so you
can show the difference live.

**2. Classify a real cell.** Picks a real cell, shows its true age, then asks four models.
The optimistic model (random split) and the two honest models (each never saw one whole
experiment) often disagree. Press it several times to find a cell where the optimistic
model is right and the honest one is wrong — that is the 0.9904 versus 0.6552 story, on a
single cell.

**3. All results.** Every experiment, and every saved model with its score.

**4. Ablation and errors.** The ablation table with the direction of each metric, and the
per-combination error analysis.

## Why it is fast and small

`demo_cache.npz` (25 MB) holds the control cells, the real mean profile of every
combination, the gene names and a sample of labelled cells. Loading Norman properly costs
about 700 MB, which this laptop does not have free, so the app never does it.

Rebuild the cache only if the data changes:

```bash
python build_demo_cache.py
```

## It reproduces the report

The app encodes **all** control cells, not a sample, so the correlations it prints are the
same numbers as in the report, to four decimal places:

| combination | report | app |
|---|---|---|
| SOKM | +0.5363 | +0.5363 |
| SOK | +0.3703 | +0.3703 |
| OM | −0.1066 | −0.1066 |
| SK | −0.0760 | −0.0760 |
| M | −0.3537 | −0.3537 |
| TBX2+TBX3 | +0.7665 | +0.7665 |
| CEBPE+RUNX1T1 | +0.5144 | +0.5144 |
| CNN1+ETS2 | +0.3785 | +0.3785 |
| OSR2+UBASH3B | +0.0273 | +0.0273 |

An earlier version used 600 control cells and gave +0.4498 for SOKM instead of +0.5363.
If you ever shrink the cache to save memory, expect the numbers to move.

## One thing worth pointing out during a demo

Predict SOKM and look at the two size numbers: the real effect is about 207, the predicted
effect about 38. The model gets the **direction** roughly right but the **size** much too
small. This is visible in the scatter plot as a flat cloud against the diagonal, and it is
a known conservatism of this kind of model.
