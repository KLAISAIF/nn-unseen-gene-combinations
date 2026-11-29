# Understanding this project — a plain guide

A reference for anyone joining the project. It covers what the data actually is, what
the number 237 refers to, what correlation measures here, what every figure shows, and
what really separates the two datasets.

---

## 1. What one cell looks like to the computer

A cell is **2,000 numbers**. Nothing else.

Each number is how active one gene is in that cell. Gene number 1 might be `Actb`, gene
number 2 `Spp1`, and so on up to 2,000.

| | gene 1 | gene 2 | gene 3 | ... | gene 2000 |
|---|---|---|---|---|---|
| cell A | 5.2 | 0.0 | 1.8 | ... | 0.4 |
| cell B | 4.9 | 0.3 | 2.1 | ... | 0.0 |

We have about 10,000 such cells for Yamanaka and 45,000 for Norman. Every model in this
project takes these 2,000 numbers as input.

Each cell also has a **label**: which treatment it received.

---

## 2. What a "treatment" is — and why the two datasets differ here

This is the most important section. The two datasets do not just differ in size. **They
differ in what a treatment even is.**

### Yamanaka: 4 switches

There are exactly **four** factors, called S, O, K and M. Every cell gets some mix of
those same four. A factor is either on or off.

Four on/off switches give 2 × 2 × 2 × 2 = **16 possible treatments**. That is all of them:

```
NT (nothing),  S,  O,  K,  M,
SO, SK, SM, OK, OM, KM,
SOK, SOM, SKM, OKM,
SOKM
```

**All 16 were tested in the laboratory.** There is nothing left over.

### Norman: 105 switches

There is a library of **105 different genes** that can be switched on. The experiment
tested:

- each of the **105 genes alone**
- **131 pairs** of genes
- plus control cells

105 + 131 + 1 control = **237 different treatments**. That is the 237.

But look at how many pairs are *possible* with 105 genes: 105 x 104 / 2 = **5,460
possible pairs**.

Only **131 were tested**. That is **2.4%** of them.

### So here is the real difference

| | Yamanaka | Norman |
|---|---|---|
| building blocks | **4** factors | **105** genes |
| treatments possible | 16 | 5,565 |
| treatments tested | **16 — all of them** | **237 — about 4%** |
| is "predict an unseen one" a real problem? | No. Everything was tested | **Yes.** 96% was never tested |

Yamanaka is small *and* finished. Norman is large *and* mostly unexplored. That is why
Norman is the honest test bed for this question.

---

## 3. The Yamanaka equivalent of the 237

Yamanaka has the same thing. It is 16 rather than 237.

The task is: *show the model a cell, and ask it to guess which treatment that cell got.*

| | Yamanaka | Norman |
|---|---|---|
| how many answers are possible | 16 | 237 |
| guessing at random would give | 1/16 = **0.0625** | 1/237 = **0.0042** |
| our MLP got | **0.1148** | **0.3135** |
| how many times better than guessing | 1.8× | **75×** |

Same task, same model, same code. Only the number of possible answers changes.

And notice the result. On Norman the model is 75 times better than guessing. On Yamanaka
it is only 1.8 times better. **The treatment leaves a strong fingerprint in Norman cells
and a very weak one in Yamanaka cells.** That is an early warning of everything that
comes later.

---

## 4. What "correlation" means here

This word appears everywhere, so here it is slowly.

### Step 1 — what is "the real change"?

Take the control cells (no treatment) and average them: 2,000 numbers.

Take the cells that received treatment SOKM and average them: another 2,000 numbers.

Subtract one from the other. The result is 2,000 numbers saying **how much each gene
changed** because of the treatment.

```
gene Ftl1    went UP   by 14.2
gene Spp1    went UP   by  9.8
gene Rps12   went DOWN by  6.1
...                              (2,000 of these)
```

This list is **the real change**.

### Step 2 — what is "the predicted change"?

The model does the same thing, but from imagination. We give it control cells, we tell it
"pretend these got SOKM", and it produces its own 2,000 numbers. Subtract the control
again, and we get **the predicted change**.

### Step 3 — correlation compares the two lists

Correlation asks one question: **when the real list goes up, does the predicted list also
go up?**

| correlation | meaning |
|---|---|
| **+1.0** | perfect — every gene moves exactly the way the model said |
| **+0.5** | good — the model gets the general pattern right |
| **0.0** | useless — the model's answer has nothing to do with reality |
| **−0.5** | worse than useless — the model points the wrong way |

So when the report says **r = +0.435 on Norman** and **r = +0.074 on Yamanaka**, it means:
on Norman the model's imagined cell resembles the real cell; on Yamanaka it does not.

### Important: correlation ignores size

Correlation only looks at the **pattern**, not the **amount**. Our model gets the pattern
partly right but the size badly wrong — for SOKM, the real change has size 207 and the
predicted change has size 38. The model is too shy. Correlation does not punish this, so
we report the sizes separately.

---

## 5. Every graph, one at a time

### Figure 1 — training curves

**Left panel.** The x-axis is epochs, which means how many times the model has read the
whole training set. The y-axis is the loss, which is how wrong the model is. Lower is
better.

- The **solid line** is the error on data the model trains on. It goes to zero.
- The **dashed line** is the error on data it has never seen. It stops improving early.

When the solid line keeps falling but the dashed line does not, the model is
**memorising**, not learning. That is what the left panel shows.

**Middle and right panels.** Same idea for the autoencoders. Both lines flatten long
before the end, which means more training would not have helped much.

### Figure 2 — the ablation chart

**Left side.** Five settings of the adversarial loss, from λ = 0 to λ = 5000.

- **Dark bars = batch probe.** How easily the laboratory batch can be identified from
  the model's internal code. **Lower is better**, because the model should forget the
  laboratory.
- **Striped bars = age probe.** How much age information survives. **Higher is better**,
  because that is the biology worth keeping.

The result: λ = 0 (no adversarial loss) has the lowest dark bar. Every other setting is
worse. **So the extra loss term we added never helped.**

**Right side.** Three bars, all on Norman:

1. Ask the model for the **correct** treatment → r = 0.435
2. Ask it for an **average, meaningless** treatment → r = 0.241
3. Ask it for **nothing at all** → r = 0.039

Bar 2 is the important one. Even when we ask a nonsense question, the model still scores
0.241. So most of the 0.435 is not about the specific pair. Only **0.435 − 0.241 = 0.194**
is real knowledge of that pair.

### Figure 3 — the error analysis

**Left panel.** Each dot is one Norman pair.

- x-axis = **signal-to-noise** of the real effect. This asks: was the real biological
  change big compared to the random noise between cells? High means a clear, strong
  effect.
- y-axis = the correlation our model achieved.

The dots go up to the right. **The pairs we fail on are the pairs where the real effect
was tiny.** The model is not broken; there was almost nothing there to find.

**Right panel.** Each dot is one Yamanaka combination.

- x-axis = **how many factors** are in the combination (1, 2, 3 or 4).
- y-axis = the correlation achieved.

This line is almost perfectly straight. SOKM (4 factors) does best, M (1 factor) does
worst. **The model learned how strong a treatment is, not which treatment it is.** If it
really understood the combinations, the number of factors would not predict the score
this neatly.

### The specificity matrix (in the slides)

A grid. The row is the combination we **asked** the model for. The column is the
combination we **compared against**.

- Numbers on the **diagonal** = we asked for A, we compared with A. Correct match.
- Numbers **off the diagonal** = we asked for A, we compared with B. Wrong match.

If the model understands treatments, the diagonal should be high and everything else low.
On Norman that is exactly what happens. On Yamanaka the whole row has the same value,
which means **the model gives nearly the same answer whatever combination it is asked
for.**

---

## 6. The results from the app, explained

Ticking S, O, K and M and pressing Predict returns:

| field | what it means |
|---|---|
| **this model NEVER saw this combination** | SOKM was removed from training. This is a genuine test |
| **predicted size 37.62** | how big a change the model thinks happens (length of the 2,000-number list) |
| **real effect size 207.22** | how big the change really is. The model is about 5× too shy |
| **+0.536** | correlation — the pattern is moderately right |
| **198 real cells carry this treatment** | how much real data we are comparing against |
| **genes the model turns UP** | the genes with the largest predicted increase |
| **the scatter plot** | one dot per gene. x = real change, y = predicted change. The dashed line is "perfect". Dots near the line are good |

The scatter plot shows both facts at once: the cloud leans along the diagonal (the
pattern is right) but it is flat (the sizes are too small).

---

## 7. The short version

1. A cell is 2,000 numbers. A treatment is a list of switches.
2. Yamanaka has 4 switches, so only 16 treatments exist, and all 16 were tested.
3. Norman has 105 switches, so 5,565 treatments exist, and only 237 were tested.
4. **237 is the number of different treatments in Norman. Yamanaka's equivalent is 16.**
5. Correlation compares two lists of 2,000 gene changes: the real one and the predicted
   one. +1 is perfect, 0 is useless.
6. Norman gets +0.435, Yamanaka +0.074.
7. The reason is not the model — it is the same code. It is that Yamanaka has 4 building
   blocks and Norman has 105, so Norman gives the model enough examples to learn how
   treatments combine.
8. Even the Norman result is partly generic: only 0.194 of the 0.435 comes from knowing
   which pair was asked for.

---

## 8. Why the limit is in the data and not in the model

The Yamanaka result is poor, so the obvious question is whether the model is at fault.
Three independent pieces of evidence say it is not, in order of strength:

1. **The same code reaches +0.435 on the other dataset.** A faulty implementation would
   fail on both.
2. **The specificity test.** On Yamanaka, asking for the correct combination and asking
   for a different one give the same score (difference 0.007, p = 0.36). The model is not
   responding to the treatment input at all, so there is no hyper-parameter to tune.
3. **The error analysis.** The score is explained almost entirely by how many factors a
   combination contains (rho = 0.97). That is the signature of a dataset with too few
   distinct treatments, not of a badly built network.
