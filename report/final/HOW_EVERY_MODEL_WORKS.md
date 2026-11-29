# How every model works — the full explanation

This is the long version. It explains the words first, then the data pipeline, then every
model step by step: what we built, what settings we used, what numbers came out, and why
it worked or failed.

Every number here is taken from the saved training logs, not from memory.

---

# Part 1 — The words you need first

## Treatment

A **treatment** is what we did to a cell. Nothing is injected into our models — the
treatment is just a list of switches saying which genes were turned on.

For Yamanaka there are 4 switches. The treatment `SOKM` means: S on, O on, K on, M on.
As a vector the model sees `[1, 1, 1, 1]`. The treatment `SK` is `[1, 0, 1, 0]`.

For Norman there are 105 switches, so the vector has 105 entries, almost all zero.
`CEBPE+SET` means two of the 105 entries are 1 and the other 103 are 0.

Other papers say **perturbation** for the same thing.

## Control

A **control** cell is a cell that received **no treatment**. It is the "before" picture.

Controls matter because a gene's raw activity means nothing on its own. What means
something is the **change**: this gene is higher than it would have been without the
treatment. You can only measure a change if you have something to compare against.

In Yamanaka the controls are the cells labelled `NT` (no transgene) — 5,479 of them. In
Norman there are 4 dedicated control groups, 4,856 cells.

> This is one of the quality problems with Yamanaka: its `NT` group is **contaminated**.
> 68.5% of those cells came from libraries that were exposed to the virus, so some of
> them were probably treated and we simply failed to detect it. A dirty "before" picture
> makes every measured change slightly wrong.

## Label

The **label** is the correct answer we are trying to predict. For the classifiers the
label is the cell's age (Young or Aged) or which treatment it received.

## Epoch

One **epoch** means the model has looked at every training cell exactly once. Training
for 100 epochs means it went through the whole dataset 100 times.

## Batch

We do not show the model one cell at a time, and we do not show it all 10,000 at once. We
show it **128 cells at a time**. That group of 128 is a batch. After each batch the model
updates itself slightly.

With 8,000 training cells and batch size 128, one epoch is about 63 updates.

## Loss

The **loss** is a single number saying how wrong the model currently is. Low is good.
Training means: change the model's numbers so that the loss goes down.

Different models need different loss functions, explained in Part 5.

## Optimizer and learning rate

The **optimizer** decides how to change the model after seeing the loss. We used **Adam**
for every neural network.

Adam is the standard choice. Plain gradient descent moves every parameter by the same
step size. Adam keeps a running memory of how each individual parameter has been
behaving, and gives a bigger step to parameters that have been consistently pushed in one
direction, and a smaller step to parameters that keep flip-flopping. In practice it just
trains faster and needs less tuning.

The **learning rate** is how big those steps are. We used **0.001** everywhere, which is
Adam's usual default.

- Too big → the model jumps over the good answer and the loss bounces around.
- Too small → training takes forever.

We did not tune it. 0.001 worked on the first try for all models, and the training curves
are smooth, which is the sign that it was a reasonable choice.

## Overfitting

**Overfitting** is when a model memorises the training examples instead of learning a
general rule. You detect it by watching two numbers: the error on data the model trains
on, and the error on data it has never seen. If the first keeps falling while the second
stops falling, the model is memorising. Part 4 shows exactly this happening.

## Latent space

The **latent space** is a short summary. Our autoencoders squeeze a cell from 2,000
numbers down to **64 numbers**, and then try to rebuild the original 2,000 from those 64.

Those 64 numbers are the latent code. If the rebuild works, the 64 numbers must contain
almost everything important about the cell.

---

# Part 2 — What we did to the data before any model

The raw data from the sequencing machine is a count: for each gene, how many molecules
were detected in this cell. Three problems with using it directly.

### Step 1 — Keep only 2,000 genes

The original data has about 20,000 to 30,000 genes. Most of them are either off in every
cell, or on at the same level in every cell. They carry no information for us and they
make everything 10 times slower.

We keep the **2,000 highly variable genes** — the ones that differ most between cells.

### Step 2 — Correct for sequencing depth

Some cells simply got read more deeply than others. A cell with 20,000 total molecules
will look "higher" on every gene than a cell with 5,000, even if biologically they are
identical.

So we divide each cell by its own total and multiply by 10,000. This is called **CP10K**
— counts per ten thousand. Now every cell is on the same scale, and we are comparing the
*proportion* of each gene rather than the raw amount.

```
CP10K  =  count / (total count in that cell)  x  10,000
```

### Step 3 — Take the logarithm

Gene activity spans a huge range. A few genes sit at thousands while most sit near zero.
Without a log, those few loud genes dominate everything.

We use `log(1 + CP10K)`. The `1 +` is there so that a zero count stays zero instead of
becoming minus infinity.

**This log-normalised value is what every model takes as input.**

### Step 4 — Standardise (classifiers only)

For the two classifiers we go one step further: for each gene we subtract its mean and
divide by its standard deviation, so every gene has mean 0 and spread 1. Neural network
classifiers train much better this way.

**Important:** the mean and standard deviation are computed on the **training split
only**. If we computed them on all the data, information from the test set would leak
into training. These numbers are saved inside each classifier file, because a classifier
cannot be reused without them.

The autoencoders do **not** get standardised input, because they must predict real counts
and the negative binomial loss needs the original scale.

---

# Part 3 — Model 1: PCA + Logistic Regression

## What this actually is — we did not download a model

This is worth being clear about, because it is a common misunderstanding.

**We did not download a trained model.** PCA and logistic regression are **algorithms** —
recipes. They come from a Python library called **scikit-learn**, which is a toolbox of
classical machine learning methods. Installing scikit-learn gives you the empty recipe,
not a model.

A model only exists after you **fit** the recipe to your own data. We fitted both on our
Yamanaka cells. The result is ours, trained on our 8,000 training cells, and it is saved
as `yam_pca_logreg_age.joblib`.

Compare this with CPA and GEARS, which are **other people's finished programs**. We never
ran those. We only borrowed design ideas from their papers.

| | PCA + LogReg | CPA / GEARS |
|---|---|---|
| what it is | an algorithm from a library | another team's complete program |
| did we fit it to our data? | **yes** | **no** |
| is it in our results table? | **yes**, 0.9772 | no — their numbers come from their papers |

## Step by step, what we did

**Step 1. PCA — squeeze 2,000 genes into 50 numbers.**

PCA stands for Principal Component Analysis. It looks at all the training cells and finds
the 50 directions along which cells differ most. Then it describes every cell by just 50
numbers instead of 2,000.

Why: logistic regression with 2,000 inputs and only 8,000 cells would overfit badly.
Cutting to 50 removes most of the noise and keeps the main structure.

```python
p = PCA(50, random_state=0).fit(yam.lognorm[train])
```

`random_state=0` makes it reproducible — run it again, get the identical result.

**Step 2. Logistic regression on those 50 numbers.**

Logistic regression draws a single straight boundary through that 50-dimensional space.
Cells on one side are called Young, cells on the other side Aged.

```python
clf = LogisticRegression(max_iter=3000).fit(p.transform(X_train), y_train)
```

## Settings

| setting | value | why |
|---|---|---|
| PCA components | 50 | enough to keep the structure, small enough to avoid overfitting |
| optimizer | **lbfgs** (scikit-learn default) | **not** Adam — this is not a neural network |
| learning rate | **none** | lbfgs does not use one; it solves the problem directly |
| max_iter | 3,000 | how long to let the solver work before giving up |
| loss function | logistic (cross-entropy) | the standard loss for yes/no problems |

**There is no learning rate here, and no epochs.** That is a real difference between a
classical model and a neural network, and it is worth saying out loud if you are asked.

## Result and why it worked

**0.9772 balanced accuracy.** It worked because the task is genuinely easy: young and old
cells differ in hundreds of genes at once, and a straight line through 50 dimensions is
enough to separate them.

That is exactly why we need this model. It sets the bar. The MLP got 0.9904 — better, but
only by 1.3 points. **A neural network that beats a straight line by one point has not
earned its 1.09 million parameters.** Without this baseline we would not know that.

---

# Part 4 — Model 2: The MLP classifier

## What it is

MLP means Multi-Layer Perceptron — the simplest kind of neural network. Numbers go in at
one end, pass through a few layers, and a prediction comes out the other end.

## The architecture, layer by layer

```
input:  2000 genes (standardised)
   |
   Linear(2000 -> 512)      1,024,512 parameters
   BatchNorm(512)
   ReLU
   Dropout(0.2)
   |
   Linear(512 -> 128)          65,664 parameters
   BatchNorm(128)
   ReLU
   Dropout(0.2)
   |
   Linear(128 -> 2)               258 parameters
   |
output: 2 numbers -> Young or Aged
```

Total: **1,091,714 parameters**.

**Linear** is the actual learning part. Each of the 512 units in the first layer looks at
all 2,000 genes, multiplies each by its own weight, and adds them up. The weights are
what training changes.

**BatchNorm** re-centres the numbers flowing through the network so they stay in a sane
range. Without it, values can grow or shrink layer by layer until training becomes
unstable. It also speeds training up a lot.

**ReLU** is the non-linear part: it replaces negative values with zero. Without something
like this, stacking three Linear layers would be mathematically identical to one Linear
layer, and the network could only ever learn straight lines.

**Dropout(0.2)** randomly switches off 20% of the units during each training step. This
forces the network not to depend on any single unit, which reduces overfitting. It is
turned off automatically when making real predictions.

## Loss function: cross-entropy

The network outputs two numbers, which get turned into probabilities, for example
`Young 0.93, Aged 0.07`.

Cross-entropy loss is simply **how surprised the model is by the right answer**:

```
loss  =  - log( probability the model gave to the correct class )
```

| model said about the correct class | loss |
|---|---|
| 0.99 (confident and right) | 0.01 |
| 0.50 (no idea) | 0.69 |
| 0.10 (confident and wrong) | 2.30 |

## Settings

| setting | value |
|---|---|
| optimizer | **Adam** |
| learning rate | **0.001** |
| batch size | 128 |
| epochs | 100 (Yamanaka), 60 (Norman 237-class) |
| loss | cross-entropy |
| dropout | 0.2 |
| seed | 0 |

## What actually happened during training

These are the real logged values:

| epoch | training loss | test loss | test accuracy |
|---|---|---|---|
| 1 | 0.1417 | 0.0354 | 0.9891 |
| 5 | 0.0054 | 0.0203 | 0.9921 |
| 10 | 0.0013 | 0.0215 | 0.9917 |
| **20** | 0.0003 | 0.0211 | **0.9931  ← best** |
| 50 | 0.0014 | 0.0281 | 0.9914 |
| 100 | **0.0000** | **0.0343** | 0.9904 |

Read the last two columns together. The **training loss goes to exactly zero** — the
model has memorised every training cell perfectly. But the **test loss gets worse** after
epoch 5, rising from 0.0203 to 0.0343.

**This is textbook overfitting, and it is visible in our own logs.** The honest thing to
say is that we trained 100 epochs when about 20 would have been better. The best test
accuracy, 0.9931, happened at epoch 20; by epoch 100 it had slipped to 0.9904.

In practice it cost us almost nothing here — 0.3 of a percentage point — because the task
is easy. But adding **early stopping** (stop when the test loss stops improving) is a
genuine, cheap improvement for the next phase.

## Why it succeeded, and the trap

**0.9904** on a random split. But this is the most misleading number in the project.

In this dataset **each sequencing library contains only one age group**. So "guess the
age" and "guess the library" are almost the same question. On a random split, cells from
the same library appear in both training and test, so the network can recognise the
library instead of learning anything about ageing.

When we instead hold out a **whole experiment**, accuracy falls to **0.6552**.

Both numbers are real. The second one is the honest one.

---

# Part 5 — The two loss terms in the autoencoders

Models 3, 4 and 5 use a loss made of two parts: `NB + KL`. Here is each one.

## Negative binomial negative log-likelihood (NB NLL)

### Why not mean squared error?

The obvious loss would be squared error: take the difference between predicted and real,
square it, add up. For gene counts this is a bad choice for three reasons.

1. **Counts are whole numbers**, never negative. Squared error happily predicts −3.4
   molecules.
2. **Counts are full of zeros.** In a typical cell, most of the 2,000 genes are exactly 0.
3. **The variance grows with the mean.** A gene averaging 1,000 counts might swing by
   ±300 between cells. A gene averaging 2 swings by ±2. Squared error treats both errors
   as equally bad, so the loud genes dominate completely and the model stops caring about
   the other 1,900.

### What the negative binomial does

The negative binomial is a probability distribution built for counting things that are
**over-dispersed** — meaning they vary more than pure randomness would predict.

It has two settings per gene:

- the **mean** — how much of this gene we expect. The decoder predicts this.
- the **dispersion** (written θ) — how much extra variability this gene has. This is a
  learned parameter, one per gene, stored as `log_theta` in our code.

So the model does not just predict a number, it predicts a whole **distribution** of
plausible counts for that gene.

### What NLL means

NLL = **negative log-likelihood**. It asks: given the distribution the model predicted,
how surprising was the number we actually observed?

- The model says "this gene is probably around 5" and we observe 5 → small loss.
- The model says "probably around 5" and we observe 400 → big loss.

Then `negative log` turns "high probability" into "low loss", so that minimising the loss
means maximising how well the model explains reality.

### Why our numbers look so large

Our NB loss values are about **5,000** for Yamanaka and **3,200** for Norman. That seems
enormous next to a cross-entropy of 0.03.

The reason is that the NB loss is **summed over all 2,000 genes**, and then averaged over
the cells in a batch. Per gene it is about `5000 / 2000 = 2.5`, which is an ordinary
value.

**This matters later.** In Part 8 you will see that we had to multiply the adversarial
loss by 200, precisely because it had to compete with a number of size 5,000.

## The KL term

### What it is for

An autoencoder could cheat. It could give every training cell its own private corner of
the latent space, memorise which corner belongs to which cell, and rebuild each one
perfectly — while learning nothing general. The latent space would be full of holes, and
any point between two cells would decode to nonsense.

The **KL term** prevents that. It pushes all the latent codes toward a standard shape
(centred at zero, spread of one). It is a tidiness penalty.

The model then faces a trade-off:

- **NB term** says: spread the cells far apart so I can rebuild each one exactly.
- **KL term** says: keep everyone close to the centre and tidy.

The useful latent space sits between those two pressures.

### Warm-up

We start with the KL term switched off and fade it in over the first **50 epochs**:

```python
warm = min(1.0, (epoch + 1) / 50)
loss = nb_loss + warm * kl_term
```

Why: if the KL penalty is at full strength from epoch 1, the model takes the easy way out
and collapses every cell to the same latent code — the KL term becomes zero and the model
has learned nothing. This failure has a name, **posterior collapse**. Fading the penalty
in gives the model time to learn something useful first.

**You can see the warm-up in our training curves.** The KL value rises early while it is
cheap, then settles once the penalty reaches full strength:

| epoch | NB loss | KL | what is happening |
|---|---|---|---|
| 1 | 6258.8 | 52.2 | just started |
| 10 | 5665.1 | 90.1 | KL penalty still weak, so the model spreads out freely |
| 50 | 5137.0 | 64.2 | full KL penalty now applied, latent space tightens |
| 100 | 5028.0 | 70.4 | settled into the trade-off |
| 300 | 4956.2 | 75.5 | slow final improvement |

The dotted vertical line at epoch 50 in Figure 1 of the report is exactly this moment.

---

# Part 6 — Model 3: The VAE

## What it does

An autoencoder with no knowledge of treatments. It takes a cell, squeezes it to 64
numbers, and rebuilds it. Its only job is to answer: **can 64 numbers describe a cell?**

## Architecture

```
ENCODER
  2000 genes
   -> Linear(2000 -> 512) + BatchNorm + ReLU
   -> Linear(512 -> 256)  + BatchNorm + ReLU
   -> two separate outputs:  mu (64 numbers)   log-variance (64 numbers)

SAMPLING
   z = mu + random_noise * exp(0.5 * log_variance)

DECODER
  64 numbers
   -> Linear(64 -> 256)  + BatchNorm + ReLU
   -> Linear(256 -> 512) + BatchNorm + ReLU
   -> Linear(512 -> 2000)
   -> softmax  -> multiply by the cell's own sequencing depth
```

Total: **2,368,032 parameters**.

## Two details worth explaining

**Why two outputs, mu and log-variance?**

This is the "variational" in VAE. The encoder does not output one point; it outputs a
small *cloud* — a centre (`mu`) and a width. During training we pick a random point from
that cloud. This forces nearby points in the latent space to decode to similar cells,
which is what makes the space smooth enough to do the counterfactual trick in Model 4.

We store the **log** of the variance rather than the variance because variance must be
positive, and a network output can be negative. Taking `exp()` of it guarantees positivity.

**Why softmax then multiply by depth?**

The final layer gives 2,000 raw numbers. `softmax` turns them into proportions that add
up to 1 — "this cell is 3% gene A, 0.1% gene B, ...". Then we multiply by that specific
cell's own total depth to get back to counts.

This means the network only ever has to learn **composition**, not how deeply the cell
happened to be sequenced. That matters a lot here, because in Yamanaka sequencing depth
is confounded with the label.

## Settings and result

| setting | value |
|---|---|
| optimizer | Adam |
| learning rate | 0.001 |
| batch size | 128 |
| epochs | 300 |
| loss | NB NLL + KL (warm-up over 50 epochs) |

**Result: 0.8252 explained variance.** That means the rebuilt cells recover 82.5% of the
real variation. Good. 64 numbers really are enough to describe a cell.

---

# Part 7 — Model 4: The Conditional VAE

## The one change

Exactly the same as Model 3, except the decoder also receives the treatment vector:

```
DECODER input:  64 latent numbers  +  4 treatment switches   (Yamanaka)
DECODER input:  64 latent numbers  +  105 treatment switches (Norman)
```

That is the whole difference. 2,369,056 parameters instead of 2,368,032 — about a
thousand more.

## Why this tiny change is the entire project

Because it lets us **lie to the model on purpose**.

The counterfactual procedure, step by step:

1. Take a real **control** cell — one that received no treatment.
2. Push it through the encoder. Get its 64 latent numbers. These describe *this particular
   cell*: its size, its state, its noise.
3. Now hand the decoder those 64 numbers **plus a treatment the cell never received** —
   for example `SOKM`.
4. The decoder produces 2,000 gene values: its answer to *"what would this exact cell look
   like if it had been treated with SOKM?"*
5. Do this for all 5,479 control cells and average.
6. Subtract the control average. This gives the **predicted change**.
7. Compare with the **real change** measured from cells that genuinely got SOKM.

Step 3 is the point. We are asking a question the data never answered.

## Why a plain regressor cannot do this

If we trained a simple network `treatment -> expression`, it would output one fixed
profile per treatment. It could not take a specific cell into account, and it could not
say anything about a treatment it never saw during training.

The CVAE separates **what this cell is** (the latent code) from **what was done to it**
(the treatment vector). Because those two are separate inputs, we can swap one while
keeping the other. That is the mechanism.

## Results

| experiment | result |
|---|---|
| reconstruction, Yamanaka | 0.8311 explained variance |
| reconstruction, Norman | 0.8700 |
| **held-out combination, Norman** | **+0.4348 correlation** |
| **held-out combination, Yamanaka** | **+0.0741 correlation** |

Notice that conditioning barely improved reconstruction: 0.8252 → 0.8311. That is
expected and not a disappointment. Most of what makes a cell look the way it does is the
cell itself, not the treatment. The treatment is a small nudge on top.

---

# Part 8 — Model 5: The adversarial batch remover

This is the one you asked most about, so here it is slowly.

## The problem it is trying to solve

Cells were processed in **6 separate sequencing libraries** — six physical batches, run at
different times with slightly different conditions.

This leaves a fingerprint. You can look at a cell and tell which library it came from,
just from technical artefacts. That is a nuisance: we want the model to learn **biology**,
not **which machine run this came from**.

## How we measure the problem: a "probe"

A probe is a small test. Here is how it works:

1. Train the autoencoder as normal.
2. Take the 64 latent numbers for every cell.
3. Throw away the autoencoder and train a **separate, simple logistic regression** whose
   only job is: given those 64 numbers, guess which of the 6 libraries this cell came from.
4. See how well it does.

| probe accuracy | meaning |
|---|---|
| 0.167 (= 1/6) | pure guessing — the latent space contains **no** batch information |
| 0.88 | the batch is written all over the latent space |

Our plain CVAE scored **0.8795**. Very bad. The latent space was mostly recording which
library the cell came from.

> The probe is only a measuring device. It is not part of the model and it is thrown away
> afterwards.

## Attempt 1: the adversarial head (this is Model 5)

The idea comes from a method called DANN. It is a **tug of war** between two parts of the
same network.

```
          cell
            |
        [ENCODER]
            |
       64 latent numbers
          /        \
   [DECODER]      [DISCRIMINATOR]   64 -> 128 -> 64 -> 6
        |               |
   rebuilt cell    guess the library
```

- The **discriminator** tries to guess the library from the latent code. It wants to be
  **right**.
- The **encoder** is pushed to make the discriminator **wrong**, by hiding the library
  information.

If the encoder wins, the latent space ends up with no batch information left, and the
probe accuracy falls to chance.

### The gradient reversal layer

Here is the trick that makes one network fight itself.

Normally, training pushes every part of the network in the direction that reduces the
loss. If we just added the discriminator, the encoder would *help* it — the encoder would
make the library **easier** to read, which is the opposite of what we want.

The **gradient reversal layer** sits between the encoder and the discriminator. In the
forward direction it does nothing at all. But when the correction signal flows backwards
through it, it **multiplies the signal by −λ**, flipping its sign.

```python
class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)          # forwards: unchanged

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None    # backwards: sign flipped
```

The consequence:

- the **discriminator** still learns normally and gets better at reading the library
- the **encoder** receives the opposite instruction and learns to hide it

One loss, two parts pulling in opposite directions.

### The two knobs we had to set

| knob | our value | what it controls |
|---|---|---|
| **λ (adv_lam)** | 5.0 | how hard the reversal pushes back on the encoder |
| **weight (adv_w)** | 200 | how much the discriminator's loss counts in the total |

**Why the weight had to be 200.** The NB loss is about **5,000** (Part 5). The
discriminator's cross-entropy is about **1.8**. Added together without a weight, the
adversarial part would be 0.04% of the total — the optimizer would simply ignore it. We
multiplied it by 200 to bring it into the same range.

We also **ramp λ up** over the first 30% of epochs, for the same reason as the KL warm-up:
attacking the encoder from epoch 1 destroys it before it has learned anything.

### What happened: it failed

| setting | batch probe (lower is better) | age probe (higher is better) |
|---|---|---|
| plain CVAE, no batch handling | 0.8795 | 0.9715 |
| **batch label to the decoder, no adversary** | **0.4520** | 0.6172 |
| + adversary, weight 50 | 0.7844 | 0.8529 |
| + adversary, weight 200 | 0.7881 | 0.9146 |
| + adversary, weight 1000 | 0.8302 | 0.8737 |
| + adversary, weight 5000 | 0.6377 | 0.7402 |

**Every adversarial setting is worse than not using one.** We tried five strengths across
two orders of magnitude. None of them beat simply switching it off.

## Attempt 2: the architectural fix (this is what actually worked)

The fix is almost embarrassingly simple, and it comes from scVI.

**Give the batch label to the decoder.**

Think about why the latent space was full of batch information in the first place. The
decoder had to rebuild the cell exactly, including its batch-specific quirks. The only
place it could get that information was the latent code. **So the encoder was forced to
store the batch there** — not out of stupidity, but out of necessity.

Hand the batch label straight to the decoder, and the latent code no longer needs to carry
it. The pressure disappears.

Result: **0.8795 → 0.4520**. A single architectural change, no adversarial training, no
tuning.

## Why the adversary failed — two honest reasons

**Reason 1: the problem was architectural, not adversarial.** The encoder was storing the
batch because it had to. No amount of pushing back on the encoder removes a genuine
requirement. The decoder fix removed the requirement itself.

**Reason 2 — and this is the more interesting one: in this dataset, batch and age are
nearly the same information.**

Look at the age column in the table above. As batch information goes down, age
information goes down with it:

| | batch probe | age probe |
|---|---|---|
| plain CVAE | 0.8795 | 0.9715 |
| batch-aware decoder | 0.4520 | 0.6172 |
| **change** | **−0.4275** | **−0.3543** |

That is **0.83 points of age lost for every 1 point of batch removed**.

The reason is in the data: **each of the 6 libraries contains only one age group.** So
"library 3" and "Aged" are nearly the same statement. Any method that erases the library
necessarily erases most of the age signal too. **No algorithm can separate two things that
are the same thing in your data.**

This is the data audit's confounding problem showing up inside the network — and it is a
genuine finding, not a bug.

## How to present this failure

Do not hide it. Say it like this:

> "We added an adversarial loss term that is not in the papers we built on, and we ablated
> it properly across five strengths. It never helped. We found the real cause — the
> decoder had no other source of batch information — and the architectural fix moved the
> probe from 0.88 to 0.45. We also measured why the adversary could never have fully
> worked: batch and age are confounded in this dataset at a ratio of 0.83 to 1."

A gradient-reversal minimax that fails to converge is a common and well-documented
outcome. An ablation that proves the added term is useless is a **result**, not a failure
of the project.

---

# Part 9 — Every setting in one table

| | Model 1 PCA+LogReg | Model 2 MLP | Model 3 VAE | Model 4 CVAE | Model 5 CVAE+adv |
|---|---|---|---|---|---|
| neural network? | no | yes | yes | yes | yes |
| parameters | — | 1.09 M | 2.37 M | 2.39 M | 2.39 M |
| input | lognorm | lognorm, standardised | lognorm | lognorm | lognorm |
| optimizer | lbfgs | **Adam** | **Adam** | **Adam** | **Adam** |
| learning rate | none | 0.001 | 0.001 | 0.001 | 0.001 |
| batch size | — | 128 | 128 | 128 | 128 |
| epochs | — | 100 | 300 | 300 / 150 | 400 |
| loss | logistic | cross-entropy | NB NLL + KL | NB NLL + KL | NB NLL + KL + 200 × CE |
| final loss | — | 0.0000 train / 0.0343 test | ~4,956 | ~4,956 | — |
| extra settings | PCA 50, max_iter 3000 | dropout 0.2 | KL warm-up 50 ep | KL warm-up 50 ep | λ = 5.0, ramp 30% |
| result | 0.9772 | 0.9904 / 0.6552 | 0.8252 | 0.8311, r = 0.4348 | 0.8168 — failed |
| seed | 0 | 0 | 0 | 0 | 0 |

---

# Part 10 — Why each model succeeded or failed

| model | outcome | the reason |
|---|---|---|
| **1. PCA + LogReg** | **worked**, 0.9772 | the task is easy; a straight line through 50 dimensions is enough. Its job is to set the bar, and it set it high |
| **2. MLP** | **worked**, 0.9904 | found the same signal plus a little more. But it overfitted — training loss hit exactly 0 and the best test accuracy was at epoch 20, not 100. And the number is inflated: 0.6552 on an honest split |
| **3. VAE** | **worked**, 0.8252 | 64 numbers genuinely are enough to describe a cell |
| **4. CVAE** | **worked on Norman**, r = 0.4348 | 105 building blocks and 237 observed treatments give enough examples to learn how treatments combine |
| **4. CVAE** | **failed on Yamanaka**, r = 0.0741 | only 4 building blocks and 15 treatments. The specificity test shows it cannot tell the combinations apart at all (p = 0.36) |
| **5. CVAE + adversarial** | **failed**, 0.8168 | the cause was architectural, not adversarial. And batch and age are confounded 0.83 to 1, so no method could have fully succeeded |
| **5b. batch-aware decoder** | **worked**, 0.4520 | removed the decoder's *need* for batch information instead of fighting the encoder |

## The one sentence to remember

Four of the five models did what we asked. The fifth failed, we found out exactly why, and
the explanation turned out to be a property of the dataset rather than a mistake in the
code — which is the same conclusion the whole project reaches about Yamanaka.
