# 06-02: Data Mismatch & Transfer Learning

> Your digit-recognition "app" will be used on USPS-style digits (scanned US postal
> envelopes). You have 60,000 labelled MNIST digits and only a few thousand labelled USPS
> digits. You train on MNIST, the app sees USPS, and accuracy drops. Is the cause variance,
> or something else? In this project you set up the course's **train / train-dev / dev /
> test** splits, measure the **data-mismatch** gap, find its causes through error analysis,
> reduce it with **artificial data synthesis** and by mixing in target data, and measure when
> **transfer learning** (pretrain on MNIST, fine-tune on USPS) beats training from scratch.
> Along the way you build `augment`, the augmentation library used for the rest of the
> curriculum.

**Syllabus coverage:** DL3 module 2 (training and testing on different distributions, bias/variance with mismatched data, addressing data mismatch, artificial data synthesis, transfer learning) · **Prerequisites:** 06-01 (`eval`, terminal viewer), 05-02/05-03 (`data`, `optim`, `serialize`), `idx` (02-01), `image` (03-01) · **Dataset:** MNIST (`data/mnist/`), USPS (`data/usps/usps`, `data/usps/usps.t`) · **New in core/:** `augment`; extensions to `image` (bounding box, centre of mass, pad/crop), `data` (concatenated / mixed datasets), `eval` (mismatch error table) · **Estimated time:** 1.5–2 weeks of evenings · **Core path:** ~20 h (all steps except 9); full: ~22 h

## What you will learn

- Why dev and test sets should reflect the **target** distribution even when most of your
  training data comes from elsewhere, and how to split data when the distributions differ.
- How the **train-dev** set separates **variance** from **data mismatch**, and how to read
  the full error ladder: human → train → train-dev → dev → test.
- How to find the *causes* of a mismatch by comparing the two distributions directly.
- **Artificial data synthesis**: what it can do, and the trap of synthesizing from a tiny
  corner of the space.
- **Transfer learning**: pretraining, fine-tuning the last layer vs all layers, and the
  conditions under which it helps.
- How to implement and test image augmentations (shift, rotation, blur, noise, elastic
  distortion, stroke thickening).

## Background

### Training and testing on different distributions

The course's example: you build a cat app. You have 200,000 high-quality web images and
10,000 blurry mobile-app uploads, and you care about the mobile uploads. Shuffling everything
into a 205k/2.5k/2.5k split gives a dev set that is about 95% web images, so you'd be aiming
at the wrong target. The recommended split is:

- **train** = 200k web + 5k mobile,
- **dev** = 2.5k mobile, **test** = 2.5k mobile.

Training now comes from a different distribution than dev/test. That is acceptable, because
you aim at the right target. Here the roles are: MNIST plays "web" and USPS plays "mobile".

### Bias and variance with mismatched data

When train and dev distributions differ, a gap between train and dev error has two possible
causes: the model doesn't generalize (variance), or the dev data is different (mismatch).
To separate them, carve a **train-dev** set out of the *training distribution* and don't train
on it:

| Level | Gap to the previous level means |
| --- | --- |
| human-level error (proxy for Bayes) | n/a |
| training error | **avoidable bias** |
| train-dev error | **variance** |
| dev error | **data mismatch** |
| test error | **overfitting to the dev set** (degree of) |

The course also uses a 2×3 table: rows = "human level" / "error on examples trained on" /
"error on examples not trained on", columns = general (source) data / target data. Filling the
missing cells, for example human error on the target distribution, sometimes shows that the
target task is simply *easier or harder* for everyone, not that your model fails at it.

### Addressing data mismatch

There is no systematic recipe, but this helps:

1. Do **manual error analysis** to understand how train and dev/test differ (noise? scale?
   stroke width? framing?).
2. Make the training data **more similar** to dev/test, or collect more data like dev/test.
   One way is **artificial data synthesis**: transform source examples so they look like
   target examples.

**Warning about synthesis.** If you add the same one hour of car noise to 10,000 hours of
speech, the network can overfit to that one hour, even though it sounds fine to a human.
If you train on images from 20 car models in a video game, the network may overfit to those 20
cars. Synthesized data can cover a **tiny subset** of the real variation without you noticing,
because to you it "looks right". Randomize the synthesis parameters widely and check against
real target data.

### Transfer learning

Train a network on task A (**pretraining**), then replace and re-initialize the last layer
(or a few layers) and train on task B (**fine-tuning**). With little B data, retrain only the
new last layer(s) and keep the rest frozen. With more B data, fine-tune all layers, usually with
a smaller learning rate. Transfer from A to B makes sense when:

1. A and B have the **same kind of input** x,
2. you have **a lot more data for A** than for B,
3. **low-level features** from A could help with B.

MNIST → USPS satisfies all three in a strong form: the input is the same kind of image, and
even the label space is the same, so the pretrained network can be evaluated on USPS
with no fine-tuning at all (n = 0).

**Exercise (think):** In which regime of n (number of target examples) do you expect each
strategy to win: (a) retrain last layer only, (b) fine-tune all layers, (c) train from scratch
on target only? Write the hypothesis down in NOTES.md *before* Step 12.

### Augmentation transforms

All geometric transforms below are implemented by **inverse mapping**. For each output pixel
$(x', y')$, compute the source location $(x, y) = T^{-1}(x', y')$ and sample the input
bilinearly (outside the image → background value). This avoids holes.

**Exercise (derive):** Write $T^{-1}$ for a rotation by angle $\theta$ about the image centre
$(c_x, c_y)$ combined with a shift $(t_x, t_y)$ applied after the rotation. Then derive the
discrete 1-D Gaussian kernel for standard deviation $\sigma$ (truncate at $3\sigma$,
normalize to sum 1), and explain why a 2-D Gaussian blur can be done as two 1-D passes.

<details><summary>Check your derivation</summary>

Forward: $p' = R_\theta (p - c) + c + t$. Inverse: $p = R_{-\theta}(p' - c - t) + c$, i.e.
$x = \cos\theta\,(x'-c_x-t_x) + \sin\theta\,(y'-c_y-t_y) + c_x$,
$y = -\sin\theta\,(x'-c_x-t_x) + \cos\theta\,(y'-c_y-t_y) + c_y$.
Gaussian: $k_i = e^{-i^2/(2\sigma^2)} / \sum_{j=-r}^{r} e^{-j^2/(2\sigma^2)}$ for
$i = -r..r$, $r = \lceil 3\sigma\rceil$. The 2-D Gaussian factorizes,
$g(x,y) = g(x)\,g(y)$, so convolving rows then columns is equivalent and costs $O(r)$ per
pixel instead of $O(r^2)$.
</details>

**Elastic distortion** (Simard et al., 2003): draw a random displacement field
$\Delta x, \Delta y \sim U(-1,1)$ per pixel, smooth each with a Gaussian of std $\sigma$
(about 4 px for 28×28), scale by $\alpha$ (about 30), and sample the input at
$(x+\Delta x, y+\Delta y)$. Small $\sigma$ looks like noise and large $\sigma$ looks like an
affine transform. In between it looks like handwriting variation.

## The data

**MNIST** (`data/mnist/`): 60k train / 10k test, 28×28, ink bright on dark, pixel values
0–255. From the dataset's documentation: digits were size-normalized to fit a **20×20 box**
(keeping aspect ratio), then centred in the 28×28 field **by centre of mass**. So there is
about a 4-pixel empty margin.

**USPS** (`data/usps/usps` = 7,291 train, `data/usps/usps.t` = 2,007 test): LIBSVM sparse
text, one example per line: `label idx:val idx:val ...`, with 1-based indices into a 16×16
image (row-major) and values in [-1, 1]. Labels are **1–10**. Find out which digit each label
means by rendering a grid per label with your terminal viewer or `image` grids.

Gotchas:

- In LIBSVM format, an **absent index means 0**, which here is the middle of the
  [-1, 1] range, not background. Initialize to 0 and fill in what's listed. (The files from
  the LIBSVM site happen to list all 256 indices on every line, but don't rely on that:
  count the entries per line and report it.) Then plot a histogram of values to find out
  which end is background.
- **Polarity.** Check whether ink is the high or the low value, and map to MNIST's
  convention (ink bright, background 0) in [0, 1].
- Validate as you parse: indices in 1..256, labels in 1..10, line counts 7291 and 2007.
  Fail loudly on anything else.
- **Framing.** USPS digits fill most of their 16×16 frame, while MNIST digits sit in a 20×20
  box with margins. Don't fix this up front. Steps 6–8 make you discover it from errors.

**Preprocessing (naive version, used first):** rescale to [0, 1] with MNIST polarity, then
bilinearly resize 16×16 → 28×28 with your `image` module.

**Split strategy (the course recipe):**

| Split | Source | Size | Role |
| --- | --- | --- | --- |
| train | MNIST train | 55,000 | fitting (source distribution) |
| train-dev | MNIST train (held out) | 5,000 | variance check |
| usps-pool | USPS train | 5,291 | target data you *may* train on (mixing, fine-tuning) |
| dev | USPS train (held out) | 2,000 | every decision |
| test | USPS test | 2,007 | report once |

Shuffle USPS train with a fixed seed before carving out dev. Save all indices. MNIST's official
test set is not needed, but keep it as a second train-dev check if you like.

## Step-by-step

### Step 1: USPS loader and the label mapping

Write `load_libsvm_dense(path, dim)` returning images and integer labels. Render 10 examples
per label as a grid image and in the terminal, then write the label→digit mapping into your
code as a documented constant.

✅ **Checkpoint:** Counts 7,291 and 2,007. The per-label grid shows ten clean groups of
digits. You know the mapping without having looked it up. The class histogram is printed:
USPS classes are *not* balanced, so note which ones are frequent.

### Step 2: Naive preprocessing and a first visual comparison

Convert USPS to MNIST conventions (polarity, [0, 1], resize to 28×28). Compute the **mean
image per class** for both datasets and plot them side by side in a 2×10 grid. Also put 32
random MNIST and 32 random preprocessed USPS digits next to each other.

✅ **Checkpoint:** USPS digits look the same kind of thing as MNIST (bright ink, dark
background). Write one sentence in NOTES.md about any differences you see in the mean images,
but don't act on them yet.

### Step 3: Splits and mixed datasets

Create the five splits above. Extend `data` with a `ConcatDataset` (several datasets behind one
index space) and a `MixedSampler` that draws a configurable fraction of each mini-batch from
each source. You need the second one in Step 10.

✅ **Checkpoint:** A size table matching the split table. A unit test shows that a 90/10 mix
yields, over many batches, about 10% target examples per batch.

### Step 4: Baseline trained on MNIST only

Train your best MLP recipe (from 05-03) on the 55k MNIST train split. Evaluate on train,
train-dev, dev (USPS) and test (USPS). Cache the predictions.

✅ **Checkpoint:** Train-dev accuracy is about 98% (your MNIST MLP level). Dev accuracy on
USPS is **substantially lower**. The size of the drop is the key measurement of this project,
so measure it, record it with a 95% interval, and don't trust any number you read elsewhere
over your own.

### Step 5: The error ladder

Add a `MismatchReport` to `eval` that takes the error at each level and prints the table
with all gaps labelled. For human level, use a proxy: older literature often quotes human
error on the USPS test set at around 2.5%, and MNIST human error is generally considered to be
well under 1%. Better still, label 100 USPS dev images yourself with your 06-01 tool.

```text
human (proxy)  train  train-dev  dev  test   → avoidable bias | variance | mismatch | dev overfit
```

✅ **Checkpoint:** The table shows small avoidable bias and small variance, and the
**data-mismatch gap dominates**. You can say so in one sentence, with numbers. Also fill in
the 2×3 table from the Background where you can.

### Step 6: Error analysis of the mismatch

Use your 06-01 tools on the USPS dev mistakes: per-class F1, confusion heatmap and mistake
gallery. Then compare the two distributions *quantitatively*. Add to `image`:

```cpp
struct BBox { int x0, y0, x1, y1; };                       // inclusive, of pixels > threshold
BBox ink_bbox(const Image&, float threshold = 0.1f);
std::pair<float, float> centre_of_mass(const Image&);       // intensity-weighted
```

For both datasets (on the 28×28 versions), plot histograms of bounding-box height, width,
centre-of-mass offset from the image centre, and ink mass (sum of intensities, a rough
stroke-thickness × length proxy). Use 2-series histograms with your `plot`.

✅ **Checkpoint:** At least one histogram shows the two distributions clearly separated. Name
the main difference in one sentence, and link it to the mistakes in the gallery. (Hint: think
about what "fit into a 20×20 box" means compared with "fill the frame".) Tag 50 dev mistakes
with categories you invent (e.g. `big`, `thick`, `offcentre`, `style`) and compute their
ceilings, as in 06-01.

### Step 7: The `augment` module

Build the transforms as free functions that take an `Image`, parameters and an RNG. Each one
gets a unit test.

| Transform | Test idea |
| --- | --- |
| `shift(img, dx, dy)` / `random_crop_pad(img, pad)` | shift by (0,0) is the identity; shifting +1 then −1 restores the interior |
| `rotate(img, theta)` (inverse mapping, bilinear) | θ = 0 is the identity; 4 × 90° restores the image up to interpolation error |
| `gaussian_blur(img, sigma)` (separable) | preserves total intensity away from borders; σ → 0 is the identity |
| `add_noise(img, std)` | empirical std of (out − in) ≈ std |
| `elastic(img, alpha, sigma)` | α = 0 is the identity |
| `dilate(img, r)` (max filter, stroke thickening) / `erode` | dilate of a single bright pixel is a (2r+1)² square |
| `hflip(img)` | flip twice is the identity |

Also add a `RandomPipeline` that composes transforms, each with a probability and a parameter
range, drawn from a seeded RNG. Flips are in the library but **not appropriate for digits**:
a mirrored 2 is not a 2. You'll need them for CIFAR in 07-02.

✅ **Checkpoint:** All tests pass. A grid shows one MNIST digit under 16 random pipeline draws,
each clearly the same digit with visibly different shapes.

### Step 8: Synthesize USPS-like data from MNIST

Using what Step 6 told you, write `mnist_to_usps_like(img, rng)`. For example: crop to the ink
bounding box, rescale to fill most of the frame (decide whether to keep the aspect ratio by
looking at USPS), optionally blur or dilate to match stroke statistics, and resample to 28×28.
Randomize every parameter over a range taken from the measured USPS histograms. Train on
synthesized MNIST (apply it on the fly in the data loader) and fill in the error ladder again.

Also try the opposite fix, **target-side normalization**: preprocess every USPS image the MNIST
way (fit into a 20×20 box, centre by centre of mass in 28×28) and evaluate the *original*
baseline model on it.

✅ **Checkpoint:** Both fixes shrink the mismatch gap measurably on dev. Record which one helps
more. Then compare the Step-6 histograms of synthesized MNIST and USPS: they should now overlap.
Note the trade-off: target-side normalization requires that you can run the same
preprocessing in the app.

### Step 9: The "tiny subset" trap (optional)

Replicate the course's warning on purpose. Train a model on MNIST synthesized with **one
fixed** parameter setting (one scale, one blur, no randomness), and compare it with Step 8's
randomized synthesis. Look at the dev error, and also at the error on *differently* framed
USPS digits (e.g. dev images whose bounding box is in the smallest or largest 20%).

✅ **Checkpoint:** A small table: fixed vs randomized synthesis, overall dev error and the
error on the extreme subsets. Describe what you see. The fixed-parameter version usually looks
fine on "typical" images and is more brittle on the tails. If your numbers don't show that,
say so and offer an explanation.

### Step 10: Mix real target data into training

Using the `MixedSampler`, add USPS-pool examples to training: 500, 2,000 and all 5,291, and
for each try a target fraction per batch of about 10% and 30% (oversampling the small target
set). Keep dev and test untouched.

✅ **Checkpoint:** A table of dev error for each (amount, fraction). Adding real target data
helps, often more than synthesis alone, and the two combine. With a high fraction and little
data, the gap between USPS-pool training error and dev error grows: you are overfitting the
few target examples. Read the train-dev and dev rows to show it.

### Step 11: Freezing layers and fine-tuning machinery

Transfer learning needs three operations: load a pretrained model (`serialize`), replace
and re-initialize the last `Linear`, and **freeze** a subset of parameters. You already have
the freezing machinery from 05-01 (`set_requires_grad(module, false)`, and `frozen` to keep a
submodule in eval mode), and 04-03's autograd skips VJPs for inputs that don't need them. Here
you wire them together. Pass only the trainable parameters (or groups, 05-02) to the optimizer.

✅ **Checkpoint:** Unit test: after 10 optimizer steps with everything except the head frozen,
the frozen weights are bit-identical to before, and the head changed. Fine-tuning steps on the
frozen version run noticeably faster than full backprop.

### Step 12: Transfer learning vs n

Pretrain on MNIST (plain, or with your Step-8 synthesis; say which). Then, for
n ∈ {0, 50, 100, 500, 1000, all 5,291} USPS-pool examples (class-stratified, fixed seed), run:

- **(a) head only:** re-initialize the last layer, freeze the rest, train,
- **(b) fine-tune all:** start from the pretrained weights, smaller learning rate (e.g. 1/10),
- **(c) scratch:** same architecture, random init, USPS-pool subset only.

For n ≤ 100, repeat with 3–5 different subsets and plot the mean ± std. For n = 0, only the
pretrained model evaluated directly makes sense. Use dev for early stopping or epoch choice in
all cases.

✅ **Checkpoint:** `out/transfer_vs_n.ppm`: dev accuracy vs n (log x-axis), three curves plus
the n = 0 point. Compare with your written hypothesis. Typically, transfer beats scratch by a
wide margin at small n and the gap narrows as n grows. Whether (a) or (b) wins at each n is
for you to measure. Explain any crossing using the course's three conditions.

### Step 13: Final evaluation

Choose your best system on dev (any combination of synthesis, mixing and fine-tuning).
Evaluate it **once** on the USPS test set and complete the full error ladder including the
dev → test gap.

✅ **Checkpoint:** A final ladder in NOTES.md, with the gaps of the original baseline and of
your final system side by side. Dev and test should agree within their confidence intervals.
If they don't, you've overfit dev; explain how.

## Experiments

Answer these in `NOTES.md`:

1. **Diagnosis before treatment.** Show the baseline ladder and explain why adding more
   MNIST, or more regularization, would hardly help. If you have time, train once with 2× the
   regularization to demonstrate it.
2. **Which mismatch matters most?** Ablate your synthesis: framing only, framing + blur,
   framing + dilation, all. Which component carries the gain? Does that match your
   tag-ceiling analysis from Step 6?
3. **Synthesis vs collection.** How many real USPS examples (Step 10) buy the same dev
   improvement as your best synthesis? That exchange rate is what a team uses to decide whether
   to spend effort on synthesis or on labeling.
4. **Transfer curve.** At what n does training from scratch catch up with fine-tuning, if
   it does? How does the pretrain-data choice (plain MNIST vs synthesized) shift the curves?
5. **Class imbalance.** USPS classes are unbalanced. Does your per-class F1 on dev reveal
   classes that the mismatch hurts much more than others?
6. **The reverse direction (short).** Train on the full USPS train set and test on MNIST
   train-dev. Is the mismatch symmetric?

## Common pitfalls

- **Polarity or scale mismatch from the loader.** If USPS dev accuracy is near chance, check
  that ink is bright and values are in [0, 1] before doing any "analysis".
- **Leaking dev into training.** The USPS pool and the USPS dev set must be disjoint. Assert
  it on the saved indices.
- **Augmenting dev/test.** Synthesis and augmentation apply only to training data. Evaluation
  uses the same deterministic preprocessing every time.
- **Interpolation off by half a pixel.** Use pixel *centres* consistently,
  $x = (x' + 0.5)\,s - 0.5$ for resizing. Otherwise your crops and rescales shift the digit,
  which is itself a mismatch.
- **Fine-tuning with the pretraining learning rate.** A large learning rate in the first
  steps destroys the pretrained features. Use a smaller one, or briefly train only the head
  first.
- **BatchNorm statistics during transfer.** Running means/variances from MNIST may not match
  USPS. When fine-tuning all layers, let them update. When freezing, decide deliberately and
  write the choice down.
- **Single-seed conclusions at n = 50.** Small-n results vary a lot between subsets. Always use
  several seeds.

## Stretch goals

- **CNN revisit (after 07-01).** Redo Steps 4, 8 and 12 with your LeNet. Is the mismatch
  smaller, since convolutions are more tolerant to shifts? Is it smaller for scale differences?
- **Domain-adversarial training** (Ganin & Lempitsky): add a small "MNIST or USPS?" classifier
  on the hidden features with a gradient-reversal layer, using *unlabelled* USPS. A nice
  autograd exercise.
- **Test-time normalization search.** Learn the best framing on dev: grid-search the target
  box size for target-side normalization and plot dev error vs box size.
- **Elastic-distortion ablation on MNIST itself.** How much does `elastic` help the MNIST
  train-dev error (no mismatch involved)?

## Done when

- [ ] Robust LIBSVM loader; label mapping discovered and documented.
- [ ] Five fixed splits saved; `ConcatDataset` and `MixedSampler` tested.
- [ ] Baseline error ladder with the mismatch gap identified and quantified.
- [ ] Distribution comparison (histograms) and tagged dev mistakes identify the main cause(s).
- [ ] `augment` with tested transforms and a seeded random pipeline.
- [ ] USPS-like synthesis and target-side normalization, both measured.
- [ ] (optional) "Tiny subset" experiment done and discussed.
- [ ] Mixing experiment table.
- [ ] Freezing implemented and tested; transfer-vs-n plot with three strategies and multiple seeds.
- [ ] Final test-set number and ladder in NOTES.md.
- [ ] **Promote to `core/`:** `augment` (all transforms + `RandomPipeline`), `image::ink_bbox` / `centre_of_mass` / pad-crop helpers, `data::ConcatDataset` / `MixedSampler`, `eval::MismatchReport`, and parameter freezing in `nn`/`optim`. Keep the USPS loader in the project folder (move it beside `idx` only if you do the CNN revisit).

## Self-check quiz

**Before you start**

1. In 06-01's terms, what does a large gap between training error and dev error mean when train and dev come from the *same* distribution?
   <details><summary>Answer</summary>

   Variance: the model fits the training examples but doesn't generalize to new examples of the same kind. The usual knobs are regularization, augmentation and more data.
   </details>

2. To rotate an image without leaving holes in the output, do you loop over input pixels or output pixels, and why?
   <details><summary>Answer</summary>

   Over output pixels (inverse mapping): for each output pixel compute where it came from and interpolate the input there. Forward-mapping input pixels leaves some output pixels unvisited (holes) and visits others twice.
   </details>

3. What does "freezing" a layer mean operationally in your engine?
   <details><summary>Answer</summary>

   Its parameters are not updated: they are left out of the optimizer (and ideally no gradients are computed for them). The forward pass still uses them unchanged.
   </details>

**After you finish**

1. Your ladder reads: human 1%, train 0.5%, train-dev 1.8%, dev 12%, test 12.5%. Name the dominant problem and two things you would *not* bother trying.
   <details><summary>Answer</summary>

   Data mismatch (train-dev → dev is about 10%). More MNIST data and more regularization target variance (1.3%) and would barely move dev error; a bigger network targets bias, which is already negligible.
   </details>

2. Why do the dev and test sets both come from USPS, while most training data is MNIST? What would go wrong with a random 50/50 shuffle of everything?
   <details><summary>Answer</summary>

   Dev/test must reflect the distribution you care about (the app's USPS-like digits). A shuffled dev set would be mostly MNIST, so you would optimize and report a number dominated by the wrong distribution.
   </details>

3. Estimate: MNIST digits fit a 20×20 box in a 28×28 frame, while USPS digits fill almost the whole 16×16 frame (most are 16 rows tall). After naively resizing USPS to 28×28, roughly how much taller is a typical USPS digit than an MNIST digit?
   <details><summary>Answer</summary>

   About 28 vs 20 pixels, so roughly 1.4× taller (and its strokes are thicker too). That scale difference is the main mismatch a fully connected network can't absorb.
   </details>

4. Predict what happens if you synthesize USPS-like data with one fixed scale and blur, then evaluate on USPS dev digits that are unusually small or large.
   <details><summary>Answer</summary>

   The model looks fine on typical dev digits but is brittle on the tails, because the synthetic data covers only a tiny slice of the real variation. Randomizing the synthesis parameters over the measured USPS ranges reduces this.
   </details>

5. At n = 50 USPS examples, why does "fine-tune all layers" risk doing worse than "head only", and what changes as n grows?
   <details><summary>Answer</summary>

   With 50 examples, updating all weights can overfit and wreck the pretrained features, while the head-only model has few parameters to fit. As n grows there is enough target data to adapt lower layers too, so fine-tuning all layers catches up or wins, and eventually scratch training closes the gap.
   </details>

6. Why does target-side normalization (making USPS look like MNIST at test time) come with a deployment requirement that synthesis doesn't?
   <details><summary>Answer</summary>

   The app must run exactly the same preprocessing (ink bounding box, 20×20 fit, centre of mass) on every live image before inference. Synthesis changes only the training data, so the deployed model takes raw target images.
   </details>

7. Why might USPS test error legitimately differ from USPS dev error even if you never touched test?
   <details><summary>Answer</summary>

   Both are finite samples (2,000 and 2,007 images) with 95% intervals of about ±1% at 90–95% accuracy. Also, your dev set was carved from USPS *train*, while the official test file was collected separately, so the two may differ slightly in distribution. A gap well beyond the intervals suggests you overfit dev through many decisions, or that dev and test differ.
   </details>

## Further reading

- Andrew Ng, *Structuring Machine Learning Projects* (DeepLearning.AI), Week 2: "Training and testing on different distributions", "Bias and variance with mismatched data distributions", "Addressing data mismatch", "Transfer learning".
- Andrew Ng, *Machine Learning Yearning* (draft, 2018). Chapters on training and testing on different distributions and on data mismatch.
- Yann LeCun, Léon Bottou, Yoshua Bengio, Patrick Haffner, "Gradient-Based Learning Applied to Document Recognition" (Proc. IEEE, 1998). Describes MNIST's construction and normalization.
- Patrice Simard, Dave Steinkraus, John Platt, "Best Practices for Convolutional Neural Networks Applied to Visual Document Analysis" (ICDAR 2003). Elastic distortions.
- Jason Yosinski, Jeff Clune, Yoshua Bengio, Hod Lipson, "How transferable are features in deep neural networks?" (NeurIPS 2014), arXiv:1411.1792.
- Yaroslav Ganin, Victor Lempitsky, "Unsupervised Domain Adaptation by Backpropagation" (ICML 2015), arXiv:1409.7495.
- Jonathan J. Hull, "A Database for Handwritten Text Recognition Research" (IEEE TPAMI, 1994). The USPS/CEDAR source.
