# 02-02: Model Evaluation, Bias & Variance

> Training a model is the easy part. Knowing what to try next is the hard part. On the Wine
> Quality dataset you split data three ways, establish baselines, sweep polynomial degree,
> regularization and network size, and draw learning curves. You learn to read two errors
> (train and cross-validation) and decide whether you have a bias problem or a variance
> problem. Then you turn the task into a rare-event detector ("is this wine excellent?")
> where 96% accuracy means nothing, and you build precision, recall, F1, a threshold sweep
> and a precision–recall curve. By the end you'll have a diagnostic toolkit and the habit of
> using it before you reach for a bigger model.

**Syllabus coverage:** ML2 module 3 (model evaluation, train/CV/test, bias and variance, regularization and model-size sweeps, learning curves, baselines, the ML development loop, error analysis, adding data, skewed datasets, precision/recall, ethics) · **Prerequisites:** 02-01 (`nn_basic`), 01-03 (regularized linear/logistic regression, `metrics`, decision regions), 01-02 (`preprocess`, polynomial features, normal equation) · **Dataset:** Wine Quality, white (`data/wine/winequality-white.csv`), optionally red; Breast Cancer Wisconsin (`data/wdbc/wdbc.data`) for one experiment · **New in core/:** `preprocess` (3-way and stratified 3-way split), `metrics` (threshold sweep, PR curve, average precision), `plot` (multi-series polish: markers, reference lines, step curves), `nn_basic` (L2 regularization, MSE loss) · **Estimated time:** 5–6 evenings (14–18 h) · **Core path:** ~13 h (all steps except 8, 13); full: ~16 h

## What you will learn

- Why the training error is an optimistic estimate, and why choosing a model on the test set
  makes the test error optimistic too. Hence **train / cross-validation (dev) / test**.
- Reading $J_{\text{train}}$ vs. $J_{\text{cv}}$ against a **baseline level of performance**:
  high bias, high variance, or both.
- How polynomial degree, $\lambda$, training-set size and network size move bias and variance,
  and the course's list of "what to try next" fixes for each problem.
- Learning curves for a high-bias and a high-variance model, and what more data will (and won't) buy.
- The iterative ML development loop: choose architecture → train → diagnose → repeat. Error
  analysis on tabular data. Adding data and data augmentation as ideas. A brief look at ethics and fairness.
- Skewed classes: why accuracy fails, precision/recall/F1, choosing a threshold, PR curves.

## Background

### Three splits

You choose among models (degree, $\lambda$, architecture) by their error on the
**cross-validation set** (also called the validation or dev set). The test set is touched **once**, at the end,
to report an unbiased estimate of the chosen model's generalization error. If you pick the
degree by test error, that test error is no longer an unbiased estimate, because you optimized
against it.

For regression the errors are the unregularized costs
$J_{\text{train}} = \frac{1}{2m_{\text{train}}}\sum(f - y)^2$ (and likewise $J_{\text{cv}}$, $J_{\text{test}}$).
**Report errors without the regularization term**, even when you trained with it. For classification you
can use the fraction misclassified. This guide also reports RMSE because it has interpretable units
(quality points).

### Bias and variance

Compare three numbers: the **baseline** (what's achievable, e.g. human-level performance, a competing
algorithm, or prior experience), $J_{\text{train}}$ and $J_{\text{cv}}$.

| Symptom | Diagnosis | Things to try (from the course) |
| --- | --- | --- |
| $J_{\text{train}}$ far above baseline | **high bias** (underfit) | more/better features, polynomial features, bigger network, decrease $\lambda$ |
| $J_{\text{cv}} \gg J_{\text{train}}$ | **high variance** (overfit) | more training examples, fewer features, increase $\lambda$ |
| both | both | usually: bigger network + regularization + more data |

Sweeping a complexity knob (degree $d$) traces the classic U-shape: $J_{\text{train}}$ falls
monotonically and $J_{\text{cv}}$ falls, then rises. Sweeping $\lambda$ gives the mirror image.
The course's neural-network rule of thumb: "a large neural network will usually do as well or
better than a smaller one, *so long as regularization is chosen appropriately*". The cost of a big
network is mostly compute. You will test this claim.

**Exercise 1.** Sketch, before running anything, the expected **learning curves**
($J_{\text{train}}$ and $J_{\text{cv}}$ vs. $m_{\text{train}}$) for (a) linear regression on this
dataset and (b) a degree-3 polynomial with $\lambda = 0$. Why does $J_{\text{train}}$ *increase*
with $m$?

<details><summary>Check your reasoning</summary>

(a) High bias: both curves flatten quickly and converge to a similar, high plateau. More data won't help.
(b) High variance: $J_{\text{train}}$ is very low for small $m$ (with fewer examples than features
it can interpolate them exactly), and $J_{\text{cv}}$ is very high. The gap narrows as $m$
grows, so more data helps. $J_{\text{train}}$ rises because fitting more points exactly gets harder.

</details>

### A baseline for wine quality

Each wine's `quality` is the **median of at least three expert ratings**, rounded to an integer.
Two consequences. First, even a perfect model of the "true" quality can't beat the rounding noise:
a uniform rounding error has standard deviation $1/\sqrt{12} \approx 0.29$. Second, experts disagree,
so the real floor is higher. Your trivial baseline, predicting the training mean, has RMSE equal to
the label's standard deviation, about 0.87–0.89. Good models land between those numbers. A
competing-algorithm baseline arrives in 02-03 (tree ensembles), so revisit it then.

### Skewed classes: precision and recall

When positives are rare, "always predict 0" achieves accuracy = (1 − positive rate). With
$y = 1$ the rare class:

$$\text{precision} = \frac{TP}{TP + FP}\;(\text{of those flagged, how many are real}), \qquad
\text{recall} = \frac{TP}{TP + FN}\;(\text{of the real ones, how many were found}).$$

A logistic model outputs $f(\mathbf x) \in (0,1)$. Raising the threshold trades recall for precision.
The **precision–recall curve** plots that trade-off for every threshold. The **F1 score**
$F_1 = \frac{2PR}{P + R}$ (a harmonic mean, which punishes one of them being tiny) gives a single number
for picking a threshold. **Average precision** (the area under the PR curve, computed as a
step-sum) summarizes the whole curve.

**Exercise 2.** Show that the "always predict 0" classifier has recall 0 and undefined precision.
Then show that "always predict 1" has recall 1 and precision equal to the positive rate. Where do
these two sit on a PR plot?

### The development loop, data and ethics (briefly)

The course frames ML work as a loop: **choose architecture** (model, data, features) →
**train** → **diagnostics** (bias/variance, error analysis) → repeat. **Error analysis** means
looking at the CV examples the model gets wrong, grouping them, and counting which groups matter
most. On tabular data that means slicing errors by feature ranges and by true label. **Adding data**
is targeted: add more of the kind error analysis says you're failing on. **Data augmentation** creates
modified copies of examples. It is natural for images and audio (06-02, 08-04). For tabular data it
is less natural; oversampling the rare class or adding small noise are the usual analogues. **Transfer
learning** reuses a network trained on another task (06-02, 07-02). And before deployment: whose data
is this, who could the model harm, and are errors evenly distributed across groups? On wine the stakes
are low. On loans or medical data (02-03's Adult dataset contains `race` and `sex`) they are not.

## The data

`data/wine/winequality-white.csv`: 4,898 rows, **semicolon-separated**, with a header whose names are in
**double quotes**. Your `csv` from 01-01 should already handle both (delimiter parameter, quote
stripping). Eleven physico-chemical features (fixed acidity, volatile acidity, citric acid, residual sugar,
chlorides, free and total sulfur dioxide, density, pH, sulphates, alcohol) and the integer target `quality`.
The red file has 1,599 rows and the same columns.

Facts to verify in code:

- White quality distribution: 3 → 20, 4 → 163, 5 → 1457, 6 → 2198, 7 → 880, 8 → 175, 9 → 5.
  Mean ≈ 5.88, standard deviation ≈ 0.89. The extremes are very rare.
- **"Excellent" = quality ≥ 8:** 180 of 4,898 white wines (≈ 3.7%). For red it is 18 of 1,599 (≈ 1.1%).
- **Duplicates:** the white file contains 937 rows that exactly duplicate another row. Random splits put copies
  of the same wine into train and CV/test, which flatters high-variance models. The main steps keep them
  (comparable to published numbers). Experiment 4 measures the effect of deduplicating.

**Split 60/20/20** (train/CV/test ≈ 2938/980/980) with a fixed seed. For Part B use a **stratified** split
on the excellent label. With only ~36 positives per CV or test set, an unstratified split can leave
one of them with 20 or 50 positives, and every metric is noisy anyway. Standardize on the training set.

## Step-by-step

Answer keys for this project: `checks/02-02_*.txt` (format in checks/README.md).

**Part A — regression on quality**

### Step 1: Load, split, baseline

**Goal:** add `train_cv_test_split(n, fracs, rng)` and a stratified variant to `preprocess`. Load
white wine, split, scale. Compute the baseline: predict the training mean.

✅ **Checkpoint:** the counts above match. The baseline CV RMSE is roughly 0.87–0.89 (≈ the label standard
deviation). Note your seed.

### Step 2: Polish `plot` for diagnostics

**Goal:** the curve plots in this project need a few additions to your 01-01 line plot: per-series
**markers** (so you can plot points at discrete degrees or $\lambda$ values), **dashed horizontal
reference lines** with a label (for the baseline), and **step-style** series (for the PR curve). Keep
the legend from 01-01. For quantities that span decades ($\lambda$, exploding errors), plot
$\log_{10}$ of the value on an ordinary axis and say so in the axis title, as you did for
$\log_{10} J$ in 01-01. Proper log-scale axes arrive in 05-03.

✅ **Checkpoint:** a test chart with two marker series over $\log_{10}\lambda \in \{-3, \dots, 2\}$, a
dashed baseline at $y = 0.88$ labeled "baseline", a step series, and a legend in which nothing overlaps.

### Step 3: Linear regression

**Goal:** fit linear regression (normal equation or GD from 01-02) and report train and CV RMSE.

✅ **Checkpoint:** train RMSE ≈ 0.74–0.76 and CV RMSE ≈ 0.72–0.75. They are close to each other and both far
above the rounding floor. That's high bias relative to what you'd hope for. Write that diagnosis in `NOTES.md`.

### Step 4: Degree sweep

**Goal:** polynomial features of degree 1–4 (01-02's `polynomial_features` on the 11 raw features, then
scale), unregularized. Record the feature count, train RMSE and CV RMSE. Plot both RMSEs vs. degree
with the baseline line. The CV curve may need $\log_{10}$ RMSE on the y-axis (or a clipped y-range).

✅ **Checkpoint (roughly; seed-dependent):**

| Degree | Features | Train RMSE | CV RMSE |
| --- | --- | --- | --- |
| 1 | 11 | ≈ 0.75 | ≈ 0.72–0.75 |
| 2 | 77 | ≈ 0.69–0.71 | ≈ 0.71–0.74 |
| 3 | 363 | ≈ 0.63 | unstable: ≈ 0.8 to above 2 |
| 4 | 1364 | ≈ 0.49 | far above baseline (often several units) |

The textbook U-shape is there, with a very steep right side: degree 4 has 1,364 features for about 2,900 examples.
Solve with Cholesky only if it succeeds. At degree 4 the system may be numerically singular, so use a tiny
ridge ($\lambda = 10^{-8}$) and say so in your notes. The normal-equation solve at degree 4 ($1364^2 \times 2938$
multiply-adds for $\tilde X^\top\tilde X$) takes seconds with your `At_times`.

### Step 5: λ sweep

**Goal:** at degree 3, sweep $\lambda \in \{0, 10^{-2}, 10^{-1}, 1, 10, 100, 1000\}$ (regularized normal
equation from 01-03, intercept unpenalized). Plot train and CV RMSE vs. $\log_{10}\lambda$ (plot
$\lambda = 0$ separately or as a marker at the left edge). Choose $\lambda^\star$ by CV.

✅ **Checkpoint:** train RMSE rises monotonically with $\lambda$. CV RMSE drops from its unstable
$\lambda = 0$ value to a minimum of roughly **0.70–0.71**, around $\lambda \sim 10$ (your $\lambda^\star$ may differ by a decade),
then rises again toward the linear-model level. This is the best model of Part A so far, though only slightly
better than degree 2.

### Step 6: Learning curves

**Goal:** for $m_{\text{train}} \in \{25, 50, 100, 200, 400, 800, 1600, \text{all}\}$ (random subsets of the training
split; average 5 subsets per size for smoothness), plot train and CV RMSE for:
(a) linear regression (high bias); (b) degree 3, $\lambda = 0$ (high variance); (c) degree 3, $\lambda^\star$.

✅ **Checkpoint:** (a) the curves meet quickly at a plateau around 0.73–0.76. More data is pointless.
(b) Train error is near 0 while $m_{\text{train}} < 364$ (exact interpolation; why?) and the CV error is enormous,
then the gap narrows but is still large at full size. (c) sits in between with a small gap. Compare against your
Exercise 1 sketches.

### Step 7: L2 in `nn_basic`, and the network-size sweep

**Goal:** add an L2 penalty to `nn_basic`: $\frac{\lambda}{2m}\sum_l\lVert W^{[l]}\rVert_F^2$ with gradient
$+\frac{\lambda}{m}W^{[l]}$ (biases not penalized), and an MSE loss for linear outputs.
The MSE loss **keeps the ½**, exactly like $J_{\text{train}}$: $\frac{1}{2m}\sum_i(\hat y_i - y_i)^2$ over the
$m$ examples of a batch, so $G^{[L]} = \partial J/\partial\hat Y = (\hat Y - Y)/m$. (Without the ½ the loss and its
gradient double.) Gradient-check both. Then train regression networks (linear output, MSE loss)
of sizes 11-8-1, 11-32-1, 11-128-64-1 and 11-256-128-1 with $\lambda \in \{0, 0.01, 0.1, 1\}$
(where $m$ is the training-set size). Use mini-batch SGD with early epochs logged to choose a
fixed epoch budget, and the same budget for all runs. Plot a grid or grouped curves of CV RMSE.

✅ **Checkpoint:** the gradient check passes with $\lambda > 0$. Small networks land near the degree-2/3 models (CV ≈ 0.70–0.74).
Large unregularized networks drive train RMSE well below CV RMSE (variance). With a suitable $\lambda$, the largest
network is about as good as or slightly better than the small ones. Check whether your result supports the course's
"bigger + regularized is fine" claim. Each run takes seconds; the whole sweep takes a few minutes.
Compare the full-batch loss and gradients of a small 3-4-1 network with `checks/02-02_l2_mlp_mse_grad.txt`
(same layout as 02-01: $W$ is $n_\text{out}\times n_\text{in}$).

### Step 8: Error analysis on tabular data (optional)

**Goal:** with your best model on the CV set: (a) mean error and RMSE grouped by **true quality**; (b) RMSE grouped by
quartiles of `alcohol`, `volatile acidity` and `residual sugar`; (c) list the 20 worst CV predictions with their features.

✅ **Checkpoint:** the model **regresses toward the mean**. It over-predicts quality 3–4 wines and under-predicts 8–9
wines by a point or more on average, and its RMSE per quality class is lowest for 5–6, where most of the data is.
Write two hypotheses about what would help (more data of the rare grades? a classification framing? trees in 02-03?)
and one about what wouldn't.

### Step 9: Final test evaluation

**Goal:** pick **one** final regression model from Steps 3–7 using CV only, retrain it on train (or train + CV, your
choice; document it), and evaluate it on the test set **once**.

✅ **Checkpoint:** test RMSE is close to the CV RMSE of the chosen model (within a few hundredths), and clearly below the
baseline. If it is much worse, you probably tuned on noise. Write the number in `NOTES.md` and don't touch the test set
again in this project.

**Part B — skewed classification: "excellent" wines**

### Step 10: Accuracy is not enough

**Goal:** label $y = [\text{quality} \ge 8]$, use a stratified 60/20/20 split, and evaluate the classifier "always predict 0".

✅ **Checkpoint:** positive rate ≈ 3.7% in every split. "Always 0" has accuracy ≈ **96%**, recall 0, and undefined precision.
Make your `metrics` functions report undefined precision explicitly (an `std::optional`, or a flag), not as 0 or NaN silently.

### Step 11: Logistic regression and the default threshold

**Goal:** regularized logistic regression (01-03) on the 11 standardized features, plus a degree-2 variant. Evaluate at threshold 0.5,
with 01-03's conventions: $\hat y = 1$ iff $f \ge T$, confusion matrix rows = true class, columns = predicted class.

✅ **Checkpoint:** at 0.5 the linear model flags almost nothing: recall near 0, sometimes zero predicted positives, and
accuracy ≈ 96%, the same as the trivial classifier. The model's probabilities for real positives are mostly in the 0.05–0.3
range. A histogram of $f(\mathbf x)$ for positives vs. negatives makes this obvious; plot it.

### Step 12: Threshold sweep and PR curve

**Goal:** add to `metrics`: `precision_recall_curve(scores, labels)`, which sorts by score once and emits (threshold, precision,
recall) at every distinct score, and `average_precision`. Conventions: the thresholds are the **distinct scores in
descending order**; at threshold $t$ an example is flagged iff its score $\ge t$, so tied scores enter together;
recall is $TP/\#\text{positives}$; and $\text{AP} = \sum_k (R_k - R_{k-1})\,P_k$ with $R_0 = 0$ (a step sum, no interpolation). Plot the PR curve(s) as step curves with the positive-rate
line (the "random classifier" baseline). Plot precision, recall and F1 vs. threshold on one chart.

✅ **Checkpoint:** lowering the threshold to ≈ 0.05–0.1 raises recall to roughly 0.4–0.8, at a precision of only ≈ 0.1–0.2
for the linear model. Your best F1 is modest (well below 0.5). The PR curve lies above the positive-rate line but far below
the top-right corner. A unit test checks AP = 1 for a perfect ranking and AP ≈ positive rate for random scores
(averaged over many shuffles). Compare your curve (with ties), AP and best-F1 threshold with
`checks/02-02_pr_curve.txt`. Pick a threshold on CV and report test precision, recall and F1 once.

### Step 13: Can a better model rank better? (optional)

**Goal:** compare PR curves (on CV) for: linear logistic, degree-2 logistic with tuned $\lambda$, and an `nn_basic` network
(11-32-1 or 11-64-32-1, sigmoid output, L2) on one chart with a legend. Report AP for each.

✅ **Checkpoint:** the nonlinear models usually give a higher AP than linear logistic, but with ~36 CV positives the curves are
jagged and differences of a few AP points are within noise. Say so in your notes, and check by repeating with 3 different
split seeds.

### Step 14: Promote to `core/`

Promote: `preprocess` (3-way split, stratified 3-way split), `metrics` (`precision_recall_curve`,
`average_precision`, threshold sweep helpers, optional-precision API), `plot` (markers, reference lines,
step series), `nn_basic` (L2 penalty, MSE loss for regression heads). Keep the sweep/learning-curve programs in this folder.
Consider a small reusable `learning_curve(fit_fn, eval_fn, sizes, …)` helper; 06-01 builds the full `eval` module.

✅ **Checkpoint:** tests are green, including the L2 gradient check and the AP sanity tests.

## Experiments

1. **Red vs. white.** Repeat Steps 3–5 on red wine (1,599 rows). Which diagnosis changes, and why does a smaller dataset
   push the U-curve's minimum to a lower degree or a higher $\lambda$?
2. **Combine red and white** with an `is_red` feature. Does it help either color's CV error? This is a tiny version of "add
   more data".
3. **Classification framing.** Predict quality as a 7-class softmax problem with `nn_basic`, then compute the RMSE of the
   predicted class (or of the expected value under the softmax). Better or worse than regression?
4. **Duplicates.** Deduplicate the white wine data *before* splitting and rerun Steps 4–5. Which models' CV errors get worse,
   and why are high-variance models affected most?
5. **wdbc revisited.** On the Breast Cancer Wisconsin data from 01-03 (37% positives, not skewed), draw the PR curve and
   pick the threshold that achieves recall ≥ 0.98 for malignant. What precision does that cost? Compare with the wine curve. Why
   is the cancer problem so much easier to rank?
6. **Oversampling.** For Part B, duplicate the positive training examples 10× (never the CV/test ones) and retrain. How do the
   PR curve and the best threshold move? Is this different from just lowering the threshold?

## Common pitfalls

- **Reporting regularized cost as the error.** Use the plain error for train/CV/test comparisons.
- **Refitting the scaler on CV or test**, or fitting the polynomial scaler before splitting.
- **Peeking at the test set** during sweeps. The test set is evaluated exactly once, at the end of each part.
- **Unstratified splits on rare classes:** CV sets with very different positive counts make metrics jump around.
- **Precision when nothing is predicted positive:** silently returning 0 or NaN hides the real situation. Return "undefined".
- **PR curve from a few fixed thresholds** (0.1, 0.2, …): you miss most of the curve for skewed problems where all scores are small.
  Sweep over the sorted scores.
- **Confusing learning curves vs. iteration curves.** Learning curves vary the *number of training examples*, not epochs.

## Stretch goals

- **k-fold cross-validation** (k = 5) for the degree/λ choice. Compare the chosen model and its error bars with the single CV split.
- **ROC curve and AUC**, and a comparison with the PR curve on the skewed problem. Why does ROC look deceptively good? (06-01 adds ROC to `core/`.)
- **Bootstrap confidence intervals** for test precision/recall (resample the test set 1,000×).
- Revisit Part A after 02-03 with a gradient-boosted tree baseline and update your "baseline level of performance".

## Done when

- [ ] 60/20/20 and stratified splits are in `preprocess`. The baseline RMSE is recorded.
- [ ] Degree-sweep and λ-sweep plots (train vs. CV, with the baseline line) are in `out/`, with a written bias/variance diagnosis for each regime.
- [ ] Learning curves for a high-bias and a high-variance model match your Exercise 1 sketches (or you explained the difference).
- [ ] The NN size × λ sweep with L2 in `nn_basic` passes the gradient check. The result is discussed.
- [ ] Error-analysis tables (by true quality and by feature quartile) are in `NOTES.md` (optional Step 8).
- [ ] Part B: "always 0" accuracy, precision/recall/F1 at several thresholds, PR curves with AP, and a CV-chosen threshold evaluated once on test.
- [ ] Ethics paragraph in `NOTES.md`: one realistic harm for a model like this in a higher-stakes domain, and one mitigation.
- [ ] New functions are promoted to `core/` with tests.

## Self-check quiz

**Before you start**

1. Why must a scaler (or imputer, or encoder) be fitted on the training split only?

   <details><summary>Answer</summary>

   Held-out data has to simulate data you have never seen. Statistics computed on it leak information
   into training and make the held-out error optimistic.

   </details>

2. Write the regularized normal equation with an unpenalized intercept.

   <details><summary>Answer</summary>

   $(\tilde X^\top\tilde X + \lambda D)\boldsymbol\theta = \tilde X^\top\mathbf y$ with
   $D = \operatorname{diag}(0, 1, \dots, 1)$, from 01-03 Exercise 4.

   </details>

3. How many polynomial features of degree ≤ 3 (no constant) do 11 inputs give?

   <details><summary>Answer</summary>

   $\binom{11+3}{3} - 1 = 363$. With the intercept, that is 364 parameters, which matters for the
   learning curves.

   </details>

**After you finish**

1. Suppose expert disagreement limits any model to an RMSE of about 0.60. Your model has train RMSE
   0.74 and CV RMSE 0.75. Diagnose it and name one thing that would help and one that would not.

   <details><summary>Answer</summary>

   High bias: the training error is far above the baseline and the train/CV gap is tiny. Richer features,
   a bigger model or a smaller $\lambda$ could help. More data of the same kind would not.

   </details>

2. Why is the test error of a degree chosen by test error biased downward?

   <details><summary>Answer</summary>

   You pick the minimum of several noisy estimates, and the minimum of noisy numbers is systematically
   lower than the true value of the chosen model. The CV set absorbs that selection bias, so the test set
   stays unbiased.

   </details>

3. Predict train and CV RMSE for degree 3, $\lambda = 0$, trained on 300 examples.

   <details><summary>Answer</summary>

   Train RMSE is essentially 0, because 364 parameters can interpolate 300 points exactly. CV RMSE is
   huge, far above the baseline. That is the left end of the high-variance learning curve.

   </details>

4. A classifier finds 18 of the 36 positive wines in the CV set. Estimate the standard error of that
   recall.

   <details><summary>Answer</summary>

   $\sqrt{0.5 \cdot 0.5 / 36} \approx 0.083$. Recalls of 0.42 and 0.58 are within one standard error of
   each other, so small differences between models on this CV set are noise.

   </details>

5. Why does a random scorer have average precision about equal to the positive rate?

   <details><summary>Answer</summary>

   At every threshold, a random subset of examples is flagged, and the expected fraction of positives in
   any random subset is the positive rate. So precision hovers there along the whole curve.

   </details>

6. Predict what happens to the predicted probabilities and to the PR curve if you duplicate every
   positive training example 10 times.

   <details><summary>Answer</summary>

   The model learns an inflated prior, so all probabilities shift up and the best threshold moves up with
   them. The ranking of examples barely changes, so the PR curve and AP stay roughly the same. For a
   lightly regularized linear model, it is close to just lowering the threshold.

   </details>

7. Why do the 937 duplicate rows flatter high-variance models in particular?

   <details><summary>Answer</summary>

   A model that memorizes its training rows predicts the CV copy of a memorized wine perfectly. The CV
   error then partly measures memorization, not generalization. Low-variance models don't memorize, so
   they gain little from the leak.

   </details>

8. Why do you report the unregularized cost for train and CV, even for a model trained with $\lambda > 0$?

   <details><summary>Answer</summary>

   Models with different $\lambda$ must be compared on the same yardstick, prediction error. The penalty
   term is not an error and grows with $\lambda$, so including it would make the comparison meaningless.

   </details>

## Further reading

- Andrew Ng, *Machine Learning Specialization*, Course 2, Week 3: "Deciding what to try next", "Evaluating a model",
  "Model selection and training/cross validation/test sets", "Diagnosing bias and variance", "Regularization and bias/variance",
  "Establishing a baseline level of performance", "Learning curves", "Bias/variance and neural networks",
  "Iterative loop of ML development", "Error analysis", "Adding data", "Transfer learning", "Full cycle of a machine learning project",
  "Fairness, bias, and ethics", "Error metrics for skewed datasets", "Trading off precision and recall".
- P. Cortez, A. Cerdeira, F. Almeida, T. Matos, J. Reis, "Modeling wine preferences by data mining from physicochemical properties",
  *Decision Support Systems* 47(4), 2009 (the Wine Quality dataset).
- T. Hastie, R. Tibshirani, J. Friedman, *The Elements of Statistical Learning*, 2nd ed. (2009), Chapter 7 (model assessment and selection, bias–variance decomposition).
- J. Davis and M. Goadrich, "The Relationship Between Precision-Recall and ROC Curves", ICML 2006.
- N. V. Chawla, K. W. Bowyer, L. O. Hall, W. P. Kegelmeyer, "SMOTE: Synthetic Minority Over-sampling Technique", *JAIR* 16, 2002.
- A. Ng, *Machine Learning Yearning* (draft, 2018), chapters on dev/test sets and bias/variance.
