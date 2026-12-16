# 02-03: Decision Trees, Random Forests & Gradient Boosting

> Trees are the other workhorse of tabular ML, and they need no gradients through the model at
> all. You build a decision tree learner from entropy and information gain on the Mushroom dataset,
> extend it to continuous features and regression, and compare a regression tree with 01-02's linear
> model on California Housing. Then you grow a random forest on the Adult census data and finally an
> XGBoost-style gradient-boosting machine. You derive its leaf weights from a second-order Taylor
> expansion and make it fast with histogram binning. The last step puts logistic regression, a
> neural network, a forest and boosted trees side by side on the same data.

**Syllabus coverage:** ML2 module 4 (decision trees, entropy, information gain, one-hot features, continuous features, regression trees, tree ensembles, sampling with replacement, random forests, XGBoost, when to use trees vs. neural networks) · **Prerequisites:** 02-02 (validation discipline, `metrics`, `plot` multi-series), 02-01 (`nn_basic`, for the comparison), 01-03 (logistic regression), 01-02 (housing pipeline) · **Dataset:** Mushroom (`data/mushroom/agaricus-lepiota.data`), California Housing (`data/housing/housing.csv`), Adult (`data/adult/adult.data`, `data/adult/adult.test`) · **New in core/:** `tree` (classification & regression trees, random forest, gradient-boosted trees), `csv` (Adult quirks), `plot` (bar charts) · **Estimated time:** 7–10 evenings (20–30 h) · **Core path:** ~25 h (all steps); full: ~25 h

## What you will learn

- How a decision tree makes predictions and how it is learned greedily: choose the split with the highest
  **information gain**, recurse, stop on depth, size or gain criteria.
- **Entropy** as a measure of impurity, and why it beats "misclassification rate" as a splitting criterion.
- Splitting on one-hot categorical features (course style) and on continuous features via sorted thresholds.
- **Regression trees** with variance reduction, and their piecewise-constant predictions.
- Why single trees are high-variance, and how **bagging** (sampling with replacement) and **random feature subsets**
  make a random forest.
- **Gradient boosting:** fitting trees to what the current ensemble gets wrong. The XGBoost formulation with
  gradients and Hessians, the gain formula with $\lambda$ and $\gamma$, the leaf weight $-G/(H+\lambda)$,
  shrinkage, row/column subsampling and histogram split finding.
- When to reach for trees and when for neural networks.

## Background

### Decision trees and entropy

A decision tree routes an example from the root down through **decision nodes** (each tests one feature)
to a **leaf node** that holds a prediction. Learning picks, at each node, the feature (and threshold) whose
split makes the children **purest**. For binary labels with a fraction $p_1$ of positives at a node, the
**entropy** is

$$H(p_1) = -p_1\log_2 p_1 - (1-p_1)\log_2(1-p_1), \qquad H(0) = H(1) = 0,\; H(0.5) = 1.$$

The **information gain** of splitting a node into left/right children with fractions $w^{\text{left}}, w^{\text{right}}$
of its examples is

$$\text{IG} = H(p_1^{\text{root}}) - \big(w^{\text{left}}H(p_1^{\text{left}}) + w^{\text{right}}H(p_1^{\text{right}})\big).$$

Stop splitting when the node is pure, the maximum depth is reached, the node has too few examples, or the best gain is
below a threshold. Each criterion limits variance (overfitting), the same story as 02-02.

**Exercise 1.** A node has 800 examples, 400 positive. Split A gives children (300+/100−) and (100+/300−). Split B gives
(200+/400−) and (200+/0−). Compute both information gains. Then compute the **misclassification** count after each split
and show that it can't tell them apart.

<details><summary>Check your derivation</summary>

A: $H(0.75) \approx 0.811$ for both children, so $\text{IG}_A \approx 1 - 0.811 = 0.189$.
B: the left child has $p_1 = 1/3$, $H \approx 0.918$, weight $0.75$; the right child is pure. So $\text{IG}_B \approx 1 - 0.689 = 0.311$.
Both splits leave 200 misclassified examples, so misclassification rate ties. Entropy is strictly concave and
rewards the split that produces a pure child, which is what makes further splitting productive.

</details>

**Categorical features.** The course one-hot encodes a feature with $k$ values into $k$ binary features, so every split is binary.
**Continuous features.** Sort the node's examples by the feature and consider thresholds at midpoints between consecutive distinct
values. With running counts, all thresholds of one feature are evaluated in $O(n)$ after an $O(n\log n)$ sort.
**Regression trees.** Replace entropy by the **variance** of the targets: choose the split with the largest
**variance reduction** $\operatorname{Var}(\text{node}) - (w^{\text{left}}\operatorname{Var}^{\text{left}} + w^{\text{right}}\operatorname{Var}^{\text{right}})$.
A leaf predicts the mean of its targets. Use running sums $\sum y$, $\sum y^2$ for an $O(n)$ scan.

### Tree ensembles

A single tree is **highly sensitive to small changes in the data** (a different root split changes everything below it):
high variance. **Bagging** trains $B$ trees, each on a **bootstrap sample** (draw $m$ examples *with replacement*), and averages
their votes or probabilities. A **random forest** additionally considers only a random subset of $k \approx \sqrt n$ features at
each split. That decorrelates the trees, so averaging removes more variance. Forests need little tuning and rarely get worse with more trees.

### Gradient boosting, XGBoost-style

Boosting builds trees **sequentially**. Each new tree focuses on the examples the current ensemble gets wrong. (The course's intuition is
"deliberate practice": sample the misclassified examples more often.) The modern formulation: the ensemble's raw score is
$\hat y_i^{(t)} = \hat y_i^{(t-1)} + \eta\,f_t(\mathbf x_i)$, where $f_t$ is a tree with $T$ leaves and leaf weights $w_j$. For the next tree
you minimize

$$\text{Obj}^{(t)} = \sum_i \ell\big(y_i, \hat y_i^{(t-1)} + f_t(\mathbf x_i)\big) + \gamma T + \frac{\lambda}{2}\sum_{j=1}^T w_j^2 .$$

**Exercise 2.** (a) Expand $\ell$ to second order around $\hat y_i^{(t-1)}$ with $g_i = \partial\ell/\partial\hat y$, $h_i = \partial^2\ell/\partial\hat y^2$.
Group examples by leaf ($G_j = \sum_{i\in I_j} g_i$, $H_j = \sum_{i\in I_j} h_i$) and find the optimal $w_j$ and the optimal objective.
(b) Derive the **gain** of splitting a leaf into L and R. (c) Compute $g_i, h_i$ for the logistic loss on the raw score (log-odds)
and for squared error. Show that for squared error with $\lambda = 0$ you recover "fit a tree to the residuals".

<details><summary>Check your derivation</summary>

(a) $\text{Obj} \approx \sum_j \big[G_jw_j + \tfrac12(H_j + \lambda)w_j^2\big] + \gamma T$, so

$$w_j^\star = -\frac{G_j}{H_j + \lambda}, \qquad \text{Obj}^\star = -\frac12\sum_j\frac{G_j^2}{H_j + \lambda} + \gamma T .$$

(b) $$\text{Gain} = \frac12\left[\frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{(G_L + G_R)^2}{H_L + H_R + \lambda}\right] - \gamma .$$

Split only if Gain $> 0$.

(c) Logistic, with $p_i = \sigma(\hat y_i)$: $g_i = p_i - y_i$, $h_i = p_i(1 - p_i)$. Squared error $\frac12(\hat y - y)^2$: $g_i = \hat y_i - y_i$, $h_i = 1$,
so $w_j^\star = $ mean residual in the leaf, shrunk by $\lambda$.

</details>

Practical ingredients: start from the **base score** $\hat y^{(0)} = \log\frac{\bar y}{1-\bar y}$ (the prior log-odds); use **shrinkage**
$\eta \approx 0.05$–$0.3$; require a minimum Hessian sum per child (`min_child_weight`) so leaves aren't fit to a handful of confident
examples; **subsample rows and columns** per tree for variance reduction and speed; and find splits on **histograms**: bucket each
continuous feature once into ≤ 256 quantile bins, store `uint8` bin indices, and at each node accumulate $(G, H)$ per bin and scan the
bins instead of sorting.

### Trees vs. neural networks (the course's summary)

Trees and tree ensembles: great on **tabular (structured)** data, fast to train, small trees are interpretable, and they need almost no
feature scaling. Neural networks: work on all data types including **unstructured** data (images, audio, text), can use transfer learning,
and compose into larger systems. They are usually slower to train. You'll test the tabular half of that claim on Adult.

## The data

**Mushroom** (`data/mushroom/agaricus-lepiota.data`): 8,124 rows, no header; column 0 is the class (`e` 4,208 / `p` 3,916), followed by 22 categorical
attributes coded as single letters. Missing values (`?`) occur only in attribute 11 (stalk-root, 2,480 rows); treat `?` as its own category.
One attribute (veil-type) has a single value. One-hot encoding all attributes gives about **117 binary features**; verify your count.

**California Housing**: as in 01-02 (same split seed, same imputation). Trees don't need scaling or one-hot for ordered features, but
`ocean_proximity` still needs one-hot (or an ordinal code; try both if curious).

**Adult** (`data/adult/adult.data` 32,561 rows; `data/adult/adult.test` 16,281 rows), predicting income `>50K`. Fourteen features: 6 continuous
(age, fnlwgt, education-num, capital-gain, capital-loss, hours-per-week) and 8 categorical (workclass, education, marital-status, occupation,
relationship, race, sex, native-country). Gotchas (also in `data/README.md`):

- Fields are separated by **`", "`** (comma + space). Trim whitespace from every field.
- Missing values are **`?`** in workclass, occupation and native-country (2,399 training rows contain at least one). Treat `?` as its own category.
- `adult.test` starts with a **junk line** (`|1x3 Cross validator`), and its labels end with a **period** (`>50K.`, `<=50K.`). Both files end with an empty line.
- Positive rate ≈ **24%** (train) / ≈ 24% (test), so the majority-class baseline is ≈ 76% accuracy.
- `education` and `education-num` carry the same information. `fnlwgt` is a census sampling weight, not a person attribute. Keep it in, but see what the importance chart says.
- Hold out 20% of `adult.data` (stratified) as a **validation set** for every choice (depth, number of trees, $\eta$). Use `adult.test` only for the final table.

## Step-by-step

Answer keys for this project: `checks/02-03_*.txt` (format in checks/README.md).

**Part A — classification trees on Mushroom**

### Step 1: Load and one-hot encode

**Goal:** load Mushroom with your `csv` (`has_header = false`), one-hot encode all 22 attributes with feature names like `odor=n`,
and make a stratified 80/20 train/test split.

✅ **Checkpoint:** 8,124 rows, 4,208 edible / 3,916 poisonous, about 117 binary columns, 2,480 `stalk-root=?`.

### Step 2: Entropy, information gain, best split

**Goal:** `entropy(p)`, `information_gain(parent_counts, left_counts, right_counts)` and `best_binary_split(X, y, indices)` that
returns the feature and the gain.

✅ **Checkpoint:** unit tests reproduce Exercise 1. On the full Mushroom data, the best root split is **`odor=n`** (no odor) with IG ≈ **0.529 bits**.
As a cross-check, the multiway split on the raw `odor` attribute (9 values) has IG ≈ 0.906, and odor alone classifies ≈ 98.5% correctly.
That's why one feature dominates this dataset. Compare entropy, information gains and the best split on a small example
with `checks/02-03_entropy_info_gain.txt`.

### Step 3: Recursive tree building and printing

**Goal:** a tree stored as a `std::vector<Node>` with child indices (no pointers needed), built recursively on index lists, with
stopping criteria `max_depth`, `min_samples_split` and `min_gain`. A leaf stores class counts, so it can return a probability.
Add `print_tree` that writes an indented text view, e.g. `odor=n? yes → ... no → ...` with counts at the leaves.

```cpp
namespace ml {
struct TreeNode { int feature = -1; double threshold = 0; int left = -1, right = -1; double value = 0; int n = 0; };
struct TreeParams { int max_depth = 10; int min_samples_split = 2; double min_gain = 1e-9;
                    int max_features = 0; /* 0 = all; used by forests */ };
}
```

✅ **Checkpoint:** errors on the full dataset vs. `max_depth` (training on all rows) decrease sharply: about 920 errors at depth 1
(≈ 89% accuracy), about 100 at depth 4, a handful at depth 5, and **0** at depth 6. Your exact counts can differ slightly with
tie-breaking. On the 80/20 split, test accuracy reaches 100% (or within an example or two of it) at depth 5–6. The printed depth-3
tree is short enough to read. Ask yourself whether you'd trust it to pick mushrooms (no!).

**Part B — continuous features and regression trees**

### Step 4: Continuous thresholds

**Goal:** generalize `best_split` to continuous features: per candidate feature, sort the node's indices by value, sweep left to right
maintaining class counts (or $\sum y$, $\sum y^2$), and evaluate thresholds only between distinct consecutive values. Respect a
`min_samples_leaf`.

✅ **Checkpoint:** a brute-force test (try every threshold, recount from scratch) agrees with the sweep on random data with ties. A
1-D test with $y = [x > 0.3]$ finds a threshold between the two values that straddle 0.3. Convention: left = $x < t$,
right = $x \ge t$, and regression variances divide by the count (population variance). Compare candidate thresholds,
information gains and variance reductions (with ties) with `checks/02-03_continuous_split.txt`.

### Step 5: Regression tree on California Housing

**Goal:** variance-reduction splits, mean-valued leaves. Use the same split, imputation and one-hot as 01-02. No scaling needed. Sweep
`max_depth` ∈ {4, 6, 8, 10, 12, 16} with `min_samples_leaf` ≈ 5. Plot train and test RMSE vs. depth (in a fair setup you'd use a
validation split; say which you used). Render a prediction map: scatter of (longitude, latitude) colored by the predicted price.

✅ **Checkpoint (roughly; seed-dependent):**

| max_depth | Train RMSE | Test RMSE |
| --- | --- | --- |
| 4 | ≈ $72k | ≈ $72k |
| 8 | ≈ $57k | ≈ $62k |
| 10–12 | ≈ $44–50k | ≈ $59k |
| 16 | ≈ $37k | ≈ $60k, rising again |

A depth-10 tree beats 01-02's plain linear model (≈ $69k) and is close to 01-03's regularized polynomial model, with zero
feature engineering. The train/test gap at depth 16 is high variance. The map shows blocky, axis-aligned regions (coastal
cities, the Bay Area), which is exactly how a tree carves feature space. Building a depth-12 tree should take around a second.

**Part C — random forest on Adult**

### Step 6: Load Adult robustly

**Goal:** extend `csv` (multi-character separator `", "`, or split on `,` then trim; skip a configurable number of leading
lines; skip empty lines; strip a trailing `.` from the label). One-hot the categoricals using categories seen in **training** (unknown → all zeros);
keep the continuous ones raw.

✅ **Checkpoint:** 32,561 train and 16,281 test rows. Positive rates ≈ 24.1% and ≈ 23.6%. Both files give the same number of
one-hot columns: 102 with `?` as its own category (99 without), plus the 6 continuous columns. A test feeds the exact junk-line and trailing-period
cases into your loader.

### Step 7: A single tree on Adult

**Goal:** sweep `max_depth` on the validation split.

✅ **Checkpoint:** a fully grown tree overfits (≈ 100% train, validation accuracy around the low 80s). A depth-limited tree (around
depth 6–10) reaches about the mid-80s. The majority baseline is ≈ 76%. Write these into your comparison table.

### Step 8: Bagging and random forests

**Goal:** `RandomForest{n_trees, max_features, bootstrap, tree params}`. Each tree gets a bootstrap sample (use `rng`; each tree gets
its own seed derived from the forest seed for reproducibility) and draws `max_features` ≈ √(number of features) candidate features **per split**.
Predict by averaging leaf probabilities. Trees are independent, so optionally train them on 4–8 `std::thread`s.

✅ **Checkpoint:** plot validation accuracy vs. number of trees (1 to 200, evaluating prefix ensembles of one trained forest) for
(a) bagging only (`max_features` = all) and (b) a random forest. Both rise quickly and plateau within roughly 50–100 trees. The forest
ends at **roughly 85–86%** and is at least as good as bagging. Training 100 trees takes on the order of a minute or less,
depending on depth and threading. Record your time.

**Part D — gradient boosting**

### Step 9: Histogram binning

**Goal:** `BinnedMatrix`: for each feature, compute up to 255 bin edges from the training quantiles (binary features get 2 bins). Map every
value to a `uint8_t` bin index once. Apply the same edges to validation and test.

✅ **Checkpoint:** binary columns map to {0, 1}. `age` gets one bin per distinct age (it has fewer than 255 distinct values). `capital-gain` is mostly
zero, so check that your quantile code handles huge ties without producing empty or duplicate bins. Round-trip tests: values on either
side of an edge land in adjacent bins.

### Step 10: The XGBoost tree builder

**Goal:** a regression tree that splits on $(g_i, h_i)$ instead of labels. At each node, build per-feature histograms of $(\sum g, \sum h, \text{count})$
over bins, scan bins left to right computing the **gain** from Exercise 2, and respect `max_depth`, `min_child_weight` (minimum $H$ per child) and
$\gamma$. Leaves store $w^\star = -G/(H+\lambda)$.

✅ **Checkpoint:** (a) with squared-error $g, h$ and $\lambda = 0$, one tree's leaf values equal the mean residuals per leaf, and its splits match your
Part B regression tree on binned data. (b) On a toy set where all $g_i$ are equal, no split has positive gain. (c) Increasing $\gamma$ monotonically
reduces the number of leaves. Compare $g$, $h$, the gain of every threshold, the leaf weights and the squared-error
leaf with `checks/02-03_xgb_leaf_gain.txt`.

### Step 11: The boosting loop

**Goal:** `GradientBoostedTrees{n_rounds, eta, max_depth, lambda, gamma, min_child_weight, subsample, colsample}` with the logistic loss. Start
from the prior log-odds, and each round compute $p_i$, $g_i$, $h_i$, fit a tree on a row subsample (with a column subsample), and add
$\eta$ × tree to the scores. Log the training and validation log-loss every round and stop early when validation log-loss hasn't improved for, say, 30 rounds.

✅ **Checkpoint:** training log-loss decreases every round (it's a descent method). Validation log-loss decreases and then flattens or rises. With
$\eta = 0.1$, depth 4–6 and a few hundred rounds, validation accuracy reaches **roughly 86–87%**. With $\eta = 1$ it converges in far fewer rounds but
to a worse optimum. Plot both curves. A full run takes seconds to a minute thanks to the histograms. Compare with a slow, sorting-based version if
you're curious.

### Step 12: Compare models on Adult

**Goal:** the final table, evaluated **once** on `adult.test` with hyperparameters chosen on validation: majority baseline; logistic regression (01-03,
one-hot + standardized continuous features, tuned $\lambda$); `nn_basic` network (for example 2 hidden layers of 64 and 32 ReLU units, L2 from 02-02);
single tree; random forest; gradient boosting. Report accuracy, log-loss, F1 for `>50K` and training time.

✅ **Checkpoint (roughly):** baseline ≈ 76%; logistic regression ≈ 85%; NN ≈ 85%; single tree ≈ mid-80s; random forest ≈ 85–86%;
gradient boosting ≈ **86–87%**, the best. Expect the differences between the top models to be about a point, which is still meaningful with
16k test examples (work out the standard error of an accuracy estimate and say so in your notes).

### Step 13: Feature importance bar chart

**Goal:** add `bar_chart(labels, values)` (horizontal bars with labels, sorted) to `plot`. Compute **total gain** per feature for the boosted model
(sum of split gains where the feature is used) and plot the top 20 normalized importances. Also plot **split counts** for comparison.

✅ **Checkpoint:** the top of the gain chart is likely dominated by marital status/relationship indicators (e.g. `relationship=Husband`,
`marital-status=Married-civ-spouse`), `capital-gain`, `education-num` and `age`. Split-count importance ranks continuous features like `fnlwgt`
and `age` much higher, because they offer many thresholds. Explain in your notes why gain is usually more meaningful than counts.

### Step 14: Promote to `core/`

Promote as `tree`: decision tree (classification with entropy, regression with variance; binary/continuous splits; `print_tree`), `RandomForest`,
`BinnedMatrix`, `GradientBoostedTrees` (logistic and squared-error losses, early stopping, feature importances). Promote the `csv` extensions and
`plot::bar_chart`. Tests: entropy/IG values, brute-force vs. sweep split equality, leaf weight formula, the gain-with-$\gamma$ monotonicity test,
and a deterministic seed test (same seed → identical forest predictions).

✅ **Checkpoint:** `ctest` green. The Adult comparison program is a short `main` over `core/` components.

## Experiments

1. **Entropy vs. Gini.** Add Gini impurity $1 - \sum_k p_k^2$ as an option. Does it change the Mushroom tree or Adult accuracy?
2. **Bagging vs. random features.** On housing (regression forest; use `max_features` ≈ n/3 for regression), compare a single tree, bagging and a random forest.
   A forest should get well below the single tree's test RMSE (roughly around $50k is plausible). How close does it get to the boosted model?
3. **Out-of-bag error.** Each bootstrap sample leaves out about $(1 - 1/m)^m \approx 1/e \approx 37\%$ of the rows. Compute the OOB accuracy of your forest and compare it with the validation accuracy.
4. **Shrinkage vs. rounds.** For $\eta \in \{0.3, 0.1, 0.03\}$, plot validation log-loss vs. round on one chart (x = $\log_{10}$ round works well). Relate it to learning-rate experiments in 01-01.
5. **Robustness to scale.** Multiply `capital-gain` by 1000 or log-transform it. Which of your models change their predictions, and why are trees invariant to monotone transforms?
6. **Fairness check.** Break down the boosted model's accuracy and positive-prediction rate by `sex` and by `race` on the test set. What do you see, and what would you need to know before using such a model for any real decision (02-02's ethics discussion)?

## Common pitfalls

- **Adult parsing:** stray spaces making `" Male"` ≠ `"Male"`, the `.` on test labels turning every test label into "unknown", the junk first line parsed as a row.
- **One-hot categories fitted on test** or on train+test combined. Fit on train; unseen test categories become all zeros.
- **Threshold off-by-one:** splitting *at* a value instead of between distinct values, so equal values end up on both sides.
- **Recomputing counts from scratch for every threshold** ($O(n^2)$ per feature): your tree takes minutes instead of seconds.
- **Bootstrap without replacement** (that's a subsample, not a bootstrap), or the same seed for every tree (all trees identical).
- **Boosting on probabilities instead of log-odds:** the scores must be raw logits, with $p = \sigma(\text{score})$.
- **Forgetting the minus sign** in $w^\star = -G/(H+\lambda)$: training loss goes *up* every round.
- **Using `adult.test` for early stopping:** that's tuning on test. Use the validation split.

## Stretch goals

- **Histogram subtraction trick:** compute only the smaller child's histogram and get the sibling as parent − child. Measure the speed-up.
- **Multiclass boosting:** one tree per class per round with softmax $g, h$. Try it on Wine Quality (02-02) as a 7-class problem, or as regression,
  and update 02-02's "competing algorithm" baseline.
- **Native categorical splits:** split a categorical feature into two subsets by sorting categories by mean gradient (as LightGBM does) instead of one-hot.
- **Cost-complexity pruning** of a fully grown CART tree, with the pruning strength chosen on validation.
- **MNIST with trees:** a gradient-boosted model on 784 pixel features (binning makes it feasible). How close does it get to 02-01's MLP, and at what training time?

## Done when

- [ ] Entropy/IG tests pass. The Mushroom root split is `odor=n`. The depth sweep reaches 0 training errors by about depth 6. A printed small tree is in `NOTES.md`.
- [ ] Continuous splits match a brute-force reference.
- [ ] Regression-tree depth sweep on housing with the train/test plot and a comparison with 01-02/01-03.
- [ ] The Adult loader handles all listed quirks, with tests.
- [ ] Accuracy-vs-number-of-trees plot for bagging and random forest.
- [ ] Gradient boosting with histogram splits, early stopping and the leaf-weight/gain formulas from your derivation. Train/validation log-loss curves are in `out/`.
- [ ] The final Adult comparison table (baseline, LR, NN, tree, RF, GBT) evaluated once on the test set.
- [ ] Feature-importance bar chart (gain vs. split count) with a short interpretation.
- [ ] `tree`, the `csv` extensions and `plot::bar_chart` are promoted to `core/` with tests.

## Self-check quiz

**Before you start**

1. What is the entropy (in bits) of a fair coin, and of a coin with $P(\text{heads}) = 0.9$?

   <details><summary>Answer</summary>

   1 bit and $-0.9\log_2 0.9 - 0.1\log_2 0.1 \approx 0.469$ bits. Entropy measures how unpredictable
   the label is, which is what a split should reduce.

   </details>

2. Write the second-order Taylor expansion of $\ell(\hat y + \delta)$ around $\hat y$.

   <details><summary>Answer</summary>

   $\ell(\hat y) + g\,\delta + \tfrac12 h\,\delta^2$ with $g = \ell'(\hat y)$ and $h = \ell''(\hat y)$.
   Exercise 2 sums this over the examples in a leaf.

   </details>

3. You draw $m$ items with replacement from $m$. What is the probability that a given item is never
   drawn, for large $m$?

   <details><summary>Answer</summary>

   $(1 - 1/m)^m \to 1/e \approx 0.368$. About 37% of the rows are out-of-bag for each tree.

   </details>

**After you finish**

1. A forest has 100 trees. For about how many of them is a given training row out-of-bag, and why
   does that make OOB error a free validation estimate?

   <details><summary>Answer</summary>

   About 37. Averaging only those trees gives a prediction from models that never saw the row, so the
   OOB error estimates generalization without a separate validation split.

   </details>

2. A leaf has $G = -12$, $H = 3$ and $\lambda = 1$. What is its weight, and how much does it add to the
   log-odds with $\eta = 0.1$?

   <details><summary>Answer</summary>

   $w^\star = -G/(H + \lambda) = 12/4 = 3$, so the leaf adds $0.1 \times 3 = 0.3$ to the raw score of every
   example routed to it.

   </details>

3. Predict which models change if you multiply `capital-gain` by 1000, and which change if you
   replace it by $\log(1 + x)$.

   <details><summary>Answer</summary>

   Times 1000: none, if LR and the NN standardize their inputs, and trees only care about the order of
   values. The log transform: trees, forests and boosting are unchanged (it is monotone, so the same
   splits exist), while LR and the NN change because the feature's shape changes.

   </details>

4. Why does adding more trees to a random forest essentially never hurt, while adding more boosting
   rounds eventually does?

   <details><summary>Answer</summary>

   Forest trees are trained independently and averaged, so more trees only reduce the variance of the
   average. Each boosting round fits the remaining training error, so after the signal is used up it
   starts fitting noise, which is why boosting needs early stopping.

   </details>

5. Predict what happens with $\eta = 1$ instead of $\eta = 0.1$.

   <details><summary>Answer</summary>

   Training loss drops much faster and validation loss reaches its minimum in far fewer rounds, but the
   minimum is higher and the curve turns up sooner. Each tree is fitted to a noisy greedy estimate, and
   small steps average out those errors.

   </details>

6. Your boosted model beats the forest by one point on `adult.test` (about 87% vs. 86%). Estimate the
   standard error of each accuracy and say whether the difference is meaningful.

   <details><summary>Answer</summary>

   $\sqrt{0.87 \cdot 0.13 / 16{,}281} \approx 0.26\%$. One point is about four standard errors, and since
   both models are evaluated on the same examples, the paired comparison is even tighter. It is
   meaningful.

   </details>

7. Why is split-count importance biased toward `fnlwgt` and `age`?

   <details><summary>Answer</summary>

   Continuous features offer many thresholds, so they are picked for many small, low-gain splits deep in
   the trees. Total gain weights each split by how much it actually reduced the loss, so a few decisive
   splits on `relationship` or `capital-gain` dominate.

   </details>

## Further reading

- Andrew Ng, *Machine Learning Specialization*, Course 2, Week 4: "Decision tree model", "Learning process", "Measuring purity",
  "Choosing a split: Information Gain", "Putting it together", "Using one-hot encoding of categorical features", "Continuous valued features",
  "Regression trees", "Using multiple decision trees", "Sampling with replacement", "Random forest algorithm", "XGBoost", "When to use decision trees".
- J. R. Quinlan, "Induction of Decision Trees", *Machine Learning* 1, 1986 (ID3).
- L. Breiman, J. Friedman, R. Olshen, C. Stone, *Classification and Regression Trees* (1984) (CART).
- L. Breiman, "Bagging Predictors", *Machine Learning* 24, 1996; L. Breiman, "Random Forests", *Machine Learning* 45, 2001.
- J. H. Friedman, "Greedy Function Approximation: A Gradient Boosting Machine", *Annals of Statistics* 29(5), 2001.
- T. Chen and C. Guestrin, "XGBoost: A Scalable Tree Boosting System", KDD 2016.
- G. Ke et al., "LightGBM: A Highly Efficient Gradient Boosting Decision Tree", NeurIPS 2017 (histograms, gradient-based sampling).
- R. Kohavi, "Scaling Up the Accuracy of Naive-Bayes Classifiers: a Decision-Tree Hybrid", KDD 1996 (origin of the Adult dataset).
- T. Hastie, R. Tibshirani, J. Friedman, *The Elements of Statistical Learning*, 2nd ed. (2009), Chapters 9.2, 10 and 15.
