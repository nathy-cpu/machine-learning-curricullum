# 09-01: Support Vector Machines with SMO — a Spam Filter

> You build a support vector machine three ways: as a primal hinge-loss minimizer
> (subgradient descent and Pegasos), with the simplified SMO algorithm from Stanford's CS229
> notes, and with John Platt's full Sequential Minimal Optimization, including its
> working-set heuristics, error cache and kernel cache. You plot margins and support vectors
> on toy data until the geometry is second nature, then recreate the original course's spam
> exercise on real SMS messages: normalize text, build a vocabulary, train a linear SVM,
> read off the most "spammy" words, and compare it honestly with logistic regression and a
> Gaussian-kernel SVM.

**Syllabus coverage:** Original ML course (2011), Week 7: support vector machines (large
margin classification, kernels, SVMs in practice) · **Prerequisites:** 01-01 (`rng`,
`plot` with contours), 01-02 (`matrix`, `preprocess`, `metrics`), 01-03 (logistic
regression, decision-region plots, precision/recall), 02-02 (train/dev/test and model
selection) · **Dataset:** synthetic 2-D data, SMS Spam Collection (`data/sms_spam/`) ·
**New in core/:** `svm` (kernels, Pegasos, simplified SMO, full SMO, kernel cache) ·
**Estimated time:** ~2 weeks of evenings (25–30 h) · **Core path:** ~25 h (all steps except 9);
full: ~28 h

## What you will learn

- The SVM as the course introduced it: logistic regression with its log-loss replaced by
  hinge-shaped surrogates, and why that produces a large margin.
- The role of $C$ (inverse regularization) and how outliers affect the boundary.
- Kernels as similarity to landmarks, the Gaussian kernel, and what $\sigma$ does to bias
  and variance.
- The primal and dual problems, KKT conditions, support vectors, and why the dual makes
  kernels cheap.
- How SMO solves the dual two variables at a time, and how Platt's heuristics and caches
  make it fast.
- A realistic text-classification pipeline, and when to choose logistic regression, an SVM
  or a neural network.

## Background

### From logistic regression to the SVM cost

The course writes logistic regression's per-example cost for $z = \theta^\top x$ as
$-y\log\sigma(z) - (1-y)\log(1-\sigma(z))$ and replaces each branch with a piecewise-linear
surrogate: $\text{cost}_1(z) = \max(0, 1 - z)$ for $y = 1$ and
$\text{cost}_0(z) = \max(0, 1 + z)$ for $y = 0$ (up to a scale factor). Scaling the
objective by $1/\lambda$ and writing $C = 1/\lambda$ gives the course's SVM objective

$$\min_\theta\; C\sum_{i=1}^m\left[y^{(i)}\,\text{cost}_1(\theta^\top x^{(i)}) + (1-y^{(i)})\,\text{cost}_0(\theta^\top x^{(i)})\right] + \frac12\sum_{j=1}^n\theta_j^2 .$$

From here on use labels $y \in \{-1, +1\}$, weights $w$ and a separate, unregularized bias
$b$; both costs become the **hinge loss** $\max(0, 1 - y(w^\top x + b))$. Unlike logistic
regression, the SVM is not satisfied with $y(w^\top x + b) > 0$: it wants $\ge 1$. Points
beyond that margin cost exactly nothing.

**Exercise (derive):** for separable data and very large $C$ the problem becomes
$\min \frac12\lVert w\rVert^2$ subject to $y^{(i)}(w^\top x^{(i)} + b) \ge 1$. Show that the
distance between the two hyperplanes $w^\top x + b = \pm1$ is $2/\lVert w\rVert$, so this
maximizes the margin.

### Kernels

The course motivates kernels with **landmarks** $l^{(1)}, l^{(2)}, \dots$: new features
$f_k = \text{similarity}(x, l^{(k)})$, with the Gaussian kernel

$$K(x, l) = \exp\left(-\frac{\lVert x - l\rVert^2}{2\sigma^2}\right),$$

and every training example used as a landmark. Large $\sigma$ gives smooth features (higher
bias, lower variance), small $\sigma$ gives spiky ones (lower bias, higher variance). Large
$C$ means less regularization (lower bias, higher variance). Scale features before using a
Gaussian kernel, or one feature dominates the distance. Any valid kernel must satisfy
Mercer's condition (its Gram matrix is positive semidefinite for every set of points).

### The dual

Soft-margin primal: $\min_{w,b,\xi}\frac12\lVert w\rVert^2 + C\sum_i\xi_i$ subject to
$y^{(i)}(w^\top x^{(i)} + b) \ge 1 - \xi_i$, $\xi_i \ge 0$.

**Exercise (derive):** form the Lagrangian with multipliers $\alpha_i \ge 0$ (margin
constraints) and $\mu_i \ge 0$ ($\xi_i \ge 0$), eliminate $w$, $b$ and $\xi$, and obtain the
dual. Then write the KKT conditions that tell you, from $\alpha_i$ alone, whether example
$i$ is outside the margin, on it, or inside it/misclassified.

<details><summary>Check your derivation</summary>

Stationarity gives $w = \sum_i\alpha_i y^{(i)}x^{(i)}$, $\sum_i\alpha_i y^{(i)} = 0$ and
$\alpha_i + \mu_i = C$. Substituting:

$$\max_\alpha\; W(\alpha) = \sum_i\alpha_i - \frac12\sum_{i,j}\alpha_i\alpha_j y^{(i)}y^{(j)}K(x^{(i)}, x^{(j)})\quad\text{s.t. } 0\le\alpha_i\le C,\; \sum_i\alpha_i y^{(i)} = 0,$$

with $K(x, z) = x^\top z$ for the linear case. The decision function is
$f(x) = \sum_i\alpha_i y^{(i)}K(x^{(i)}, x) + b$. KKT (complementary slackness):

- $\alpha_i = 0 \Rightarrow y^{(i)}f(x^{(i)}) \ge 1$ (outside the margin, not a support vector),
- $0 < \alpha_i < C \Rightarrow y^{(i)}f(x^{(i)}) = 1$ (exactly on the margin),
- $\alpha_i = C \Rightarrow y^{(i)}f(x^{(i)}) \le 1$ (inside the margin or misclassified).

Examples with $\alpha_i > 0$ are the **support vectors**. Only they matter for prediction.
</details>

### SMO

The equality constraint $\sum_i\alpha_iy^{(i)} = 0$ means you cannot change one $\alpha$ alone.
SMO (Platt, 1998) changes **two** at a time, which has a closed-form solution, and repeats
until all KKT conditions hold within a tolerance.

**Exercise (derive):** fix all multipliers except $\alpha_i, \alpha_j$. Show that they move
along the line $y^{(i)}\alpha_i + y^{(j)}\alpha_j = \text{const}$ inside the box
$[0, C]^2$, derive the bounds $L, H$ for $\alpha_j$, and maximize $W$ along the line. Use
$E_k = f(x^{(k)}) - y^{(k)}$ and $\eta = 2K_{ij} - K_{ii} - K_{jj}$. Then derive the update for
$b$ that makes the KKT conditions hold for whichever multiplier ends up strictly inside
$(0, C)$.

<details><summary>Check your derivation</summary>

Bounds: if $y^{(i)} \ne y^{(j)}$: $L = \max(0, \alpha_j - \alpha_i)$,
$H = \min(C, C + \alpha_j - \alpha_i)$; otherwise $L = \max(0, \alpha_i + \alpha_j - C)$,
$H = \min(C, \alpha_i + \alpha_j)$.

Update (CS229 notation, $\eta < 0$ for a strictly positive definite pair):

$$\alpha_j \leftarrow \operatorname{clip}_{[L,H]}\!\left(\alpha_j - \frac{y^{(j)}(E_i - E_j)}{\eta}\right),\qquad \alpha_i \leftarrow \alpha_i + y^{(i)}y^{(j)}(\alpha_j^{\text{old}} - \alpha_j).$$

Bias: $b_1 = b - E_i - y^{(i)}\Delta\alpha_iK_{ii} - y^{(j)}\Delta\alpha_jK_{ij}$ and
$b_2 = b - E_j - y^{(i)}\Delta\alpha_iK_{ij} - y^{(j)}\Delta\alpha_jK_{jj}$. Use $b_1$ if
$0<\alpha_i<C$, else $b_2$ if $0<\alpha_j<C$, else their average. If $\eta \ge 0$ (duplicate
points, or a non-PSD kernel), the simplified algorithm skips the pair; Platt's full version
evaluates the objective at both ends of the segment.
</details>

### The primal, stochastically: Pegasos

For a linear kernel you can skip the dual and minimize
$\frac\lambda2\lVert w\rVert^2 + \frac1m\sum_i\max(0, 1 - y^{(i)}w^\top x^{(i)})$ by stochastic
subgradient descent with step $\eta_t = 1/(\lambda t)$ (Shalev-Shwartz et al., 2007). It
matches the $C$-form with $\lambda = 1/(Cm)$. Pegasos has no separate bias; append a constant
feature (which then gets regularized: a small, usually harmless difference) or handle $b$
separately.

### Logistic regression, SVM or neural network?

The course's rule of thumb, with $n$ features and $m$ examples:

| Situation | Suggested model |
| --- | --- |
| $n$ large relative to $m$ (e.g. $n = 10{,}000$, $m = 10$–$1{,}000$) | Logistic regression or a linear SVM |
| $n$ small (1–1,000), $m$ intermediate (10–10,000) | SVM with a Gaussian kernel |
| $n$ small, $m$ large (50,000+) | Create more features, then logistic regression or a linear SVM |

A neural network is likely to work well in all these settings but may be slower to train.
Spam is the first row: thousands of word features, a few thousand messages.

## The data

**Synthetic:** generate 2-D data with your `rng`: two separable Gaussian blobs; the same plus
one outlier; and a non-linearly separable set (a ring around a blob, or two interleaved
half-moons).

**SMS Spam Collection** (`data/sms_spam/SMSSpamCollection`): 5,574 lines,
`label<TAB>text`, label `ham` or `spam`. About 13% are spam (747 messages). Gotchas:

- **Duplicates.** The collection contains 403 exact repeats of earlier messages: 309 ham
  (stock replies such as "Sorry, I'll call later", which appears 30 times) and 94 spam
  broadcasts. If a copy lands in train and another in test, your test accuracy is
  optimistic. Deduplicate exact matches before splitting, and report how many you removed.
- **Encoding.** The text is mostly ASCII. The rest is UTF-8 (the pound sign £, common in
  spam, is the two bytes `C2 A3`), and a few hundred messages contain HTML entities such as
  `&lt;`. Inspect a few spam messages before writing your
  normalizer, and decide how to treat bytes ≥ 0x80.
- **Imbalance.** Use stratified splits: e.g. 70% train, 15% dev (choose $C$, $\sigma$,
  vocabulary threshold), 15% test (touch once). Report precision and recall for the spam
  class, not just accuracy: always predicting "ham" already gets about 87%.

## Step-by-step

### Step 1: Toy data and a plotting harness

**Goal:** see every SVM you train.

Generate the synthetic sets. Write a plotting function that draws points by class, the
decision boundary $f(x) = 0$ and the margins $f(x) = \pm1$ as contours (marching squares from
01-01, decision regions from 01-03), and circles the support vectors.

✅ **Checkpoint:** plotting a hand-chosen $w, b$ on separable blobs shows three parallel
lines and the shaded regions you expect.

### Step 2: Primal subgradient descent

**Goal:** the course's cost, minimized directly.

Implement the $C$-form primal objective and a full-batch subgradient descent for $w$, $b$
(subgradient of the hinge at its kink: pick 0). Use a decaying step size. Plot the
objective against iteration.

✅ **Checkpoint:** your margins, hinge losses, objective and subgradient match
`checks/09-01_hinge_primal.txt` (the file format is described in `checks/README.md`). On
separable blobs with large $C$ the boundary sits in the middle of the gap,
and every point satisfies $y f(x) \ge 1$ up to optimization error. The objective decreases
but is not monotone (subgradient methods aren't); plot the best-so-far value as well.

### Step 3: Pegasos

**Goal:** a fast stochastic linear SVM for later.

Implement Pegasos with mini-batches of size 1 (and optionally $k$), with the optional
projection onto the ball of radius $1/\sqrt\lambda$. Support sparse inputs from the start
(`std::vector<std::pair<int, double>>` or a CSR matrix); you need them for text.

✅ **Checkpoint:** on the toy data Pegasos (with $\lambda = 1/(Cm)$ and a constant feature)
reaches an objective within about 1% of Step 2's after a few epochs (the Pegasos-form
objective is also in `checks/09-01_hinge_primal.txt`). Plot both boundaries on
one chart.

### Step 4: The effect of C

**Goal:** the course's outlier picture.

Add a single outlier of class +1 deep inside the −1 blob. Train with
$C \in \{0.01, 0.1, 1, 10, 100, 1000\}$ and render each boundary.

✅ **Checkpoint:** small $C$ ignores the outlier and keeps a wide margin with many support
vectors; large $C$ bends the boundary towards the outlier with a narrow margin. A grid of
six plots in `out/` makes this obvious.

### Step 5: Kernels

**Goal:** `core/svm` kernel functions you trust.

Implement linear $K = x\cdot z$, polynomial $K = (x\cdot z + c_0)^d$ (`coef0` $= c_0$,
`degree` $= d$; no extra scale factor) and Gaussian
$K = \exp(-\lVert x - z\rVert^2/(2\sigma^2))$ kernels behind a small interface (parametrized by
$\sigma$, not LIBSVM's $\gamma = 1/(2\sigma^2)$). For binary or
sparse vectors use $\lVert x - z\rVert^2 = \lVert x\rVert^2 + \lVert z\rVert^2 - 2x^\top z$ with
precomputed norms.

```cpp
struct Kernel {
    enum class Type { Linear, Poly, Gaussian } type;
    double sigma = 1.0, degree = 2.0, coef0 = 1.0;
    double operator()(const SparseVec& a, double na2, const SparseVec& b, double nb2) const;
};
```

✅ **Checkpoint:** your kernel values match `checks/09-01_kernels.txt`; $K(x, x) = 1$ for the
Gaussian kernel; Gram matrices of 50 random points
are symmetric with no eigenvalue below about $-10^{-10}$ (check with your `eig` from 03-03).

### Step 6: Simplified SMO

**Goal:** the dual, solved.

Implement the simplified SMO from the CS229 notes: loop over $i$; if $\alpha_i$ violates KKT by
more than `tol`, pick $j \ne i$ at random, update the pair as derived, and stop after
`max_passes` consecutive passes with no change. Compute $E_k$ from scratch each time (slow but
simple). Write $W(\alpha)$, the primal objective with $w = \sum_i\alpha_iy^{(i)}x^{(i)}$, and a
KKT-violation counter.

✅ **Checkpoint:** a single pair update (bounds, $\eta$, new $\alpha_i, \alpha_j$, $b$) matches
`checks/09-01_smo_step.txt`. With a linear kernel on the toy data, the primal objective from
SMO matches
Step 2/3 to about 3 significant digits, and the **duality gap** (primal minus dual objective)
is small and positive. $\sum_i\alpha_iy^{(i)} = 0$ to machine precision. The support vectors
are the circled points on or inside the margins.

### Step 7: Gaussian kernel on non-linear data

**Goal:** non-linear boundaries and the bias–variance knobs.

Train on the ring/moons data with a Gaussian kernel. Choose $C$ and $\sigma$ from
$\{0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30\}^2$ by dev accuracy (as in the course's exercise).
Render boundaries for a few combinations.

✅ **Checkpoint:** tiny $\sigma$ wraps each training point in its own island (high variance);
huge $\sigma$ gives an almost linear boundary (high bias). The chosen pair gives a smooth
boundary that follows the data. Linear SVM fails here; show it.

### Step 8: Platt's full SMO

**Goal:** the real algorithm.

Restructure into Platt's `examineExample(i2)` / `takeStep(i1, i2)`:

- Outer loop alternates between a pass over **all** examples and repeated passes over the
  **non-bound** ones ($0 < \alpha < C$) until those are consistent.
- Second-choice heuristic: among non-bound examples pick $i_1$ maximizing $|E_1 - E_2|$;
  fall back to non-bound examples from a random start, then all examples from a random
  start.
- **Error cache:** keep $E_k$ for non-bound examples and update it after each step in
  $O(\#\text{non-bound})$ using the changes in $\alpha_1, \alpha_2, b$.
- Handle $\eta \ge 0$ by comparing the objective at $L$ and $H$.

✅ **Checkpoint:** same final dual objective as simplified SMO (to about $10^{-4}$ relative)
on the toy problems, with far fewer kernel evaluations. Instrument both: number of
`takeStep` calls, kernel evaluations, wall time. Tabulate them in NOTES.md.

### Step 9: Kernel cache (optional)

**Goal:** avoid recomputing kernel rows.

Add an LRU cache of kernel rows $K(x^{(i)}, \cdot)$ with a memory budget (e.g. 100–500 MB).
Count hits and misses. For a few thousand examples the full kernel matrix would fit in RAM;
build the cache anyway (with a small budget) so you understand what LIBSVM-style solvers do
at scale.

✅ **Checkpoint:** identical results with and without the cache; the hit rate is high (most
work concentrates on a small set of non-bound examples). Report the speed-up on the spam
data in Step 13.

### Step 10: Load and inspect the SMS data

**Goal:** know your data before featurizing it.

Load `SMSSpamCollection`, count classes, deduplicate, make the stratified 70/15/15 split with
a fixed seed. Print 10 random spam and 10 random ham messages.

✅ **Checkpoint:** 5,574 lines (747 spam, 13.4%) before deduplication, 5,171 after (653
spam, 12.6%); the spam fraction stays at about 12.6% in each stratified split. Always
predicting "ham" now scores 87.4%. You can name three surface features of spam
(phone numbers, prize words, currency amounts, URLs, all caps...).

### Step 11: Preprocessing and vocabulary

**Goal:** the course's email normalization, adapted to SMS.

Lowercase; replace URLs with `httpaddr`, email addresses with `emailaddr`, currency amounts
with `dollar` (or `currency`), remaining digit runs with `number`; strip punctuation; split on
whitespace. (The course also stemmed words with a Porter stemmer; that is a stretch goal.)
Build the vocabulary from the **training split only**: words appearing at least $N$ times
($N$ = 2–5; tune on dev). Map each message to a sparse binary vector.

✅ **Checkpoint:** a test on a handful of hand-written messages produces exactly the tokens you
expect. The vocabulary size is roughly 3,000 words for $N = 2$, 2,000 for $N = 3$ and 1,300
for $N = 5$ (it depends on your normalizer and split). The average message has only about
a dozen active features.

### Step 12: Linear SVM spam filter

**Goal:** the course's exercise result on new data.

Train a linear SVM (Pegasos or SMO with a linear kernel; try both) with $C$ chosen on dev.
Report on test: accuracy, precision, recall, F1 for spam, and the confusion matrix.

✅ **Checkpoint:** test accuracy roughly 98–99% (the test split has only about 100 spam
messages, so a single error moves recall by about 1%). Precision for spam is usually higher
than recall, typically 0.97–1.0 versus 0.85–0.95 (spam that looks like normal chat slips
through). Both solvers give nearly the same
test metrics.

### Step 13: Interpret and compare

**Goal:** understand the model and place it among the alternatives.

1. List the 20 words with the largest positive weights (most spam-indicative) and the 20 most
   negative. Expect tokens like call-to-action and prize words (and your `number` token) on
   the spam side, conversational words on the ham side.
2. Classify 10 messages you write yourself, including tricky ones.
3. Train your 01-03 logistic regression (L2-regularized, $\lambda$ chosen on dev) on the same
   features. Train a Gaussian-kernel SVM with full SMO, using the kernel cache if you built
   it ($C$, $\sigma$ on dev).

✅ **Checkpoint:** a table (accuracy, precision, recall, F1, training time) for linear SVM,
logistic regression and Gaussian SVM. On this high-dimensional sparse problem the three are
typically close, and the Gaussian kernel does not buy much over linear: exactly the
course's first-row advice. Note the training times.

## Experiments

Answer in NOTES.md.

1. **Support vector count.** How does the number of support vectors change with $C$ on the
   toy data and on spam? Why does it matter for prediction speed with a kernel?
2. **Learning curves.** Train the linear SVM on 10%, 25%, 50%, 100% of the training split.
   Plot train and dev F1 (02-02 style). Is the spam filter bias- or variance-limited? Would
   more data help?
3. **Vocabulary threshold.** Plot dev F1 against $N$ (and vocabulary size).
4. **Threshold moving.** Instead of $f(x) > 0$, sweep a threshold on $f(x)$ and draw the
   precision–recall curve. Where would you operate a real spam filter, and why is a false
   positive (ham marked spam) worse than a false negative?
5. **Duplicates.** Re-run without deduplication. How much does the test accuracy change?
6. **Solver comparison.** On spam with a linear kernel: Pegasos vs simplified SMO vs full SMO.
   Compare objective value reached, wall time and kernel evaluations.

## Common pitfalls

- **Labels in {0, 1}** passed into formulas written for {−1, +1}.
- **Forgetting $b$** in $E_k$ or in predictions, or regularizing it unintentionally.
- **Not scaling features** before a Gaussian kernel (binary text features are fine as they
  are).
- **Stale error cache.** Every `takeStep` changes $f$ for all examples; update or invalidate.
- **Tolerances.** KKT tolerance around $10^{-3}$ is standard; a too-tight tolerance makes SMO
  run forever on noisy data; a too-loose one stops early.
- **Vocabulary from all data.** Building it on train + test leaks information.
- **Reporting only accuracy** on 13% positive data.

## Stretch goals

- **Porter stemmer** (Porter, 1980) as in the course's exercise; measure its effect on
  vocabulary size and F1.
- **Multi-class SVM** (one-vs-rest) on MNIST with PCA-50 features from 03-03, compared with
  your 02-01 network.
- **Platt scaling:** fit a sigmoid to $f(x)$ on dev to get probabilities.
- **TF-IDF features** instead of binary ones.
- **Second-order working-set selection** (Fan, Chen & Lin, 2005, as in LIBSVM) and compare the
  number of iterations with Platt's heuristic.
- **Shrinking:** temporarily remove examples that are bound and stable from the working set.

## Done when

- [ ] Toy plots: margins and support vectors, the $C$ sweep with an outlier, Gaussian-kernel
      boundaries for several $(C, \sigma)$.
- [ ] Subgradient, Pegasos, simplified SMO and full SMO agree on objectives (with a
      duality-gap check).
- [ ] Full SMO uses an error cache (and, optional Step 9, an LRU kernel cache), with
      instrumentation numbers.
- [ ] SMS pipeline: deduplication, stratified split, normalization tests, vocabulary from
      train only.
- [ ] Test table for linear SVM, logistic regression and Gaussian SVM with precision/recall.
- [ ] Top spam/ham words listed.
- [ ] NOTES.md answers all experiment questions.

**Promote to `core/`:** `svm` (kernels, `SparseVec`, Pegasos, simplified and full SMO,
kernel cache, decision function, support-vector extraction) and the text normalizer and
vocabulary builder (keep them small; `text` proper arrives in 08-01, so if you already have
it, add the normalizer there).

## Self-check quiz

**Before you start**

1. What is the distance from a point $x_0$ to the hyperplane $w^\top x + b = 0$?
   <details><summary>Answer</summary>

   $|w^\top x_0 + b|/\lVert w\rVert$. Applied to the two hyperplanes $w^\top x + b = \pm1$ it gives the margin width $2/\lVert w\rVert$.
   </details>

2. For $\min f(x)$ subject to $g(x) \le 0$, what do the KKT conditions say about the multiplier $\alpha$ when the constraint is not active ($g(x) < 0$)?
   <details><summary>Answer</summary>

   Complementary slackness $\alpha\,g(x) = 0$ forces $\alpha = 0$. Only active constraints can have nonzero multipliers, which is why only points on or inside the margin are support vectors.
   </details>

3. In your 01-03 logistic regression, what does increasing $\lambda$ do to bias and variance, and how does that map to the SVM's $C$?
   <details><summary>Answer</summary>

   Larger $\lambda$ means stronger regularization: higher bias, lower variance. $C$ plays the role of $1/\lambda$, so large $C$ means low bias and high variance.
   </details>

**After you finish**

1. A training point has $y f(x) = 3$. What is its hinge loss and its $\alpha$, and does moving it slightly change the solution?
   <details><summary>Answer</summary>

   Hinge loss 0 and $\alpha = 0$: it is outside the margin and not a support vector. Moving it a little (staying outside the margin) changes nothing, unlike logistic regression, where every point contributes.
   </details>

2. Predict what happens to the boundary and the number of support vectors on the outlier data as $C$ goes from 0.01 to 1000.
   <details><summary>Answer</summary>

   At small $C$ the margin is wide, the outlier is simply paid for, and many points sit inside the margin as support vectors. As $C$ grows the boundary bends towards the outlier, the margin narrows and the support-vector count drops to a few points near the boundary.
   </details>

3. Why can SMO not update a single $\alpha_i$ on its own?
   <details><summary>Answer</summary>

   The constraint $\sum_i\alpha_iy^{(i)} = 0$ would be violated by changing one multiplier. Two multipliers can move together along $y^{(i)}\alpha_i + y^{(j)}\alpha_j = \text{const}$, which has a closed-form optimum.
   </details>

4. Estimate the memory for the full Gaussian kernel matrix on 3,600 training messages, and for 100,000 messages.
   <details><summary>Answer</summary>

   $3600^2 \times 8$ bytes ≈ 100 MB, which fits easily. $100{,}000^2 \times 8$ bytes = 80 GB, which does not, hence kernel caches and working-set heuristics.
   </details>

5. With $\sigma$ tiny (e.g. 0.01 on scaled 2-D data), what do training and dev accuracy look like, and why?
   <details><summary>Answer</summary>

   Training accuracy near 100% and poor dev accuracy. Each kernel is a narrow bump, so the decision function is a sum of islands around training points (high variance), and a new point far from all of them gets $f(x) \approx b$.
   </details>

6. You build the vocabulary on train + test. Predict the effect on reported test F1 and explain why it is wrong.
   <details><summary>Answer</summary>

   Test F1 goes up a little: words that occur only in test messages get features, and the frequency threshold uses test counts. A real filter never sees future messages, so the number is optimistic.
   </details>

7. Why does a Gaussian kernel usually add little over a linear SVM for spam?
   <details><summary>Answer</summary>

   With thousands of sparse word features and a few thousand messages the classes are already nearly linearly separable ($n$ large relative to $m$, the course's first row). Extra flexibility mainly adds variance and training time.
   </details>

## Further reading

- Original Stanford/Coursera Machine Learning course (2011), Week 7: *Support Vector
  Machines*, and programming exercise 6 (spam classification).
- A. Ng, *CS229 Lecture Notes*, part on support vector machines, and the CS229 handout
  "The Simplified SMO Algorithm".
- J. Platt, "Sequential Minimal Optimization: A Fast Algorithm for Training Support Vector
  Machines", Microsoft Research Technical Report MSR-TR-98-14, 1998.
- C. Cortes and V. Vapnik, "Support-Vector Networks", *Machine Learning*, 1995.
- S. Shalev-Shwartz, Y. Singer and N. Srebro, "Pegasos: Primal Estimated sub-GrAdient SOlver
  for SVM", ICML 2007.
- R.-E. Fan, P.-H. Chen and C.-J. Lin, "Working Set Selection Using Second Order Information
  for Training Support Vector Machines", *JMLR*, 2005.
- T. Almeida, J. M. Gómez Hidalgo and A. Yamakami, "Contributions to the Study of SMS Spam
  Filtering: New Collection and Results", ACM DocEng 2011 (the dataset).
- M. Porter, "An algorithm for suffix stripping", *Program*, 1980.
