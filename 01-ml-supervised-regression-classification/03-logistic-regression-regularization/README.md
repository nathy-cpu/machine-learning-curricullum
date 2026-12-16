# 01-03: Logistic Regression & Regularization

> From predicting numbers to predicting classes. In Part A you build logistic regression for
> tumor diagnosis on the Breast Cancer Wisconsin dataset. You see why squared error is the
> wrong cost, derive the log-loss gradient, make the loss numerically stable and draw a
> linear decision boundary. In Part B you generate a 2-D dataset that no straight line can
> separate, give the model 27 polynomial features and watch it overfit. Then you tame it
> with L2 regularization, and render overfit, good and underfit decision regions side by
> side. You finish by regularizing 01-02's unstable polynomial housing model.

**Syllabus coverage:** ML1 module 3 (logistic regression, decision boundaries, overfitting, regularization) · **Prerequisites:** 01-02 (`matrix`, `preprocess`, `metrics`), 01-01 (`plot` incl. marching squares, `rng`) · **Dataset:** Breast Cancer Wisconsin Diagnostic (`data/wdbc/wdbc.data`); a synthetic 2-D nonlinear dataset you generate; California Housing again for regularized linear regression · **New in core/:** `metrics` (accuracy, log-loss, precision/recall/F1, confusion matrix), `plot` (filled decision regions), `preprocess` (stratified split) · **Estimated time:** 4–5 evenings (10–15 h) · **Core path:** ~12 h (all steps except 3); full: ~12.5 h

## What you will learn

- Binary classification vocabulary: positive/negative class, the predicted probability
  $f(\mathbf x) = P(y = 1 \mid \mathbf x)$, threshold, decision boundary.
- Why linear regression + threshold is a poor classifier, and why squared error is a bad cost for
  logistic regression (non-convex).
- The logistic (log-)loss: its derivation from maximum likelihood, its gradient, and a
  numerically stable implementation.
- Classification metrics beyond accuracy: confusion matrix, precision, recall, F1.
- Overfitting vs. underfitting (high variance vs. high bias) and the three remedies from the
  course: more data, fewer features, regularization.
- L2-regularized linear and logistic regression: cost, gradient, the "weight decay" reading, the
  regularized normal equation, and why $b$ is not regularized.

## Background

### Logistic regression

The model squashes a linear score through the **sigmoid**
$g(z) = \frac{1}{1 + e^{-z}}$:

$$f_{\mathbf w,b}(\mathbf x) = g(\mathbf w\cdot\mathbf x + b) \in (0, 1).$$

You read $f$ as the estimated probability that $y = 1$. To predict a class, threshold it: $\hat y = 1$ iff
$f \ge 0.5$, which is the same as $z = \mathbf w\cdot\mathbf x + b \ge 0$. So the **decision boundary**
$\mathbf w\cdot\mathbf x + b = 0$ is a hyperplane in feature space: a straight line in 2-D.
With polynomial features, the boundary is linear in the *features* but curved in the original inputs.

Why not just fit linear regression to 0/1 labels and threshold at 0.5? Because a single
far-away example tilts the line and moves the threshold point, even though it is easy to
classify. The outputs also aren't probabilities.

### The cost function

**Exercise 1 (why not squared error?).** For a 1-feature dataset, for example $x = (-2,-1,1,2)$,
$y = (0, 0, 1, 1)$ plus one mislabeled point, plot
$J_{\text{sq}}(w) = \frac{1}{2m}\sum_i (g(wx^{(i)}) - y^{(i)})^2$ for $w \in [-10, 10]$ with $b = 0$.
Find flat plateaus and verify that it is not convex. Then derive the logistic loss as the negative
log-likelihood of a Bernoulli model with $P(y = 1 \mid \mathbf x) = f(\mathbf x)$.

<details><summary>Check your derivation</summary>

Per-example loss and cost:

$$L(f, y) = -y\log f - (1-y)\log(1-f), \qquad J(\mathbf w,b) = \frac1m\sum_{i=1}^m L\big(f_{\mathbf w,b}(\mathbf x^{(i)}), y^{(i)}\big).$$

The likelihood of one label is $f^{y}(1-f)^{1-y}$. Take $-\log$ and average. $J$ is convex in
$(\mathbf w, b)$: its Hessian is $\frac1m\tilde X^\top S\tilde X$ with $S = \operatorname{diag}(f_i(1-f_i)) \succeq 0$.

</details>

**Exercise 2.** Using $g'(z) = g(z)(1 - g(z))$, derive $\partial J/\partial w_j$ and $\partial J/\partial b$.

<details><summary>Check your derivation</summary>

$$\frac{\partial J}{\partial w_j} = \frac1m\sum_i \big(f(\mathbf x^{(i)}) - y^{(i)}\big)x^{(i)}_j, \qquad
\frac{\partial J}{\partial b} = \frac1m\sum_i \big(f(\mathbf x^{(i)}) - y^{(i)}\big),$$

or $\nabla_{\mathbf w}J = \frac1m X^\top(\mathbf f - \mathbf y)$. This is **the same form as linear regression**,
only $f$ differs. The $g'$ factor cancels exactly. You will see the same cancellation again
for softmax + cross-entropy in 02-01.

</details>

### Numerical stability

Computing `log(sigmoid(z))` naively fails: for $z = -800$, $g(z)$ underflows to 0 and $\log 0 = -\infty$.
For large positive $z$, $1 - g(z)$ rounds to 0. Write the loss in terms of the **logit** $z$ instead:

$$L(z, y) = \log(1 + e^{z}) - yz = \max(z, 0) - yz + \log\!\left(1 + e^{-|z|}\right),$$

and use `std::log1p`. Also compute the sigmoid itself in a branch-stable way
(for $z < 0$ use $e^{z}/(1+e^{z})$). The simpler fallback of clamping $f$ to $[\varepsilon, 1-\varepsilon]$
works too, but it hides how wrong a prediction was. Prefer the logit form.

**Exercise 3.** Verify the identity above. Show that $\log(1+e^{z}) - yz$ equals the Bernoulli
loss for $y \in \{0,1\}$.

### Overfitting, underfitting and regularization

A model **underfits** (has **high bias**) when it is too simple to capture the pattern: the training error
is high. It **overfits** (has **high variance**) when it fits the noise of this particular
training set: training error is low, but it **generalizes** poorly to new examples. A degree-6
polynomial boundary through 100 noisy points is the classic picture. The course's remedies:
(1) collect more data, (2) use fewer features (feature selection), (3) **regularize**, meaning keep all
features but shrink their weights.

L2-regularized cost (same form for linear and logistic regression):

$$J(\mathbf w,b) = \underbrace{\frac1m\sum_i L^{(i)}}_{\text{or }\frac1{2m}\sum(f-y)^2} + \frac{\lambda}{2m}\sum_{j=1}^n w_j^2 .$$

$b$ is **not** regularized. Shrinking it would bias predictions toward 0 without making the
function any smoother. In practice it makes almost no difference, but follow the convention.

**Exercise 4.** Derive the regularized gradient, and rewrite the GD update to show that each step
first multiplies $w_j$ by a factor slightly less than 1 ("weight decay"). Then derive the
**regularized normal equation** for linear regression.

<details><summary>Check your derivation</summary>

$$\frac{\partial J}{\partial w_j} = \frac1m\sum_i (f^{(i)} - y^{(i)})x^{(i)}_j + \frac{\lambda}{m}w_j, \qquad
w_j \leftarrow w_j\Big(1 - \alpha\frac{\lambda}{m}\Big) - \alpha\frac1m\sum_i(f^{(i)}-y^{(i)})x^{(i)}_j .$$

For linear regression with $\tilde X = [\mathbf 1\;X]$:

$$\big(\tilde X^\top\tilde X + \lambda D\big)\boldsymbol\theta = \tilde X^\top\mathbf y, \qquad D = \operatorname{diag}(0, 1, \dots, 1).$$

For $\lambda > 0$, $\tilde X^\top\tilde X + \lambda D$ is positive definite whenever the
intercept column is non-zero, even if the features are collinear. So regularization also cures
the singular systems you met in 01-02.

</details>

## The data

**Part A — `data/wdbc/wdbc.data`.** 569 rows, **no header**, comma-separated: `id`, `diagnosis`
(`M` = malignant, `B` = benign), then 30 real features. These are 10 cell-nucleus measurements
(radius, texture, perimeter, area, smoothness, compactness, concavity, concave points,
symmetry, fractal dimension), each given as mean (columns 3–12 counting from 1), standard error (13–22) and
"worst" (23–32). Class balance: 357 B / 212 M (37% malignant). Use **malignant = positive
class (y = 1)**, since that's the case you must not miss. Drop the `id` column (why is it dangerous
to keep it?). Features span very different scales (area in the hundreds to thousands, smoothness
around 0.1), so standardize on train.

Split 80/20 **stratified** by class (shuffle each class separately, then take 80% of each), with
a fixed seed. The test set has only ~114 examples, so one example is ~0.9% accuracy. Small
differences between runs are noise.

**Part B — synthetic.** You generate it (Step 9). Because you control the generator,
you can also draw an independent, large **validation set** from the same distribution. That
is a luxury you rarely have with real data.

## Step-by-step

Answer keys for this project: `checks/01-03_*.txt` (format in checks/README.md).

**Part A — logistic regression on tumors**

### Step 1: Load wdbc and split

**Goal:** extend `csv` with a `has_header = false` option (column names `c0, c1, …`), load the
file, build $X$ (569×30) and $\mathbf y$, and add `stratified_split` to `preprocess`.

✅ **Checkpoint:** 357 benign, 212 malignant. Your train and test sets each have about 37%
positives (±1%). A test checks that the stratified split is a partition of all indices.

### Step 2: Sigmoid and stable log-loss

**Goal:** `sigmoid(z)` and `log_loss_from_logit(z, y)` as in the Background.

✅ **Checkpoint:** tests: `sigmoid(0) == 0.5`; `sigmoid(±800)` is finite and in $[0,1]$;
`log_loss_from_logit(1000, 0)` ≈ 1000 and `log_loss_from_logit(-1000, 0)` ≈ 0 (not NaN or inf).
Both agree with the naive formula to $10^{-12}$ for $|z| < 20$.

### Step 3: See the non-convexity (optional)

**Goal:** Exercise 1 in code: line-plot $J_{\text{sq}}(w)$ and $J_{\text{log}}(w)$ on the toy 1-D
dataset (two series, one chart, or two charts if the scales differ wildly).

✅ **Checkpoint:** the squared-error curve has flat plateaus at large $|w|$ where the gradient almost
vanishes, and an inflection that breaks convexity. The log-loss curve is a single smooth valley.

### Step 4: Cost, gradient, gradient check

**Goal:** vectorized `cost` and `gradient` for logistic regression, written in terms of the logits $X\mathbf w + b$.

✅ **Checkpoint:** central differences agree to about $10^{-7}$ relative error on a random 20×5
problem, including points with large $|z|$ (scale the weights up to test the stable path).
Compare the per-example losses, $J$ and the gradient with `checks/01-03_logistic_cost_grad.txt`
(it also covers Step 2's extreme logits and Step 11's $\lambda$).

### Step 5: Two features and a visible decision boundary

**Goal:** train on **mean radius** and **mean texture** only (standardized). Plot the training points
(two colors/markers) and the line $w_1x_1 + w_2x_2 + b = 0$, converted back to raw units with
01-02's unscaling formula. Also plot $J$ vs. iteration.

✅ **Checkpoint:** $J$ decreases monotonically and flattens out (the minimum is well above 0,
because the classes overlap). The boundary runs diagonally between the clusters (large radius
→ malignant). Test accuracy is **roughly 85–90%**, and the overlap region is visibly mixed.

### Step 6: All 30 features

**Goal:** train on all standardized features with plain GD (λ = 0 for now) and evaluate.

✅ **Checkpoint:** train accuracy roughly 98–99%. Test accuracy **roughly 95–98%**, varying with
the seed. Some splits give 100%; don't read much into that with 114 examples. Training takes
well under a second.

### Step 7: Classification metrics

**Goal:** add to `metrics`: `accuracy`, `log_loss` (from probabilities, with clamping), a 2×2
`confusion_matrix`, and `precision`, `recall`, `f1` (return 0 and/or a flag when undefined).
Print the confusion matrix with labels. Conventions used everywhere from here on: the predicted
class is $\hat y = 1$ iff $f \ge T$ for threshold $T$ (note the $\ge$), and the confusion matrix has
**rows = true class, columns = predicted class**, so the 2×2 case is
$\begin{pmatrix} TN & FP \\ FN & TP\end{pmatrix}$.

$$\text{precision} = \frac{TP}{TP + FP}, \qquad \text{recall} = \frac{TP}{TP + FN}, \qquad F_1 = \frac{2PR}{P + R}.$$

✅ **Checkpoint:** hand-computed tests pass. On the wdbc test set you see a handful of errors
in total. Note how many are **false negatives** (malignant called benign). Lower the threshold to 0.3
and observe that FN goes down while FP goes up. 02-02 makes this a full precision–recall curve.
Compare your metrics at $T = 0.5$ and $T = 0.3$ with `checks/01-03_classification_metrics.txt`.

**Part B — nonlinear boundaries, overfitting, regularization**

### Step 8: Filled decision regions in `plot`

**Goal:** `decision_regions(predict_proba, x_range, y_range, resolution)`. Shade every
pixel of the plot area by the predicted class, with a light tint, or by the probability with a two-color ramp.
Draw the $p = 0.5$ boundary with your marching-squares contour on a probability grid, then
overlay the data scatter.

✅ **Checkpoint:** on Part A's two-feature model, the boundary drawn by marching squares
coincides with the analytic line from Step 5, and the shaded halves match the predictions
at every training point you check.

### Step 9: Generate a nonlinear dataset

**Goal:** a "microchip QA"-like 2-D dataset with your `rng`. One suggestion (vary it freely):
sample $\mathbf x \sim U([-1, 1]^2)$; label $y = 1$ if $r < 0.6 + 0.1\sin(3\theta)$ (polar
coordinates), else 0; then **flip 10% of labels** at random. Generate $m = 120$ training points
and $5000$ validation points with different seeds.

✅ **Checkpoint:** the scatter shows a wobbly blob of positives with noisy points on both sides.
About a third of the points are positive (29% before the label flips, 33% after), so always
predicting 0 scores about 67% for this generator. Train Part A's linear model on the raw $(x_1, x_2)$ and draw its boundary. It
barely beats that majority-class rate, which is underfitting.

### Step 10: Polynomial feature map

**Goal:** apply 01-02's `polynomial_features` to $(x_1, x_2)$ with degree 6. That gives
$\binom{8}{2} - 1 = 27$ monomials ($x_1, x_2, x_1^2, x_1x_2, \ldots, x_2^6$), or 28 including the
constant term, as in the course. Standardize them on train. Without scaling, GD on $x^6$
terms is slow, as you saw in 01-02.

✅ **Checkpoint:** 27 columns. A unit test checks a few monomial values at $(x_1,x_2) = (2, 3)$
*before* scaling, for example the $x_1^2x_2^4$ column = 324. The column order is 01-02's
(degree by degree, lexicographic within a degree), which for two inputs is the course's order.
Compare with `checks/01-03_poly_map_deg6.txt`.

### Step 11: Regularized logistic regression

**Goal:** add $\lambda$ to `cost` and `gradient` (not on $b$). Gradient-check with $\lambda = 1$.
Add a stopping rule (gradient norm $< 10^{-6}$, or a max iteration count).

✅ **Checkpoint:** gradient check passes with $\lambda > 0$. A check confirms that the $b$
component of the gradient is unchanged by $\lambda$. For $\lambda = 0$, $J$ keeps creeping down
for a very long time and $\lVert\mathbf w\rVert$ keeps growing. That is the signature of a model
trying to fit noise. For $\lambda = 1$, it converges within a few thousand iterations.
Compare the regularized cost and gradient with `checks/01-03_logistic_cost_grad.txt`.

### Step 12: The λ sweep

**Goal:** train with $\lambda \in \{0, 0.01, 1, 100\}$ (give $\lambda = 0$ a large iteration budget, such
as $10^5$; each iteration on 120×27 takes microseconds). For each, render decision regions + boundary
+ training points, and record train accuracy, validation accuracy and $\lVert\mathbf w\rVert$.

✅ **Checkpoint (qualitative; exact numbers depend on your generator):**

| λ | Boundary | Train acc. | Validation acc. |
| --- | --- | --- | --- |
| 0 | wiggly, small islands around individual noisy points | highest | noticeably below train |
| 0.01 | still too wiggly | high | slightly better |
| 1 | smooth closed curve close to the true wobbly circle | lower | best, near the ceiling the 10% label noise allows |
| 100 | nearly a blob or no boundary at all; predicts mostly the majority class | low | low |

The best validation accuracy can't exceed about 90%, because 10% of labels are flipped.
Explain why in `NOTES.md`. Combine the four images into one figure (2×2 canvas) for your notes.

### Step 13: Regularized linear regression on polynomial housing

**Goal:** revisit 01-02's unstable **log-counts + degree-3** model (164 polynomial features
+ 4 one-hot). Solve the regularized normal equation with $\lambda \in \{0, 1, 10, 100\}$ (on
standardized features, $D_{00} = 0$). Verify one $\lambda$ with regularized GD.

✅ **Checkpoint (roughly; seed-dependent):** at $\lambda = 0$, the test RMSE is unstable across seeds
(fine on some, $90k+ on others). At $\lambda \approx 1$–$10$, the test RMSE settles around **$57–62k** on every
seed, typically 1–3k dollars better than 01-02's best (log + degree 2) model on the same seed. At $\lambda = 100$, the train error rises (toward
underfitting) and the test error is slightly worse again. Training RMSE rises monotonically with
$\lambda$. Regularized GD matches the regularized normal equation to $10^{-6}$. Note that you
picked $\lambda$ by looking at the test set. 02-02 does it properly with a cross-validation set.
Compare your regularized normal-equation solver (including the singular $\lambda = 0$ case) with
`checks/01-03_ridge_normal_equation.txt`.

### Step 14: Promote to `core/`

Promote: `metrics` (accuracy, log-loss, precision, recall, F1, confusion matrix), `plot`
(`decision_regions`, multi-panel composition if you made one), `preprocess`
(`stratified_split`), `csv` (`has_header` option). Consider a small `logistic.hpp` with
`sigmoid` and the stable loss. 02-01 needs the same numerics for its output layer.

✅ **Checkpoint:** `ctest` is green. The Part B program is short because it only wires core
pieces together.

## Experiments

1. **Linear regression as a classifier.** On the two-feature wdbc problem, fit linear regression to
   0/1 labels and threshold at 0.5. Compare the boundary and accuracy with logistic regression. Then
   add 20 synthetic "very obviously malignant" points far to the right and refit both. Which boundary moves?
2. **More data vs. regularization.** Repeat Step 12 at $\lambda = 0$ with $m = 1000$ training points.
   How does the overfit boundary change? Relate it to the course's first remedy for overfitting.
3. **Degree vs. λ.** For $\lambda = 1$, compare degree 2, 6 and 10 boundaries. Which knob,
   degree or $\lambda$, is easier to tune, and why?
4. **Regularization on wdbc.** Sweep $\lambda \in \{0, 0.1, 1, 10, 100\}$ on all 30 features. Does it help
   the test accuracy measurably given 114 test examples? What happens to the weight magnitudes of the
   strongly correlated radius/perimeter/area features?
5. **Threshold.** For a screening test, would you rather have high precision or high recall for
   "malignant"? Pick a threshold and justify it.

## Common pitfalls

- **Computing `log(sigmoid(z))` naively:** NaN losses on well-separated data.
- **Regularizing $b$**, or adding $\lambda w_j/m$ to the bias gradient.
- **Scaling with statistics from the validation/test set**, or forgetting to apply the train-set scaler to the
  decision-region grid points before predicting. The boundary is then drawn in the wrong place.
- **Mixing up rows and columns** in the polynomial map, so features of different points get multiplied together.
- **Too few iterations at λ = 0:** the boundary looks "nicely regularized" only because GD stopped
  early. Early stopping acts like a regularizer, which is a real effect but a confusing one here.
- **Positive-class confusion:** precision/recall depend on which class is "positive". Fix
  malignant = 1 everywhere.

## Stretch goals

- **Newton's method** (IRLS) for logistic regression using the Hessian from Exercise 1 and your Cholesky
  solver. It converges in about 10 iterations. Compare with GD.
- **L1 regularization** via subgradient or proximal (soft-threshold) updates on wdbc. How many
  weights become exactly zero?
- Plot validation accuracy vs. $\log_{10}\lambda$ for 20 values of $\lambda$ in Part B. You
  have just reinvented the regularization curve of 02-02.
- **One-vs-rest** multiclass logistic regression on a 3-class synthetic dataset, with a 3-color region plot.

## Done when

- [ ] The stable log-loss and the logistic gradient pass tests and a gradient check (with and without λ).
- [ ] wdbc: the two-feature boundary plot and the 30-feature model with test accuracy in the roughly 95–98% range, plus a confusion matrix, precision, recall and F1.
- [ ] Part B: a 2×2 figure of decision regions for λ ∈ {0, 0.01, 1, 100} plus a table of train/validation accuracy.
- [ ] Regularized normal equation and GD agree. The housing λ table is in `NOTES.md`.
- [ ] Non-convexity plot of squared error with a sigmoid (optional Step 3).
- [ ] New `metrics`, `plot` and `preprocess` functions are promoted to `core/` with tests.

## Self-check quiz

**Before you start**

1. What is the derivative of the sigmoid $g(z) = 1/(1 + e^{-z})$, written in terms of $g$?

   <details><summary>Answer</summary>

   $g'(z) = g(z)\,(1 - g(z))$. It peaks at $0.25$ for $z = 0$ and vanishes for large $|z|$.

   </details>

2. A coin lands heads with probability $p$. What is the likelihood of one observation $y \in \{0, 1\}$,
   written as a single expression?

   <details><summary>Answer</summary>

   $p^{y}(1-p)^{1-y}$. Its negative log is the logistic loss of this project.

   </details>

3. $A$ is symmetric positive semidefinite. Is $A + \lambda I$ positive definite for $\lambda > 0$? Why?

   <details><summary>Answer</summary>

   Yes. Every eigenvalue shifts up by $\lambda$, so the smallest is at least $\lambda > 0$. Ridge
   regression relies on the same fact.

   </details>

**After you finish**

1. Estimate the log-loss of one benign example ($y = 0$) predicted as $p = 0.999$ malignant, and of
   one predicted as $p = 0.6$.

   <details><summary>Answer</summary>

   $-\ln(0.001) \approx 6.9$ versus $-\ln(0.4) \approx 0.92$. A single confident mistake costs as
   much as several mild ones, which is why log-loss punishes overconfidence.

   </details>

2. Predict what happens when you run unregularized logistic regression on perfectly linearly
   separable data.

   <details><summary>Answer</summary>

   No finite minimizer exists. $\lVert\mathbf w\rVert$ grows without bound, the loss creeps toward 0, and
   GD never converges. Regularization (or early stopping) gives a finite, well-defined answer.

   </details>

3. Why does the logistic-regression gradient have exactly the same form,
   $\frac1m X^\top(\mathbf f - \mathbf y)$, as linear regression's?

   <details><summary>Answer</summary>

   The derivative of the log-loss with respect to $f$ is $\frac{f - y}{f(1-f)}$, and $g'(z) = f(1-f)$
   cancels the denominator exactly. Softmax with cross-entropy has the same cancellation (02-01).

   </details>

4. In Part B, the $\lambda = 0$ model reaches 97% training accuracy. What does that tell you, given
   the generator?

   <details><summary>Answer</summary>

   10% of the labels were flipped at random and cannot be predicted from $\mathbf x$, so any honest model
   tops out near 90%. Training accuracy above that means the model memorized several flipped points:
   it is overfitting.

   </details>

5. Your wdbc test accuracy is 96.5% on 114 examples. Estimate its standard error.

   <details><summary>Answer</summary>

   $\sqrt{0.965 \cdot 0.035 / 114} \approx 0.017$, so about ±1.7 points. A 95% vs. 98% difference
   between two settings is within noise.

   </details>

6. Predict what happens to the $\lambda = 100$ model if you also regularize $b$.

   <details><summary>Answer</summary>

   With $\mathbf w$ already shrunk toward 0, an unregularized $b$ can still encode the base rate (about
   33% positives here). If $b$ is also pulled toward 0, all predictions drift toward $p = 0.5$ and the
   model loses even the "predict the majority class" behaviour.

   </details>

7. Why does $\tilde X^\top\tilde X + \lambda D$ stay solvable even in the dummy-variable trap, although
   $D_{00} = 0$?

   <details><summary>Answer</summary>

   For $\mathbf v = (v_0, \mathbf v')$, $\mathbf v^\top(\tilde X^\top\tilde X + \lambda D)\mathbf v =
   \lVert\tilde X\mathbf v\rVert^2 + \lambda\lVert\mathbf v'\rVert^2$. That is positive if $\mathbf v' \ne 0$,
   and if $\mathbf v' = 0$ it equals $m v_0^2 > 0$. The penalty removes every null direction that
   involves a weight.

   </details>

## Further reading

- Andrew Ng, *Machine Learning Specialization*, Course 1, Week 3: "Classification with logistic regression",
  "Decision boundary", "Cost function for logistic regression", "Gradient descent for logistic regression",
  "The problem of overfitting", "Regularized linear regression", "Regularized logistic regression".
- W. N. Street, W. H. Wolberg, O. L. Mangasarian, "Nuclear feature extraction for breast tumor diagnosis",
  *IS&T/SPIE Symposium on Electronic Imaging*, 1993 (origin of the wdbc features).
- C. M. Bishop, *Pattern Recognition and Machine Learning* (2006), Sections 4.3.2–4.3.3 (logistic regression, IRLS).
- T. Hastie, R. Tibshirani, J. Friedman, *The Elements of Statistical Learning*, 2nd ed. (2009),
  Sections 3.4 (ridge regression) and 4.4 (logistic regression).
- A. E. Hoerl and R. W. Kennard, "Ridge Regression: Biased Estimation for Nonorthogonal Problems",
  *Technometrics* 12(1), 1970.
