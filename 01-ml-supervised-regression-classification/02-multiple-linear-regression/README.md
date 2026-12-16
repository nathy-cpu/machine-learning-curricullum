# 01-02: Multiple Linear Regression

> Move from one feature to all of them. You build the dense `Matrix` type that the rest of
> classical ML in this curriculum runs on, a preprocessing pipeline (imputation, one-hot
> encoding, train/test split, standardization, polynomial features) and a metrics module.
> Then you predict California house prices with vectorized gradient descent and check it
> against the normal equation. You also see, in iteration counts, why feature scaling is
> not optional. Expect an honest result. Plain linear regression on this data lands at
> roughly $66–72k test RMSE, and the interesting part is understanding why.

**Syllabus coverage:** ML1 module 2 (multiple linear regression, vectorization, feature scaling, feature engineering, polynomial features) · **Prerequisites:** 01-01 (`rng`, `csv`, `plot`) · **Dataset:** California Housing, all features (`data/housing/housing.csv`) · **New in core/:** `matrix` (incl. Gaussian elimination with partial pivoting and Cholesky), `preprocess` (median imputation, one-hot, train/test split, standard scaler, polynomial features), `metrics` (MSE, RMSE, MAE, R²) · **Estimated time:** 4–6 evenings (12–18 h) · **Core path:** ~13 h (all steps except 11, 12); full: ~15 h

## What you will learn

- Multiple linear regression notation: $\mathbf{x}^{(i)} \in \mathbb{R}^n$, $x^{(i)}_j$, weight vector
  $\mathbf w$, design matrix $X \in \mathbb{R}^{m\times n}$, and the vectorized model and gradient.
- Why vectorization matters, both for speed and for writing math that maps 1:1 to code.
- The **normal equation** as an independent check on gradient descent, and why it doesn't
  scale to very many features.
- **Feature scaling** (z-score), seen through the cost-contour picture, the condition number
  and iteration counts.
- Debugging gradient descent: reading cost curves, choosing $\alpha$ (try 0.001, 0.003, 0.01, 0.03, …).
- **Feature engineering** and **polynomial features**: how to give a linear model nonlinear power,
  and the first signs of overfitting.
- Evaluation hygiene: hold out a test set, fit every preprocessing statistic on the
  training set only, and compare against a trivial baseline.

## Background

### The model, vectorized

With $n$ features,

$$f_{\mathbf w,b}(\mathbf x) = w_1x_1 + \dots + w_nx_n + b = \mathbf w\cdot\mathbf x + b .$$

Stack the $m$ training examples as the rows of $X \in \mathbb{R}^{m\times n}$ and the targets
as $\mathbf y \in \mathbb{R}^m$. Then the predictions are $\hat{\mathbf y} = X\mathbf w + b\mathbf 1$ and

$$J(\mathbf w,b) = \frac{1}{2m}\,\lVert X\mathbf w + b\mathbf 1 - \mathbf y\rVert^2 .$$

**Exercise 1.** Derive $\nabla_{\mathbf w}J$ and $\partial J/\partial b$ in matrix form.

<details><summary>Check your derivation</summary>

With residual $\mathbf r = X\mathbf w + b\mathbf 1 - \mathbf y$:

$$\nabla_{\mathbf w}J = \frac1m X^\top\mathbf r, \qquad \frac{\partial J}{\partial b} = \frac1m \mathbf 1^\top\mathbf r .$$

Component-wise, $\frac{\partial J}{\partial w_j} = \frac1m\sum_i (f(\mathbf x^{(i)}) - y^{(i)})\,x^{(i)}_j$:
the same form as in 01-01, once per feature.

</details>

### The normal equation

Absorb $b$ by prepending a column of ones: $\tilde X = [\mathbf 1 \; X]$, $\boldsymbol\theta = (b, \mathbf w)$.

**Exercise 2.** Set $\nabla_{\boldsymbol\theta}J = 0$ and show that the minimizer solves a
linear system. When is that system's matrix invertible? Why is it symmetric positive
(semi)definite?

<details><summary>Check your derivation</summary>

$$\tilde X^\top\tilde X\,\boldsymbol\theta = \tilde X^\top\mathbf y .$$

$\tilde X^\top\tilde X$ is symmetric and PSD ($\mathbf v^\top\tilde X^\top\tilde X\mathbf v = \lVert\tilde X\mathbf v\rVert^2 \ge 0$).
It is positive definite, and the solution unique, iff the columns of $\tilde X$ are linearly
independent. That is why you solve with **Cholesky** (or Gaussian elimination), never by
forming an explicit inverse.

</details>

Two things to note. First, $\kappa(\tilde X^\top\tilde X) = \kappa(\tilde X)^2$: forming the
normal equations squares the conditioning, so scale features before solving. Second, the cost is
$O(mn^2 + n^3)$. That is trivial for $n = 12$, but it is why gradient descent wins when $n$ is
huge. Andrew Ng's course mentions the normal equation only briefly for that reason. Here it is
your verification tool.

### Feature scaling

In 01-01 you saw that the Hessian of $J$ controls gradient descent. Here
$H = \frac1m\tilde X^\top\tilde X$. If one feature is in the tens of thousands (`total_rooms`)
and another is around 3 (`median_income`), $H$'s eigenvalues differ by many orders of magnitude.
The contours of $J$ become needle-thin ellipses, any $\alpha$ small enough not to diverge
along the steep direction barely moves along the flat one, and gradient descent crawls.
**Z-score standardization** fixes most of it:

$$x_j \leftarrow \frac{x_j - \mu_j}{\sigma_j},$$

with $\mu_j, \sigma_j$ computed **on the training set only** and then applied unchanged to
the test set. Otherwise you leak test information into training. Other options from the
course are mean normalization and dividing by the max. Aim for features roughly in $[-1, 1]$
to $[-3, 3]$.

**Exercise 3.** You trained on standardized features and got $(\mathbf w_z, b_z)$. Derive the
equivalent $(\mathbf w, b)$ for the raw features. You'll use it to compare against an
unscaled normal-equation solution.

<details><summary>Check your derivation</summary>

$$w_j = \frac{w_{z,j}}{\sigma_j}, \qquad b = b_z - \sum_j \frac{w_{z,j}\,\mu_j}{\sigma_j}.$$

</details>

### Feature engineering and polynomial features

A linear model is linear in its **parameters**, not necessarily in the raw inputs. You can
feed it new features: ratios that carry domain meaning (rooms per household), transforms
that tame heavy tails ($\log$ of counts), or **polynomial features**, meaning all monomials of
degree $\le d$ in the inputs. With $n$ inputs there are $\binom{n+d}{d} - 1$ such monomials
(excluding the constant). For example, 8 numeric housing features → 44 at degree 2 and 164
at degree 3. More features give more capacity to fit the training set, and a bigger risk of
fitting noise. That is overfitting, the subject of 01-03.

### Evaluation metrics

On held-out data you'll report **MSE**, **RMSE** (same units as $y$, the headline number),
**MAE** (less sensitive to outliers) and $R^2 = 1 - \frac{\sum(y-\hat y)^2}{\sum(y-\bar y)^2}$
(the fraction of variance explained). Always compare against the **baseline** "predict
the training mean". Its RMSE on this dataset is about the standard deviation of the
target, roughly $115k.

## The data

`data/housing/housing.csv`: 20,640 rows. Nine numeric columns (eight features plus the target
`median_house_value`) and one categorical, `ocean_proximity`.

Gotchas, all of which you should verify in code:

- **Missing values:** `total_bedrooms` is empty in 207 rows. Impute with the **median of the
  training set** (median, because the column is heavy-tailed).
- **Categorical feature:** `ocean_proximity` ∈ {`<1H OCEAN`, `INLAND`, `NEAR OCEAN`, `NEAR BAY`,
  `ISLAND`}. `ISLAND` has only 5 rows. One-hot encode it. If you keep all 5 indicator
  columns *and* an intercept, they sum to the intercept column: the **dummy-variable trap**.
  $\tilde X^\top\tilde X$ becomes singular and Cholesky fails. Drop one level (the most common one
  works well as a reference), so you have 8 + 4 = 12 features.
- **Caps:** as in 01-01, the target is capped at 500,001 and `median_income` at 15.0001.
  `housing_median_age` is also capped at 52.
- **Heavy tails:** `total_rooms`, `total_bedrooms`, `population` and `households` are counts
  per district with very long right tails (a few districts are huge). This matters a lot for
  polynomial features (Step 13).
- **Split:** shuffle with your seeded `rng`, 80% train (16,512 rows), 20% test (4,128).
  Fix the seed and keep it in `NOTES.md`. Results vary by a few $k between seeds.

## Step-by-step

Answer keys for this project: `checks/01-02_*.txt` (format in checks/README.md).

### Step 1: `Matrix` basics

**Goal:** a dense, row-major `Matrix` (double) with value semantics.

```cpp
namespace ml {
class Matrix {
public:
    Matrix(std::size_t rows, std::size_t cols, double fill = 0.0);
    std::size_t rows() const; std::size_t cols() const;
    double& operator()(std::size_t r, std::size_t c);       // bounds-checked in debug builds
    std::span<double> row(std::size_t r);
    // static Matrix identity(n), from_rows({{...},{...}}), column-vector helpers ...
};
}
```

Add elementwise `+ - *` (Hadamard) and scalar ops, `transpose`, row/column `sum`/`mean`,
`apply(f)`, slicing helpers (`rows(begin, end)`, `select_rows(indices)`, `col(j)`) and a
`print` for small matrices. Every binary op **throws on a shape mismatch** with a message
containing both shapes.

✅ **Checkpoint:** tests cover construction, element access, transpose of a 2×3 matrix,
row/column sums of a known matrix, and a shape-mismatch throw whose message contains
both shapes.

### Step 2: Matrix multiplication

**Goal:** `matmul(A, B)` with the **i-k-j loop order**, so the innermost loop walks
contiguous memory in both `B` and `C`. Also add `matvec` and the fused `At_times(B)`
($A^\top B$ without materializing $A^\top$).

✅ **Checkpoint:** `matmul` matches a hand-computed 2×3 · 3×2 product and satisfies
$(AB)^\top = B^\top A^\top$ on random matrices to about $10^{-12}$. Time a 500×500 product with
i-j-k vs. i-k-j order in `Release`. The i-k-j version should be several times faster.
Write the ratio in `NOTES.md`. (The really fast version is 04-01's `gemm`.)

### Step 3: Linear solvers

**Goal:** `solve_gauss(A, b)` (Gaussian elimination with **partial pivoting**, back-substitution)
and `cholesky(A)` / `solve_cholesky(L, b)` for symmetric positive definite systems. Both
should detect failure: a zero or tiny pivot, or a non-positive diagonal in Cholesky.

✅ **Checkpoint:** on random $50\times50$ systems, the residual $\lVert A\mathbf x - \mathbf b\rVert/\lVert\mathbf b\rVert$
is below $10^{-10}$. Cholesky on $A^\top A + I$ (random $A$) agrees with Gaussian elimination.
A system with two identical rows is reported as singular, not answered with garbage. A system
like $\begin{pmatrix}10^{-20} & 1\\ 1 & 1\end{pmatrix}$ is solved correctly only *with*
pivoting. Test both. Compare with `checks/01-02_linear_solvers.txt`.

### Step 4: Load all housing columns

**Goal:** extend your `csv` table so it can return a categorical column as strings and report
the missing count per column. Build the raw numeric feature matrix and the target vector.

✅ **Checkpoint:** 20,640 rows. 207 NaNs in `total_bedrooms`, none elsewhere. Category counts:
`<1H OCEAN` 9136, `INLAND` 6551, `NEAR OCEAN` 2658, `NEAR BAY` 2290, `ISLAND` 5.

### Step 5: `preprocess`

**Goal:** a small, explicit set of functions and fit/transform structs:

```cpp
namespace ml {
struct Split { std::vector<std::size_t> train, test; };
Split train_test_split(std::size_t n, double test_frac, Rng& rng);
struct StandardScaler { Matrix mean, stddev; void fit(const Matrix&); Matrix transform(const Matrix&) const; };
struct MedianImputer  { /* fit per column on train, fill NaNs */ };
struct OneHotEncoder  { /* fit categories on train; drop_first option; unseen → all zeros */ };
}
```

Order matters: split → fit imputer, encoder and scaler on train → transform both splits.
Use the **population** standard deviation $\sigma_j = \sqrt{\frac1m\sum_i (x^{(i)}_j - \mu_j)^2}$
(divide by $m$). Guard the scaler against $\sigma = 0$ (a constant column, or a one-hot column
absent from the training set): store the raw 0, but divide by 1 instead when transforming, so the
column becomes $x - \mu$. (Dividing by $m - 1$ is the other common choice; with 16k rows the
difference is negligible, but pick one and say which.)

✅ **Checkpoint:** after scaling, every training column has mean $\approx 0$ ($|{\cdot}| < 10^{-12}$)
and stddev $\approx 1$. Test columns are close to that but **not** exactly. A unit test checks
that `transform` never refits. The imputed median for `total_bedrooms` is around 435, so
sanity-check yours. Compare the scaler (including the $\sigma = 0$ guard) and Exercise 3's
unscaling with `checks/01-02_standard_scaler.txt`.

### Step 6: `metrics`

**Goal:** `mse`, `rmse`, `mae`, `r2` on `std::span<const double>` (or column matrices).

✅ **Checkpoint:** hand-computed tests pass. On the test set, the **baseline** (predict the
training-set mean) gives RMSE ≈ $115k (±a few $k depending on the seed) and $R^2 \approx 0$
(slightly negative is normal).

### Step 7: Vectorized cost and gradient, with a gradient check

**Goal:** `cost(X, y, w, b)` and `gradient(X, y, w, b)` with no explicit loops over examples
in the experiment code. Use matrix ops only.

✅ **Checkpoint:** central-difference check on a random $20\times5$ problem: relative error
below about $10^{-7}$ for every component. On a $1$-feature input, your vectorized cost and
gradient match 01-01's scalar versions exactly. Compare with `checks/01-02_normal_equation.txt`
(intercept column **first**: $\boldsymbol\theta = (b, w_1, \dots, w_n)$).

### Step 8: Normal-equation solution

**Goal:** solve $\tilde X^\top\tilde X\boldsymbol\theta = \tilde X^\top\mathbf y$ with Cholesky on the
**scaled** training features. Evaluate on the test set.

✅ **Checkpoint:** test RMSE **roughly $66–72k** (about $69k on average over seeds), train RMSE about
$68–69k, and test $R^2$ about 0.62–0.68. Train and test errors are close, so this model is
not overfitting: it is **underfitting** (high bias, in the language of 01-03). With all 5
one-hot columns kept, Cholesky should fail or warn. Confirm that it does. On a small unscaled
problem, compare $\tilde X^\top\tilde X$, its Cholesky factor and $\boldsymbol\theta$ with
`checks/01-02_normal_equation.txt`.

### Step 9: Vectorized gradient descent with scaled features

**Goal:** batch GD on the scaled training set. Plot $\log_{10} J$ vs. iteration for
$\alpha \in \{0.001, 0.01, 0.1, 0.3, 1.0\}$ as one multi-series chart with a legend.
Add a run with an $\alpha$ that diverges.

✅ **Checkpoint:** even after scaling, $\lambda_{\max}$ of $H$ is about 4 here, so
$\alpha = 1$ **diverges** and the stable limit is about 0.5. Correlated features (`total_rooms`,
`total_bedrooms`, `households`, `population`) all point in nearly the same direction. With
$\alpha \approx 0.3$, the parameters get within $10^{-6}$ (in dollars) of the normal-equation
solution after a few thousand iterations; with $\alpha = 0.1$, roughly three times as many.
The remaining slowness is the correlated features, which scaling doesn't fix. Each run
takes at most a few seconds on this CPU.

### Step 10: Gradient descent *without* scaling

**Goal:** see the problem quantitatively.

1. Estimate $\lambda_{\max}$ of $H = \frac1m\tilde X^\top\tilde X$ with **power iteration**
   (repeat $\mathbf v \leftarrow H\mathbf v/\lVert H\mathbf v\rVert$, about 100 iterations, a few lines),
   for raw and for scaled features. That gives the largest stable $\alpha \approx 2/\lambda_{\max}$.
2. For $\lambda_{\min}$ in the scaled case, run power iteration on $H^{-1}$ via your Cholesky
   solver (inverse iteration). Compute $\kappa$.
3. Run raw-feature GD with $\alpha$ just below its stability limit for 10,000 iterations and
   compare the cost and test RMSE with the scaled run.

✅ **Checkpoint:** for the raw features $\lambda_{\max}$ is huge (order $10^{7}$ or more,
dominated by `total_rooms`²), so the stable $\alpha$ is tiny. After 10k iterations, raw GD is
still far from the optimum (test RMSE far above $69k), while scaled GD converged long ago.
Scaled $\kappa$ should be modest (roughly 200); write your number down.
Explain in `NOTES.md`, in terms of contour ellipses, why one $\alpha$ can't suit both
`total_rooms` and `median_income`.

### Step 11: Debugging gradient descent deliberately (optional)

**Goal:** practise the course's debugging rules by breaking things on purpose:
(a) flip the sign of the update, (b) forget the $\frac1m$, (c) update $\mathbf w$ before
computing the $b$-gradient, (d) set $\alpha$ 3× too large.

✅ **Checkpoint:** for each bug, describe the cost curve you see. Confirm the rule of thumb:
"with a small enough $\alpha$, $J$ must decrease every iteration. If it doesn't even then,
it's a bug."

### Step 12: Diagnostic plots (optional)

**Goal:** (a) predicted vs. actual scatter on the test set with the $y = x$ line;
(b) residuals $y - \hat y$ vs. predicted.

✅ **Checkpoint:** in the predicted-vs-actual plot, the capped districts form a **horizontal
row** at actual = $500k with predictions spread out below it. Some predictions are negative
(a linear model doesn't know prices are positive). The residual plot shows clear structure: a
diagonal band from the cap and a funnel shape (larger errors for pricier districts). Structured
residuals mean the model is missing something.

### Step 13: Feature engineering and polynomial features

**Goal:** improve the model with new features, evaluated honestly on the test set.

1. Add `rooms_per_household`, `bedrooms_per_room` and `population_per_household`. Compute them
   **before** imputation-sensitive steps, and decide how to handle the imputed bedrooms.
2. Replace the four count features by their $\log$. Optionally do the same for the ratios.
3. Implement `polynomial_features(X, degree)` in `preprocess`: all monomials up to `degree`
   (combinations with repetition of column indices), applied to the numeric features only, then
   scaled. Unit-test the column count against $\binom{n+d}{d} - 1$. **Column order:** degree 1
   first, then degree 2, then degree 3; within one degree, the index multisets in lexicographic
   order (Python's `combinations_with_replacement` order): $x_0, x_1, x_2, x_0^2, x_0x_1, x_0x_2,
   x_1^2, \ldots$. For 2 inputs this is exactly the course's order used in 01-03
   ($x_1, x_2, x_1^2, x_1x_2, x_2^2, x_1^3, \ldots$). Compare with
   `checks/01-02_polynomial_features.txt`.
4. Fit with the normal equation for degree 1, 2 and 3. Record train and test RMSE for
   each variant in a table.

✅ **Checkpoint (roughly; seed-dependent):**

| Variant | Train RMSE | Test RMSE |
| --- | --- | --- |
| Plain (12 features) | ≈ $68–69k | ≈ $66–72k |
| + ratio features | about the same | within ±$2k of plain; often no real gain |
| log of counts | ≈ $66–67k | ≈ $64–69k |
| log + degree 2 | ≈ $60–61k | ≈ $58–63k |
| raw (no log) + degree 2 | ≈ $62–64k | **unstable**: fine on some seeds, far worse on others |
| log + degree 3 (unregularized) | ≈ $56–57k | unstable; can exceed $90k on some seeds |

Expect the pattern more than the exact numbers. Train error always goes down as you add
features. Test error goes down only when the new features describe real structure *and*
the model doesn't latch onto a few extreme districts. The unstable rows are overfitting:
a handful of huge districts get cubed. You will fix them with regularization in 01-03.

### Step 14: Promote to `core/`

Move `matrix` (incl. solvers and power iteration), `preprocess` (split, imputer, one-hot,
scaler, polynomial features) and `metrics` (MSE, RMSE, MAE, R²) into `core/`, each with
tests. Keep the experiment programs in this folder.

✅ **Checkpoint:** a fresh experiment program that loads, splits, preprocesses, fits with the
normal equation and prints test metrics is under ~60 lines.

## Experiments

1. **Seeds.** Repeat the plain model with 10 split seeds. Report mean ± std of the test RMSE.
   How much of the difference between your variants in Step 13 is within this noise?
2. **Scaler leakage.** Fit the scaler on all data instead of train only. Does the test RMSE
   change measurably here? Why is it still wrong, and when would it matter a lot?
3. **Without the capped rows.** Drop districts with target = 500,001 from *train* only, then
   evaluate on the full test set and on the test set without capped rows. Which numbers are
   honest for which question?
4. **Which features matter?** With standardized features, compare $|w_j|$. Is the largest
   weight the one you'd guess? Why are the weights of correlated features (`total_rooms`,
   `households`, …) hard to interpret, and why can they have opposite signs?
5. **GD vs. normal equation cost.** Time both for degree-3 features. At what $n$ would you
   expect GD to win?

## Common pitfalls

- **Fitting the scaler, imputer or encoder on the whole dataset** before splitting.
- **The dummy-variable trap:** singular $\tilde X^\top\tilde X$ with all one-hot levels plus an intercept.
- **Scaling the target** and then reporting RMSE in scaled units. Report in dollars.
- **Forming $(X^\top X)^{-1}$ explicitly.** Solve instead.
- **Applying polynomial features after scaling**, then scaling again incorrectly. Pick one
  order (expand raw → scale) and stick to it.
- **Shape bugs in broadcasting `+ b`:** decide once whether vectors are $m\times1$ matrices or
  `std::vector`, and give helpers clear names.
- **Comparing variants on the test set over and over.** You're effectively tuning on it. 02-02
  introduces a separate cross-validation set. For now, note that you're doing it.

## Stretch goals

- Implement **QR decomposition** (Householder) and solve least squares without forming
  $X^\top X$. Compare accuracy with Cholesky on an ill-conditioned degree-3 problem.
- **Mini-batch GD** with batch sizes 32/256/full: plot cost vs. *epochs* and vs. wall-time.
- Add `latitude × longitude` interaction features or a coarse grid one-hot over the map,
  and plot the residuals on a map (scatter at (longitude, latitude), colored by residual).
- Predict $\log(\text{price})$ instead of price and compare RMSE in dollars.

## Done when

- [ ] `matrix`, `preprocess` and `metrics` are in `core/` with passing tests (including solver residuals and shape-mismatch throws).
- [ ] The vectorized gradient passes a numerical gradient check.
- [ ] Scaled GD matches the normal-equation solution to $10^{-6}$.
- [ ] Test RMSE for the plain model is in the roughly $66–72k range and is compared with the $115k baseline.
- [ ] `out/` has the multi-$\alpha$ cost chart (plus predicted-vs-actual and residual plots if you did optional Step 12).
- [ ] Raw vs. scaled GD is documented with $\lambda_{\max}$, iteration counts and a short explanation.
- [ ] The feature-engineering/polynomial table is in `NOTES.md` with your seed(s).

## Self-check quiz

**Before you start**

1. For $A \in \mathbb R^{m\times n}$, what is $\nabla_{\mathbf v}\lVert A\mathbf v - \mathbf y\rVert^2$?

   <details><summary>Answer</summary>

   $2A^\top(A\mathbf v - \mathbf y)$. Exercise 1 is this identity with the $\frac{1}{2m}$ in front.

   </details>

2. When is $A^\top A$ singular?

   <details><summary>Answer</summary>

   Exactly when the columns of $A$ are linearly dependent, for example a duplicated column, a column
   that is a sum of others, or more columns than rows.

   </details>

3. How many multiply-adds does the product of an $m\times n$ and an $n\times p$ matrix take?

   <details><summary>Answer</summary>

   $m\,n\,p$. Forming $X^\top X$ for $X \in \mathbb R^{m\times n}$ therefore costs about $mn^2$ (half
   that if you exploit symmetry).

   </details>

**After you finish**

1. Estimate the cost of the normal-equation fit for the degree-3 housing model ($m = 16{,}512$,
   about 168 features) and say which part dominates.

   <details><summary>Answer</summary>

   Forming $\tilde X^\top\tilde X$ takes about $mn^2 \approx 16{,}512 \times 169^2 \approx 5\times10^8$
   multiply-adds, a fraction of a second. Cholesky is $n^3/3 \approx 1.6\times10^6$, negligible. With
   $n$ in the tens of thousands, the $n^3$ term and the $n^2$ memory take over and GD wins.

   </details>

2. Predict what happens if you keep all 5 `ocean_proximity` columns plus the intercept but fit with
   gradient descent instead of Cholesky.

   <details><summary>Answer</summary>

   GD still converges in cost and gives the same predictions, because the cost has a flat valley rather
   than a single minimum. The individual parameters are not unique (which point of the valley you land
   on depends on the initialization), and along the flat direction GD simply never moves.

   </details>

3. After standardization, a single feature in 01-01 let $\alpha = 1$ jump to the optimum in one step.
   Why does $\alpha = 1$ diverge here?

   <details><summary>Answer</summary>

   With one standardized feature, $H = I$. With 12 correlated standardized features, $H$ is their
   correlation matrix (plus the intercept). Several near-parallel count features add up to
   $\lambda_{\max} \approx 4$, so stability needs $\alpha < 2/4 = 0.5$.

   </details>

4. Predict the largest stable $\alpha$ if you scale every feature to standard deviation 2 instead
   of 1.

   <details><summary>Answer</summary>

   The feature block of $H$ is multiplied by 4, so $\lambda_{\max} \approx 16$ and the limit drops to about
   $2/16 \approx 0.125$. Both extreme eigenvalues come from the feature block, so $\kappa$ stays about
   the same: the iteration count barely changes, you just need a smaller $\alpha$.

   </details>

5. Train RMSE and test RMSE are both about 69k dollars. What is the diagnosis, and would doubling
   the dataset help?

   <details><summary>Answer</summary>

   High bias (underfitting): the model is too simple, not overfitting. More data of the same kind would
   barely move either number. Richer features (logs, polynomials, location) are what helps.

   </details>

6. Why does taking the log of the count features make the degree-3 model far more stable?

   <details><summary>Answer</summary>

   Counts like `total_rooms` have huge right tails. Cubing them gives a few districts enormous values
   (leverage), and the least-squares fit bends to match them. Logs compress the tails, so no single row
   dominates the polynomial features.

   </details>

7. If $\kappa(\tilde X) = 10^6$, roughly how many correct digits can you expect from solving the normal
   equations in double precision?

   <details><summary>Answer</summary>

   $\kappa(\tilde X^\top\tilde X) = 10^{12}$, and the relative error is about $\kappa \cdot 10^{-16} =
   10^{-4}$, so about 4 correct digits. That is why you scale before solving, and why QR (stretch goal)
   exists.

   </details>

## Further reading

- Andrew Ng, *Machine Learning Specialization*, Course 1, Week 2: "Multiple linear regression",
  "Vectorization", "Gradient descent for multiple linear regression", "Feature scaling",
  "Checking gradient descent for convergence", "Choosing the learning rate",
  "Feature engineering", "Polynomial regression".
- G. James, D. Witten, T. Hastie, R. Tibshirani, *An Introduction to Statistical Learning*,
  2nd ed. (2021), Chapter 3.2–3.3 (multiple regression, qualitative predictors, interactions).
- G. H. Golub and C. F. Van Loan, *Matrix Computations*, 4th ed. (2013), Chapters 3–5
  (Gaussian elimination with pivoting, Cholesky, least squares and QR).
- L. N. Trefethen and D. Bau, *Numerical Linear Algebra* (1997), Lectures 11, 20–23 and
  Lecture 27 (power iteration).
- A. Géron, *Hands-On Machine Learning*, Chapter 2 (the same dataset end to end, including
  the ratio features).
