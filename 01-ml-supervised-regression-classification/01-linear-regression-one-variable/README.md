# 01-01: Linear Regression with One Variable

> Fit a straight line to data, the hard way. You write a reproducible random-number
> generator, a CSV reader and a plotting library that rasterizes charts into PPM images.
> Then you use them to see the squared-error cost as a contour map and watch gradient descent
> walk down it. You check that it lands on the closed-form least-squares solution to six
> decimal places. The model is the simplest one in ML. Most of the habits you build here
> carry through the whole curriculum: derive, implement, verify, visualize.

**Syllabus coverage:** ML1 module 1 (supervised vs. unsupervised learning, single-variable linear regression, cost function, gradient descent) · **Prerequisites:** none, this is the first project · **Dataset:** synthetic $y = 3x + 4 + \varepsilon$, then California Housing (`data/housing/housing.csv`, `median_income` → `median_house_value`) · **New in core/:** `rng`, `csv` (minimal), `plot` (canvas, lines, scatter, axes, text, line plots, contours) · **Estimated time:** 4–6 evenings (12–20 h). At least half of it goes into `plot` · **Core path:** ~15 h (all steps except 13); full: ~16 h

## What you will learn

- The vocabulary of supervised learning: training set, features, targets, model, parameters,
  prediction $\hat y$, cost function. How supervised learning differs from unsupervised learning.
- Why the squared-error cost is a convex bowl for linear regression, and what its contour
  plot tells you.
- How to derive and implement batch gradient descent, and verify it two independent ways
  (numerical gradients and the closed-form solution).
- How the learning rate $\alpha$ controls convergence, and how to tell "too small",
  "good" and "diverging" apart from a cost-vs-iteration plot.
- A first look at why the *scale* of a feature changes how fast gradient descent converges.
- Systems skills: a seeded PRNG with Box–Muller normals, Bresenham lines, bitmap-font text,
  "nice" axis ticks and marching squares.

## Background

### Supervised vs. unsupervised learning

In **supervised learning** you are given input–output pairs $(x^{(i)}, y^{(i)})$,
$i = 1..m$. These pairs are the **training set**, $x$ is the **input feature** and $y$ is the
**target** (or label). You learn a function $f$ such that $\hat y = f(x)$ predicts $y$ well
on *new* inputs. If $y$ is a number from a continuum (a house price), the task is
**regression**. If $y$ comes from a small set of categories (malignant/benign), it is
**classification** (project 01-03).

In **unsupervised learning** there are no targets. You only have inputs $x^{(i)}$ and look
for structure in them: **clustering** (group similar examples), **anomaly detection**
(flag unusual ones) and **dimensionality reduction** (compress while keeping the
important information). You will build these in course 03.

### The model

Univariate linear regression uses the model

$$f_{w,b}(x) = w x + b,$$

with **parameters** (also called weights) $w$ (slope) and $b$ (intercept, or bias). "Learning"
means choosing $w, b$ from data.

### The cost function

To measure how well a particular $(w, b)$ fits, use the **squared-error cost**:

$$J(w,b) = \frac{1}{2m}\sum_{i=1}^{m}\left(f_{w,b}(x^{(i)}) - y^{(i)}\right)^2 .$$

The $\frac{1}{m}$ makes it an average, so it doesn't grow with the dataset size. The
$\frac12$ is a convention that cancels the 2 from differentiation. The goal is
$\min_{w,b} J(w,b)$. For a linear model $J$ is a convex quadratic in $(w, b)$: an
elliptical bowl with a single global minimum. Its contour lines are concentric ellipses.
How elongated those ellipses are decides how hard gradient descent has to work. (If you
know statistics: minimizing squared error is maximum-likelihood estimation under Gaussian
noise. Not needed here, but worth knowing.)

### Gradient descent

Start somewhere, for example $w = b = 0$, and repeatedly take a step downhill:

$$w \leftarrow w - \alpha\,\frac{\partial J}{\partial w}, \qquad b \leftarrow b - \alpha\,\frac{\partial J}{\partial b},$$

**updating both simultaneously**: compute both derivatives at the old $(w,b)$ before
changing either. $\alpha > 0$ is the **learning rate**. Each step uses all $m$ examples,
so this is **batch** gradient descent.

**Exercise 1.** Derive $\partial J/\partial w$ and $\partial J/\partial b$.

<details><summary>Check your derivation</summary>

$$\frac{\partial J}{\partial w} = \frac1m\sum_{i=1}^m \left(f_{w,b}(x^{(i)}) - y^{(i)}\right)x^{(i)},\qquad
\frac{\partial J}{\partial b} = \frac1m\sum_{i=1}^m \left(f_{w,b}(x^{(i)}) - y^{(i)}\right).$$

</details>

**Exercise 2.** Set both derivatives to zero and solve for the closed-form minimizer.
Express it with means, the variance of $x$ and the covariance of $x$ and $y$.

<details><summary>Check your derivation</summary>

With $\bar x, \bar y$ the sample means,

$$w^\star = \frac{\sum_i (x^{(i)}-\bar x)(y^{(i)}-\bar y)}{\sum_i (x^{(i)}-\bar x)^2} = \frac{\operatorname{cov}(x,y)}{\operatorname{var}(x)}, \qquad b^\star = \bar y - w^\star \bar x .$$

Compute it with centered sums as written, not as $\sum xy - m\bar x\bar y$. The second form
suffers catastrophic cancellation when the means are large.

</details>

**Exercise 3 (the learning-rate limit).** $J$ is quadratic, so its Hessian $H$ is constant.
Write $H$ in terms of $\overline{x^2}$ and $\bar x$. Then show that gradient descent converges
for every starting point if and only if $0 < \alpha < 2/\lambda_{\max}(H)$, and that the error
along the eigenvector of $\lambda_{\min}$ shrinks by a factor $|1 - \alpha\lambda_{\min}|$
per step.

<details><summary>Check your derivation</summary>

$$H = \begin{pmatrix} \overline{x^2} & \bar x \\ \bar x & 1\end{pmatrix}, \qquad
\theta_{k+1} - \theta^\star = (I - \alpha H)(\theta_k - \theta^\star).$$

Each eigen-component is multiplied by $1 - \alpha\lambda$ per step. It converges iff
$|1-\alpha\lambda| < 1$ for both eigenvalues, that is, $\alpha < 2/\lambda_{\max}$. The best
achievable rate is set by the **condition number** $\kappa = \lambda_{\max}/\lambda_{\min}$:
roughly $\kappa$ iterations per factor-$e$ error reduction. If $x$ is standardized
($\bar x = 0$, $\overline{x^2} = 1$), then $H = I$, $\kappa = 1$, and $\alpha = 1$ jumps to the
minimum in **one** step.

</details>

You will use Exercise 3 to *predict* the divergence threshold before you observe it.

### Reproducible randomness

You need random numbers for synthetic data now, and later for splits, initialization and
mini-batches. `std::mt19937` is fully specified, but `std::normal_distribution` is not:
different standard libraries give different sequences. So you write your own small
generator and the transforms on top of it:

- a 64-bit PRNG: **PCG32** (O'Neill, 2014), **xorshift64\***, or **splitmix64**. Each is a
  few lines.
- uniform doubles in $[0,1)$ from the top 53 bits of a 64-bit output;
- standard normals via **Box–Muller**: with $u_1 \in (0,1]$, $u_2 \in [0,1)$,
  $z = \sqrt{-2\ln u_1}\cos(2\pi u_2)$. Guard against $u_1 = 0$.

## The data

**Synthetic.** $m = 100$ points, $x \sim U(0, 10)$, $y = 3x + 4 + \varepsilon$,
$\varepsilon \sim \mathcal N(0, 1)$, from a fixed seed. You know the true answer, so this
is your test bench.

**California Housing** (`data/housing/housing.csv`, from the 1990 California census; one
row per *district*, i.e. block group). The file has 20,640 data rows plus a header and 10
columns (see `data/README.md`). This project uses only two:

- `median_income` is the feature $x$, in units of **$10,000** (for example, 3.87 ≈ $38,700). It is
  **capped at 15.0001**.
- `median_house_value` is the target $y$, in dollars, and it is **capped at 500,001**: 965 districts
  (about 4.7%) sit exactly at the cap. These are "$500k or more", not "$500k". In a
  scatter plot they form a horizontal line. They pull the fit down at high incomes, and
  no linear model can predict them correctly. Keep them for the main fit, then do an
  experiment without them.

Divide $y$ by 100,000 so that the target is in units of $100k. The numbers in $J$ stay
readable (around 0.35 instead of $3.5\times10^{9}$) and the contour plots are easier to frame.
This changes nothing about the math. Report errors back in dollars.

No train/test split yet. This project is about the optimization, not generalization. You
start holding out data in 01-02.

## Step-by-step

Answer keys for this project: `checks/01-01_*.txt` (format in checks/README.md).

### Step 1: Project skeleton and test harness

**Goal:** a build that compiles `core/` as a static library and runs tests through CTest.

Create the top-level `CMakeLists.txt` (C++20, `Release` with `-O3 -march=native` by default,
an option for `-fsanitize=address,undefined`), `core/` with `include/ml/`, `src/`, `tests/`,
and this project's folder with its own experiment programs. Then write a tiny test harness
header: `CHECK(cond)` and `CHECK_NEAR(a, b, tol)` that print file, line and values on
failure and count failures, plus a `main` that returns non-zero if anything failed.

✅ **Checkpoint:** `ctest` runs one deliberately failing test and reports it with file/line
and both values. You then fix it and see a green run.

### Step 2: `rng`

**Goal:** a seedable generator plus `uniform(lo, hi)`, `normal(mean, stddev)`,
`shuffle(span)` (Fisher–Yates) and `sample_without_replacement(n, k)`.

```cpp
namespace ml {
class Rng {
public:
    explicit Rng(std::uint64_t seed);
    std::uint64_t next_u64();
    double uniform();                      // [0, 1)
    double uniform(double lo, double hi);
    double normal(double mean = 0.0, double stddev = 1.0);
};
}
```

Hints: Box–Muller produces two normals per call. Caching the second one is optional. Use
an unbiased bounded integer (rejection or Lemire's method) for shuffling, not `x % n`.

✅ **Checkpoint:** tests pass for (a) same seed → identical sequence, different seed →
different sequence; (b) over $10^6$ uniforms, mean within $0.5 \pm 0.002$ and all values in
$[0,1)$; (c) over $10^6$ normals, mean within $\pm 0.005$ and variance within
$1 \pm 0.01$, with about 68.3% within one standard deviation; (d) a shuffle is a permutation.

### Step 3: PPM canvas and lines

**Goal:** a `Canvas` (width × height RGB bytes, white background) with `set_pixel`
(bounds-checked: silently clip outside points), `fill_rect`, `draw_line` (Bresenham,
integer-only, all octants), thick lines (draw a few offset copies) and
`save_ppm(path)` (binary `P6`).

✅ **Checkpoint:** a 400×400 "starburst" test image with 36 lines from the center at 10°
steps opens in your image viewer. There are no gaps, every line reaches its endpoint, and
lines into all 8 octants look the same. A unit test checks that a horizontal line from
(2,5) to (7,5) sets exactly 6 pixels.

### Step 4: Text

**Goal:** `draw_text(x, y, string, color, scale)` using the public-domain font8x8 table
(`data/fonts/font8x8_basic.h`, see `data/README.md`). Copy it into `core/`. Each glyph is 8
bytes, one per row from top to bottom; bit 0 is the leftmost pixel. Integer `scale` draws each
font pixel as a `scale × scale` block. Add a vertical (rotated 90°) variant for y-axis labels.

✅ **Checkpoint:** an image showing `"Hello, plot! 0123456789 -1.5e+03"` is legible at
scale 1 and 2. If letters come out mirrored, your bit order is reversed.

### Step 5: Axes, ticks, scatter and line plots

**Goal:** a small plotting layer on top of the canvas:

- A data→pixel transform for a plot area with margins. Remember that pixel $y$ grows downward.
- **Nice ticks:** given a data range, choose a step of $1, 2$ or $5 \times 10^k$ so that you get
  about 5–8 ticks. Then format the labels compactly (avoid `0.30000000000000004`).
- Axes with tick marks, tick labels, axis titles and a plot title.
- `scatter(xs, ys, color, marker)` with at least circle and cross markers.
- `line_plot` that accepts **several series**, each with a color and a name, and draws a small
  legend box. You will overlay several cost curves in Step 10.

A small `Figure` struct holding the axes ranges, series and labels, plus a `render(path)`
function, is plenty. No class hierarchy needed.

✅ **Checkpoint:** one image with $\sin x$ and $\cos x$ on $[0, 2\pi]$ as two named
series with a legend, and a second image with a scatter plot of 200 random normal points.
The ticks fall on round numbers (for example, $0, 1, 2, \ldots, 6$ and $-1, -0.5, 0, 0.5, 1$).

### Step 6: Synthetic data, model and cost

**Goal:** generate the synthetic dataset, implement `predict(w, b, x)` and
`cost(w, b, xs, ys)`, and scatter-plot the data.

✅ **Checkpoint:** $J(3, 4)$ is close to $\sigma^2/2 = 0.5$ (somewhere around 0.4–0.6
for $m = 100$). $J(0, 0)$ is in the hundreds. The scatter plot shows a clear line with
slope about 3. Compare your `cost` with `checks/01-01_linreg_cost_grad.txt`.

### Step 7: Contour plots with marching squares

**Goal:** `contour(grid, xs, ys, levels)` that draws iso-lines of a function sampled on a
regular grid.

For each grid cell, compare its 4 corners against the level to form a 4-bit case index (16
cases). A lookup table tells you which cell edges the contour crosses. Find the crossing
points by linear interpolation along those edges and draw a segment between them. Cases 5 and
10 are **saddles**, where the table is ambiguous. Resolve them with the average of the four
corners. Color each level from a simple colormap (for example, blue → red by level index).

Since $J$ spans orders of magnitude, use **logarithmically spaced levels** between slightly
above $J_{\min}$ and the grid's maximum.

✅ **Checkpoint:** (a) contours of $f(x,y) = x^2 + y^2$ on $[-1,1]^2$ are circles;
(b) contours of $x^2 + 10y^2$ are ellipses elongated along $x$; (c) the synthetic $J(w,b)$
over, say, $w \in [0, 6]$, $b \in [-6, 14]$ shows nested, strongly elongated ellipses
centered near $(3, 4)$, tilted because $w$ and $b$ are correlated when $\bar x \ne 0$.

### Step 8: Gradients and a gradient check

**Goal:** implement the gradient from Exercise 1 and compare it against **central
differences**, $\frac{J(w+h,b) - J(w-h,b)}{2h}$ with $h \approx 10^{-5}$, at a few random
$(w, b)$.

✅ **Checkpoint:** the relative error
$\frac{|g_{\text{analytic}} - g_{\text{numeric}}|}{\max(|g_{\text{analytic}}|, |g_{\text{numeric}}|, 10^{-12})}$
is below about $10^{-7}$ for both partial derivatives. Make this a unit test. You will
gradient-check every model in this curriculum. Compare your analytic gradient with
`checks/01-01_linreg_cost_grad.txt`.

### Step 9: Batch gradient descent vs. closed form

**Goal:** `gradient_descent(xs, ys, w0, b0, alpha, iters)` that returns the final parameters
and records $J$ and $(w, b)$ at every iteration. Also implement the closed form from
Exercise 2.

Overlay the recorded path on the contour plot from Step 7: a polyline through the $(w,b)$
iterates, with a marker at the start and at the closed-form optimum.

✅ **Checkpoint:** from $(0,0)$, with an $\alpha$ comfortably below the limit (see Step 10),
gradient descent reaches the closed-form $(w^\star, b^\star)$ to within $10^{-6}$ after a few
thousand iterations. $(w^\star, b^\star)$ is close to, **but not exactly**, $(3, 4)$, because
the noise shifts it by a few hundredths to tenths. Explain in `NOTES.md` why "exactly
(3, 4)" would be a bug. The path first drops quickly down the steep walls of the valley,
then crawls along its floor.

### Step 10: Learning-rate experiments

**Goal:** understand $\alpha$ empirically and match it to theory.

1. Compute $H$ (Exercise 3) for your synthetic sample and its eigenvalues (closed form for
   2×2). For $x \sim U(0,10)$, expect $\lambda_{\max} \approx 34$ (sampling noise with
   $m = 100$ moves it by a few units either way) and $\alpha_{\max} = 2/\lambda_{\max}$ around
   0.06. Compute your exact value.
2. Run gradient descent with $\alpha$ = $10^{-4}$ (too small), about $0.5\,\alpha_{\max}$ (good),
   $0.98\,\alpha_{\max}$ (oscillating), and $1.02\,\alpha_{\max}$ (divergent) for, say, 2000
   iterations.
3. Plot $\log_{10} J$ vs. iteration for all four on one chart with a legend. Plotting
   $\log_{10} J$ is easier than adding a log-scale axis. Stop a divergent run once $J$
   exceeds $10^{10}$ or becomes non-finite.
4. Add an **automatic convergence test**: stop when $J$ decreases by less than
   $\varepsilon = 10^{-9}\cdot J$ in one iteration, or when the gradient norm falls below a
   tolerance. Report the iteration count.

✅ **Checkpoint:** the threshold you observe agrees with $2/\lambda_{\max}$ to a percent or
two. The divergent curve shoots up, the oscillating one zig-zags (plot $w$ vs. iteration to
see the sign flips), and the tiny-$\alpha$ curve is still far from the minimum after 2000
iterations. On the contour plot, the oscillating path bounces between the valley walls.
Compare your closed form, $H$ (parameter order $(w, b)$), eigenvalues and $\alpha_{\max}$ with
`checks/01-01_closed_form_hessian.txt`.

### Step 11: Minimal `csv` and the housing data

**Goal:** a CSV reader good enough for this file and the next projects: read a header row
into column names and split each line on a configurable delimiter (default `,`). Strip
surrounding double quotes and whitespace. Return a table that can give you a column as
`std::vector<double>` (empty or unparsable → NaN) or as `std::vector<std::string>`. Fail
loudly on rows with the wrong number of fields. Use `std::from_chars` for parsing.

Load `median_income` and `median_house_value`. Scatter-plot them (small markers; 20k points
is fine).

✅ **Checkpoint:** 20,640 rows. 965 targets equal 500,001. `median_income` ranges from
about 0.5 to 15.0001 with mean about 3.87 and standard deviation about 1.90. The scatter shows
a fan-shaped cloud with a hard horizontal ceiling at the cap and a few faint
horizontal stripes at other round values (350k, 450k).

### Step 12: Fit the housing data

**Goal:** fit $f(x) = wx + b$ with gradient descent (target in $100k) and with the closed
form, and compare.

✅ **Checkpoint (computed on the real file; yours should match to the digits shown):** $w^\star \approx 0.418$
(≈ $41.8k per $10k of income), $b^\star \approx 0.451$ (≈ $45k), $J_{\min} \approx 0.35$ and
$J(0,0) \approx 2.8$. That gives RMSE $= \sqrt{2J_{\min}} \approx 0.84$, i.e. about **$84k**,
and $R^2 = 1 - \frac{\text{MSE}}{\operatorname{var}(y)} \approx 0.47$. Gradient descent agrees
with the closed form to $10^{-6}$. Render the scatter with the fitted line on top, the $J$
contours with the GD path, and the cost curve.

### Step 13: First taste of feature scaling (optional)

**Goal:** see why raw feature scale slows gradient descent. (01-02 Steps 9–10 cover feature
scaling in depth, so skip this on the core path if you are short on time.)

1. Compute $H$ for raw `median_income`. You should get $\lambda_{\max} \approx 19.4$,
   $\lambda_{\min} \approx 0.19$, $\kappa \approx 100$, and a divergence threshold of
   $\alpha_{\max} \approx 0.10$.
2. Run GD at $\alpha = 0.09$ until the Step 10 convergence test fires and record the
   iterations.
3. Standardize: $z = (x - \bar x)/\sigma_x$. Fit $f(z) = w_z z + b_z$ with $\alpha = 1$ and
   with $\alpha = 0.5$. Convert back: $w = w_z/\sigma_x$, $b = b_z - w_z\bar x/\sigma_x$.
4. Draw the $J$ contours in the scaled parameter space next to the raw ones.

✅ **Checkpoint:** raw GD needs hundreds to a few thousand iterations. Scaled GD with
$\alpha = 1$ is essentially done after one iteration, and with $\alpha = 0.5$ after about 20
(the error halves every step).
The converted parameters match Step 12. The scaled contours are **circles**, while the raw
ones are long thin ellipses. This picture is the whole story of feature scaling, which
becomes essential in 01-02.

### Step 14: Promote to `core/`

Move into `core/` with tests: `rng` (Step 2), `csv` (Step 11), and `plot` (canvas, lines,
text, axes/ticks, scatter, multi-series line plot with legend, contour). Keep the
linear-regression code itself in this project. 01-02 rewrites it in vector form on top of
`Matrix`.

✅ **Checkpoint:** the experiment programs only `#include <ml/...>` headers and contain
nothing but loading, fitting and plotting. `ctest` is green.

## Experiments

Answer these in `NOTES.md` with plots:

1. **Noise.** Regenerate the synthetic data with $\sigma \in \{0.1, 1, 5\}$ and $m \in \{10, 100, 10000\}$.
   How far is the closed-form $(w^\star,b^\star)$ from $(3,4)$ in each case? How does $J_{\min}$
   relate to $\sigma^2$?
2. **The cap.** Refit housing without the 965 capped rows. How do $w$, $b$ and RMSE change,
   and why does the slope move in that direction?
3. **Initialization.** Start GD from several far-away $(w_0, b_0)$. Do they all reach the same
   point? Why is this guaranteed here, and why will it *not* be guaranteed for neural networks
   (02-01)?
4. **Shifted feature.** Add 100 to every synthetic $x$ (same targets, shifted). Recompute
   $\kappa$ and the iteration count. What does centering alone do to the Hessian?
5. **Is a line the right model?** Look at the housing scatter and the residual pattern
   ($y - \hat y$ vs. $x$). Name two things a straight line in one feature cannot capture.
   Course 01-02 addresses some of them.

## Common pitfalls

- **Non-simultaneous update:** updating $w$ and then computing $\partial J/\partial b$ with the
  new $w$. It often still "works", which makes it nasty. Your closed-form comparison catches it.
- **Integer division or `float`** in the cost: use `double` and `1.0 / (2.0 * m)`.
- **The y-axis upside down** in the plot: pixel row 0 is the top.
- **Bresenham gaps** for steep lines, from handling only one octant.
- **Marching-squares edge mix-ups:** test on $x^2 + y^2$ first. Wrong edge indexing gives
  plausible-looking but broken contours.
- **Linear contour levels** on $J$: everything interesting collapses into one ring near the
  minimum. Use log spacing.
- **Comparing GD to closed form too early:** stopping after 100 iterations and concluding a
  bug. Use the convergence test, or iterate until the change is at machine precision.
- **Box–Muller with $u_1 = 0$** gives $\log 0$. Map $[0,1)$ to $(0,1]$ first.

## Stretch goals

- Animate gradient descent: write one PPM per 10 iterations of the contour + path plot and
  turn them into a GIF with an external tool.
- Add anti-aliased lines (Xiaolin Wu) to `plot`.
- Implement **stochastic gradient descent** (one example per update) and compare its noisy
  path on the contour plot with batch GD. Mini-batches reappear in 02-01.
- Fit with **least absolute deviations** (minimize $\frac1m\sum|f - y|$) via subgradient
  descent and compare with the squared-error line on the housing data. Which is more
  affected by the capped rows?
- Render a 3-D-looking surface of $J$ with a simple isometric projection.

## Done when

- [ ] `ctest` passes for `rng`, `csv` and `plot` (including the marching-squares circle test).
- [ ] The analytic gradient matches finite differences to about $10^{-7}$ relative error.
- [ ] Gradient descent matches the closed-form solution to $10^{-6}$ on synthetic and housing data.
- [ ] `out/` contains the housing scatter with the fitted line, $J$ contours with the GD path, a
      multi-$\alpha$ cost-curve chart, and (if you did optional Step 13) raw vs. scaled contour plots.
- [ ] The observed divergence threshold matches $2/\lambda_{\max}$.
- [ ] `NOTES.md` answers the experiment questions.
- [ ] `rng`, `csv` and `plot` are promoted to `core/`.

## Self-check quiz

**Before you start**

1. What is $\frac{\partial}{\partial w}(wx + b - y)^2$?

   <details><summary>Answer</summary>

   $2(wx + b - y)\,x$. The $\frac12$ in the cost exists only to cancel this 2.

   </details>

2. What are the eigenvalues of the symmetric matrix $\begin{pmatrix} a & c \\ c & d\end{pmatrix}$?

   <details><summary>Answer</summary>

   $\lambda_{\pm} = \frac{a+d}{2} \pm \sqrt{\left(\frac{a-d}{2}\right)^2 + c^2}$. Both are real, and
   their product is the determinant $ad - c^2$.

   </details>

3. A binary PPM stores a $W\times H$ RGB image row by row, 3 bytes per pixel, top row first. At
   which byte offset (after the header) does pixel $(x, y)$ start?

   <details><summary>Answer</summary>

   $3\,(yW + x)$. Row $y = 0$ is the top of the image, which is why plot coordinates must be flipped.

   </details>

**After you finish**

1. Without running code, estimate $\lambda_{\max}(H)$ and $\alpha_{\max}$ for $x \sim U(0, 10)$.

   <details><summary>Answer</summary>

   $\overline{x^2} \approx 100/3 \approx 33.3$ and $\bar x \approx 5$, so the trace is about 34.3 and the
   determinant about $33.3 - 25 = 8.3$. That gives $\lambda_{\max} \approx 34.1$ and
   $\alpha_{\max} = 2/\lambda_{\max} \approx 0.059$.

   </details>

2. Predict what happens to $w^\star$, $b^\star$, $J_{\min}$ and $\alpha_{\max}$ if you multiply every
   target $y$ by 2.

   <details><summary>Answer</summary>

   $w^\star$ and $b^\star$ double and $J_{\min}$ quadruples. $\alpha_{\max}$ does not change, because the
   Hessian depends only on $x$.

   </details>

3. Predict what happens if you feed `median_income` in dollars (e.g. 38,700) instead of units of
   10k dollars, and keep the target in units of 100k dollars.

   <details><summary>Answer</summary>

   $w^\star$ shrinks by $10^4$ and $b^\star$ is unchanged. $\overline{x^2}$ grows by $10^8$, so
   $\lambda_{\max} \approx 2\times10^9$ and $\alpha_{\max} \approx 10^{-9}$. $\kappa$ grows to about
   $10^{10}$, and gradient descent barely moves $b$ in any reasonable number of iterations.

   </details>

4. Why are the contour ellipses of the synthetic $J(w, b)$ tilted?

   <details><summary>Answer</summary>

   The off-diagonal Hessian entry is $\bar x \ne 0$, so $w$ and $b$ are coupled. A larger slope can be
   partly compensated by a smaller intercept, so the valley runs diagonally. With centered $x$ the
   ellipses align with the axes.

   </details>

5. Your gradient descent lowers $J$ every iteration. Why is that not enough evidence that the
   gradient is correct?

   <details><summary>Answer</summary>

   Many wrong "gradients" (a missing factor, a non-simultaneous update, a slightly wrong sign on one
   term) still point downhill and lower $J$. Only matching finite differences and reaching the
   closed-form stationary point to $10^{-6}$ shows that you converge to the right place.

   </details>

6. The housing fit has an RMSE of about 84k dollars and $R^2 \approx 0.47$. Estimate the RMSE of
   always predicting the mean price.

   <details><summary>Answer</summary>

   $R^2 = 1 - \text{MSE}/\operatorname{var}(y)$, so $\operatorname{std}(y) = 84/\sqrt{1 - 0.47} \approx 115$,
   i.e. about 115k dollars. That baseline reappears in 01-02.

   </details>

7. Why use central differences $\frac{J(w+h) - J(w-h)}{2h}$ instead of forward differences
   $\frac{J(w+h) - J(w)}{h}$ for the gradient check?

   <details><summary>Answer</summary>

   The truncation error of central differences is $O(h^2)$ (about $10^{-10}$ at $h = 10^{-5}$), while
   forward differences have $O(h)$ error (about $10^{-5}$). Only the central version can reach the
   $10^{-7}$ relative-error target.

   </details>

## Further reading

- Andrew Ng, *Machine Learning Specialization*, Course 1, Week 1: "Supervised vs. unsupervised
  learning", "Regression model", "Cost function", "Train the model with gradient descent".
- G. James, D. Witten, T. Hastie, R. Tibshirani, *An Introduction to Statistical Learning*,
  2nd ed. (2021), Chapter 3.1 (simple linear regression).
- M. E. O'Neill, "PCG: A Family of Simple Fast Space-Efficient Statistically Good Algorithms
  for Random Number Generation", Harvey Mudd College tech report HMC-CS-2014-0905 (2014).
- G. E. P. Box and M. E. Muller, "A Note on the Generation of Random Normal Deviates",
  *Annals of Mathematical Statistics* 29(2), 1958.
- J. E. Bresenham, "Algorithm for computer control of a digital plotter", *IBM Systems
  Journal* 4(1), 1965.
- W. E. Lorensen and H. E. Cline, "Marching Cubes: A High Resolution 3D Surface Construction
  Algorithm", SIGGRAPH 1987 (marching squares is its 2-D analogue).
- R. Pace and R. Barry, "Sparse Spatial Autoregressions", *Statistics & Probability Letters*
  33(3), 1997 (source of the California Housing data).
- A. Géron, *Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow*, Chapter 2
  (the same housing data, explored in Python).
