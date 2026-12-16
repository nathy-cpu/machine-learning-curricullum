# Course 01 — Supervised Machine Learning: Regression and Classification

This is the first course of the Machine Learning Specialization, rebuilt as three C++ projects.
You start with an empty `core/` folder and a blank image file. By the end you have a small
numerical toolkit, a plotting library that renders to PPM, and working linear and logistic
regression. You will have checked every gradient you wrote against finite differences or a
closed-form solution.

## Syllabus modules covered

1. **Supervised vs. unsupervised learning, single-variable linear regression, cost functions
   and gradient descent.** The vocabulary of ML (training set, features, targets, model,
   parameters, cost), the squared-error cost and how batch gradient descent minimizes it.
2. **Multiple linear regression, feature scaling and polynomial features.** Vectorized models,
   why scaling makes gradient descent fast, feature engineering and the normal equation.
3. **Logistic regression, decision boundaries, overfitting and regularization.** Classification
   with the sigmoid and log-loss, linear and nonlinear decision boundaries, the bias/variance
   picture of over- and underfitting, and L2 regularization for linear and logistic models.

## Projects

| Project | Syllabus modules | New in `core/` | Estimated time |
| --- | --- | --- | --- |
| [01 — Linear regression, one variable](01-linear-regression-one-variable/README.md) | 1 | `rng`, `csv` (minimal), `plot` (canvas, lines, scatter, axes, text, line plots, contours) | 4–6 evenings (12–20 h) |
| [02 — Multiple linear regression](02-multiple-linear-regression/README.md) | 2 | `matrix` (incl. Gaussian elimination / Cholesky), `preprocess` (imputation, one-hot, split, scaler, polynomial features), `metrics` (MSE, RMSE, MAE, R²) | 4–6 evenings (12–18 h) |
| [03 — Logistic regression & regularization](03-logistic-regression-regularization/README.md) | 3 | `metrics` (accuracy, log-loss, precision/recall/F1, confusion matrix), `plot` (filled decision regions), `preprocess` (stratified split), `csv` (no-header option) | 4–5 evenings (10–15 h) |

The times assume you write and test everything yourself. 01-01 takes longest relative to
its ML content because you also build the plotting library there.

## Core path and fast track

Steps marked **(optional)** in the guides are not needed by any later project. Experiments
and stretch goals are always optional.

| Project | Core path | Optional steps | Core / full time |
| --- | --- | --- | --- |
| 01-01 | Steps 1–12, 14 | 13 (first taste of feature scaling) | ~15 h / ~16 h |
| 01-02 | Steps 1–10, 13, 14 | 11 (deliberate GD bugs), 12 (diagnostic plots) | ~13 h / ~15 h |
| 01-03 | Steps 1–2, 4–14 | 3 (non-convexity plot) | ~12 h / ~12.5 h |

Fast-track notes:

- **Don't skip the library work.** `rng`, `csv`, `plot` (incl. contours and decision regions),
  `matrix` (incl. Cholesky), `preprocess` and `metrics` are used in nearly every later
  project. If the ML content is familiar, move quickly through the derivations, but build
  and test these modules properly.
- **Feature scaling** is introduced in 01-01 Step 13 and done properly in 01-02 Steps 9–10.
  Doing only the 01-02 version is enough.
- **Polynomial features** (01-02 Step 13) are reused in 01-03 Step 10 and 02-02 Step 4, and the
  **regularized normal equation** (01-03 Step 13) drives 02-02's λ sweeps. Both are core.
- **Logistic regression recurs** in 04-01 as a one-neuron network, derived in both the course's
  column layout and your row layout.
  If you know it well, the 01-03 derivations go fast here, and 04-01's re-derivation becomes a
  translation exercise.
- **Overfitting and λ** come back systematically in 02-02 (train/CV/test, learning curves). 01-03
  Part B is the intuition; 02-02 is the method. Don't spend long polishing 01-03's λ table.

## What you will have built by the end

- A `core/` static library (`namespace ml`) with a home-made test harness registered in CTest.
- `rng`: a reproducible PRNG with uniform/normal sampling, shuffling and sampling.
- `csv`: a small CSV reader that handles headers, numeric and categorical columns and missing values.
- `plot`: PPM canvas, Bresenham lines, markers, axes with "nice" ticks, bitmap-font text,
  scatter and multi-series line plots with a simple legend, contour plots (marching squares)
  and filled decision-region plots.
- `matrix`: a dense row-major `Matrix` of `double` with the operations classical ML needs
  and two linear solvers.
- `preprocess` and `metrics`: the data pipeline and the evaluation functions you will reuse
  in every later classical-ML project.
- Experiment programs that fit and diagnose linear regression on California Housing,
  logistic regression on the Breast Cancer Wisconsin dataset, and regularized polynomial
  logistic regression on a 2-D dataset you generate yourself.

## Prerequisites

- Modern C++ (C++20), CMake, a debugger. No ML background needed.
- Calculus (partial derivatives, chain rule) and linear algebra (matrix products, transpose,
  solving linear systems).
- Datasets: California Housing and Breast Cancer Wisconsin. See [data/README.md](../data/README.md)
  for download commands. They go in `data/housing/` and `data/wdbc/`.

## Course-specific notes

- **Use `double` everywhere in this course.** The datasets are small. Precision makes it much
  easier to compare gradient descent against closed-form solutions to 1e-6.
- **Plots are part of the deliverable.** Every project writes PPM images to its own `out/`
  folder. Put the important ones in your `NOTES.md` (convert to PNG with your image viewer
  if your Markdown viewer can't show PPM).
- **The library grows across projects.** 01-01 deliberately keeps `csv` and the math minimal
  (plain `std::vector<double>`). 01-02 adds `Matrix` and you may refactor 01-01's code to use
  it, but you don't have to.
- **Vocabulary follows Andrew Ng's course:** $m$ training examples, $n$ features,
  $x^{(i)}$ / $y^{(i)}$ for the $i$-th example, $x_j$ for the $j$-th feature, model
  $f_{\mathbf{w},b}$, cost $J$, learning rate $\alpha$, regularization parameter $\lambda$.
- Course 02 builds directly on `matrix`, `preprocess`, `metrics` and `plot`, so keep their
  interfaces clean and tested.
