# Course 02 — Advanced Learning Algorithms

The second course of the Machine Learning Specialization, rebuilt as three C++ projects.
You write a neural network with hand-derived backpropagation and train it on MNIST. Then you
learn to diagnose models systematically (bias, variance, learning curves, skewed classes).
Finally you build decision trees, random forests and an XGBoost-style gradient-boosting library.
The course uses TensorFlow. Here every layer, gradient and split criterion is your own code.

## Syllabus modules covered

1. **Neural network layers and forward propagation.** Neurons, layers, the $a^{[l]}$ / $W^{[l]}$
   notation, how a network computes its output, and forward propagation by hand ("coffee
   roasting", XOR).
2. **Training neural networks, activation functions, softmax and multiclass classification.**
   Loss functions, backpropagation, ReLU vs. sigmoid vs. linear, why non-linear activations are
   necessary, softmax + cross-entropy, numerically stable "from logits" losses, multiclass
   vs. multi-label.
3. **Model evaluation, bias and variance, and the ML development process.** Train/cross-validation/test
   splits, diagnosing bias and variance, regularization and model-size sweeps, learning curves,
   baselines, error analysis, adding data, skewed datasets and precision/recall, ethics.
4. **Decision trees, information gain, random forests and XGBoost.** Entropy, information gain,
   one-hot and continuous splits, regression trees, bagging, random forests, gradient boosting with
   second-order (XGBoost-style) trees, and when to use trees vs. neural networks.

## Projects

| Project | Syllabus modules | New in `core/` | Estimated time |
| --- | --- | --- | --- |
| [01 — Neural network for MNIST from scratch](01-neural-network-mnist-from-scratch/README.md) | 1, 2 | `idx` loader, `nn_basic` (Dense layer with hand-written backward, sigmoid/ReLU/linear, softmax + cross-entropy, mini-batch SGD trainer) | 6–8 evenings (18–25 h) |
| [02 — Model evaluation, bias & variance](02-model-evaluation-bias-variance/README.md) | 3 | `preprocess` (3-way split), `metrics` (PR curve, threshold sweep), `plot` (multi-series polish: markers, reference lines, step curves), `nn_basic` (L2 regularization, MSE loss) | 5–6 evenings (14–18 h) |
| [03 — Decision trees, random forests & gradient boosting](03-decision-trees-forests-boosting/README.md) | 4 | `tree` (classification & regression trees, random forest, gradient-boosted trees), `csv` (Adult quirks), `plot` (bar charts) | 7–10 evenings (20–30 h) |

## Core path and fast track

Steps marked **(optional)** in the guides are not needed by any later project. Experiments
and stretch goals are always optional.

| Project | Core path | Optional steps | Core / full time |
| --- | --- | --- | --- |
| 02-01 | Steps 1–4, 6–8, 10–13 | 5 (linear-collapse demo), 9 (learning the coffee boundary) | ~19 h / ~21 h |
| 02-02 | Steps 1–7, 9–12, 14 | 8 (tabular error analysis), 13 (comparing PR curves of several models) | ~13 h / ~16 h |
| 02-03 | all steps | none | ~25 h / ~25 h |

Fast-track notes:

- **What later projects use:** `idx` and `nn_basic` (02-01; extended in 03-02 and 03-04), the
  3-way split, L2 and MSE in `nn_basic`, PR curves and multi-series plots (02-02; reused in
  03-02, 04-01, 06-01, 07-03), and `plot::bar_chart` (02-03; reused in 06-01). The `tree`
  module itself is not used again, so if you are short on time you can keep 02-03's Step 5
  depth sweep and Step 12 comparison brief, but build the bar chart.
- **The MLP comes back** in 04-03, rebuilt on autograd (its Step 10 reproduces 02-01 on MNIST).
  Do 02-01's hand-derived backprop and gradient checks properly; they are what you will compare
  the autograd engine against.
- **Error analysis** is a syllabus item here (02-02 Step 8, optional) and the main subject of
  06-01, on images. If you skip Step 8, read its goal and checkpoint so you know the idea.
- **Bias/variance** returns in 06-01 and 06-02 (avoidable bias, data mismatch) with the same
  train/dev comparison you learn in 02-02.
- **Optimizers:** 02-01 uses plain mini-batch SGD on purpose. Momentum, RMSprop and Adam are
  05-02's subject, so don't build them here (except Adam's small `adam_step` in 03-02).

## What you will have built by the end

- An IDX reader that validates magic numbers and sizes and loads MNIST.
- A small neural-network library on top of your `Matrix`: dense layers with forward and
  backward passes you derived, activations, softmax + cross-entropy from logits, L2
  regularization, and a mini-batch SGD loop. It reaches roughly 97–98% test accuracy on MNIST.
- A diagnostics toolkit: 60/20/20 splits, degree and $\lambda$ sweeps, learning curves,
  precision–recall curves and threshold selection, all rendered by your own `plot`.
- A tree library: ID3-style classification trees on one-hot features, CART-style
  threshold splits on continuous features, regression trees, a random forest and a
  histogram-based gradient-boosting machine with XGBoost's gain formula.
- Honest comparisons of linear models, neural networks and tree ensembles on the same
  tabular datasets.

## Prerequisites

- Course 01, in particular `matrix`, `preprocess`, `metrics`, `plot` (contours, decision
  regions) and `rng`.
- Matrix calculus at the level of "derivative of a scalar loss w.r.t. a matrix of weights".
  02-01 walks you through it.
- Datasets: MNIST, Wine Quality, Mushroom, Adult, plus California Housing again (and optionally
  Breast Cancer Wisconsin). See [data/README.md](../data/README.md).

## Course-specific notes

- **Still `double`, still `Matrix`.** These projects run on your 01-02 `Matrix`. MNIST
  training in double precision with a simple (well-ordered, single-threaded) matmul takes tens of
  seconds to a few minutes per epoch on this CPU. That's acceptable. The fast `float` engine
  (`gemm`, `tensor`, `autograd`) comes in course 04, and `nn_basic` stays around for 03-02 and
  03-04.
- **Derive before you code.** 02-01's backpropagation and 02-03's XGBoost leaf weights are
  derivation exercises with "check your derivation" blocks. Do them on paper first.
- **Gradient checking is mandatory** for every layer in `nn_basic`, done in double on tiny networks.
- **From 02-02 on, never tune on the test set.** Choose models on the cross-validation set and
  report the test number once.
- **Adam** is mentioned in 02-01 but implemented properly in 05-02. Plain mini-batch SGD is
  enough for everything here.
