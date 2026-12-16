# DL 1 — Neural Networks & Deep Learning

This is where the deep-learning engine gets built. In the ML specialization you already wrote
logistic regression (01-03) and an MLP with hand-derived backprop (02-01). This course covers
the same models again, but each project looks at them from a new angle: **performance**
(a fast, threaded matmul that everything later depends on), **careful derivation** (the
computation-graph view of backprop), and **generality** (a reverse-mode autograd engine on an
N-d tensor, which is the foundation for courses 05–08).

## Syllabus modules covered

From the Deep Learning Specialization, Course 1 *"Neural Networks and Deep Learning"*:

1. **Introduction to deep learning**: what a neural network is, supervised learning with
   NNs, structured vs. unstructured data, why deep learning took off (data, compute, algorithms).
2. **Logistic regression as a neural network, NumPy, and vectorization**: binary
   classification, the cost function, gradient descent on a computation graph, vectorizing
   over examples, broadcasting.
3. **Single-hidden-layer networks, activation functions, and backpropagation**: network
   representation, vectorized forward pass, tanh/sigmoid/ReLU and their derivatives,
   backprop for a shallow network, random initialization.
4. **Building and training deep, fully connected networks**: L-layer notation, forward and
   backward propagation in deep nets, getting matrix dimensions right, why deep
   representations help, parameters vs. hyperparameters.

## Projects

| # | Project | Syllabus modules | New in `core/` | Est. time |
| --- | --- | --- | --- | --- |
| 04-01 | [Vectorization & logistic regression as a neural net](01-vectorization-and-logistic-regression-nn/README.md) | 1, 2 | `gemm` (blocked, packed, threaded matmul + thread pool), `cifar` | 20–30 h |
| 04-02 | [Shallow network on planar data](02-shallow-network-planar-data/README.md) | 3 | (project-local float matrix wrapper; dataset generators you may keep) | 10–15 h |
| 04-03 | [Autograd engine & deep L-layer networks](03-autograd-and-deep-networks/README.md) | 3, 4 | `tensor` (views, general broadcasting, `concat`/`stack`/`split`, `index_select`), `autograd`, `nn` (`Module`, `Linear`, activations, losses) | 35–50 h |

Times assume you write and test every line yourself. 04-03 is the biggest project of the
first half of the curriculum, so give it the time it needs.

## Core path and fast track

Steps marked **(optional)** in the guides are not needed by any later project. Everything else
is on the core path.

| Project | Core path | Optional | Core / full time |
| --- | --- | --- | --- |
| 04-01 | `gemm` ladder (Steps 1–3, 5–7), `cifar` loader, logistic regression loop vs. vectorized, training | Step 4 (reassociation lesson), Step 8 (bandwidth), Step 14 (error analysis, weight image) | ~16–24 h / ~20–30 h |
| 04-02 | matrix wrapper, generators, LR baseline, shallow net with gradient check, training, zero init, hidden-size sweep | Step 9 (init scale), Step 11 (activations), Step 12 (other datasets) | ~7–10 h / ~10–15 h |
| 04-03 | everything engine-related (Steps 1–12) and the Fashion-MNIST baseline (Step 14) | Step 13 (CIFAR cat 2- vs. 4-layer) | ~32–46 h / ~35–50 h |

**Fast track.** Courses 01–02 already covered some of this material, so you can move faster
through these parts:

- **Logistic regression (04-01 Steps 11–13)** is the same model as 01-03. Only the row-layout
  vectorization on `gemm`, the stable BCE-from-logits and the CIFAR data are new. Reuse your
  01-03 derivation and spend the time on the timing comparison.
- **Hand-derived backprop (04-02)** repeats the idea of 02-01 for one hidden layer. If 02-01
  went smoothly, do the derivation in both layouts quickly. Don't skip the gradient check
  (Step 6) or the zero-init demo (Step 8), because 04-03 Step 9 compares your autograd against
  this manual network.
- **Do not fast-track 04-03.** Every later course depends on its views, broadcasting, gather and
  graph-ownership design. If anything, budget more time for it.

## What you will have by the end

- A single-precision `gemm` that runs tens of GFLOPS (possibly 100+) on your laptop, with
  correctness tests on awkward sizes, a benchmark plot, and an honest comparison with the
  CPU's theoretical peak.
- A CIFAR-10 loader and a "cat vs. non-cat" logistic-regression baseline with error analysis.
- A from-scratch shallow network whose backprop you derived on paper and verified numerically,
  with a grid of decision-boundary plots.
- An N-d `Tensor` with views on any axis, general broadcasting, `concat`/`stack`/`split` and
  row gathering, reverse-mode autodiff, a `Module`/`Linear` layer system and fused,
  numerically stable losses. Every DL project after this one is built on it.
- Deep MLPs trained with that engine on MNIST, Fashion-MNIST and CIFAR cat-vs-non-cat.

## Prerequisites

- Courses 01–03 done, in particular: `plot` (01-01, contours from 01-03), `rng`, `metrics`,
  `idx` loader and `nn_basic` (02-01), `image` grids (03-01).
- Data: CIFAR-10 binary (`data/cifar-10-batches-bin/`), MNIST (`data/mnist/`),
  Fashion-MNIST (`data/fashion-mnist/`). See [data/README.md](../data/README.md).

## Course-specific notes

- **Switch to `float`.** From here on the engine is single precision. Put a
  `using real = float;` alias in one header and use it in the engine instead of writing
  `float` everywhere. In 05-01 you will compile a `double` build of the engine for gradient
  checking, and this alias makes that a one-line change.
- **One layout convention for the whole DL half.** Examples are **rows** (batch-first,
  row-major): a mini-batch of activations is `m × n`. Weight matrices keep the course's
  shape `n_out × n_in`, and a dense layer computes $Z = A_{\text{prev}} W^\top + b$.
  04-01 explains the choice and gives the translation table for the course formulas
  (which put examples in columns). Later image tensors are `N × C × H × W`.
- **Release builds for anything timed.** `-O3 -march=native`. Keep a Debug +
  `-fsanitize=address,undefined` build for the tests.
- **Benchmarks on a laptop are noisy.** Turbo boost, thermal throttling and power profiles
  change clock speeds. Plug in, close heavy apps, repeat measurements and report medians.
