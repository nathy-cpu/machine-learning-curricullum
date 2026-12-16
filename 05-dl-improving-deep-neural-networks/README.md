# DL 2 — Improving Deep Neural Networks: Hyperparameter Tuning, Regularization and Optimization

By the end of course 04 you have an autograd engine that can train an MLP. This course turns it
into a small framework and teaches the practical craft of making networks train *well*:
setting up train/dev/test data, diagnosing bias and variance, initializing so signals neither
vanish nor explode, regularizing, using optimizers that are faster than plain gradient descent,
normalizing activations, and searching hyperparameters systematically. Every technique gets
built from scratch, verified (now with a proper double-precision gradient checker), and measured
on experiments you design.

## Syllabus modules covered

From the Deep Learning Specialization, Course 2 *"Improving Deep Neural Networks:
Hyperparameter Tuning, Regularization and Optimization"*:

1. **Practical aspects of deep learning**: train/dev/test splits, bias and variance, the basic
   recipe, weight initialization, L2 regularization, dropout, other regularizers (data
   augmentation, early stopping), normalizing inputs, vanishing/exploding gradients, and gradient
   checking.
2. **Optimization algorithms**: mini-batch gradient descent, exponentially weighted averages
   and bias correction, momentum, RMSprop, Adam, learning-rate decay, local optima and plateaus.
3. **Hyperparameter tuning, batch normalization and programming frameworks**: tuning process,
   appropriate scales, "pandas vs. caviar", batch norm (train and test time), softmax regression,
   and deep learning frameworks / TensorFlow. Here you build your own framework, and that
   build replaces the TensorFlow part.

## Projects

| # | Project | Syllabus modules | New in `core/` | Est. time |
| --- | --- | --- | --- | --- |
| 05-01 | [Initialization, regularization & gradient checking](01-initialization-regularization-gradcheck/README.md) | 1 | `gradcheck`, `init`, `Dropout` + recursive train/eval mode, parameter freezing, L2 helper | 20–28 h |
| 05-02 | [Optimization algorithms](02-optimization-algorithms/README.md) | 2 | `optim` (SGD, Momentum, RMSprop, Adam/AdamW, parameter groups, step-indexed schedules incl. warm-up + cosine, clipping), `data` (sample-struct Dataset, DataLoader with collate, splits) | 20–28 h |
| 05-03 | [BatchNorm, hyperparameter search & framework polish](03-batchnorm-hyperparameter-search-framework/README.md) | 3 | `BatchNorm1d`, `Sequential`, buffers, `serialize`, `hparam`, log axes in `plot` | 22–30 h |

## Core path and fast track

Steps marked **(optional)** in the guides are not needed by any later project. Everything else
is on the core path. Most of this course is framework code that courses 06–08 build on, so
little is optional.

| Project | Core path | Optional | Core / full time |
| --- | --- | --- | --- |
| 05-01 | double build, `gradcheck` on the whole engine, `init`, init and vanishing-gradient experiments, bias/variance, overfitting testbeds, L2, `Dropout` + train/eval + freezing, early stopping | Step 12 (augmentation), Step 13 (input normalization), Step 14 (regularization showdown) | ~15–21 h / ~20–28 h |
| 05-02 | EWMA, `Optimizer` + parameter groups, all optimizers, playground, schedules + clipping, `data`, batch-size study, optimizer comparison | Step 9 (LR decay on Fashion-MNIST), Step 10 (plateaus) | ~17–24 h / ~20–28 h |
| 05-03 | BatchNorm (composite + fused), buffers, `Sequential`, `serialize`, log axes, softmax baseline, BN comparison, `hparam`, parallel trials, search, final model | Step 13 (framework write-up) | ~20–27 h / ~22–30 h |

**Fast track.**

- **Bias/variance and the basic recipe (05-01 Step 7)** repeat 02-02 on a new dataset. If
  02-02's diagnostics are fresh, run the two models and write the diagnosis briefly.
- **Softmax regression (05-03 Step 7)** is the model from 02-01 and 04-03 with no hidden layer.
  It takes minutes with your framework. The new part is using it as a baseline.
- **L2 regularization (05-01 Step 9)** is the same penalty as in 01-03 and 02-02. The new parts
  are gradchecking the regularized loss and the weight-decay view.

## What you will have by the end

- A double-precision gradient checker that every differentiable op and module in `core/` passes,
  now and in every later course.
- Initialization schemes with plots that show *why* they work (per-layer activation and gradient
  histograms in a deep net).
- L2/weight decay, inverted dropout and early stopping, compared on deliberately overfit models.
- A `DataLoader`, four optimizers with learning-rate schedules and gradient clipping, and a 2-D
  "optimizer playground" that draws their trajectories over contour plots.
- `BatchNorm1d` with a hand-derived backward, `Sequential`, checkpoint save/load, and a parallel
  random-search harness with log-scale sampling.
- A tuned Fashion-MNIST MLP at roughly 89–90% test accuracy, and a short write-up that compares
  your framework with TensorFlow/PyTorch.

## Prerequisites

- Course 04 complete: `gemm` + thread pool, `tensor`, `autograd`, `nn` (`Module`, `Linear`,
  activations, losses).
- From earlier courses: `plot` (lines, scatter, contours, histograms; 01-01/01-03/03-01),
  bias/variance diagnostics and learning curves (02-02), `image` grids (03-01).
- Data: Fashion-MNIST (`data/fashion-mnist/`). Everything else is synthetic and generated by
  you (2-D datasets from 04-02, 2-D test functions).

## Course-specific notes

- **One fixed data split for the whole course.** Shuffle Fashion-MNIST's 60,000 training
  images with a fixed seed and take 10,000 as the **dev** set and the rest (50,000) as **train**.
  The official 10,000 test images are the **test** set. Touch it only for final numbers. Use the
  same seed in all three projects so results stay comparable.
- **Report ranges across seeds.** Many differences in this course (optimizer A vs. B, dropout
  0.8 vs. 0.9) are smaller than seed-to-seed noise. Run 3 seeds for anything you claim.
- **Keep runs short.** A Fashion-MNIST MLP epoch should take seconds with your `gemm`. Plan
  experiments around 10–30 epoch runs and use subsets when sweeping many settings.
- **Mind the threads.** Your `gemm` already uses all cores. When you start running several
  trainings in parallel (05-03), give each one a single-threaded `gemm`, or run trials
  sequentially. Never both.
