# `core/` — your growing ML library

This folder starts empty. Over the 30 projects it grows into a small machine-learning
framework: a matrix library, a plotter, classical ML algorithms, a tensor type with
reverse-mode automatic differentiation, neural-network layers, optimizers, data loaders,
convolution, recurrent and attention layers.

Project folders contain only **experiment programs** (the `main()`s that load data, train,
evaluate and plot). Anything a later project will reuse belongs here. Each guide has a
"Promote to `core/`" note that tells you what to move in.

---

## Design principles

- **Readable first.** Choose the clearest implementation, then optimize the few hot spots
  a guide points at (mainly matmul and convolution).
- **Small, explicit interfaces.** Plain structs and free functions are fine. Avoid deep
  inheritance hierarchies; a `Module` base class in the DL part is about as fancy as it
  needs to get.
- **Value semantics + RAII.** `std::vector` for storage, no raw `new`/`delete`.
- **Fail loudly.** Shape mismatches should throw (or assert) with a message that prints
  both shapes. You will hit hundreds of these; good messages save hours.
- **Tests for everything in `core/`.** A home-made `CHECK`/`CHECK_NEAR` harness + CTest.
  Gradient-check every differentiable op you add (from 05-01 on, use your `gradcheck`).

## Suggested layout

```text
core/
├── CMakeLists.txt          # builds libmlcore.a
├── include/ml/             # public headers: #include <ml/matrix.hpp>
├── src/                    # implementations
└── tests/                  # test_matrix.cpp, test_autograd.cpp, ...
```

---

## Module roadmap

The **Introduced** column is the project that first builds the module; **Extended** lists
projects that add to it. Project IDs are `<course folder>-<project>`, e.g. `04-03` =
`04-dl-neural-networks-and-deep-learning/03-autograd-and-deep-networks`.

### Foundations (classical ML, `double`)

| Module | What it is | Introduced | Extended |
| --- | --- | --- | --- |
| `rng` | Seeded RNG helpers: uniform, normal (Box–Muller), shuffle, sampling without replacement | 01-01 | 03-04 |
| `csv` | CSV reader: header, numeric/categorical columns, missing values | 01-01 | 01-02, 01-03 (no-header files), 02-03 |
| `plot` | PPM canvas, lines (Bresenham), scatter, axes/ticks, text (8×8 bitmap font), legend, contour (marching squares) | 01-01 | 01-03 decision boundaries · 02-02 markers, reference lines, step curves, PR curves · 02-03 bar charts · 03-01 image grids, histograms · 05-03 log axes · 06-01 heatmaps / confusion matrices · 08-03 labelled attention maps |
| `matrix` | Dense row-major `Matrix` (double): arithmetic, transpose, matmul, row/col reductions, slicing; linear solvers (Gaussian elimination with partial pivoting, Cholesky), power iteration | 01-02 | 02-01 (`AᵀB` / `ABᵀ` products) · 03-03 |
| `preprocess` | Standard scaler, polynomial features, one-hot encoding, imputation, train/test split | 01-02 | 01-03, 02-02 |
| `metrics` | MSE/RMSE/MAE, R², accuracy, log-loss, precision/recall/F1, confusion matrix, PR & ROC curves | 01-02 | 01-03, 02-01 (multi-class confusion matrix), 02-02 (PR curve), 06-01 (ROC/AUC, used in 07-04) |
| `idx` | Loader for the IDX format (MNIST, Fashion-MNIST, EMNIST) | 02-01 | — |
| `nn_basic` | Dense layer with hand-written forward/backward, activations, softmax + cross-entropy, simple trainer | 02-01 | 02-02 (L2, MSE loss), 03-02, 03-04 (later superseded by `nn`) |
| `tree` | Decision tree (classification & regression), random forest, gradient-boosted trees | 02-03 | — |
| `image` | `Image` type (HxWxC floats), PGM/PPM read & write, resize (bilinear), crop, flip, grid composition | 03-01 | 06-02, 06-03 (connected components), 07-02, 09-02 (alpha compositing) |
| `cluster` | K-means, k-means++ init, multiple restarts | 03-01 | 07-03 (anchor boxes) |
| `stats` | Mean/variance/covariance, Gaussian densities (univariate; multivariate optional) | 03-01 | 03-03 |
| `eig` | Symmetric eigensolver (cyclic Jacobi), power iteration (optional); used for PCA | 03-03 | 08-02 (2-D embedding plots) |
| `rl` | Environment interface, tabular MDP + value iteration (policy iteration optional), replay buffer, ε-greedy policy helpers | 03-04 | — |

### Deep-learning engine (`float`)

| Module | What it is | Introduced | Extended |
| --- | --- | --- | --- |
| `gemm` | Fast single-precision matmul: loop reordering, cache blocking, transposed packing, `std::thread` parallelism; a small thread pool | 04-01 | 07-01 (`im2col` uses it) |
| `cifar` | CIFAR-10 / CIFAR-100 binary-format loader | 04-01 | 07-02 |
| `datasets2d` (optional) | Synthetic 2-D datasets: planar flower, moons, circles, blobs, Gaussian quantiles | 04-02 | 05-01, 05-02 |
| `tensor` | N-d contiguous float tensor: shape, strides, views on any axis (reshape, `slice`, `permute`, `expand`), `contiguous()`, general broadcasting, `concat`/`stack`/`split`, `index_select`, an `Index` type for integer labels | 04-03 | every DL project; 08-05 batched matmul, softmax over last axis |
| `autograd` | Reverse-mode autodiff: computation graph, topological sort, gradient accumulation, `no_grad` scope, `detach` | 04-03 | every DL project; 08-01 `retain_grad` (gradients of non-leaf tensors) |
| `nn` | `Module` base with parameter registry; `Linear` (accepts `[..., in]`), activations (sigmoid, tanh, ReLU, leaky ReLU), losses (BCE, softmax-CE, MSE) | 04-03 | 05-01 `Dropout`, recursive `train()`/`eval()`, freezing (`set_requires_grad`, `frozen`), L2 penalty helper · 05-03 `BatchNorm`, `Sequential`, buffers, save/load · 06-03 masked BCE · 07-03 weighted/masked loss family (CE, MSE, BCE), per-pixel CE · 08-04 positive-weighted BCE · 07-xx conv layers · 08-xx recurrent/attention layers |
| `gradcheck` | Numerical gradient checking for any op/module (central differences in double) | 05-01 | — |
| `init` | Zeros, random normal, `lecun_normal_` (the course's "Xavier"), `xavier_normal_` (Glorot), He initialization | 05-01 | — |
| `optim` | `SGD`, `Momentum`, `RMSprop`, `Adam` (+ weight decay), parameter groups, step-indexed LR schedules incl. warm-up + cosine, gradient clipping | 05-02 | 08-01 (clip by value) · used heavily in 07-02, 08-05 |
| `data` | `Dataset` returning an `Example` struct of tensors, `DataLoader` with collate (stack or pad + mask): shuffling, mini-batching, train/dev/test splits | 05-02 | 06-02 |
| `serialize` | Save/load model parameters and buffers to a simple binary format; non-strict loads (report missing/unexpected names), dtype conversion | 05-03 | 07-02 (optimizer state) |
| `hparam` | Random/log-scale hyperparameter search harness, parallel trials | 05-03 | — |
| `eval` | Confusion matrix rendering, mistake galleries, error-tagging CSV, latency measurement | 06-01 | 06-02 |
| `augment` | Random crop/pad, flip, rotation, noise, blur, elastic-ish distortion | 06-02 | 07-02 |
| `shapeworld` | Synthetic scene generator: shapes, colors, clutter, bounding boxes, masks, multi-labels | 06-03 | 07-03 |
| `conv` | `Conv2d` (naive + `im2col`), `MaxPool2d`, `AvgPool2d`, `Flatten`, `BatchNorm2d`, later `GlobalAvgPool`, `ConvTranspose2d` | 07-01 | 07-02 residual blocks, `GlobalAvgPool`, depthwise conv · 07-03 `ConvTranspose2d`, `upsample_bilinear2x` (optional) · 08-04 `Conv1d` |
| `detect` | IoU, non-max suppression, mAP, YOLO target encoding/decoding | 07-03 | 09-02 sliding-window scan, heatmap → boxes, 1-D peak picking |
| `text` | Vocabulary, char/word tokenization, one-hot / index encoding, sampling with temperature | 08-01 | 08-02 · 08-03 beam search, BLEU · 08-05 top-k sampling (BPE stretch) |
| `rnn` | `RNNCell`, `GRUCell`, `LSTMCell`, unrolling helpers, length-aware bidirectional wrapper, `Embedding` | 08-01 | 08-02, 08-03, 08-04 |
| `audio` | WAV (RIFF PCM) read/write, radix-2 FFT, STFT/spectrogram, mixing & gain | 08-04 | — |
| `attention` | Scaled dot-product attention, masks, `MultiHeadAttention`, `LayerNorm`, positional encodings, Transformer encoder/decoder blocks | 08-03 (additive attention) | 08-05 |
| `svm` | Linear SVM (Pegasos), kernel SVM via SMO, kernels, kernel cache (optional) | 09-01 | — |

---

## Two numeric worlds

Courses 01–03 use `Matrix` (double, 2-D, hand-derived gradients). From 04-03 on you use
`Tensor` (float, N-d, autograd). They can coexist. Write a pair of conversion functions so
you can, for example, run your `eig`-based PCA on embeddings produced by the DL engine.
