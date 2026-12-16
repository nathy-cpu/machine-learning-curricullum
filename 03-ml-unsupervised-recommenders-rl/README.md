# ML 3 – Unsupervised Learning, Recommenders, Reinforcement Learning

The third course of the Machine Learning Specialization leaves the comfortable world of
"inputs `x` with labels `y`". You will find structure in unlabeled data, learn what users
like from a sparse table of ratings, compress data along its directions of largest
variance, and train an agent that learns from rewards instead of labels.

## Syllabus modules covered

From the specialization syllabus:

1. **K-means clustering and anomaly detection.** Clustering, the distortion cost function,
   initialization and choosing K; Gaussian density estimation, choosing ε, anomaly
   detection versus supervised learning, feature choice.
2. **Collaborative filtering, content-based recommendations, and principal component
   analysis (PCA).** Collaborative filtering with per-user and per-item parameters, mean
   normalization, finding related items, content-based filtering with neural networks,
   recommending from a large catalogue, ethics; PCA for visualization and compression.
3. **Rewards, state–action values, continuous state spaces, and deep reinforcement
   learning.** Return, discount factor, policy, the Bellman equation, stochastic
   environments, continuous states, deep Q-networks, ε-greedy exploration, mini-batches
   and soft updates.

## Projects

| Project | Syllabus modules | New in `core/` | Estimated time |
| --- | --- | --- | --- |
| [01 K-means & anomaly detection](01-kmeans-and-anomaly-detection/README.md) | 1 | `image`, `cluster`, `stats`; `plot` image grids + histograms | 2 weeks of evenings (~25–30 h) |
| [02 Recommender systems](02-recommender-systems/README.md) | 2 (CF, content-based, ethics) | `nn_basic` extended (linear output, input gradients, small Adam step) | 1.5–2 weeks (~20–25 h) |
| [03 PCA & eigenfaces](03-pca-eigenfaces/README.md) | 2 (PCA) | `eig` (Jacobi + power iteration), PCA in `stats`, `matrix` helpers | 1–1.5 weeks (~15–20 h) |
| [04 Reinforcement learning](04-reinforcement-learning/README.md) | 3 | `rl`; `rng` extended; `nn_basic` extended (copy/soft update, Huber) | 2–3 weeks (~30–40 h) |

Do them in order. 03-03 does not depend on 03-02, so you can swap those two if you want
to get the eigensolver out of the way first. 03-04 needs 03-02's `nn_basic` extensions
(Step 9) and `adam_step` (Step 5).

## Core path and fast track

Steps marked **(optional)** are not needed by later projects; everything else is on the core
path. The guide headers give core and full hours.

| Project | Core | Optional | Core / full |
| --- | --- | --- | --- |
| 03-01 | Steps 1–11, 13: `image` (used from 04-01 on), k-means + k-means++ in `cluster` (07-03 anchors), histograms (05-01), `stats` with the product Gaussian model, ε by CV F1, comparison with logistic regression | Step 12 (multivariate Gaussian) | ~24 h / ~28 h |
| 03-02 | Steps 1–12: baselines, gradient-checked CF, Adam step and `nn_basic` extensions (both needed by 03-04), two-tower model | Step 13 (retrieval + ranking demo; the idea is in the Background) | ~20 h / ~23 h |
| 03-03 | Steps 1–2, 4–13: Jacobi `eig` (07-04, 08-02), PCA with the Gram-matrix path (07-04 eigenfaces), MNIST and face experiments | Step 3 (power iteration) | ~16 h / ~18 h |
| 03-04 | Steps 1–6, 9–14: rover, 4×3 world by value iteration, Q-learning, CartPole, DQN with multi-seed reporting | Steps 7–8 (policy iteration, heatmap renderer), Part D (lunar lander) | ~30 h / ~55 h |

Nothing after course 03 uses `rl`, so 03-04 is needed only for its own syllabus module; it
is still on the core path because it is the only RL in the curriculum.

**Fast track and compute savers.**

- **03-01:** in Step 4 use 30 random-init runs instead of 100; in Step 7 cap k-means at 20
  iterations (the cost has flattened by then) and use 1–2 restarts. Experiment 6 (contaminated
  fit set) can be skipped if time is short.
- **03-02:** tune on a small grid first ($n \in \{10, 20\}$, three values of $\lambda$); the
  Step 4 GD run only needs to show the curve shape, then switch to Adam.
- **03-03:** develop Jacobi on $n \le 100$ and run the 784 × 784 solve once, saving the
  eigenpairs to disk so Steps 6–8 never recompute them. If you already know power iteration,
  skip Step 3.
- **03-04:** the multi-seed runs in Step 14 and the ablations are the expensive part; 3 seeds
  of 300–500 episodes each are enough to see the spread.
- **Overlap with later courses:** 06-01 builds a general `plot::heatmap`, so 03-04 Step 8 is
  safe to skip; 07-04 rebuilds an eigenfaces baseline at 46×56 with your PCA, so the 03-03
  face steps double as preparation for it.

## What you will have built by the end

- An `Image` type with PGM/PPM I/O, resizing and grid composition: the start of every
  image pipeline in the deep-learning courses.
- K-means with k-means++ and restarts (you reuse it for YOLO anchor boxes in 07-03).
- Gaussian density estimation in log-space, optionally with a Cholesky-based multivariate
  Gaussian.
- A matrix-factorization recommender and a two-tower neural recommender that recommend
  movies to *you*.
- A symmetric eigensolver, PCA, and eigenfaces with a nearest-neighbour face recognizer.
- Value iteration, (optionally) policy iteration and Q-learning on gridworlds; a CartPole simulator
  and a DQN agent that balances it, written without any RL or NN library.

## Prerequisites

- All of course 01 (`rng`, `csv`, `plot`, `matrix`, `preprocess`, `metrics`, logistic
  regression).
- 02-01 (`idx` loader, `nn_basic`) and 02-02 (bias/variance tooling, multi-series plots).
- Linear algebra: eigenvalues/eigenvectors of symmetric matrices, orthogonal matrices.
  Probability: Gaussian density, expectation.

## Course-specific notes

- **No labels, so different checks.** Most unsupervised algorithms have no accuracy to
  watch. You verify them differently: monotonic cost decrease (k-means), recovering known
  structure from synthetic data, comparing with closed-form answers (eigenpairs, the
  6-state rover's Q-table). Each guide starts with such a test before the real data.
- **Still `double` and `Matrix`.** These are the last projects on the classical
  `Matrix<double>` stack. The neural pieces (two-tower model, DQN) use your `nn_basic`
  from 02-01. You will meet `Tensor` and autograd in 04-03. Proper optimizers arrive in
  05-02, so 03-02 and 03-04 use a small hand-written Adam step.
- **Reinforcement learning is noisy.** Unlike supervised training, two DQN runs with
  different seeds can look completely different. Always plot several seeds and moving
  averages before drawing conclusions.
- **Datasets:** MNIST (`data/mnist/`), Thyroid (`data/thyroid/`), MovieLens 100K
  (`data/ml-100k/`), AT&T faces (`data/att_faces/`). See [data/README.md](../data/README.md).
  The RL environments are synthetic: you write them yourself.
