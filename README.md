# Machine Learning & Deep Learning from Scratch in C++

A project-based curriculum that follows the syllabus of Andrew Ng's **Machine Learning
Specialization** (3 courses) and **Deep Learning Specialization** (5 courses), plus a bonus
folder for the classic-course topics (SVMs, photo OCR).

You build everything yourself in modern C++: the matrix library, the plotter, the
autograd engine, the layers, the optimizers, the data loaders. Each course folder has 2–5
projects, and each project folder has a `README.md` guide that walks you step by step.
The guides contain theory, numbered steps, interface sketches, hints, checkpoints with
expected numbers, experiments and stretch goals. They do **not** contain solutions.

> The goal is understanding, not production software. Keep code simple and readable.
> Optimize only where a guide asks you to (or when waiting on training gets painful).

---

## Ground rules

1. **C++ standard library only** (C++20). No Eigen, no BLAS, no OpenCV, no plotting libs,
   no test frameworks. If you need it, you build it.
2. **External command-line tools are allowed only around the code**: `curl`/`wget` to
   download data, `gunzip`/`tar`/`unzip` to unpack it, an image viewer to look at the PPM/PGM
   files you produce, and (optionally) ImageMagick to convert *your own* photos to PPM for
   input. Nothing in your C++ links against anything but the standard library.
3. **Visualization is pure C++.** You build a small plotting library (`core/plot`) that
   rasterizes charts into PPM images, starting in the very first project, and you extend it
   as you go (contours, decision boundaries, heatmaps, image grids, attention maps...).
4. **One growing library.** Reusable code goes into `core/` (see [core/README.md](core/README.md)).
   Project folders hold only the project-specific programs. By the end, `core/` is a small
   PyTorch-like framework that you wrote and understand line by line.
5. **Every weight is trained by you.** No pretrained models. Topics that normally need huge
   pretrained networks (YOLO, face recognition, style transfer) are scaled down so a laptop
   CPU can train them from scratch.
6. **Verify, don't trust.** Every guide has *checkpoints*. Numerical gradient checking,
   comparing against closed-form solutions and sanity-checking on tiny data are habits, not
   extras.

---

## Repository layout

```text
machine-learning/
├── README.md                    ← you are here (roadmap, workflow, progress)
├── core/                        ← YOUR growing library (starts empty)
│   ├── README.md                   module roadmap: what each project adds
│   └── ENGINE_REQUIREMENTS.md      everything the DL engine must support; read before 04-03
├── docs/
│   ├── CONVENTIONS.md              layouts, formulas, data paths shared by all guides
│   ├── DEBUGGING.md                what to do when training misbehaves
│   ├── MATH_APPENDIX.md            matrix calculus, probability, numerics
│   └── NOTES_TEMPLATE.md           copy into each project as NOTES.md
├── checks/                      ← answer keys: exact inputs + expected outputs/gradients
├── data/                        ← datasets (download instructions in data/README.md)
├── 01-ml-supervised-regression-classification/
├── 02-ml-advanced-learning-algorithms/
├── 03-ml-unsupervised-recommenders-rl/
├── 04-dl-neural-networks-and-deep-learning/
├── 05-dl-improving-deep-neural-networks/
├── 06-dl-structuring-ml-projects/
├── 07-dl-convolutional-neural-networks/
├── 08-dl-sequence-models/
├── 09-bonus-classic-ml/
└── 10-capstone/
```

Each course folder has a `README.md` (course overview, project list, what you add to
`core/`, core path and fast track) and one sub-folder per project with its guide.

---

## Curriculum at a glance

| # | Course | Projects | Main additions to `core/` | Core / full hours |
| --- | --- | --- | --- | --- |
| 01 | **ML 1 – Supervised Learning: Regression & Classification** | 1. Linear regression, one variable · 2. Multiple linear regression · 3. Logistic regression & regularization | `csv`, `rng`, `plot` (lines, scatter, contours), `matrix`, `preprocess`, `metrics` | ~40 / ~44 |
| 02 | **ML 2 – Advanced Learning Algorithms** | 1. Neural network for MNIST from scratch · 2. Model evaluation, bias & variance · 3. Decision trees, random forests & gradient boosting | `idx` loader, `nn_basic` (hand-derived backprop), `tree`, more `metrics`/`plot` | ~57 / ~62 |
| 03 | **ML 3 – Unsupervised Learning, Recommenders, RL** | 1. K-means & anomaly detection · 2. Recommender systems · 3. PCA & eigenfaces · 4. Reinforcement learning (value iteration → DQN) | `image`, `cluster`, `eig` (symmetric eigensolver), `rl` | ~90 / ~124 |
| 04 | **DL 1 – Neural Networks & Deep Learning** | 1. Vectorization & logistic regression as a neural net · 2. Shallow network on planar data · 3. Autograd engine & deep L-layer networks | `gemm` (fast matmul, threads), `cifar` loader, `tensor` (views, broadcasting) + `autograd`, `nn` | ~55–80 / ~65–95 |
| 05 | **DL 2 – Improving Deep Neural Networks** | 1. Initialization, regularization & gradient checking · 2. Optimization algorithms · 3. BatchNorm, hyperparameter search & framework polish | `gradcheck`, `init`, `Dropout`, freezing, `optim` (parameter groups, schedules), `data` loader, `BatchNorm`, serialization | ~52–72 / ~62–86 |
| 06 | **DL 3 – Structuring ML Projects** | 1. Metrics, baselines & error analysis · 2. Data mismatch & transfer learning · 3. Multi-task & end-to-end learning | `eval` tools, labeling tool, `augment`, `shapeworld` synthetic scene generator | ~58 / ~67 |
| 07 | **DL 4 – Convolutional Neural Networks** | 1. Convolution engine & LeNet · 2. ResNet & transfer learning · 3. Object detection (YOLO-lite) & segmentation (U-Net-lite) · 4. Face verification & neural style transfer | `Conv2d`, pooling, `im2col`, residual blocks, `ConvTranspose2d`, detection utils | ~96 / ~120 + overnight runs |
| 08 | **DL 5 – Sequence Models** | 1. Char-level language models (RNN/GRU/LSTM) · 2. Word embeddings & sentiment · 3. Seq2seq with attention · 4. Trigger word detection · 5. Transformers from scratch | `rnn` cells, `Embedding`, `text` vocab, `audio` (WAV, FFT, spectrogram), attention, `LayerNorm`, Transformer blocks | ~159 / ~183 |
| 09 | **Bonus – Classic ML** | 1. SVM with SMO: spam filter · 2. Photo OCR pipeline & ceiling analysis | `svm`, kernel cache, sliding-window utilities | ~55 / ~66 (all optional) |
| 10 | **Capstone** | One of: reproduce a paper · turn `core/` into a documented library · build an end-to-end application | whatever your project needs | ~3–6 weeks |

Totals: 30 projects in 9 folders, plus a capstone. Hours are rough estimates from the
guides: the **core path** for courses 01–08 is roughly 610–650 hours, the full path about
730–780. At 10 hours a week that's 14–15 months for the core path; at 15 hours a week,
about 10. Don't treat these as deadlines: some steps will take you a fraction of the
estimate, and a single bug can eat a weekend.

### Core path and optional steps

Steps marked **(optional)** in a guide aren't needed by any later project. Each guide's
header gives its core-path and full hours, and each course README has a *Core path and fast
track* section with the details. Skipping optional steps on a first pass is a good default.
Come back to them when a topic grabs you.

---

## Recommended order

Do the folders **in numerical order**. Each project lists its prerequisites at the top of
its guide, and the `core/` library is designed to grow in that order. A few notes:

- **01 → 02 → 03** builds the classical ML toolbox on a `Matrix<double>` type with
  hand-derived gradients.
- **04** is where you build the real engine: a fast matmul and an N-d `Tensor` with
  reverse-mode automatic differentiation. Everything after 04 is built on that engine.
- **05** turns the engine into a small framework (optimizers, modules, BatchNorm,
  checkpoints).
- **06** is the least "algorithmic" course, but its projects build tools you rely on later
  (error analysis viewer, augmentation, the ShapeWorld generator used in 07).
- **07** and **08** are the most compute-heavy. Their guides keep models small enough for
  a CPU.
- **09** (bonus, optional): 09-01 (SVM) can be done any time after 03. 09-02 (photo OCR)
  needs 06-01, 06-03 and 07-01, and ideally 07-03.
- **10** (capstone) comes last. It has no step-by-step guide on purpose.

A project takes anywhere from a week of evenings (01-01) to a month (04-03, 08-05). Don't
rush. The checkpoints are where the learning happens.

---

## Workflow for each project

1. **Copy [docs/NOTES_TEMPLATE.md](docs/NOTES_TEMPLATE.md)** into the project folder as
   `NOTES.md`.
2. **Answer the "Before you start" quiz questions** at the end of the guide. If you miss
   some, revisit the project they come from first.
3. **Read the whole guide.** Skim the theory, steps and "done when" checklist.
4. **Derive on paper.** Every guide's theory section tells you what to derive (gradients,
   update rules, shapes). Do it before coding.
5. **Build in the order of the steps.** Hit each checkpoint before moving on. Where a step
   points to an answer key in [checks/](checks/README.md), compare your numbers with it.
6. **Promote reusable code into `core/`** when the guide says so, with a small test. Wire
   the answer keys into CTest as regression tests.
7. **Run the experiments.** Write your prediction in `NOTES.md` *before* each run, then the
   result and plots.
8. **Answer the "After you finish" quiz** without opening the answers, then check.
9. **Tick the "done when" checklist**, commit, and tag the project (see below).

When something goes wrong, start with [docs/DEBUGGING.md](docs/DEBUGGING.md). When the math
gets dense, [docs/MATH_APPENDIX.md](docs/MATH_APPENDIX.md) has the matrix-calculus and
probability background.

---

## Conventions

All shared conventions (build setup, data layouts, formulas, optimizer forms, data paths and
splits) are in [docs/CONVENTIONS.md](docs/CONVENTIONS.md). The guides and the answer keys
follow them. The short version: C++20, `namespace ml`, CMake with `core` as a static
library, `double` for 01–03 and `float` (`real`) for the DL engine, examples as rows, `NCHW`
images, seeded RNG objects passed explicitly, a home-made `CHECK` harness with CTest, PPM/PGM
outputs in each project's `out/` folder.

---

## Git milestones

The repository is under git. Commit as you go, and tag each finished project so the history
shows `core/` growing:

```sh
git add -A && git commit -m "04-03: autograd engine, deep nets on Fashion-MNIST"
git tag 04-03-done
```

`git diff 04-03-done 07-01-done -- core/` then shows exactly what the CNN course added to
your engine. Datasets, build folders and `out/` are ignored (see `.gitignore`).

---

## Your hardware

The guides assume a CPU-only laptop (this one: 4-core/8-thread Intel i7-1165G7 with
AVX-512, 15 GB RAM, GCC 14). Model sizes and expected training times in the guides are
chosen for that. In DL 1 you build a multithreaded, cache-blocked matmul. That single
kernel decides how fast everything in courses 04–08 trains, so it is worth getting right.

---

## Progress tracker

- [ ] 01-01 Linear regression, one variable
- [ ] 01-02 Multiple linear regression
- [ ] 01-03 Logistic regression & regularization
- [ ] 02-01 Neural network for MNIST from scratch
- [ ] 02-02 Model evaluation, bias & variance
- [ ] 02-03 Decision trees, random forests & gradient boosting
- [ ] 03-01 K-means & anomaly detection
- [ ] 03-02 Recommender systems
- [ ] 03-03 PCA & eigenfaces
- [ ] 03-04 Reinforcement learning
- [ ] 04-01 Vectorization & logistic regression as a neural net
- [ ] 04-02 Shallow network on planar data
- [ ] 04-03 Autograd engine & deep networks
- [ ] 05-01 Initialization, regularization & gradient checking
- [ ] 05-02 Optimization algorithms
- [ ] 05-03 BatchNorm, hyperparameter search & framework polish
- [ ] 06-01 Metrics, baselines & error analysis
- [ ] 06-02 Data mismatch & transfer learning
- [ ] 06-03 Multi-task & end-to-end learning
- [ ] 07-01 Convolution engine & LeNet
- [ ] 07-02 ResNet & transfer learning
- [ ] 07-03 Object detection & segmentation
- [ ] 07-04 Face verification & neural style transfer
- [ ] 08-01 Character-level language models
- [ ] 08-02 Word embeddings & sentiment
- [ ] 08-03 Seq2seq with attention
- [ ] 08-04 Trigger word detection
- [ ] 08-05 Transformers from scratch
- [ ] 09-01 SVM with SMO: spam filter (bonus)
- [ ] 09-02 Photo OCR pipeline & ceiling analysis (bonus)
- [ ] 10 Capstone

Source syllabus: `Andrew_Ng's_Machine_Learning_&_Deep_Learning_Specializations_Syllabus.pdf`.
