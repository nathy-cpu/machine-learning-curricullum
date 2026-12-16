# 10: Capstone

> Thirty guided projects taught you the pieces. The capstone checks that you can put them
> together without a guide: pick a problem, scope it, plan it, build it, and judge the result
> yourself. Choose **one** track (or combine two). There are no step-by-step instructions
> here on purpose. Writing your own plan is the skill being practiced.

**Prerequisites:** courses 01–08 (the bonus folder is optional) · **Estimated time:** 3–6 weeks

## The three tracks

### Track A: Reproduce a paper

Pick a paper, choose **one** figure or table from it, scale it down to your CPU, and
reproduce the *qualitative* result with your own framework. Then write up what matched,
what didn't, and why.

Good candidates (all feasible on your laptop at reduced scale, all new or deeper than what
the guides covered):

| Paper | What to reproduce | New ideas you'd learn |
| --- | --- | --- |
| Kingma & Welling, "Auto-Encoding Variational Bayes" (2014) | VAE on MNIST: samples, latent-space interpolation, a 2-D latent map | generative models, reparameterization trick, ELBO |
| Goodfellow et al., "Generative Adversarial Nets" (2014), or Radford et al., "DCGAN" (2016) | GAN on MNIST/Fashion-MNIST: samples over training | adversarial training, its instability |
| Hinton, Vinyals & Dean, "Distilling the Knowledge in a Neural Network" (2015) | distill your 07-02 ResNet into a small MLP/CNN; accuracy vs temperature | soft targets, model compression |
| Srivastava et al., "Dropout" (2014) | test error vs dropout rate and network size on MNIST | systematic ablation studies |
| Ioffe & Szegedy, "Batch Normalization" (2015) | Figure 1: activation distributions and training speed with/without BN | internal statistics over training |
| Zhang et al., "Understanding deep learning requires rethinking generalization" (2017) | fit random labels on a CIFAR-10 subset; time-to-fit vs label noise | memorization vs generalization |
| He et al., "Deep Residual Learning" (2016) | Figure 6 at small scale: plain vs residual training curves, more depths than 07-02 | careful, controlled experiments |
| Bahdanau et al. (2015) or Vaswani et al. (2017) | a harder sequence task (e.g. arithmetic expressions → results) comparing RNN-attention vs Transformer vs input length | evaluation design |

**Done when:** a write-up (`REPORT.md`) states the claim you tested, your setup and how it
differs from the paper, plots side by side with the paper's (described, not copied), and an
honest discussion of the gaps.

### Track B: Turn `core/` into a real library

Your `core/` grew over 30 projects. Some of it shows. Give it the cleanup a library deserves:

- **Design review.** Re-read `core/` top to bottom. Write `core/DESIGN.md`: the tensor
  model, the autograd graph, ownership, threading, and what you'd change if you started over.
- **API consistency.** Make naming, argument order, error messages and ownership rules
  uniform. Remove dead code and duplicated helpers from early projects.
- **Tests.** Every op gradient-checked; every module has tests; all answer keys in `checks/`
  wired into CTest as regression tests.
- **Benchmarks.** A `bench/` program that times `gemm`, conv, an LSTM step and a Transformer
  block at fixed sizes and writes a CSV, so you can detect performance regressions.
- **Docs and examples.** A `core/README.md` that explains how to use the library (not the
  curriculum roadmap), and 3–4 short example programs: an MLP on MNIST, a CNN on CIFAR-10,
  a char-level LSTM, a tiny GPT. Each under 100 lines thanks to your API.
- **One performance project.** Pick the biggest hot spot your profiler shows and make it at
  least 2× faster. Candidates: a packed AVX-512 micro-kernel, fusing elementwise ops,
  a Winograd or direct convolution for 3×3, a buffer pool to kill allocations.

**Done when:** a fresh clone builds and passes CTest, the examples run, and `DESIGN.md`
would let someone else extend the library.

### Track C: Build an end-to-end application

Something a person can actually use, built only on your library, with a real data pipeline,
a trained model, an evaluation, and an interface (terminal is fine). Ideas:

| Application | Pieces you'd combine |
| --- | --- |
| **Voice-command terminal:** say "marvin" (wake word), then one of 10 command words; the program runs a matching action | 08-04 streaming detector + a keyword classifier on Speech Commands + `arecord` streaming |
| **Handwritten-number reader:** photograph a handwritten multi-digit number (convert to PGM), get the number back | 09-02 detection/segmentation + 07-01 CNN + 06-02 domain-shift lessons (your handwriting ≠ MNIST) |
| **Movie recommender CLI:** rate a few movies interactively, get recommendations with explanations ("because you liked…") | 03-02 collaborative filtering + content model + 08-02 embeddings of plot keywords |
| **Shakespeare/name generator with controls:** temperature, top-k, prompt, length; compare models live | 08-01 LSTM + 08-05 GPT + a KV cache for speed |
| **Sketch classifier:** draw in the terminal (mouse or keyboard) or load a PGM, classify into shapes/digits in real time | 06-03 ShapeWorld + 07-01 CNN + latency budget from 06-01 |

**Done when:** someone else can run it from a README, it handles bad input without crashing,
and you've measured its accuracy *on data you collected yourself*, not only on the benchmark.
Expect a gap between the two, and analyze it with the course-06 tools.

## How to approach it (any track)

1. **Write a one-page plan first** (`PLAN.md`): goal, success criterion (one number, plus
   satisficing constraints), data, baseline, milestones with dates, risks. This is the
   course-06 workflow applied to yourself.
2. **Get a baseline end-to-end in the first week**, even a bad one. Then iterate.
3. **Keep the run log** from [docs/NOTES_TEMPLATE.md](../docs/NOTES_TEMPLATE.md).
4. **Cut scope early.** If a milestone slips by more than a week, shrink the goal rather than
   extending the deadline.
5. **Finish with a write-up** (`REPORT.md`): what you built, results, error analysis, what
   you'd do next. Two pages is plenty.

## Self-check quiz

**Before you start**

1. What is the difference between an optimizing metric and a satisficing metric, and which
   ones will your capstone have?

<details><summary>Answer</summary>

An optimizing metric is the one number you try to make as good as possible; satisficing
metrics only need to meet a threshold (e.g. latency under 50 ms). Write both down in
`PLAN.md` before you start, or you'll keep moving the goalposts.

</details>

2. Why build a weak end-to-end baseline before improving any single component?

<details><summary>Answer</summary>

Because you can't know which component limits the system until the whole pipeline runs and
you can do error or ceiling analysis on it (06-01, 09-02). Polishing a component first often
optimizes something that doesn't matter.

</details>

**After you finish**

1. Which of your initial assumptions turned out to be wrong, and how did you find out?

<details><summary>Answer</summary>

There is no fixed answer. A good one names a specific assumption (about data, model
capacity, compute, or evaluation) and the measurement that disproved it.

</details>

2. If you had 10× more compute, what would you change first, and what would you expect to gain?

<details><summary>Answer</summary>

A good answer uses your own learning curves: if dev error was still falling with more data or
epochs, scale those; if training error was high, scale the model; if the gap was due to data
mismatch, more compute won't help and more matching data will.

</details>

## Further reading

- Andrew Ng, *Machine Learning Yearning* (2018): a short book that expands course 06's
  material on structuring projects.
- Andrej Karpathy, "A Recipe for Training Neural Networks" (blog post, 2019): a practical
  workflow for getting models to train.
- The papers listed in Track A.
