# Bonus – Classic ML: Support Vector Machines & Photo OCR

The current Machine Learning Specialization dropped two topics that the original
Stanford/Coursera *Machine Learning* course (Andrew Ng, 2011) covered. The syllabus notes:
"The original ML course also covered support vector machines and a photo text recognition
case study." This folder covers both. They are worth your time: SVMs are a beautiful
piece of convex optimization and still a strong baseline for sparse, high-dimensional data
such as text, and the photo OCR case study teaches how to reason about a *pipeline* of
learned components: where it fails and where effort pays off.

## Syllabus modules covered

From the original course (2011 Coursera edition):

1. **Support vector machines** (Week 7): large-margin classification as a modification of
   logistic regression's cost, the C parameter, kernels as similarity to landmarks, the
   Gaussian kernel and σ, using an SVM in practice, and choosing between logistic
   regression, SVMs and neural networks. Programming exercise: a spam classifier.
2. **Application example: Photo OCR** (Week 11): the problem-description-and-pipeline
   view, sliding windows, getting lots of data through artificial data synthesis, and
   ceiling analysis to decide which part of the pipeline to work on next.

## Projects

| Project | Syllabus modules | New in `core/` | Estimated time |
| --- | --- | --- | --- |
| [01 SVM with SMO: spam filter](01-svm-smo-spam-filter/README.md) | 1 | `svm` (Pegasos, simplified and full SMO, kernels, kernel cache) | 2 weeks of evenings (~25–30 h) |
| [02 Photo OCR pipeline & ceiling analysis](02-photo-ocr-pipeline/README.md) | 2 | `detect` extended (sliding windows, heatmap → boxes on top of 06-03's connected components, 1-D peak picking) | 2–3 weeks (~30–40 h) |

## When to do them

- **09-01** can be done any time after course 03 (it needs `matrix`, `plot`, `metrics`,
  `preprocess` and your 01-03 logistic regression). Doing it right after 03-03 works well.
- **09-02** needs a convolution engine: do it after 07-01 at the earliest (then write the
  small IoU and box-matching helpers yourself), ideally after 07-03 (it reuses `detect`), and
  it borrows ideas from 06-03's ShapeWorld generator and 06-02's `augment`.

## Core path and fast track

**This whole folder is optional.** No later project depends on it (the capstone ideas
mention 09-02 only as one possible building block). Do it for the topics the current
specialization dropped: SVMs and pipeline/ceiling analysis.

- **09-01 depends on** courses 01–03: `matrix`, `plot` (contours, decision regions),
  `preprocess`, `metrics`, 01-03 logistic regression, 02-02 model selection, and `eig` from
  03-03 for one kernel check.
- **09-02 depends on** 02-01 (`idx`), 03-01 (`image`), 04-01 (`cifar`), 06-01 (`eval`),
  06-02 (`augment`), 06-03 (`shapeworld`, connected components), 07-01 (`conv`) and 07-03
  (`detect`).

Within each project, steps marked **(optional)** can be skipped; the guide headers give core
and full hours.

| Project | Core | Optional | Core / full |
| --- | --- | --- | --- |
| 09-01 | Steps 1–8, 10–13: toy SVMs, Pegasos, simplified and full SMO, Gaussian kernel, SMS spam pipeline and comparison | Step 9 (LRU kernel cache) | ~25 h / ~28 h |
| 09-02 | Steps 1–11, 13: EMNIST recognizer, synthesis comparison, sliding-window detector, gap classifier, end-to-end pipeline, ceiling analysis | Step 12 (dictionary correction), Step 14 (acting on the ceiling analysis) | ~30 h / ~38 h |

**Fast track.**

- **09-01:** if you only want the ideas, do Steps 1–7 and 10–12 (Pegasos for spam) and skip
  full SMO; the core lesson (margins, $C$, kernels, the dual) is all there. The SMS data is
  tiny, so nothing here is compute-bound.
- **09-02:** 06-03 Step 11 already built a hand-made pipeline with connected components and
  07-03 a sliding-window detector; reuse both rather than re-deriving them. Train the
  recognizer for 2–3 epochs on a 50k EMNIST subset while developing, and generate photos
  once and cache them. The ceiling analysis (Step 13) is the point of the project: get a
  rough pipeline working end to end early, then improve stages.

## What you will have built by the end

- A support vector machine library: a primal subgradient solver (Pegasos), the simplified
  SMO from Stanford's CS229 notes, Platt's full SMO with an error cache and an LRU kernel
  cache, linear and Gaussian kernels, and plots of margins and support vectors.
- A text-preprocessing pipeline and a spam filter on real SMS data, compared against your
  logistic regression.
- A synthetic "photo" generator with ground truth, and a three-stage OCR pipeline (text
  detection, character segmentation, character recognition) built from sliding-window
  classifiers and a CNN.
- A ceiling-analysis table that tells you, with numbers, which stage of the pipeline to
  improve next.

## Prerequisites

- 09-01: courses 01–03 (especially 01-03 logistic regression and regularization, 02-02
  model selection). Comfort with Lagrange multipliers helps for the dual derivation.
- 09-02: the deep-learning engine through 07-01 (`tensor`, `autograd`, `nn`, `optim`,
  `data`, `conv`), `eval` (06-01: confusion matrices, mistake galleries, labelling tool),
  `augment` (06-02), `shapeworld` and `image::connected_components` (06-03), `detect`
  (07-03), and `idx` (02-01) for EMNIST.

## Course-specific notes

- **Numeric types.** 09-01 lives in the classical world (`double`, `Matrix`, sparse
  vectors). 09-02 lives in the DL world (`float`, `Tensor`). Use your conversion helpers
  where they meet.
- **The original course's style.** The 2011 course leans more on engineering judgement:
  learning curves, error analysis, "how much work would it be to get 10× more data?",
  ceiling analysis. Write those judgements down in NOTES.md, with numbers.
- **Datasets:** SMS Spam Collection (`data/sms_spam/`), EMNIST (`data/emnist/`), CIFAR-10
  (`data/cifar-10-batches-bin/`) for photo backgrounds, and `data/names/` or `data/text8/`
  for word lists. See [data/README.md](../data/README.md).
