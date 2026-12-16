# DL 3: Structuring Machine Learning Projects

This course is about **ML strategy**: deciding what to work on next when a model isn't good
enough. You could collect more data, train longer, try a bigger network, add regularization,
change the architecture, fix labels, or change the metric. Picking the wrong one can cost
months. Andrew Ng's course teaches a set of diagnostics for that decision. Here you apply each
diagnostic to models you trained yourself and measured yourself, so the lessons come from your
own numbers.

The course has no new network math, but these projects still involve a lot of code. You build
an evaluation toolkit, a terminal labeling tool, an augmentation library and a synthetic scene
generator. Courses 07 and 09 reuse all of them.

## Syllabus modules covered

From the source syllabus (*DL Course 3, Structuring Machine Learning Projects*):

1. **Choosing evaluation metrics and data splits, comparing performance with human baselines,
   and diagnosing avoidable bias.** This covers orthogonalization, single-number and
   optimizing/satisficing metrics, train/dev/test distributions and sizes, when to change the
   metric, human-level performance as a proxy for Bayes error, avoidable bias vs variance, and
   surpassing human level.
2. **Error analysis, mismatched data distributions, transfer learning, multitask learning, and
   end-to-end learning.** This covers manual error analysis, cleaning up mislabeled data,
   "build your first system quickly, then iterate", training and testing on different
   distributions, bias/variance with data mismatch, artificial data synthesis, transfer
   learning, multi-task learning, and when to use end-to-end deep learning.

## Projects

| Project | Syllabus modules | New in `core/` | Est. time |
| --- | --- | --- | --- |
| [01-metrics-baselines-error-analysis](01-metrics-baselines-error-analysis/README.md) | 1, 2 (error analysis, label cleaning) | `eval` (latency bench, mistake galleries, error-tag CSV, terminal image viewer/labeler), `plot` heatmaps, macro-F1 / ROC-AUC / cost-weighted error in `metrics` | 1–2 weeks |
| [02-data-mismatch-transfer-learning](02-data-mismatch-transfer-learning/README.md) | 2 (data mismatch, synthesis, transfer learning) | `augment`, mismatch error table in `eval`, dataset mixing in `data`, bounding-box / centre-of-mass helpers in `image` | 1.5–2 weeks |
| [03-multitask-and-end-to-end-learning](03-multitask-and-end-to-end-learning/README.md) | 2 (multi-task, end-to-end) | `shapeworld` scene generator, masked BCE loss | 1.5–2 weeks |

## What you'll have by the end

- A habit of writing down **one number** you are trying to improve and the **constraints** it
  must satisfy, before you start tuning anything.
- Your own measured **human-level error** on Fashion-MNIST, and a bias/variance table that
  tells you what to try next.
- A confusion-matrix heatmap, a mistake gallery, and a tagged error-analysis spreadsheet that
  give each improvement idea a ceiling on how much it could help.
- A measured diagnosis of **data mismatch** (MNIST → USPS), two ways of reducing it, and a
  transfer-learning curve showing when pretraining helps and when it stops helping.
- `shapeworld`, a seeded generator of labelled synthetic scenes (boxes, masks, multi-hot
  labels). It is the dataset for object detection and segmentation in 07-03.
- Measurements comparing one multi-task network against separate single-task networks, and a
  hand-engineered pipeline against an end-to-end network, as the training-set size grows.

## Prerequisites

- Courses 04 and 05 done. You need the full DL stack: `tensor`, `autograd`, `nn`, `optim`,
  `data`, `BatchNorm`, `Sequential`, `serialize`, `hparam`, and your best Fashion-MNIST MLP from
  05-03 (about 89–90% accuracy).
- `metrics` (precision/recall/F1, PR/ROC), `image` (PGM/PPM, bilinear resize, grids) and
  `plot` from courses 01–03.
- Datasets: Fashion-MNIST (06-01), MNIST and USPS (06-02). See [data/README.md](../data/README.md).
  06-03 generates its own data.

## Notes for this course

- **Keep a decision log.** In each project's `NOTES.md`, write down every diagnosis in the
  same form: what you measured, what you concluded, what you decided to try, and what happened.
  That log is the main product of this course.
- **Never tune on the test set.** Each project fixes train/dev/test splits early. Look at test
  numbers once, at the end. You will be tempted, especially in 06-02.
- **Hedged expectations are deliberate.** Many checkpoints say "measure it" instead of giving
  a number, because the point is that *your* numbers decide what you do next. If a result
  surprises you, investigate it before moving on. Surprises are where most of the learning is.
- **Some steps are manual.** You will label a few hundred images by hand and tag about a
  hundred mistakes. Doing this tedious work yourself is the course's most practical lesson:
  error analysis takes hours, and it often saves months.
- **The models stay small.** Everything in this course trains in seconds to a few minutes on
  the CPU. The experiment grids (several model sizes, several data sizes, several seeds) are
  where the time goes. Use your `hparam` harness from 05-03 to run trials in parallel.

## Core path and fast track

Steps marked **(optional)** are not needed by later projects; everything else is on the core
path. The guide headers give core and full hours.

| Project | Core | Optional | Core / full |
| --- | --- | --- | --- |
| 06-01 | Steps 1–11, 13: metrics + ROC/AUC (07-04), heatmap (08-xx), latency, cost matrix, terminal viewer and labeling tool (06-02, 06-03, 09-02), human-level error, mistake gallery and tagging (06-02, 07-03, 09-02) | Step 12 (label-noise estimate) | ~18 h / ~22 h |
| 06-02 | Steps 1–8, 10–13: USPS mismatch ladder, `augment` (07-02, 07-04, 09-02), synthesis, mixing, freezing (07-02), transfer vs n | Step 9 ("tiny subset" trap) | ~20 h / ~22 h |
| 06-03 | Steps 1–11, 13–14: `shapeworld` (07-03, 09-02), masked BCE, multi-task vs single-task, rule pipeline + connected components, end-to-end curves | Step 12 (learned pipeline stage) | ~20 h / ~23 h |

**Fast track and compute savers.**

- **Shrink the grids, not the questions.** In 06-01 Step 4, four MLP sizes are enough. In
  06-02 Step 12 and 06-03 Steps 9 and 13, use training sizes {500, 2k, 10k} and 2 seeds; add
  50k only if the curves haven't settled.
- **Label fewer images if you must,** but always report intervals: 100 blind labels in 06-01
  Step 8 still give a usable (wide) human-level estimate, and 50 tagged mistakes are enough for
  a first ceiling table.
- **Cache predictions** (06-01 Step 1) and generated scenes (06-03 Step 5) so that analysis
  steps never retrain or regenerate.
- **Synthesis on the fly is cheap; training is not.** In 06-02, compare synthesis variants
  with short runs (2–3 epochs) on a 10k MNIST subset before committing to full runs.
