# 06-01: Metrics, Baselines & Error Analysis

> Your Fashion-MNIST MLP from 05-03 gets roughly 90% accuracy. Is that good? Should you make it
> bigger, regularize it, collect more data, or clean the labels? You can't answer from
> accuracy alone. In this project you build the instruments that answer it: a single-number
> metric with explicit constraints, a latency benchmark, a cost-weighted metric, a terminal
> labeling tool you use to measure your own human-level error, a confusion-matrix heatmap,
> a mistake gallery and a tagged error-analysis spreadsheet. By the end, a table of numbers
> you measured yourself tells you what to work on next.

**Syllabus coverage:** DL3 module 1 (metrics, splits, human-level performance, avoidable bias) and module 2 (error analysis, cleaning mislabeled data, build-then-iterate) · **Prerequisites:** 05-03 (trained Fashion-MNIST MLP, `serialize`, `hparam`), `metrics` (01-02/01-03/02-02), `plot`, `image` (03-01) · **Dataset:** Fashion-MNIST (`data/fashion-mnist/`) · **New in core/:** `eval` (latency, galleries, error-tag CSV, terminal image viewer & labeler), `plot` heatmap, macro-F1, ROC/AUC and cost-weighted error in `metrics` · **Estimated time:** 1–2 weeks of evenings · **Core path:** ~18 h (all steps except 12); full: ~22 h

## What you will learn

- **Orthogonalization**: tune one "knob" per problem, and know which knob fixes which problem.
- How to choose a **single-number evaluation metric**, and how to combine an **optimizing**
  metric with **satisficing** constraints (accuracy subject to a latency budget).
- When and how to **change the metric**, using a cost-weighted error that encodes "some
  mistakes are worse than others".
- How large dev and test sets need to be, and why they must come from the same distribution.
- How to measure **human-level performance**, why it is a proxy for **Bayes error**, and how
  to split your error into **avoidable bias** and **variance**.
- **Manual error analysis**: confusion matrices, mistake galleries, tagging errors into
  categories, and computing the **ceiling** for each possible fix.
- How to handle **incorrectly labeled** examples in dev/test sets without fooling yourself.

## Background

### Orthogonalization

An old TV had separate knobs for width, height, horizontal position and rotation. Each knob
did one thing. A single knob that changed 0.3·width + 0.1·rotation − 0.5·height would make the
picture almost impossible to adjust. ML strategy works the same way. You want four things to
hold, in order, and each has its own set of knobs:

| Goal | If it fails, typical knobs |
| --- | --- |
| 1. Fit the training set well (close to human level) | bigger network, better optimizer (Adam), train longer, architecture search |
| 2. Fit the dev set well | regularization (L2, dropout, augmentation), more training data |
| 3. Fit the test set well | bigger dev set (you overfit the dev set) |
| 4. Perform well in the real world | change the dev set and/or the cost function |

**Early stopping** is a knob that is *not* orthogonal. It makes the training fit worse and
the dev fit better at the same time. It isn't forbidden, but it makes diagnosis harder.

### Single-number metrics, optimizing and satisficing

Precision and recall are two numbers. If classifier A has better precision and B has better
recall, you can't rank them. You need a single number, such as the F1 score (harmonic mean)
or, for multi-class problems, the **macro-F1** (average of per-class F1):

$$\text{F1}_k = \frac{2 P_k R_k}{P_k + R_k},\qquad \text{macro-F1} = \frac{1}{K}\sum_{k=1}^{K}\text{F1}_k .$$

Some requirements don't belong inside the number. They are constraints. With $N$ metrics,
pick **one to optimize** and make the other $N-1$ **satisficing**: "maximize accuracy subject
to latency ≤ X ms and model size ≤ Y MB". A satisficing metric only has to be good enough.
Doing better on it earns nothing.

### When to change the metric

The course's example: cat classifier A has 3% error but sometimes shows pornographic images
to users. B has 5% error and never does. Users prefer B, so the metric (plain error) is
wrong. Fix it by weighting the costly mistakes:

$$\text{Error}_w = \frac{1}{\sum_i w^{(i)}} \sum_i w^{(i)}\, \mathbb{1}\{\hat y^{(i)} \neq y^{(i)}\},\qquad w^{(i)} = \begin{cases}10 & x^{(i)}\text{ is pornographic}\\ 1 & \text{otherwise.}\end{cases}$$

For multi-class problems the general form is a **cost matrix** $C_{jk}$, the cost of predicting
$k$ when the truth is $j$, with zeros on the diagonal. This follows orthogonalization too:
**step 1** is defining the metric (placing the target), and **step 2** is working out how to
do well on it (aiming at the target), for example by changing the decision rule or the loss.

**Exercise (derive):** Your model outputs calibrated class probabilities $p_j = P(y=j\mid x)$.
Which prediction $k$ minimizes the expected cost $\mathbb{E}[C_{y,k}]$? What does it reduce
to when $C_{jk} = 1 - \delta_{jk}$?

<details><summary>Check your derivation</summary>

$\mathbb{E}[C_{y,k}\mid x] = \sum_j p_j C_{jk}$, so the Bayes decision is
$\hat y = \arg\min_k \sum_j p_j C_{jk}$. With 0–1 cost, $\sum_j p_j (1-\delta_{jk}) = 1 - p_k$,
so you predict $\arg\max_k p_k$, the usual rule. A non-uniform cost matrix shifts predictions
toward "safe" classes when the model is uncertain.
</details>

### Dev and test sets

- Draw dev and test sets **from the same distribution**, and make it the distribution you
  expect to see in the future and care about doing well on. If they differ, you aim at one
  target and get graded on another.
- **Size.** In the era of 100–10k examples, 70/30 or 60/20/20 splits were standard. With
  millions of examples, 98/1/1 is fine. The dev set only needs to be big enough to detect the
  differences you care about, and the test set big enough to give high confidence in the
  final number.

**Exercise (derive):** A classifier with true accuracy $a$ is evaluated on $n$ i.i.d. dev
examples. What is the standard error of the measured accuracy? For $a = 0.9$, how large must
$n$ be for the standard error to be 0.1%?

<details><summary>Check your derivation</summary>

Each example is a Bernoulli($a$) trial, so $\text{SE} = \sqrt{a(1-a)/n}$. For $a=0.9$:
$n = 0.09 / 0.001^2 = 90{,}000$. With $n = 5000$, $\text{SE} \approx 0.42\%$, so a 0.3%
"improvement" is noise. (Comparing two models *on the same examples* is more sensitive:
only the examples where they disagree carry information. That is McNemar's test.)
</details>

### Human-level performance, Bayes error, avoidable bias

**Bayes optimal error** is the lowest error any function could achieve on the task, for
example because some images are genuinely ambiguous. Progress usually slows once a model passes
human level, for two reasons. Human level is often close to Bayes error. And while you are
still below human level, you have useful tools: humans can label more data, you can ask "why
did a human get this right?", and you can do better bias/variance analysis.

Use **human-level error as a proxy for Bayes error**. If you want a Bayes proxy, take the
*best* human performance available. In the course's medical-imaging example, a team of
experienced doctors (0.5%) beats one experienced doctor (0.7%), a typical doctor (1%) and an
untrained human (3%).

$$\underbrace{\text{train error} - \text{human-level error}}_{\textbf{avoidable bias}}, \qquad \underbrace{\text{dev error} - \text{train error}}_{\textbf{variance}}.$$

Work on whichever is larger. The same training error of 8% means "reduce bias" if humans get
1%, and "reduce variance" if humans get 7.5%. Once you **surpass human level**, the proxy is
gone and the direction becomes less clear. That has happened mostly in structured-data
problems with huge datasets (ad click prediction, loan approvals), and less often in natural
perception tasks.

### Error analysis

Before you spend a month on "make the model better at shirts", estimate how much it could
possibly help. Take about 100 misclassified dev examples and tag each with the causes that
apply (several tags per example are allowed). If 8% of the mistakes are shirts and dev error
is 10%, fixing shirts *perfectly* brings error to 9.2% at best. That is the **ceiling** for the
idea. Rank ideas by ceiling (and by cost), and work on the top ones.

**Incorrectly labeled examples.** Deep nets are robust to *random* label errors in the
training set, but not to *systematic* ones. In dev/test, add an "incorrectly labeled" column
to your error-analysis table and fix labels only if that column is a significant fraction of
the remaining error. If you fix labels:

1. Apply the same process to **dev and test**, so they stay the same distribution.
2. Also examine examples the model got **right**. Some of those may be wrong labels too, and
   checking only mistakes biases your estimate.
3. Train and dev/test may now come from slightly different distributions. That is acceptable
   (06-02 covers why).

### Build your first system quickly, then iterate

Set up dev/test and a metric, build a simple system fast, then use bias/variance analysis and
error analysis to prioritize. You already have the first system: the 05-03 MLP. This project
is the "iterate" loop.

## The data

Fashion-MNIST (`data/fashion-mnist/`): 60,000 training and 10,000 test grayscale 28×28
images, 10 classes: 0 T-shirt/top, 1 Trouser, 2 Pullover, 3 Dress, 4 Coat, 5 Sandal,
6 Shirt, 7 Sneaker, 8 Bag, 9 Ankle boot. Same IDX format as MNIST, so use your `idx` loader
from 02-01.

**Split strategy (fix it once, save the indices to a file, never change it):**

| Split | Source | Size | Use |
| --- | --- | --- | --- |
| train | official train, shuffled with a fixed seed | 50,000 | fitting |
| dev | remaining official train | 10,000 | every decision in this project, human-labeling sample, error analysis |
| test | official test | 10,000 | report once at the end |

This is the course-wide split you have used since 04-03 (same seed, same saved indices), so
your 05-03 model and its numbers carry over unchanged. All splits come from the same
distribution here, which makes this project the clean baseline.
06-02 breaks that assumption on purpose.

**Gotcha:** the four "tops" classes (T-shirt/top, Pullover, Coat, Shirt) are hard to tell
apart at 28×28, even for people. Expect them to dominate everything you measure.

## Step-by-step

### Step 1: Rebuild the baseline and fix the splits

Load your best 05-03 model with `serialize` (or retrain it with the same recipe on the same
50k train split). Write a small `evaluate(model, dataset)` that returns predictions and
softmax probabilities for every example, and cache them to a binary file (`out/dev_probs.bin`)
so later steps don't have to rerun the network. Save the split indices.

✅ **Checkpoint:** Train, dev and test accuracy printed in one table. Dev and test accuracy
are roughly 88–90% and within about 1% of each other. Training accuracy is noticeably higher.
Rerunning the evaluation reproduces the cached probabilities exactly.

### Step 2: Per-class precision, recall, F1 and macro-F1

Extend `metrics` with per-class precision/recall/F1 (one-vs-rest from the confusion matrix)
and macro-F1. Print a per-class table and draw a bar chart of per-class F1 (your 02-03 bar
charts).

```cpp
struct ClassReport { std::vector<double> precision, recall, f1, support; double macro_f1, accuracy; };
ClassReport classification_report(std::span<const int> y_true, std::span<const int> y_pred, int num_classes);
```

Also add the **ROC curve and AUC** that 02-02 left as a stretch goal: `roc_curve(scores,
labels)` sweeps the sorted scores and returns (FPR, TPR) points, and `auc` integrates them with
the trapezoid rule. Use it one-vs-rest here (e.g. "Shirt" vs the rest, scored by
$p_\text{Shirt}$). 07-04 needs it for face verification.

✅ **Checkpoint:** Macro-F1 is close to accuracy, because the classes are balanced. Shirt has
the lowest F1, usually by a wide margin. Trouser, Bag, Sandal and the other footwear classes
score high. Test `classification_report` on a hand-made 3-class example you computed on paper.
Test `auc`: perfectly separated scores give 1, reversed scores give 0, and it equals the
fraction of (positive, negative) pairs ranked correctly on a 3+3 example you count by hand.

### Step 3: Confusion-matrix heatmap

Add `heatmap` to `plot`: a matrix of values → coloured cells using a sequential colour map,
optional per-cell numbers in your bitmap font, row/column labels, and an optional
row-normalization (each row sums to 1, so each cell shows "of all true *j*, what fraction was
predicted *k*"). Use short labels ("Tsh", "Tro", "Pul", ...) because your font is 8 px wide.

✅ **Checkpoint:** `out/confusion_dev.ppm` shows a strong diagonal. Most of the off-diagonal
mass sits in the block formed by T-shirt, Pullover, Coat and Shirt, with a smaller cluster
among Sandal/Sneaker/Ankle boot. Write down the three largest off-diagonal cells.

### Step 4: Optimizing vs satisficing: accuracy under a latency budget

Pretend this model runs in a phone app that must classify a single image within a latency
budget. Train about 6 MLPs of increasing size, for example hidden layers `[32]`, `[128]`,
`[256,256]`, `[512,512]`, `[1024,1024]`, `[2048,2048,1024]`. Use the same recipe and a fixed
epoch budget, run in parallel with your `hparam` harness. Then add a latency benchmark to `eval`:

```cpp
struct LatencyStats { double median_us, p90_us, mean_us; };
LatencyStats measure_latency(const std::function<void()>& fn, int warmup = 100, int iters = 1000);
```

Use `std::chrono::steady_clock`, run the model on **one image at a time** in inference mode,
single-threaded (disable your thread pool for this measurement). Report the median, not the
mean.

Make a table (hidden sizes, #params, dev accuracy, median latency) and a scatter plot
(x = latency on a log axis, y = dev accuracy). Then pick a budget **X** so that the
constraint actually binds: roughly half your models should satisfy it. On this CPU, MLP
single-image latencies are likely to be in the microseconds-to-around-a-millisecond range, so
X will probably be well under 1 ms. Draw X as a vertical line. Choose the most accurate model
left of the line.

✅ **Checkpoint:** Latency grows roughly with parameter count once the model is large. For the
smallest ones, fixed overheads dominate (allocation, autograd bookkeeping). Accuracy saturates:
the largest models are not much better than mid-sized ones. You can state the winner in one
sentence: "maximize dev accuracy s.t. latency ≤ X µs → model M (acc A%)". Record the
median-to-p90 spread. If it's large, your benchmark is noisy (check frequency scaling or
background load).

### Step 5: Change the metric: cost-weighted error

Invent a realistic business rule. For example, an online shop routes images into
departments, and a mistake **within** a department (Shirt↔T-shirt, Sneaker↔Ankle boot) costs
1, while a mistake **across** departments (tops / bottoms & dresses / footwear / bags) costs 5,
because the item ends up in the wrong part of the shop. Write this down as a 10×10 cost matrix
$C$ (save it as CSV) and add `weighted_error(y, ŷ, C)` to `metrics`.

1. Rank your Step-4 models by plain error and by weighted error. Does the ranking change?
2. Change how you hit the target without retraining. Replace argmax by the expected-cost rule
   you derived in the Background (using the cached probabilities from Step 1).
3. Optionally, try a training-side change too: a cost-sensitive loss, such as cross-entropy
   with per-example weights based on the cost of the model's current top confusion. Keep it
   simple.

✅ **Checkpoint:** With the expected-cost rule, the weighted error drops while plain accuracy
stays the same or drops slightly. The model now prefers "safe" in-department confusions.
Draw the confusion heatmap again: cross-department cells should shrink. In NOTES.md, explain
why this is step 2 ("aim"), not step 1 ("place the target").

### Step 6: How big should dev and test be?

Using the binomial standard error and a bootstrap (resample the 10,000 dev predictions with
replacement 1,000 times using your `rng`), report 95% intervals on dev accuracy for dev sizes
500, 1k, 2k, 5k and 10k (subsample). Then compare your two best Step-4 models: count the
examples where exactly one of them is right (the discordant pairs) and judge whether their
difference is real.

✅ **Checkpoint:** At about 90% accuracy the formula $\pm 1.96\sqrt{a(1-a)/n}$ gives ±0.59% at
10,000 examples, ±0.83% at 5,000 and ±2.6% at 500. The bootstrap half-widths agree with the
formula to within a few hundredths of a percent at 5k–10k, and to within about 0.1–0.2% at 500
(the bootstrap has its own Monte-Carlo noise). You can say whether "model B beats model A by
0.4%" holds up.

### Step 7: A terminal image viewer

Before labeling anything, you need to *see* images quickly without leaving the terminal. Use
the Unicode upper half block `▀` (U+2580): its foreground colour paints the top half of a
character cell and its background colour paints the bottom half. One character cell therefore
shows two vertically stacked pixels, and since cells are about twice as tall as wide, the
pixels come out roughly square. Colours use 24-bit ANSI escapes:

```cpp
// top pixel (r1,g1,b1) as foreground, bottom pixel (r2,g2,b2) as background
std::cout << "\x1b[38;2;" << r1 << ';' << g1 << ';' << b1 << 'm'
          << "\x1b[48;2;" << r2 << ';' << g2 << ';' << b2 << "m▀";
// after each terminal row: reset attributes and newline
std::cout << "\x1b[0m\n";
```

Write `print_image(const Image&, int scale)` in `eval`. Upscale 28×28 by 2 (nearest
neighbour) so it fills 56 columns × 28 rows. Make it work for RGB too, because you'll reuse it
on CIFAR and ShapeWorld. Also add a side-by-side mode (several images in one row with
captions).

✅ **Checkpoint:** A sneaker, a bag and a trouser are instantly recognizable in your terminal.
If you see question marks or stripes, check that your terminal supports true colour (most
modern ones do; `COLORTERM=truecolor` is a hint) and that your source file is UTF-8.

### Step 8: The labeling tool and your human-level error

Build a minimal labeling loop on top of the viewer. It shows an image, prints the class
legend (`0 Tsh 1 Tro 2 Pul ...`), reads a line from `std::cin` (type a digit and press
Enter; `s` skips, `u` undoes, `q` quits), and **appends each answer to a CSV immediately** so
you can stop and resume. Reading a line keeps you within the standard library. Raw
single-key input needs POSIX `termios`, which isn't worth it here.

Protocol for **human-level error**:

1. Draw 200 dev images with a fixed seed. Never show the true label or the model's guess.
   That would bias you.
2. Label them at a natural pace. Record the time per image too.
3. Compute your error against the dataset labels, with a 95% interval
   ($\pm 1.96\sqrt{e(1-e)/200}$, which is wide, about ±4% at 10% error).
4. **Careful second pass.** Go through every disagreement again, slowly, at a larger scale.
   For each one, decide whether you were wrong, the dataset label is wrong, or the image is
   genuinely ambiguous. Your corrected error is your "expert team" estimate.

Also compute the model's error **on the same 200 images**, so the comparison is fair.

✅ **Checkpoint:** `out/human_labels.csv` has 200 rows. You have two human numbers
(first-pass and after review) with intervals, and the model's error on the same subset. Don't
expect a tiny human error. Most of the confusions are among the tops classes, and some of
your "errors" will look like label noise on review. Whatever you measured is the right
answer here.

### Step 9: Bias/variance table and a decision

Fill this table in NOTES.md, using the best human estimate as the Bayes-error proxy:

| | error |
| --- | --- |
| Human-level (proxy for Bayes) | from Step 8 |
| Training | from Step 1 |
| Dev | from Step 1 |
| **Avoidable bias** = train − human | |
| **Variance** = dev − train | |

Decide which is larger and list the knobs (from the orthogonalization table) you would try.
To see both regimes clearly, put the smallest and the largest Step-4 models through the same
table.

✅ **Checkpoint:** The tiny model shows mostly avoidable bias. The large model's training
error may be near or below your human estimate, so its remaining gap is mostly variance.
Discuss what it means that the training error is *below* human level: the proxy is no longer
informative, so what would you use as a guide instead?

### Step 10: Mistake gallery

Add `mistake_gallery` to `eval`. Given images, true labels, predicted labels and confidences,
it builds an image grid (your `image` grids from 03-01) with each tile upscaled and a caption
like `T:Shi P:Tsh .71`. Sort tiles by confidence of the wrong prediction, most confident
first. These are the most informative mistakes.

✅ **Checkpoint:** `out/mistakes_dev.ppm` shows the 64 most confident mistakes. Look at it for
five minutes and write down your first impressions *before* Step 11. Then compare them with
what the systematic tagging finds.

### Step 11: Tag 100 mistakes and compute ceilings

Reuse the labeling loop in "tagging mode": this time show the true label, the prediction and
the top-3 probabilities, and accept one or more tag codes per image. Start with these
categories and add your own when a pattern appears (that is part of the exercise):

| Tag | Meaning |
| --- | --- |
| `amb` | genuinely ambiguous: you couldn't decide either |
| `lab` | dataset label looks wrong |
| `tops` | confusion within T-shirt/Pullover/Coat/Shirt |
| `shoe` | confusion within Sandal/Sneaker/Ankle boot |
| `model` | clear model error: you'd get it right easily |
| `odd` | unusual pose/crop/contrast |

Save to `out/error_tags.csv` (`index,true,pred,conf,tags`). Add a reader/writer for this
format to `eval`. Then compute, for each tag, the fraction of mistakes and the **ceiling**:
current dev error × (1 − fraction), the best dev error you could reach by fixing that category
completely.

✅ **Checkpoint:** A table with one row per tag (count, % of mistakes, ceiling). Fractions add
up to more than 100% if you allowed several tags per image, which is fine. You have a ranked
list of ideas. Typically `tops` dominates, and some of it overlaps `amb`.

### Step 12: Label noise and the cleaning rules (optional)

From your tags, estimate the fraction of dev *mistakes* that are label errors (`lab`), and
from that the fraction of dev error they account for. Then follow the course's rules properly:

1. Draw 100 dev examples the model got **right** and check them in the tool (no tags needed,
   just "label OK?"). Estimate the label-error rate among correct predictions too.
2. Combine both into an estimate of the overall dev label-error rate, with an interval. With
   small counts it will be wide. Say so.
3. Decide whether fixing labels is worth it compared with the other ceilings from Step 11. If
   you do fix any, write corrections to a `label_fixes.csv`, apply the same procedure to an
   equal-sized sample of **test**, and report results on both the original and the corrected
   labels.

✅ **Checkpoint:** A short paragraph in NOTES.md with your estimated label-error rate, how
much of the dev error it explains, and your decision. You can explain why only checking
mistakes would bias the estimate, and in which direction.

### Step 13: Iterate once

Pick the highest-ceiling idea that you can implement in an evening. For example: a wider
model plus more dropout if variance dominates, longer training if bias dominates, or
test-time averaging over two tiny shifts for the tops classes. Implement it, then rerun
Steps 1–3, the Step-9 table and the tag counts. Finally, evaluate the chosen model on the
**test set, once**.

✅ **Checkpoint:** A before/after table (dev error, per-tag counts, macro-F1, weighted error,
latency) and the single test number. The improvement may be small. What matters is that you
predicted its size from the ceiling analysis and can explain any difference between prediction
and result.

## Experiments

Answer these in `NOTES.md`, with plots:

1. **Latency frontier.** Plot accuracy vs latency for all Step-4 models. Which models are
   Pareto-optimal? How does the winner change as X goes from very tight to unlimited?
2. **Threads and batch size.** Measure the same model at batch size 1 with 1 thread and with
   all threads, then at batch size 64. Why does multithreading help so little (or even hurt)
   at batch size 1? What does that mean for the latency constraint compared with throughput?
3. **Metric changes ranking.** Show one pair of models whose ranking flips between plain error
   and weighted error, or explain why no pair flips.
4. **Human vs model on the same 200.** Make a 2×2 table: human right/wrong × model right/wrong.
   Are the images *you* got wrong the same ones the model got wrong? Look at the "human right,
   model wrong" cell. Those are the examples where human insight could guide improvements.
5. **Dev-set size.** What's the smallest improvement you can reliably detect with your 5k dev
   set (10k)? How big would dev need to be to detect 0.2%?
6. **First impressions vs systematic tagging.** How well did your five-minute gallery glance
   (Step 10) predict the tag distribution (Step 11)?

## Common pitfalls

- **Evaluating with dropout or BatchNorm in training mode.** Dev numbers come out too low and
  latency measurements come out wrong. Check the mode switch.
- **Measuring latency in a Debug build**, or with the first call included (cold caches, lazy
  allocations). Always use Release, warm up, and take the median.
- **Letting the labeling tool show the answer.** Even the model's prediction anchors you.
  Human-level measurement must be blind. Tagging mode is not blind, on purpose.
- **Losing manual work.** Append to the CSV after every label and flush. A crash after 150
  labels is painful.
- **Peeking at test** while choosing models or thresholds. Everything except Step 13's final
  line uses dev.
- **Treating 200 labels as precise.** Always report intervals. The human-level interval is
  wide, and conclusions that depend on its third digit are not conclusions.
- **Row vs column confusion.** Decide once whether rows are true or predicted (convention:
  rows = true), and label the heatmap axes.

## Stretch goals

- **Calibration.** Plot a reliability diagram (predicted confidence vs empirical accuracy in
  10 bins) and compute the expected calibration error. The expected-cost rule from Step 5
  assumes calibrated probabilities. Does temperature scaling (fit one scalar on dev) help?
- **A second annotator.** Get a friend to label the same 200 images. Measure
  inter-annotator agreement and use the pair as a slightly better "team" proxy.
- **Precision/recall trade-off as a satisficing metric.** For the "Bag" class, maximize recall
  subject to precision ≥ 0.98, using your PR curves from 02-02.
- **Model size as a second constraint.** Add "serialized size ≤ Y KB" and quantize weights to
  int8 in the serialized file (dequantize at load). How much accuracy does that cost?

## Done when

- [ ] Fixed train/dev/test split saved; baseline numbers reproduced from cached predictions.
- [ ] Per-class P/R/F1, macro-F1 and ROC/AUC in `metrics`, tested on hand-computed examples.
- [ ] `plot::heatmap` renders a labelled, optionally row-normalized confusion matrix.
- [ ] Latency benchmark in `eval`; accuracy-vs-latency table and scatter plot; winner chosen under a stated budget.
- [ ] Cost matrix, weighted error and expected-cost decision rule implemented and compared.
- [ ] Dev-set size analysis with formula and bootstrap.
- [ ] Terminal viewer and labeling tool; 200 blind human labels; human error with interval.
- [ ] Bias/variance table filled and a written decision.
- [ ] Mistake gallery; 100 tagged mistakes; ceiling table.
- [ ] (optional) Label-noise estimate that includes correctly predicted examples.
- [ ] One iteration done; test set evaluated once.
- [ ] **Promote to `core/`:** `eval` (`measure_latency`, `print_image`, labeling/tagging loop, tag-CSV I/O, `mistake_gallery`), `plot::heatmap`, `metrics` (`classification_report`, macro-F1, `roc_curve`/`auc`, `weighted_error`, bootstrap CI helper). Each comes with a small test.

## Self-check quiz

**Before you start**

1. Your classifier has 92% training accuracy and 89% dev accuracy. What two quantities does the course compare to decide between "bias" and "variance", and what is missing from this description?
   <details><summary>Answer</summary>

   Avoidable bias (train error − human-level error) and variance (dev error − train error). Here variance is 3%, but you can't size the avoidable bias without a human-level (Bayes proxy) error, which is exactly what Step 8 measures.
   </details>

2. Precision for class $k$ is $TP/(TP+FP)$. Write recall and explain in one sentence why a classifier that predicts "Bag" for everything has perfect recall on Bag.
   <details><summary>Answer</summary>

   Recall $= TP/(TP+FN)$. If every image is predicted Bag, no true Bag is missed, so $FN = 0$ and recall is 1, while precision collapses to the Bag prevalence (about 10%).
   </details>

3. In a confusion matrix with rows = true class and columns = predicted class, what does a row sum give you, and what does dividing each cell by its row sum show?
   <details><summary>Answer</summary>

   A row sum is the support (number of true examples of that class). Row-normalizing gives, for each true class, the fraction predicted as each class, so the diagonal becomes per-class recall.
   </details>

**After you finish**

1. Estimate: on a 10,000-example dev set at about 90% accuracy, what is the 95% interval half-width? Roughly how many examples would you need to resolve a 0.2% difference with the plain binomial interval?
   <details><summary>Answer</summary>

   $1.96\sqrt{0.09/10^4} \approx 0.59\%$. Requiring $1.96\sqrt{0.09/n} \le 0.2\%$ gives $n \approx 86{,}000$. Paired comparisons (discordant examples only) need fewer, which is why McNemar's test is worth knowing.
   </details>

2. Why must the latency benchmark use batch size 1 and a single thread, when training uses batches of 64+ and all cores?
   <details><summary>Answer</summary>

   The satisficing constraint is about one user's image arriving alone on a phone. Batching and threading improve throughput, not single-request latency, and at batch 1 the thread synchronization overhead can even make latency worse.
   </details>

3. Predict what happens to plain accuracy and to weighted error when you replace argmax by the expected-cost rule, and why accuracy can't go up.
   <details><summary>Answer</summary>

   Weighted error drops and plain accuracy stays the same or drops slightly. Argmax already minimizes expected 0–1 error for calibrated probabilities, so any other rule can only match or lose on plain accuracy; it trades a few correct answers for cheaper mistakes.
   </details>

4. Your largest model's training error is 3%, below your measured human error of 5%. Why does the avoidable-bias row stop being useful, and what can you use instead?
   <details><summary>Answer</summary>

   Human error is only a proxy for Bayes error, and once you are below it the "avoidable bias" is negative and says nothing about how much is left. Use the train/dev gap (variance), error analysis on specific categories, and the best available expert or team estimate if you can get one.
   </details>

5. 40% of 100 tagged mistakes carry the `tops` tag and dev error is 10%. What is the ceiling, and why is the realistic gain smaller?
   <details><summary>Answer</summary>

   Fixing `tops` completely gives $10\% \times (1 - 0.4) = 6\%$ dev error at best. Realistically you fix only part of the category, and much of it overlaps `amb` (genuinely ambiguous images no model can resolve).
   </details>

6. Why does checking only the model's *mistakes* for label errors bias your estimate of the dataset's label-noise rate, and in which direction?
   <details><summary>Answer</summary>

   Mistakes are enriched for wrong labels (the model is often "right" against a wrong label), so the rate among mistakes overestimates the overall rate. Ignoring correct predictions also misses wrong labels the model happens to agree with, so you need both samples to estimate the total.
   </details>

7. Your human-level estimate on 200 images is 8% ± 3.8%. A teammate wants to conclude "the model (9% dev error) has 1% avoidable bias". What do you tell them?
   <details><summary>Answer</summary>

   The interval on the human estimate (about 4–12%) is wider than the gap they are interpreting, so the sign of the avoidable bias isn't even known. Either label more images or base the decision on the larger, better-measured gap (here, compare train vs dev).
   </details>

## Further reading

- Andrew Ng, *Structuring Machine Learning Projects* (DeepLearning.AI), Week 1: "Orthogonalization", "Single number evaluation metric", "Satisficing and optimizing metric", "Train/dev/test distributions", "Size of the dev and test sets", "When to change dev/test sets and metrics", "Why human-level performance?", "Avoidable bias", "Understanding human-level performance", "Surpassing human-level performance", "Improving your model performance". Week 2: "Carrying out error analysis", "Cleaning up incorrectly labeled data", "Build your first system quickly, then iterate".
- Andrew Ng, *Machine Learning Yearning* (draft, 2018). Short chapters on exactly these topics. The error-analysis and bias/variance chapters are the best companion to this project.
- Han Xiao, Kashif Rasul, Roland Vollgraf, "Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms" (2017), arXiv:1708.07747.
- Curtis Northcutt, Anish Athalye, Jonas Mueller, "Pervasive Label Errors in Test Sets Destabilize Machine Learning Benchmarks" (NeurIPS Datasets & Benchmarks, 2021), arXiv:2103.14749. Shows that test-set label errors are common in popular benchmarks.
- Chuan Guo, Geoff Pleiss, Yu Sun, Kilian Weinberger, "On Calibration of Modern Neural Networks" (ICML 2017), arXiv:1706.04599. For the calibration stretch goal.
