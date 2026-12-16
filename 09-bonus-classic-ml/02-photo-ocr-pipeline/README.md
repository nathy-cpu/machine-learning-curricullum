# 09-02: Photo OCR Pipeline & Ceiling Analysis

> The last lecture of the original course walks through reading text in photos as a
> pipeline: find the text, cut it into characters, recognize each one. It then asks the
> most practical question in applied ML: *which stage should you work on next?* You
> rebuild that case study at laptop scale. You write a generator of synthetic "photos"
> (EMNIST characters pasted onto upscaled CIFAR images and textures) that knows the ground
> truth for every word and character. You build three learned stages: a sliding-window text
> detector, a 1-D sliding-window gap detector, and a CNN character recognizer trained with
> artificial data synthesis. Then you run a ceiling analysis that tells you, with numbers,
> where your effort pays off.

**Syllabus coverage:** Original ML course (2011), Week 11: Photo OCR (problem description
and pipeline, sliding windows, getting lots of data and artificial data synthesis, ceiling
analysis) · **Prerequisites:** 07-01 (`conv`, LeNet), 07-03 (`detect`: IoU, NMS,
precision/recall for boxes), 06-03 (`shapeworld` compositing and ground-truth ideas,
`image::connected_components`), 06-02 (`augment`), 06-01 (`eval`: confusion-matrix heatmap,
mistake galleries, labelling tool), 04-01 (`cifar` loader), 03-01 (`image`), 02-01 (`idx`) · **Dataset:** EMNIST
balanced (`data/emnist/`), CIFAR-10 (`data/cifar-10-batches-bin/`), word lists
(`data/names/names.txt` or `data/text8/text8`) · **New in core/:** `detect` extended
(sliding-window scanning over an image pyramid, heatmap → threshold → dilation → boxes
via 06-03's connected components, 1-D peak picking) · **Estimated time:** 2–3 weeks of
evenings (~30–40 h) · **Core path:** ~30 h (all steps except 12 and 14); full: ~38 h

## What you will learn

- How to decompose a hard problem into a **pipeline** of simpler learned components, and
  the trade-offs of doing so versus end-to-end learning (which you met in 06-03).
- The **sliding-window** detector: patch classifier, stride, multiple scales, and turning
  a probability heatmap into boxes.
- **Artificial data synthesis**: generating training data from scratch and amplifying real
  data with realistic distortions, and why meaningless noise doesn't help.
- How to evaluate each stage on its own and the whole system end to end.
- **Ceiling analysis**: replacing stages with ground truth to measure how much each one
  could possibly improve the system.
- How to estimate the cost of "getting more data" before committing to it.

## Background

### The photo OCR pipeline

The course's pipeline for reading text in a photo:

1. **Text detection:** find rectangular regions that contain text.
2. **Character segmentation:** split each region into single characters.
3. **Character classification:** recognize each character.
4. (Optionally) **spelling correction** against a dictionary.

Each stage is a separate ML problem with its own data, model and metric. A team can work on
stages in parallel, but the overall accuracy depends on all of them in a non-obvious way.

### Sliding windows

Train a classifier on fixed-size patches (text versus non-text). To detect, slide it over
the image with a **stride** (step size) and record its output at each position: a
probability **heatmap**. Text in photos comes in many sizes, so repeat on rescaled copies of
the image (an **image pyramid**) and map detections back to original coordinates. The
course then applies an **expansion** step: mark pixels near any high-probability pixel
(dilation), find connected regions, draw bounding boxes, and discard boxes with implausible
aspect ratios (text lines are wider than tall).

For segmentation, the course uses a **1-D sliding window** along the detected text line: a
classifier answers "is there a gap between two characters at the centre of this window?".
Positions where it fires become split points.

**Exercise (estimate):** for a 192 × 128 image, a 24 × 24 window, stride 4 and scales
$\{1, 0.75, 0.5, 0.35\}$, how many classifier evaluations does one detection pass need? How
does the count change with stride 2? Relate this to why convolutional implementations of
sliding windows (07-03) exist.

<details><summary>Check your derivation</summary>

At scale $s$ the image is about $192s \times 128s$, giving roughly
$\left(\lfloor(192s - 24)/4\rfloor + 1\right)\left(\lfloor(128s - 24)/4\rfloor + 1\right)$
windows: 1,161 at $s = 1$, 589 at 0.75, 209 at 0.5 and 66 at 0.35 (rounding the scaled size
down), about 2,000 in total. Halving the stride roughly quadruples it (about 7,800).
Neighbouring windows share most of their pixels, so a fully convolutional network computes
all of them in one pass with shared work (Sermanet et al., OverFeat, 2014).
</details>

### Artificial data synthesis

Two flavours, both from the course:

- **Creating data from scratch:** render characters from fonts (here: EMNIST handwriting)
  onto random backgrounds. Unlimited labelled data, as long as it resembles the real
  distribution.
- **Amplifying a small labelled set** with distortions: scale, rotation, warping,
  contrast changes, blur, background clutter.

The course's warning: distortions should represent **variation you expect in the test
set**. Adding purely random per-pixel noise usually does not help. Before synthesizing,
make sure you have a low-bias classifier (plot learning curves), otherwise more data won't
help either.

### Getting lots of data

The course suggests asking: *how much work would it be to get 10× as much data as we
currently have?* Count it: seconds per label times number of labels, at what hourly rate.
Often the answer is "a few days", which beats weeks of model tweaking.

### Ceiling analysis

Measure end-to-end accuracy of the full system. Then, one stage at a time and cumulatively
from the first stage, **replace that stage's output with ground truth** and measure again.
The jump at each row is the most you could gain by perfecting that stage. In the lecture's
illustrative example, perfect text detection produced by far the largest jump, while
perfecting segmentation barely helped, so time spent on segmentation would have been
largely wasted.

| Component replaced by ground truth | End-to-end word accuracy |
| --- | --- |
| None (overall system) | measured |
| Text detection | measured |
| + Character segmentation | measured |
| + Character recognition | 100% (by construction) |

## The data

**EMNIST balanced** (`data/emnist/gzip/emnist-balanced-{train,test}-{images,labels}-idx{3,1}-ubyte`,
loaded with your `idx` loader): 112,800 training and 18,800 test images, 28 × 28, 47
classes: 10 digits, 26 uppercase letters, and 11 lowercase letters that look different from
their uppercase form. The other 15 lowercase letters (c, i, j, k, l, m, o, p, s, u, v, w, x,
y, z) are merged into their uppercase class. The label → character mapping is in
`emnist-balanced-mapping.txt` (label and ASCII code per line; check where unzipping put it).
Gotchas:

- **EMNIST images are stored transposed** relative to MNIST. Transpose in the loader and
  verify by rendering a grid with labels: letters must read normally, not mirrored or
  rotated.
- Like MNIST, strokes are bright on a dark background. Use the intensity as an alpha mask
  when pasting.
- Because of the merged classes, compare strings **case-insensitively**. Characters that are
  ambiguous even for humans (0/O, 1/I/l, 5/S, 2/Z) put a ceiling on accuracy: test
  accuracy around 87–90% is typical for a good small CNN on EMNIST balanced.
- Keep EMNIST's own train/test separation in your synthetic photos: training photos use
  only EMNIST training characters; dev/test photos only EMNIST test characters.

**CIFAR-10** (`data/cifar-10-batches-bin/`, via your 04-01 `cifar` loader): 32 × 32 images
upscaled to the photo size make blurry, natural-looking backgrounds. Mix them with
procedural textures (gradients, stripes, smooth noise).

**Words:** `data/names/names.txt` (lowercase first names) or the most frequent words of
`data/text8/text8` (count, keep the top few thousand with 3–10 letters). Use letters only
in the main experiment; digits can come later.

**Splits:** generate fixed sets with fixed seeds: e.g. 2,000 training photos (more on the
fly if you like), 300 dev photos for tuning, 500 test photos for the final pipeline numbers
and the ceiling analysis.

## Step-by-step

### Step 1: EMNIST loader and character grid

**Goal:** trustworthy characters.

Load EMNIST balanced with the transpose, read the mapping, and render a grid of 10 random
examples per class with the character drawn as text under each (your `plot` text from
01-01).

✅ **Checkpoint:** 112,800 / 18,800 images, exactly 2,400 / 400 per class; the mapping file
lists `0`–`9`, `A`–`Z` and `abdefghnqrt`. All 47 classes appear readable and upright. Show
the grid before and after the transpose in NOTES.md.

### Step 2: The photo generator

**Goal:** synthetic photos with complete ground truth.

Write `make_ocr_photo(rng, cfg)` returning an RGB `Image` (e.g. 192 × 128) plus a list of
words, each with its box, string, and per-character boxes. Procedure: pick a background
(upscaled CIFAR image or texture); place 1–3 words without overlap (reuse ShapeWorld's
placement logic from 06-03); for each word choose a character height (e.g. 14–36 px), text
colour with enough contrast to the local background, spacing (sometimes tight or touching),
and a small rotation (±5°); paste each EMNIST glyph scaled to the height, using its
intensity as alpha. Crop each glyph to its ink bounding box first so spacing is controlled.

```cpp
struct CharBox { Box box; char ch; };
struct WordGT  { Box box; std::string text; std::vector<CharBox> chars; };
struct OcrPhoto { Image img; std::vector<WordGT> words; };
OcrPhoto make_ocr_photo(Rng& rng, const OcrConfig& cfg);
```

✅ **Checkpoint:** a grid of 16 photos with word boxes (green) and character boxes (red)
overlaid. Boxes fit the ink tightly, words don't overlap, text is readable but not always
easy. Generating 1,000 photos takes seconds.

### Step 3: Character recognizer on EMNIST

**Goal:** stage 3 baseline.

Train a LeNet-style CNN with your 07-01 engine (e.g. two conv+pool blocks, then two dense
layers, 47 outputs) on EMNIST balanced. Hold out part of the training set as dev. Plot
learning curves.

✅ **Checkpoint:** test accuracy roughly 87–90%. The confusion matrix (06-01 tools) shows the
expected ambiguous pairs (O/0, I/1/L, S/5, Z/2, g/q/9). An epoch takes minutes rather
than hours on your engine; a handful of epochs is enough.

### Step 4: Recognizer on synthetic crops (the domain gap)

**Goal:** measure what EMNIST accuracy hides.

Using ground-truth character boxes from dev photos, crop each character (pad to square,
resize to 28 × 28, convert to grayscale, normalize so ink is bright) and classify it with
the Step 3 model.

✅ **Checkpoint:** accuracy on photo crops is noticeably lower than on EMNIST test, mostly for
low-contrast, coloured or busy-background characters. Build a mistake gallery (06-01) and
tag the top three error causes.

### Step 5: Artificial data synthesis for recognition

**Goal:** the course's data-synthesis lesson, measured.

Train three recognizers for the same number of steps:

- (a) EMNIST only (Step 3).
- (b) EMNIST + **realistic** distortions: paste each training glyph on random background
  crops with random colours and contrast, small rotation, scale jitter, slight blur, and
  imperfect crops (offset boxes, neighbouring-character fragments at the edges). Use
  `augment` from 06-02 where it fits.
- (c) EMNIST + **unrealistic** distortions: i.i.d. Gaussian pixel noise of similar strength.

Evaluate all three on dev photo crops and on EMNIST test.

✅ **Checkpoint:** (b) improves accuracy on photo crops clearly; (c) helps little or not at
all on photo crops. Expect (b) to be the same or slightly lower on clean EMNIST test. That
asymmetry is the lesson.

### Step 6: Text/non-text patch dataset

**Goal:** training data for the detector.

Fix a patch size (e.g. 24 × 24 grayscale). From training photos, sample **positives**:
patches centred on a text line, at the scale where the character height is close to the
patch height (resize the photo so that it is). Sample **negatives**: background patches,
patches that only touch text edges, text at very wrong scales. Balance roughly 1:1 or 1:2.

✅ **Checkpoint:** a grid of 64 positives and 64 negatives that you can label correctly by
eye. If you can't tell them apart, neither can the classifier: revisit the sampling rules.

### Step 7: Patch classifier

**Goal:** stage 1's core model.

Train a small CNN (or an MLP to start) on the patches. Report dev accuracy, precision and
recall.

✅ **Checkpoint:** patch accuracy high (well above 90% is achievable when the sampling is
clean). Look at false positives: textures with stroke-like structure are the usual
suspects. Add hard negatives from these if needed.

### Step 8: Sliding windows and the heatmap

**Goal:** dense detection over a full photo.

Write a generic `scan(image, window, stride, scales, classify)` in `detect` that returns a
per-scale probability map and a combined map in original coordinates (max over scales).
Batch the windows through the CNN instead of classifying one at a time.

✅ **Checkpoint:** heatmaps rendered over photos light up on words and stay mostly dark
elsewhere. Time one photo: it should be well under a second with batching. Compare the
window count with your estimate from the exercise.

### Step 9: From heatmap to boxes

**Goal:** the course's expansion step.

Threshold the heatmap, **dilate** (expand each positive pixel by a few pixels, more
horizontally than vertically), find **connected components** (your
`image::connected_components` from 06-03), take
each component's bounding box, and drop boxes that are too small or not wider than tall.
Evaluate against ground-truth word boxes: a detection is correct if IoU ≥ 0.5 with an
unmatched ground-truth box (your `detect` IoU and matching from 07-03). Tune the threshold and
dilation on dev.

✅ **Checkpoint:** a precision/recall pair on dev for your chosen settings and a PR curve as
the threshold varies. Typical failures: two nearby words merged into one box, a word split
at a wide gap, boxes cut short at the ends. Show a few in a gallery.

### Step 10: Gap classifier for segmentation

**Goal:** stage 2.

From ground-truth word crops (resized to height 28), slide a 28 × 20 window horizontally with
stride 1. Label a window positive if its centre lies within ±2 px of a gap between two
ground-truth character boxes (the midpoint between neighbouring boxes). Train a small
classifier. To segment, scan a word crop, take the score sequence, and pick **peaks** above a
threshold with 1-D non-maximum suppression (minimum distance between splits).

✅ **Checkpoint:** on dev ground-truth words, split-point precision and recall (within ±3 px)
and the fraction of words cut into exactly the right number of pieces. Touching characters
are the hard case; a gallery of word crops with predicted split lines shows where it fails.

### Step 11: The end-to-end pipeline

**Goal:** text in, text out.

Chain the stages: detect boxes → crop and normalize each → segment → recognize each segment
(apply the same crop normalization you used for training in Step 5) → assemble strings. A
ground-truth word counts as read correctly if a detection matches it (IoU ≥ 0.5) **and** the
predicted string equals the true one case-insensitively. Report **word accuracy** on the test
photos.

✅ **Checkpoint:** an image grid of test photos with predicted boxes and strings drawn on them.
End-to-end word accuracy is far below any single stage's accuracy: errors multiply. A word
of 6 characters at 90% per character is only about 53% correct even with perfect detection
and segmentation. Whatever your number is, write it down: it is row 1 of the ceiling
analysis.

### Step 12: Stage 4 — dictionary correction (optional)

**Goal:** cheap gains from prior knowledge.

Implement Levenshtein edit distance and replace each predicted word with the nearest word in
your word list (only if the distance is at most 1–2). As a refinement, make substitution
cheaper for known confusable pairs: substituting within {`O`, `0`} or within {`I`, `1`}
(uppercase, either direction) costs 0.5; everything else costs 1. Compare both variants with
`checks/09-02_levenshtein.txt` (the file format is described in `checks/README.md`).

✅ **Checkpoint:** word accuracy before and after correction. It should help, often
substantially, because the generator draws words from the same list. Discuss in NOTES.md why
this is optimistic compared with real text.

### Step 13: Ceiling analysis

**Goal:** the key lesson of the case study.

Add switches to the pipeline that replace a stage's output with ground truth: ground-truth
word boxes instead of detections; ground-truth character boxes instead of predicted splits;
ground-truth labels instead of predictions. Fill the ceiling-analysis table on the test
photos, cumulatively (detection, then detection + segmentation, ...). Include the optional
dictionary stage as its own row if you built it.

✅ **Checkpoint:** a completed table with the gain per row. Identify the stage with the
largest upside and write a one-paragraph plan for it. Your ranking may differ from the
lecture's example; the point is that you now *know*, rather than guess.

### Step 14: Act on it, then re-measure (optional)

**Goal:** close the loop.

Spend a fixed time budget (e.g. two evenings) improving the stage with the largest upside
(more or harder training data, multi-scale tweaks, a bigger model, better dilation...). Then
spend the same budget on the stage with the smallest upside. Re-run the full pipeline after
each.

✅ **Checkpoint:** before/after end-to-end accuracy for both efforts, in NOTES.md. In most cases
the high-ceiling stage gives the larger improvement for the same effort.

## Experiments

Answer in NOTES.md.

1. **More data, honestly.** Estimate how long it would take you to hand-label 10× your
   current *real* data (if you had real photos): seconds per word box and per character box
   (time yourself on 20 examples with your 06-01 labelling tool or by hand), total hours.
   Compare with the cost of generating 10× more synthetic data.
2. **Learning curves before synthesis.** For the recognizer, plot dev error against training
   set size (on EMNIST alone). Is it low-bias enough that more data should help?
3. **Stride and scales.** Detection precision/recall and runtime for strides 2, 4, 8 and for
   one versus four scales.
4. **Pipeline vs end-to-end.** Your detector and recognizer were trained separately. List
   two failure modes caused by mismatched assumptions between stages (e.g. the recognizer was
   trained on tight crops but receives loose ones). How would you fix each?
5. **Distortion ablation.** From the realistic distortions in Step 5, remove one family at a
   time (background, colour, rotation, crop offset). Which matters most?
6. **Digits.** Add words with digits (e.g. "room 42") and re-run the ceiling analysis. Which
   stage suffers?

## Common pitfalls

- **Untransposed EMNIST.** Letters look mirrored and rotated; accuracy may still look fine on
  EMNIST test (it is consistently wrong) but synthetic photos become nonsense.
- **Case-sensitive string comparison** with a recognizer that cannot distinguish merged
  classes.
- **Train/test leakage through characters**: using EMNIST test glyphs in training photos.
- **Inconsistent crop normalization** between recognizer training and pipeline inference
  (padding, aspect ratio, polarity, intensity range).
- **Coordinate bugs across scales** when mapping heatmaps back to the original image. Test
  with a synthetic heatmap that has a single hot pixel.
- **Measuring stages only in isolation.** Stage metrics can improve while end-to-end accuracy
  doesn't move. Always re-run the full pipeline.
- **Ceiling analysis without cumulative order.** Replace stages in pipeline order, each row
  including the previous replacements.

## Stretch goals

- **Fully convolutional detector:** turn the patch classifier into a convolutional network
  that outputs the whole heatmap in one pass (the 07-03 idea) and compare speed.
- **Sequence recognition without segmentation:** a small CNN over the word crop followed by
  per-column classification with CTC loss (Graves et al., 2006), or the recurrent layers from
  08-01 once you have them. Compare with the segment-then-classify pipeline.
- **Real photos:** photograph a few signs or handwritten notes, convert to PPM, and run the
  pipeline. Expect a big domain gap and analyse it.
- **Language model correction:** replace dictionary lookup with a character bigram model and
  beam search.
- **Hard-negative mining loop** for the detector, automated.

## Done when

- [ ] EMNIST loader with transpose and a verified character grid.
- [ ] Photo generator with word and character ground truth, visualized.
- [ ] Recognizer trained on EMNIST; realistic vs noise synthesis comparison on photo crops.
- [ ] Patch classifier, sliding-window scanning over scales, heatmap → boxes with dilation and
      connected components; detection precision/recall at IoU ≥ 0.5.
- [ ] Gap classifier with 1-D peak picking; segmentation metrics.
- [ ] End-to-end pipeline with word accuracy on test photos and a visual results grid.
- [ ] Completed ceiling-analysis table (and, optional Step 14, a before/after comparison of
      acting on it).
- [ ] NOTES.md answers all experiment questions, including the data-labelling estimate.

**Promote to `core/`:** in `detect`: `scan` (sliding windows over an image pyramid with batched
classification), heatmap thresholding, dilation, components-to-boxes with box filtering
(on top of `image::connected_components`), and 1-D peak picking with NMS. In `image`: alpha compositing and coloured glyph pasting. The OCR
generator and pipeline stay in the project. An edit-distance function can go into `text`
(08-01).

## Self-check quiz

**Before you start**

1. What is the IoU of two 10 × 10 boxes that overlap in a 5 × 10 strip?
   <details><summary>Answer</summary>

   Intersection 50, union $100 + 100 - 50 = 150$, so IoU = 1/3. That fails the usual 0.5 threshold even though half of each box overlaps.
   </details>

2. How does a convolutional implementation of sliding windows (07-03) avoid recomputing shared work?
   <details><summary>Answer</summary>

   It runs the patch classifier's convolutions once over the whole image; the dense layers become convolutions, so each output position corresponds to one window. Overlapping windows share the feature maps instead of recomputing them.
   </details>

3. From 02-02: if a classifier has high training error and similar dev error, will more training data help?
   <details><summary>Answer</summary>

   Not much: that is high bias, and more data mainly reduces variance. You need a bigger model or better features first. The course says the same before any data synthesis.
   </details>

**After you finish**

1. Estimate end-to-end accuracy for 6-character words if detection finds 90% of words, segmentation is right for 80% of detected words, and recognition is 92% per character.
   <details><summary>Answer</summary>

   $0.9 \times 0.8 \times 0.92^6 \approx 0.9 \times 0.8 \times 0.61 \approx 0.44$. Every stage is "pretty good", yet fewer than half the words come out right: errors multiply.
   </details>

2. Why must ceiling analysis replace stages cumulatively, in pipeline order?
   <details><summary>Answer</summary>

   A later stage's ceiling depends on the quality of its inputs. Perfect segmentation is worth little if detection still misses words, so each row must include the earlier replacements to measure the gain attributable to that stage alone.
   </details>

3. Predict what Gaussian pixel noise augmentation (Step 5c) does to photo-crop accuracy compared with realistic distortions, and why.
   <details><summary>Answer</summary>

   It helps little or not at all. The test crops differ from EMNIST by background, colour, contrast, rotation and crop offsets, not by i.i.d. pixel noise, so noise teaches the model invariances it never needs.
   </details>

4. What goes wrong if the loader does not transpose EMNIST, and why might EMNIST test accuracy not reveal it?
   <details><summary>Answer</summary>

   Every glyph is mirrored and rotated. Train and test are transformed the same way, so the CNN still learns them, but the pasted characters in your photos look like nonsense and the recognizer cannot read real (upright) text.
   </details>

5. Your detector's heatmap fires on two neighbouring words and dilation merges them into one box. Which ceiling-analysis row absorbs that error, and how could you fix it?
   <details><summary>Answer</summary>

   The detection row: the merged box does not match either word at IoU ≥ 0.5. Use less horizontal dilation, a higher threshold, or split boxes at wide low-probability gaps.
   </details>

6. Why is dictionary correction optimistic in this project?
   <details><summary>Answer</summary>

   The generator draws every word from the same list you correct against, so the right answer is always in the dictionary. Real text contains names, numbers and new words that a dictionary would "correct" into errors.
   </details>

7. Labelling real data takes 3 s per word box and 2 s per character box. Estimate the hours to label 2,000 photos with 2 words of 6 characters each.
   <details><summary>Answer</summary>

   Per photo: $2 \times 3 + 12 \times 2 = 30$ s, so $2000 \times 30 = 60{,}000$ s ≈ 17 hours. That is a few days of work, which is the course's point: compare it honestly with weeks of model tweaking.
   </details>

## Further reading

- Original Stanford/Coursera Machine Learning course (2011), Week 11: *Application Example:
  Photo OCR* (problem description and pipeline, sliding windows, getting lots of data and
  artificial data synthesis, ceiling analysis).
- G. Cohen, S. Afshar, J. Tapson and A. van Schaik, "EMNIST: an extension of MNIST to
  handwritten letters", 2017 (arXiv:1702.05373).
- A. Coates et al., "Text Detection and Character Recognition in Scene Images with
  Unsupervised Feature Learning", ICDAR 2011 (from Ng's group; the work behind the lecture).
- T. Wang, D. Wu, A. Coates and A. Ng, "End-to-End Text Recognition with Convolutional Neural
  Networks", ICPR 2012.
- M. Jaderberg, K. Simonyan, A. Vedaldi and A. Zisserman, "Synthetic Data and Artificial
  Neural Networks for Natural Scene Text Recognition", 2014 (synthetic data at scale).
- P. Sermanet et al., "OverFeat: Integrated Recognition, Localization and Detection using
  Convolutional Networks", ICLR 2014 (efficient sliding windows).
- A. Graves, S. Fernández, F. Gomez and J. Schmidhuber, "Connectionist Temporal
  Classification", ICML 2006.
- V. Levenshtein, "Binary codes capable of correcting deletions, insertions, and reversals",
  *Soviet Physics Doklady*, 1966.
