# 07-03: Object Detection & Segmentation

> Classification answers "what is in this image?". Detection answers "what is where?" by
> drawing a labelled box around every object. Segmentation labels every pixel. In this
> project you build both on ShapeWorld scenes from 06-03, where you control the difficulty and
> have perfect ground truth for free. Part A goes from single-object localization through
> sliding windows and their convolutional implementation to a **YOLO-lite** detector with
> k-means anchors, non-max suppression and an mAP@0.5 evaluator you wrote and tested. Part B
> builds a **U-Net-lite** segmenter with transposed convolutions and skip concatenations,
> evaluated with per-class IoU.

**Syllabus coverage:** DL4 module 3 (object localization, landmark detection, sliding windows and their convolutional implementation, bounding-box prediction, IoU, non-max suppression, anchor boxes, YOLO, region proposals, semantic segmentation, transposed convolutions, U-Net) · **Prerequisites:** 07-01 (`conv`), 07-02 (`GlobalAvgPool`, `model_summary`, checkpointing), 06-03 (`shapeworld`), 03-01 (`cluster`), 02-02 (`metrics` PR curves), 06-01 (`eval`) · **Dataset:** ShapeWorld (generated); optional stretch: Oxford-IIIT Pet (`data/oxford_pets/`) · **New in core/:** `detect` (box formats, IoU, NMS, mAP, YOLO target encoding/decoding), `ConvTranspose2d` in `conv`, masked/weighted loss family (softmax-CE, MSE, BCE) and per-pixel softmax-CE in `nn`, k-means with a custom distance in `cluster`, box/mask overlays in `plot` · **Estimated time:** 2–3 weeks of evenings · **Core path:** ~30 h (all steps except 11, 15); full: ~37 h

## What you will learn

- **Classification with localization**: the target vector $(p_c, b_x, b_y, b_h, b_w, c_1..c_C)$
  and its loss.
- **Sliding-window detection**, why it's expensive, and its **convolutional implementation**
  (fully connected layers rewritten as convolutions).
- **IoU**, **non-max suppression**, **anchor boxes**, and the **YOLO** output encoding, loss and
  decoding.
- How detection is evaluated: **precision–recall per class, AP, mAP@0.5**.
- **Semantic segmentation** with an encoder–decoder (**U-Net**), **transposed convolutions**,
  skip connections by concatenation, and segmentation metrics (pixel accuracy, IoU, mean IoU).
- A testing habit for this kind of code: round-trip tests (encode → decode → perfect score).

## Background

### Classification with localization

Image coordinates are normalized: top-left (0, 0), bottom-right (1, 1). For a single object,
the network predicts

$$\hat y = (p_c,\ b_x, b_y, b_h, b_w,\ c_1, \dots, c_C),$$

with $p_c$ = "is there an object?", $(b_x, b_y)$ the box centre, $(b_h, b_w)$ its height and
width (the course lists $b_h$ before $b_w$; the YOLO slots below use the order w, h, so write
down the order of every tensor you build), and $c_k$ the class. Coordinates are **continuous**:
$x$ runs along columns, $y$ along rows, and a box $(x_1, y_1, x_2, y_2)$ has area
$(x_2 - x_1)(y_2 - y_1)$, with no "+1 pixel" convention. The course writes the loss as squared error on all components if
$y_1 = p_c = 1$, and only $(\hat y_1 - y_1)^2$ if $p_c = 0$ (the other entries are "don't
care"). In practice you use **logistic loss for $p_c$, squared error for the box, and softmax
cross-entropy for the class**, the last two only for images containing an object.
**Landmark detection** uses the same idea: output $2L$ coordinates for $L$ landmarks (e.g.
eye corners), which must be in a consistent order across the training set.

### Sliding windows and their convolutional implementation

Train a classifier on tightly cropped windows (object / no object), then slide a window over
the image at several sizes and strides and classify each crop. It's simple and **very
expensive**: thousands of independent forward passes, most of them recomputing shared work.

**OverFeat's trick** (Sermanet et al., 2014): write the classifier's FC layers as
convolutions. An FC layer on a $5\times5\times16$ volume with 400 outputs is the same as a
$5\times5$ conv with 400 filters, producing $1\times1\times400$. The next FC layer becomes a
$1\times1$ conv. Now the classifier is **fully convolutional**, and running it on a bigger image
produces a **grid of outputs**, one per window position, with the window stride equal to the
product of the pooling strides. All windows share computation. The remaining weakness: box
positions are limited to the grid and window shape is fixed. YOLO fixes that.

### IoU and non-max suppression

$$\text{IoU}(A, B) = \frac{|A \cap B|}{|A \cup B|} \in [0, 1].$$

By convention, a detection is "correct" if IoU ≥ 0.5 with a ground-truth box.
**Non-max suppression** (per class): drop boxes with score below a threshold (the course uses
$p_c \le 0.6$), then repeatedly take the highest-scoring remaining box, output it, and discard
every remaining box with IoU ≥ 0.5 with it.

### YOLO

Divide the image into an $S \times S$ grid. Each object is assigned to the **cell containing its
centre**. With $A$ **anchor boxes** (prototype shapes) per cell, each object is also assigned to
the **anchor whose shape best matches it** (highest IoU when both boxes are centred at the same
point). The output volume is $S \times S \times A \times (5 + C)$: for each cell and anchor,
objectness, 4 box numbers and $C$ class scores. One forward pass predicts everything. In your
NCHW engine, the head is a 1×1 conv with $A(5+C)$ output channels on the $S\times S$ feature map.
**Slot layout used throughout this guide:** head channel $a(5+C) + k$ holds entry $k$ of anchor
$a$, and the $5 + C$ entries of a slot are in the order
$(\text{objectness}, t_x, t_y, t_w, t_h, \text{class}_0, \dots, \text{class}_{C-1})$. Targets use the
same order: $(1, \hat\tau_x, \hat\tau_y, \hat\tau_w, \hat\tau_h, \text{one-hot class})$.

**Box parameterization** (YOLOv2): work in **grid units** (normalized coordinate × S, so one
cell is 1 unit). With cell offsets $(c_x, c_y)$ (column, row) and anchor shape $(p_w, p_h)$,
also in grid units,

$$b_x = \sigma(t_x) + c_x,\quad b_y = \sigma(t_y) + c_y,\quad b_w = p_w e^{t_w},\quad b_h = p_h e^{t_h}.$$

The sigmoid keeps the centre inside its cell, and the exponential keeps sizes positive and
relative to the anchor. **Anchors** are chosen by **k-means on the training boxes' (w, h)**
with distance $d = 1 - \text{IoU}$ (YOLOv2). Euclidean distance would let large boxes dominate.

**Loss** (a simplified YOLOv1/v2 mix; you may refine it):

$$J = \lambda_{\text{coord}} \sum_{\text{pos}} \big[(\sigma(t_x) - \hat{\tau}_x)^2 + (\sigma(t_y) - \hat{\tau}_y)^2 + (t_w - \hat{\tau}_w)^2 + (t_h - \hat{\tau}_h)^2\big] + \sum_{\text{pos}} \text{BCE}(o, 1) + \lambda_{\text{noobj}} \sum_{\text{neg}} \text{BCE}(o, 0) + \sum_{\text{pos}} \text{CE}(\text{class})$$

where "pos" are the (cell, anchor) slots that own an object, "neg" are all the others, and
$\hat\tau$ are the encoded targets. YOLOv1 used $\lambda_{\text{coord}} = 5$ and
$\lambda_{\text{noobj}} = 0.5$ to balance the many empty slots against the few positive ones.

**Exercise (derive):** Given a ground-truth box (centre $g_x, g_y$, size $g_w, g_h$ in grid
units) assigned to cell $(c_x, c_y)$ and anchor $(p_w, p_h)$, write the targets
$\hat\tau_x, \hat\tau_y, \hat\tau_w, \hat\tau_h$. Then write IoU for two boxes that share a
centre, in terms of their widths and heights only.

<details><summary>Check your derivation</summary>

$\hat\tau_x = g_x - c_x$, $\hat\tau_y = g_y - c_y$ (targets for $\sigma(t_x), \sigma(t_y)$,
in [0, 1)), $\hat\tau_w = \ln(g_w / p_w)$, $\hat\tau_h = \ln(g_h / p_h)$ (targets for $t_w, t_h$).
Centred IoU: $\frac{\min(w_1,w_2)\min(h_1,h_2)}{w_1 h_1 + w_2 h_2 - \min(w_1,w_2)\min(h_1,h_2)}$.
</details>

### Evaluating detectors: AP and mAP

For one class: collect all detections over the whole dev set, sort by score (descending), and
walk down the list. For each detection, find the ground-truth box of that class in the same
image with the highest IoU. It's a **true positive** if that IoU is ≥ 0.5 and that box hasn't
been matched yet (then mark it matched); otherwise it's a **false positive** (this includes
duplicates of an already-matched object). Ground-truth boxes never matched are the misses, and
the number of GT boxes of the class is the recall denominator. This gives a precision–recall curve, and **AP** is the area
under it. Use the all-point interpolation from PASCAL VOC 2010+: make precision monotonically
non-increasing from right to left, then integrate over recall. **mAP@0.5** is the mean of AP
over the classes that have at least one ground-truth box in the evaluation set. A class with
ground truth but no detections has AP = 0 and still counts in the mean; a class with no ground
truth is left out (its recall is undefined).

### Region proposals (discussion only)

**R-CNN** (Girshick et al., 2014) proposes about 2,000 regions with a classic segmentation
algorithm and classifies each warped crop with a CNN. **Fast R-CNN** (2015) runs the CNN once
and pools features per region. **Faster R-CNN** (Ren et al., 2015) learns the proposals with a
region proposal network. These are two-stage detectors: often more accurate, usually slower
than one-stage YOLO. You won't implement them. Write a paragraph comparing them with YOLO in
NOTES.md.

### Semantic segmentation and U-Net

Segmentation outputs a class per pixel, so the network must **shrink** spatially (to build
context) and then **grow** back to full resolution. **Transposed convolution** does the
growing: each input value scatters a weighted copy of the kernel into the output, and
overlapping contributions are summed. Output size: $(n - 1)s - 2p + f$.

A transposed conv computes **exactly the input-gradient of a regular strided convolution**
with the same weights. Its forward is your conv's `dX` computation (`gemm` with
$W^\top$ then `col2im`), and its backward-to-input is a regular conv forward (`im2col` then
`gemm`). When the kernel size isn't divisible by the stride (e.g. $f = 3, s = 2$), outputs
receive uneven numbers of contributions, which produces **checkerboard artefacts**. $f = s = 2$
avoids the overlap.

**U-Net** (Ronneberger, Fischer, Brox, 2015): an encoder (conv-conv-pool, repeated), a
bottleneck, and a decoder (transposed conv up, then **concatenate** the encoder activation of the
same resolution along channels, then conv-conv). A final 1×1 conv produces per-pixel class
logits. The skip connections give the decoder fine spatial detail that the bottleneck has lost.

**Exercise (derive):** Derive the forward and backward of channel concatenation
$Y = [A; B]$ along C, and the gradient of the mean per-pixel softmax cross-entropy with respect
to the logits $Z \in \mathbb{R}^{N\times K\times H\times W}$.

<details><summary>Check your derivation</summary>

Concat backward slices the gradient: $dA = dY[:, 0{:}C_A]$, $dB = dY[:, C_A{:}C_A+C_B]$.
For per-pixel softmax-CE averaged over $NHW$ pixels:
$\partial J/\partial Z[n,k,h,w] = \big(\text{softmax}(Z[n,:,h,w])_k - \mathbb{1}\{y[n,h,w] = k\}\big)/(NHW)$.
Compute the softmax with max-subtraction per pixel.
</details>

## The data

ShapeWorld from 06-03 with a detection config: **96×96** scenes (use 64×64 while debugging),
1–5 objects, **4 classes** (circle, square, triangle, star), sizes from about 10 to 40 px,
random colours, gradient backgrounds and light noise. Make an **easy** config (no clutter,
little occlusion) and a **hard** config (clutter, more occlusion, smaller objects). Boxes come
from the visible-pixel masks (06-03 Step 3). Masks give per-pixel classes (0 = background).

**Splits:** separate base seeds for train / dev / test. Dev and test are fixed sets of 1,000
scenes each per config. Training data can be generated fresh every epoch (no overfitting to a
fixed set) or held fixed (e.g. 10k scenes) to study data size. Say which you use.

**Compute.** A backbone of four [conv3×3 → BN → ReLU → max-pool] stages with widths
16-32-64-128 on 96×96 inputs costs very roughly 35–40M multiply-adds per image, about the same
as ResNet-20 on CIFAR. Check it with `model_summary`. 10k scenes per epoch is then a few minutes
on this CPU. U-Net-lite at 64×64 costs more (decoder + concatenations). Measure it.

## Step-by-step

### Part A: Detection

### Step 1: Detection scenes and statistics

Configure ShapeWorld for detection, draw GT boxes with class colours using `plot`, and compute
statistics on 10k training scenes: objects per scene, box width/height scatter, and how often two
objects' centres fall in the same cell for S = 6 (the YOLO collision case).

✅ **Checkpoint:** Galleries for easy and hard configs. A w-h scatter plot. A collision rate
measured per S (it rises as S falls). That tells you whether multiple anchors are needed, and
whether S = 6 is too coarse.

### Step 2: `detect` basics: box formats, IoU, NMS

Implement conversions between (cx, cy, w, h) and (x1, y1, x2, y2), `iou(a, b)`, and
`nms(boxes, scores, iou_threshold)` that returns kept indices. Add a per-class wrapper. Boxes
are continuous normalized coordinates (see the Background). Boxes derived from masks (06-03's
inclusive pixel boxes `x0..x1`, `y0..y1` on a W×H image) convert as
$(x_0/W,\ y_0/H,\ (x_1 + 1)/W,\ (y_1 + 1)/H)$, since pixel $x$ covers $[x, x+1)$.

✅ **Checkpoint:** Tests: IoU of identical boxes = 1, disjoint = 0, touching edges = 0, a box
inside another = area ratio, a hand-computed partial overlap. NMS on three heavily overlapping
boxes plus one separate box keeps two. NMS is stable when scores are equal (document your
tie-break). Compare with `checks/07-03_iou_box_formats.txt` and `checks/07-03_nms.txt` (format in
checks/README.md); the NMS key also shows why greedy order matters.

### Step 3: mAP@0.5

Implement `average_precision(detections, ground_truths, cls, iou_thr)` and `mean_ap`, using the
matching procedure from the Background. Reuse your PR-curve code from 02-02 if it fits.

✅ **Checkpoint:** Tests: perfect detections → AP = 1; no detections → AP = 0; a duplicate
detection of the same object counts as a false positive; a small hand-built example (3 GT
boxes, 5 detections) matches your on-paper AP. Plot one PR curve. Compare with
`checks/07-03_average_precision.txt` (all-point interpolation; it includes a class with no
detections).

### Step 4: Classification with localization (single object)

Generate scenes with **0 or 1** object. Network: a small conv backbone → GAP → FC to
$1 + 4 + C$ outputs. Slice the output into $p_c$, box and class parts. Loss: BCE on $p_c$, plus
MSE on the box and CE on the class when an object is present.

"When an object is present" needs **masked losses**, which you haven't built yet except for
06-03's masked BCE. Generalize that into a small loss family in `nn`, all taking an optional
per-row weight/mask $w_i \ge 0$ and all **dividing by $\sum_i w_i$** (returning 0 with a
defined gradient when the sum is 0):

```cpp
Tensor softmax_ce_weighted(const Tensor& logits, const Index& y, const Tensor& w);   // [M,K], [M], [M]
Tensor mse_weighted(const Tensor& pred, const Tensor& target, const Tensor& w);      // [M,D], [M,D], [M]; mean over D too
Tensor bce_with_logits_weighted(const Tensor& z, const Tensor& y, const Tensor& w);  // 06-03's masked BCE, renamed
```

Class weights for segmentation (Step 13) and the YOLO loss (Step 9) are the same functions with
different $w$. 08-01 reuses the masked CE for padded sequences.

✅ **Checkpoint (losses):** Gradcheck each with random weights including zeros. An all-ones $w$
reproduces the unweighted mean; a row with $w_i = 0$ gets exactly zero gradient whatever its
target; scaling all $w$ by 7 changes nothing.

✅ **Checkpoint:** Overfit 64 scenes first. Then on dev: $p_c$ accuracy close to 100% on the easy
config, mean IoU of predicted vs true boxes well above 0.5 (often around 0.8 or more on easy
scenes; measure yours), and class accuracy high. A gallery shows predicted (dashed or thin) and
true boxes.

### Step 5: Sliding windows

Train a window classifier on 24×24 crops (object centred and filling most of the crop, vs
background or partial-object crops; C + 1 classes). Slide it over 96×96 dev scenes with stride
4 at one or two window sizes, keep windows with a confident object class, and apply NMS. Time it.

✅ **Checkpoint:** Detections appear around objects, with poorly fitting boxes (fixed window
size and grid). Compute mAP@0.5. It's low compared with what you'll get from YOLO, which is
expected. Record the time per image and the number of forward passes.

### Step 6: Convolutional implementation of sliding windows

Rewrite the window classifier so its FC layers become convolutions: copy the trained FC weights
into conv kernels ($5\times5$ or whatever the final feature-map size is, then $1\times1$). Run it
once on the whole 96×96 scene. For exact equivalence the window classifier's convs must be
**valid** (p = 0) and must not contain global pooling: with zero padding, a crop's border sees
zeros where the full scene has real neighbouring pixels. Design Step 5's classifier that way.

✅ **Checkpoint:** Numerical equivalence. The output at grid position (i, j) equals the
original classifier's output on the crop at (i·stride, j·stride) to within about 1e-4, where
stride is the product of the pooling strides. Explain why the stride is forced by the
architecture. The time per image is much lower than in Step 5. Report the speedup.

### Step 7: Anchors by k-means with 1 − IoU

Generalize `cluster` (03-01) to accept a distance function and a centroid-update function
(mean of w and h is fine). Cluster the training boxes' (w, h) for k = 1..6 and plot the
**average IoU between each box and its nearest anchor** against k.

✅ **Checkpoint:** Average IoU rises with k and flattens. Pick A (2–3 is usually enough for four
shapes with a modest size range; your plot decides). The chosen anchors drawn as rectangles on
the w-h scatter cover its main clusters.

### Step 8: YOLO target encoding and decoding

Implement `encode_targets(gt_boxes, classes, S, anchors)` → target tensor + positive mask, and
`decode(output, S, anchors, score_thr)` → boxes, scores, classes (followed by per-class NMS).
The target tensor is indexed **[row, col, anchor, slot]**, shape (S, S, A, 5 + C), with the slot
order from the Background, all zeros for empty slots; the positive mask is (S, S, A). Anchors are
given in grid units. Handle the collision case (two objects in one (cell, anchor) slot)
explicitly: keep the larger object (by area) and count how often it happens. Compare with
`checks/07-03_yolo_target_encoding.txt`.

✅ **Checkpoint:** **Round-trip test.** Turn encoded targets into a "perfect" raw output (inverse
sigmoid for the offsets, logits ±10 for objectness and class), decode it and run mAP. You get
1.0, except for the counted collisions. This test catches most encoding bugs before any
training.

### Step 9: YOLO-lite: network and loss

Backbone: four [conv3×3 → BN → ReLU → max-pool 2×2] stages (16-32-64-128) → one more conv3×3 →
1×1 conv head with $A(5+C)$ channels on the 6×6 grid (96 / 16 = 6). The head output is
(N, A(5+C), S, S); reshape it to (N, A, 5+C, S, S) (this relies on the channel order
$a(5+C) + k$ from the Background), **permute** to (N, S, S, A, 5+C), matching the target's
[row, col, anchor, slot] indexing, and call
`contiguous()`. That is a copy, not a view, because the channel axis must move past the spatial
axes; its backward is the inverse permutation. Then slice $t_x, t_y, t_w, t_h$, objectness and
class logits off the last axis (or skip the permute and index carefully in NCHW). Implement the
loss from the Background with the Step-4 weighted losses: the positive mask from Step 8 is $w$
for the box, class and positive-objectness terms, and (1 − mask) is $w$ for the negative
objectness term. Multiply the resulting means by $\lambda_\text{coord}$ and
$\lambda_\text{noobj}$ *outside* the loss calls (a constant factor inside $w$ cancels in the
division by $\sum w$). The Background's loss **sums** over slots, and its λ values assume
that: with about 3 positives and 100+ empty slots per scene, per-term means would make the
negatives 30× weaker than intended. So turn each mean back into a per-image sum (multiply by
its $\sum w$, a constant, and divide by the batch size N).

✅ **Checkpoint:** Gradcheck the loss on a tiny random output. Overfit **8 scenes**: loss → near
0, and decoding the training predictions gives mAP@0.5 ≈ 1.0 on those scenes. If this fails,
check the target alignment (row/column swap between y and x is the classic bug).

### Step 10: Train and evaluate

Train on the easy config (fresh scenes each epoch or a fixed 10k), with Adam and checkpoints
(07-02). Every few epochs, compute dev mAP@0.5. Tune the score threshold and NMS IoU on dev.

✅ **Checkpoint:** On easy scenes, mAP@0.5 is high. Values above 0.9 are plausible for simple
shapes on clean backgrounds, but report what you measure. A gallery shows true boxes and
predictions with class and score. Do 06-01-style error analysis on 50 dev errors, tagging
`missed-small`, `duplicate`, `bad-box`, `wrong-class`, `occluded`, `collision`, and compute
ceilings.

### Step 11: Make it hard (optional)

Evaluate the easy-trained model on the hard config, then train on hard. Plot mAP@0.5 against
one difficulty knob at a time: clutter count, minimum object size, maximum occlusion.

✅ **Checkpoint:** A plot of mAP vs difficulty. Performance degrades with clutter, overlap and
small objects. Your tags tell you which factor matters most. Training on hard data recovers part
of the gap. Report dev numbers, and test once for the final models.

### Part B: Segmentation

### Step 12: Segmentation data and trivial baselines

Use 64×64 scenes and the `class_mask` as targets (C + 1 classes including background). Before
training anything, compute the metrics for the trivial predictor "everything is background".

✅ **Checkpoint:** The trivial predictor's pixel accuracy is high (often 80–90%, depending on
object density; compute it), while its IoU for every object class is 0. That's why pixel accuracy
alone is a poor metric here. Implement pixel accuracy, per-class IoU (TP / (TP + FP + FN),
accumulated over the whole dev set) and mean IoU, with tests on tiny hand-made masks.

### Step 13: `ConvTranspose2d` and `concat`

Implement `ConvTranspose2d(c_in, c_out, f, s, p)` with weights of shape (C_in, C_out, f, f):
the forward is `gemm` with the transposed weight matrix followed by `col2im`, and the backward
reuses `im2col`. Use the `concat` from your engine (04-03) along `dim = 1` for the skips; if
yours only handles axis 0, generalize it now. Add a per-pixel softmax-CE loss: permute the
logits (N, K, H, W) → (N, H, W, K), reshape to (NHW, K) and call Step 4's
`softmax_ce_weighted` (with $w$ = per-pixel class weights, optionally).

✅ **Checkpoint:** (1) Gradcheck `ConvTranspose2d`, `concat` along axis 1 and the per-pixel
CE. (2) **Adjoint test:** for a `Conv2d` and a
`ConvTranspose2d` sharing the same weight tensor, $\langle \text{conv}(x), y\rangle = \langle x, \text{convT}(y)\rangle$
(without biases; pick sizes with $(n + 2p - f)$ divisible by $s$, so that the transposed conv's
output size equals the conv's input size). This proves "transposed conv = conv's input gradient". (3) Output sizes match
$(n-1)s - 2p + f$. (4) With f = 3, s = 2, a constant input and all-ones weights produce a
visible checkerboard pattern of overlap counts. Write it as an image. Compare with
`checks/07-03_conv_transpose2d.txt` and `checks/07-03_concat_pixel_softmax_ce.txt` (format in
checks/README.md).

Note that a stride-2 conv maps both 2m and 2m + 1 inputs to the same output size, so a
transposed conv can't know which one to recover. Frameworks add an `output_padding` argument for
this. You don't need it if all sizes stay even (U-Net-lite at 64×64 halves to 32, 16, 8); add it
(extra rows/columns on the bottom/right) only if you use odd sizes.

### Step 14: U-Net-lite

Encoder: [conv3×3 → BN → ReLU] × 2 at widths 16, 32, 64 with max-pool between them (64 → 32 →
16 → 8), bottleneck [conv × 2] at 128 channels on 8×8. Decoder: ConvTranspose 2×2 s2 → concat
with the encoder output of the same size → [conv × 2], back up to 64×64. 1×1 conv to C + 1
logits. Use "same" padding everywhere so the skip shapes match (the original U-Net used valid
convs and cropping).

✅ **Checkpoint:** `model_summary` prints the shapes symmetrically. The net overfits 8 scenes to
near-perfect masks. After training, dev mean IoU on the easy config is clearly better than
anything the trivial baseline can do. Object classes typically reach high IoU on clean scenes,
and errors concentrate at boundaries and on small or occluded shapes. Measure it. Write
colour-overlay images (input | true mask | predicted mask | errors highlighted).

### Step 15: Ablations: what do skips and upsampling buy? (optional)

Train two variants for the same budget: (a) **no skip connections** (decoder sees only the
bottleneck), and (b) **bilinear upsampling + conv** instead of transposed conv.

Variant (b) needs a new op, `upsample_bilinear2x` (N, C, H, W) → (N, C, 2H, 2W), with fixed
interpolation weights (use the pixel-centre convention from 06-02's resize). Its backward is the
transpose of the interpolation: each output gradient is scattered back to the (up to 4) input
pixels with the same weights. Gradcheck it, and check the adjoint identity
$\langle \text{up}(x), y\rangle = \langle x, \text{up}^\top(y)\rangle$ as in Step 13.

✅ **Checkpoint:** A table of mean IoU and boundary quality for full / no-skip / bilinear. You'll
probably see that removing skips mainly hurts thin structures and boundaries (blobby masks).
Look closely at the transposed-conv outputs for checkerboard patterns early in training.

## Experiments

Answer these in `NOTES.md`:

1. **Grid size and anchors.** Compare S ∈ {4, 6, 12} (change the number of pooling stages) and
   A ∈ {1, 2, 3}. How do mAP, collision rate and time change?
2. **Loss weights.** Vary $\lambda_{\text{noobj}}$ (0.1, 0.5, 1) and $\lambda_{\text{coord}}$
   (1, 5, 10). What happens to precision vs recall?
3. **mAP at stricter IoU.** Report mAP@0.5 and mAP@0.75. What does the gap say about box
   precision?
4. **Sliding windows vs YOLO.** Compare mAP, time per image and the number of forward passes for
   Steps 5, 6 and 10.
5. **Segmentation → detection.** Turn U-Net's predicted masks into boxes (connected components
   from 06-03 per class, then the bounding box of each) and compute mAP@0.5. How does it compare
   with YOLO-lite, and where does it fail (touching same-class objects)?
6. **Class imbalance in segmentation.** Train with and without class weights in the per-pixel
   CE. What happens to per-class IoU vs pixel accuracy?

## Common pitfalls

- **x/y and row/column confusion** between image arrays (row = y) and box coordinates. Pick one
  convention, write it at the top of `detect`, and test conversions both ways.
- **Grid-unit vs pixel vs normalized coordinates.** Encode in one place, decode in one place,
  and round-trip test (Step 8).
- **Applying NMS across classes** when you meant per class (or vice versa). Know which you
  chose.
- **mAP bugs**: forgetting to sort by score across *all* images, letting one GT match two
  detections, or computing AP per image instead of per class over the dataset.
- **Objectness dominated by negatives.** Most slots are empty; without $\lambda_{\text{noobj}}$
  the network learns "nothing anywhere".
- **Mask resizing with bilinear interpolation.** Class labels must be resized with
  nearest-neighbour (relevant for the Pet stretch).
- **Concat along the wrong axis**, or a decoder/encoder size mismatch by one pixel from odd
  sizes. Keep all sizes divisible by 8.

## Stretch goals

- **Oxford-IIIT Pet segmentation** (`data/oxford_pets/`). Convert images and trimaps once with
  ImageMagick to 64×64 PPM/PGM. Use point sampling for the trimaps so their label values survive.
  Trimap values are 1 = pet, 2 = background, 3 = border/unclassified (check this against your own
  conversion). Treat 3 as "ignore" in the loss, or merge it into pet. Expect much lower IoU than
  on ShapeWorld. Some files may fail to convert; skip and count them. Run this from `data/`:

  ```sh
  mkdir -p oxford_pets/img64 oxford_pets/mask64
  for f in oxford_pets/images/*.jpg; do b=$(basename "$f" .jpg)
    magick "$f" -resize 64x64! "oxford_pets/img64/$b.ppm" || echo "skip $b"
    magick "oxford_pets/annotations/trimaps/$b.png" -filter point -resize 64x64! "oxford_pets/mask64/$b.pgm" || echo "skip $b"
  done
  ```

- **Landmark detection.** Predict the 5 tip coordinates of each star (ShapeWorld knows them) in
  a classification-with-localization setup. Mind the ordering convention.
- **Instance segmentation lite.** Combine YOLO boxes with U-Net masks to separate touching
  objects of the same class.
- **Focal loss** (Lin et al., 2017) for the objectness term instead of $\lambda_{\text{noobj}}$.

## Done when

- [ ] Detection scenes, statistics and collision rate measured.
- [ ] `detect`: box conversions, IoU, NMS, AP/mAP, all with hand-computed tests.
- [ ] Classification with localization trained; mean IoU reported.
- [ ] Sliding-window detector and its convolutional implementation, with numerical equivalence and speedup shown.
- [ ] Anchors from k-means with 1 − IoU distance (generalized `cluster`); average-IoU-vs-k plot.
- [ ] YOLO encode/decode round-trip gives mAP = 1.0; YOLO-lite overfits 8 scenes.
- [ ] YOLO-lite trained; dev mAP@0.5 and error tags on the easy config (hard config optional); test reported once.
- [ ] Weighted/masked loss family (CE, MSE, BCE) gradchecked; `ConvTranspose2d` (adjoint test), axis-1 `concat`, per-pixel CE, all gradchecked.
- [ ] U-Net-lite trained; pixel accuracy, per-class IoU, mean IoU against the trivial baseline; overlay images.
- [ ] (optional) Ablation table (no skips, bilinear upsampling with a gradchecked `upsample_bilinear2x`).
- [ ] **Promote to `core/`:** `detect` (box formats, IoU, NMS, AP/mAP, YOLO encode/decode), `conv::ConvTranspose2d` (and `upsample_bilinear2x` if you did Step 15), `nn` weighted loss family and per-pixel softmax-CE, `cluster` with pluggable distance, `plot` box and mask overlays, segmentation metrics in `metrics`. 09-02 reuses `detect`.

## Self-check quiz

**Before you start**

1. Compute the IoU of boxes $(x_1, y_1, x_2, y_2) = (0, 0, 4, 4)$ and $(2, 2, 6, 6)$.
   <details><summary>Answer</summary>

   Intersection is the 2×2 square, area 4. Union $= 16 + 16 - 4 = 28$. IoU $= 4/28 \approx 0.14$.
   </details>

2. What is the area under a precision–recall curve measuring, in words, and why is a single precision or recall number not enough for a detector?
   <details><summary>Answer</summary>

   It averages precision over all recall levels as the score threshold sweeps from strict to lenient. A single threshold gives one (P, R) point, and detectors are compared across thresholds because the operating point is chosen later.
   </details>

3. What does 06-03's `generate_scene` give you that real detection datasets make expensive?
   <details><summary>Answer</summary>

   Unlimited, perfectly labelled scenes (visible-pixel boxes, class and instance masks) from a seed, with difficulty knobs (clutter, occlusion, size) you can change one at a time, and fresh dev/test sets for free.
   </details>

**After you finish**

1. Estimate the YOLO-lite head's output size for S = 6, A = 3, C = 4, and the parameters of its 1×1 conv from 128 channels.
   <details><summary>Answer</summary>

   $A(5 + C) = 27$ channels on a 6×6 grid: 972 numbers per image. The 1×1 conv has $128 \times 27 + 27 = 3{,}483$ parameters.
   </details>

2. Why does the encoding use $\sigma(t_x)$ for the centre but $p_w e^{t_w}$ for the width?
   <details><summary>Answer</summary>

   The sigmoid keeps the predicted centre inside the owning cell (offset in [0, 1)), which stabilizes early training. The exponential keeps widths positive and makes the prediction a multiplicative correction of the anchor, so a size error of 2× costs the same for small and large boxes.
   </details>

3. Predict what your detector learns if you set $\lambda_{\text{noobj}} = 1$ and there are 108 slots (6×6×3) for about 3 objects per scene.
   <details><summary>Answer</summary>

   About 97% of objectness terms say "empty", so the cheapest early solution is low objectness everywhere: recall collapses and mAP stays low for a long time. Down-weighting negatives (or focal loss) rebalances the gradient.
   </details>

4. Why does NMS run per class, and what goes wrong if two objects of different classes overlap heavily and you run it across classes?
   <details><summary>Answer</summary>

   Overlapping boxes of *different* classes usually describe different objects. Class-agnostic NMS would suppress the lower-scoring one, losing a true detection (e.g. a triangle partly occluded by a circle).
   </details>

5. Why does the round-trip test (encode targets → "perfect" output → decode → mAP) give exactly 1.0 except for collisions, and why is it worth running before any training?
   <details><summary>Answer</summary>

   Encoding and decoding are inverses for every object that owns its own (cell, anchor) slot, so every GT is recovered with IoU 1 and score ≈ 1. Any coordinate, row/column or anchor-indexing bug shows up immediately, without waiting for a training run that would fail for unclear reasons.
   </details>

6. Estimate the output size of `ConvTranspose2d` with f = 2, s = 2, p = 0 on an 8×8 input, and of f = 3, s = 2, p = 1 on the same input. Which one gives checkerboard artefacts?
   <details><summary>Answer</summary>

   $(8 - 1)\cdot 2 + 2 = 16$ and $(8 - 1)\cdot 2 - 2 + 3 = 15$. The f = 3, s = 2 version has uneven overlap (some outputs get one contribution, some two or four), which produces checkerboards; f = s = 2 tiles without overlap.
   </details>

7. The "everything is background" predictor scores 85% pixel accuracy. What are its per-class IoUs and mean IoU over 5 classes (background + 4 shapes)?
   <details><summary>Answer</summary>

   Background IoU is 0.85 (all background pixels hit, plus all object pixels as false positives), each shape's IoU is 0, so mean IoU is 0.17. That is why mean IoU, not pixel accuracy, is the headline metric.
   </details>

## Further reading

- Andrew Ng, *Convolutional Neural Networks* (DeepLearning.AI), Week 3: "Object Localization", "Landmark Detection", "Object Detection", "Convolutional Implementation of Sliding Windows", "Bounding Box Predictions", "Intersection Over Union", "Non-max Suppression", "Anchor Boxes", "YOLO Algorithm", "Region Proposals (Optional)", "Semantic Segmentation with U-Net", "Transpose Convolutions", "U-Net Architecture Intuition", "U-Net Architecture".
- Pierre Sermanet et al., "OverFeat: Integrated Recognition, Localization and Detection using Convolutional Networks" (ICLR 2014), arXiv:1312.6229.
- Joseph Redmon, Santosh Divvala, Ross Girshick, Ali Farhadi, "You Only Look Once: Unified, Real-Time Object Detection" (CVPR 2016), arXiv:1506.02640.
- Joseph Redmon, Ali Farhadi, "YOLO9000: Better, Faster, Stronger" (CVPR 2017), arXiv:1612.08242. Anchors from k-means with IoU distance, and the box parameterization used here.
- Ross Girshick et al., "Rich feature hierarchies for accurate object detection and semantic segmentation" (CVPR 2014), arXiv:1311.2524. Ross Girshick, "Fast R-CNN" (ICCV 2015), arXiv:1504.08083. Shaoqing Ren et al., "Faster R-CNN" (NeurIPS 2015), arXiv:1506.01497.
- Mark Everingham et al., "The PASCAL Visual Object Classes (VOC) Challenge" (IJCV, 2010). The AP evaluation protocol.
- Olaf Ronneberger, Philipp Fischer, Thomas Brox, "U-Net: Convolutional Networks for Biomedical Image Segmentation" (MICCAI 2015), arXiv:1505.04597.
- Jonathan Long, Evan Shelhamer, Trevor Darrell, "Fully Convolutional Networks for Semantic Segmentation" (CVPR 2015), arXiv:1411.4038.
- Augustus Odena, Vincent Dumoulin, Chris Olah, "Deconvolution and Checkerboard Artifacts" (Distill, 2016), <https://distill.pub/2016/deconv-checkerboard/>
- Tsung-Yi Lin et al., "Focal Loss for Dense Object Detection" (ICCV 2017), arXiv:1708.02002.
