# 07-02: ResNet & Transfer Learning

> LeNet has two conv layers. Modern networks have dozens, and simply stacking more layers
> makes them *harder to train*, not just slower. In this project you move to CIFAR-10 (32×32
> colour images of 10 object classes), build a small VGG-style baseline, then **residual
> networks** (ResNet-8/14/20). You reproduce the **degradation problem** that motivated
> them, at CPU scale, and watch skip connections fix it. You also look at 1×1 convolutions,
> Inception's bottleneck and MobileNet's depthwise-separable convolutions with real FLOP
> counts. Then you reuse your CIFAR-10 network as a **pretrained backbone** for a small
> CIFAR-100 task, with frozen features cached to disk. Budget for overnight runs.

**Syllabus coverage:** DL4 module 2 (classic networks, ResNets, 1×1 convolutions, Inception, MobileNet, data augmentation, transfer learning) · **Prerequisites:** 07-01 (`conv`, `BatchNorm2d`), 06-02 (`augment`, parameter freezing), 05-02/05-03 (`optim` schedules, `serialize`, `hparam`), 04-01 (`cifar` loader) · **Dataset:** CIFAR-10 and CIFAR-100 binary (`data/cifar-10-batches-bin/`, `data/cifar-100-binary/`) · **New in core/:** residual blocks and `GlobalAvgPool` in `conv`, depthwise conv, FLOP/param counter, random crop with padding + horizontal flip in `augment`, CIFAR-100 support in `cifar`, feature caching · **Estimated time:** 2–3 weeks (much of it waiting on overnight runs) · **Core path:** ~26 h plus 1–2 overnight runs (all steps except 4, 10); full: ~35 h

## What you will learn

- The classic architecture progression (LeNet-5 → AlexNet → VGG) and the design patterns it
  established.
- **Residual blocks** (identity and projection shortcuts), why they make deep networks
  trainable, and the **degradation problem**.
- **1×1 convolutions** (network-in-network), Inception's **bottleneck** cost trick, and
  **depthwise-separable** convolutions (MobileNet v1/v2).
- How to count **parameters and multiply-adds** per layer, and how to predict and measure
  training time.
- **Data augmentation** for natural images (random crop with padding, horizontal flips) and
  per-channel normalization.
- **Transfer learning** with a backbone you trained yourself: training from scratch vs a frozen
  backbone with a new head (with cached features) vs fine-tuning the last stage.
- Long-run engineering: checkpoint/resume, logging, learning-rate schedules, and experimenting
  on subsets.

## Background

### Classic networks

- **LeNet-5** (1998): conv-pool-conv-pool-FC-FC, about 60k parameters. You built it in 07-01.
- **AlexNet** (Krizhevsky, Sutskever, Hinton, 2012): about 60M parameters, ReLU, trained on
  two GPUs. It convinced the computer-vision community that deep learning works.
- **VGG-16** (Simonyan & Zisserman, 2014): only 3×3 same convs (stride 1) and 2×2 max-pools,
  with channels doubling as resolution halves (64 → 128 → 256 → 512). About 138M parameters.
  Its uniformity is what you'll copy.

### Residual networks

A **residual block** adds the block's input to its output before the final activation:

$$a^{[l+2]} = g\big(z^{[l+2]} + a^{[l]}\big).$$

The two-conv "basic block" used for CIFAR is conv3×3 → BN → ReLU → conv3×3 → BN → (+ shortcut)
→ ReLU. When the shapes differ (stride 2, more channels), the shortcut must change shape too.
Either use a **projection** (1×1 conv with stride 2 + BN, "option B" in the paper), or an
**identity with zero-padded channels and subsampling** ("option A", which He et al. used on
CIFAR).

**Why it works.** If weight decay pushes $W^{[l+2]}, b^{[l+2]}$ toward 0, then
$a^{[l+2]} = g(a^{[l]}) = a^{[l]}$ (ReLU applied to non-negative activations). So the
**identity is easy to learn**, and adding a block can hardly hurt. In a plain network, even
learning the identity through two layers is hard. Also, the backward pass gets a direct
path: $\partial a^{[l+2]}/\partial a^{[l]}$ contains an identity term, so gradients reach early
layers without being multiplied through every layer.

**Degradation problem (He et al., 2016).** In theory, deeper plain networks can represent
everything shallower ones can (extra layers can be identities). In practice, past some depth
their **training** error goes *up*. This is not overfitting, because the training error itself
is worse. It's an optimization difficulty. In the paper's CIFAR-10 experiments, with BatchNorm,
plain-20 still trained fine and the degradation was clear at 32, 44 and 56 layers. Keep that in
mind when you design your experiment.

**CIFAR ResNets** have depth $6n + 2$: a 3×3 conv with 16 channels, then three **stages** of
$n$ basic blocks with 16, 32, 64 channels at 32×32, 16×16, 8×8 (stride 2 at the first block of
stages 2 and 3), then **global average pooling** (each channel's mean over H×W → a 64-vector),
then FC → 10. $n = 1, 2, 3$ gives ResNet-8, -14, -20. ResNet-20 has about **0.27M**
parameters and about **41M** multiply-adds per 32×32 forward pass.

**Exercise (derive):** Count ResNet-20's parameters with projection shortcuts (ignore BN's
small contribution first, then add it). Then estimate its multiply-adds per image layer by layer
(a conv layer costs $H_{\text{out}} W_{\text{out}} \cdot C_{\text{out}} \cdot C_{\text{in}} f^2$).

<details><summary>Check your derivation</summary>

Stem 3→16: 432. Stage 1: 6 convs of 16→16: 6 × 2,304 = 13,824. Stage 2: 16→32 (4,608) + 5 ×
32→32 (46,080) + projection 16→32 (512). Stage 3: 32→64 (18,432) + 5 × 64→64 (184,320) +
projection 32→64 (2,048). FC 64→10: 650. Sum 270,906, plus 1,568 BN parameters ($2C$ per
BN, 21 BNs including the two on the projections): 272,474 ≈ **0.27M**. Multiply-adds: each
stage costs about the same (halving H and W, doubling C cancels out). Stage 1 is 6 convs at
$1024 \cdot 16 \cdot 144 \approx 2.36$M each ≈ 14.2M, plus 0.44M for the 3-channel stem.
Stages 2 and 3 are ≈ 13.1M each (their first, stride-2 conv costs half, and the projection
adds 0.13M). Total ≈ 40.8M ≈ **41M**.
</details>

### 1×1 convolutions, Inception, MobileNet

A **1×1 convolution** is a fully connected layer applied to every pixel's channel vector. It
mixes channels and changes their count cheaply (network-in-network). **Inception** modules run
1×1, 3×3, 5×5 convs and a pooling branch in parallel and concatenate the results. They're
affordable thanks to **bottlenecks**. The course's example maps $28\times28\times192$ to
$28\times28\times32$ with a 5×5 conv: about 120M multiplications. Putting a 1×1 conv down to 16
channels first costs about 2.4M + 10.0M ≈ 12.4M.

**Depthwise-separable convolution** (MobileNet v1) splits a conv into a **depthwise** step
($f \times f$ filter per input channel, no channel mixing) and a **pointwise** 1×1 conv.

**Exercise (derive):** Show that the cost ratio (separable / normal) is
$\frac{1}{n_C'} + \frac{1}{f^2}$. Check it on the course's example: a $6\times6\times3$ input,
3×3 filters, 5 output channels, valid padding.

<details><summary>Check your derivation</summary>

Normal: $n_{\text{out}}^2 \cdot n_C' \cdot f^2 n_C$. Depthwise: $n_{\text{out}}^2 \cdot f^2 n_C$.
Pointwise: $n_{\text{out}}^2 \cdot n_C n_C'$. Ratio:
$(f^2 n_C + n_C n_C')/(n_C' f^2 n_C) = 1/n_C' + 1/f^2$. Example: normal $16 \cdot 5 \cdot 27 = 2160$,
depthwise $16 \cdot 27 = 432$, pointwise $16 \cdot 15 = 240$, total 672 ≈ 0.31 × 2160.
</details>

**MobileNet v2** uses an **inverted-residual bottleneck**: 1×1 *expansion* (e.g. ×6 channels) →
depthwise 3×3 → 1×1 *projection* back down (no ReLU after it, a "linear bottleneck"), with a
residual connection when shapes match.

### Transfer learning (recap from 06-02, now with a CNN)

With little target data, freeze the backbone and train a new softmax head. Since the frozen part
is a fixed function, you can **precompute its outputs for every image once and save them to
disk**, then train the head on the cached features in seconds. That's the course's trick. With
more data, unfreeze the last stage (or everything) and fine-tune with a smaller learning rate.
The more data you have, the more layers you can afford to retrain.

## The data

**CIFAR-10** (`data/cifar-10-batches-bin/`): `data_batch_1.bin` … `data_batch_5.bin` (50k
train) and `test_batch.bin` (10k). Record = 1 label byte + 3,072 pixel bytes (1,024 R, then
1,024 G, then 1,024 B, row-major 32×32). That's already CHW order. Classes: airplane,
automobile, bird, cat, deer, dog, frog, horse, ship, truck. Your 04-01 `cifar` loader reads it.

**Splits:** 45k train / 5k dev (fixed seed, saved indices), and test (10k) once per final
model. For fast iteration, also save a fixed **10k subset** of train.

**Normalization:** per-channel mean and std computed on the 45k training images only, applied
to all splits. You should get means of roughly (0.49, 0.48, 0.45) and stds around 0.25 on the
[0, 1] scale.

**CIFAR-100** (`data/cifar-100-binary/`): `train.bin` (50k), `test.bin` (10k). Record = 1
coarse label byte + 1 fine label byte + 3,072 pixel bytes. Read class names from
`fine_label_names.txt` in the same folder. 500 train / 100 test images per fine class. For the
transfer task, pick **10 fine classes that are not CIFAR-10 categories** (e.g. apple, clock,
keyboard, lamp, maple_tree, mushroom, orange, rose, sunflower, telephone; check the exact names
in the file), take **100 training images per class** (1,000 total) plus 50 dev images per class
from the rest of their training images, and use their 100 test images per class (1,000) as test.

## Step-by-step

### Step 1: Data, statistics, normalization

Extend `cifar` for CIFAR-100 records. Write the 45k/5k split and the 10k subset indices.
Compute per-channel statistics. Render a 10×10 grid (10 examples per class) of CIFAR-10 and of
your 10 chosen CIFAR-100 classes.

✅ **Checkpoint:** The grids show recognizable classes with correct colours (if colours look
wrong, you mixed up the channel planes). The class counts in the 45k split are about 4,500 each.
The per-channel means match the values above approximately.

### Step 2: CIFAR augmentation

Add to `augment`: `random_crop(img, size=32, pad=4)` (zero-pad to 40×40, crop a random 32×32)
and `hflip` with p = 0.5 (it was already in 06-02's library; now it's appropriate). Apply them
on the fly in the training `DataLoader` only.

✅ **Checkpoint:** A grid of one image under 16 augmentations: shifted by up to ±4 px with black
borders, sometimes mirrored. Tests: crop with pad 0 is the identity, and every crop has the
right size. Time the data pipeline alone for one epoch. It must be a small fraction of the
epoch time; if not, optimize it or prefetch on one thread.

### Step 3: Parameter and FLOP counter

Write `model_summary(model, input_shape)`. It runs one forward pass on a dummy input and, per
layer, records the output shape, parameter count and multiply-adds (conv:
$H_o W_o C_o C_i f^2 / \text{groups}$, linear: in × out), then prints a table and totals.

✅ **Checkpoint:** On 07-01's LeNet it reports 61,706 parameters and about 0.42M multiply-adds.
Using your measured throughput from 07-01, it also prints a predicted lower bound on epoch time.
Compare its counting conventions (BN and pooling cost 0 multiply-adds; BN has $2C$ parameters,
running stats are buffers) with `checks/07-02_param_flop_counts.txt` (format in checks/README.md).

### Step 4: Small VGG-style baseline (optional)

Three stages of [conv3×3 → BN → ReLU] × 2 followed by 2×2 max-pool, with widths 32-64-128, then
global average pool (or flatten) → FC 10. Use 16-32-64 to iterate faster. Train with SGD +
momentum 0.9, weight decay about 5e-4, a learning rate around 0.05–0.1 in the papers'
momentum convention (with your course-form momentum, multiply by 10; see the note in Step 9)
with cosine or step decay, batch 128. First without, then with augmentation.

✅ **Checkpoint:** First overfit 128 images to ~100% training accuracy. On the 10k subset, a few
epochs should show learning. On the full 45k, the 32-64-128 version typically reaches roughly
**75–82%** dev accuracy within 15–30 epochs (more with augmentation and longer training).
Report the measured epoch time next to your prediction from Step 3.

### Step 5: 1×1 convolutions and `GlobalAvgPool`

A 1×1 conv needs no `im2col` (cols = input viewed as $C \times HW$). Add that fast path.
Add `GlobalAvgPool` (N, C, H, W) → (N, C) with its backward ($dY/(HW)$ broadcast).

✅ **Checkpoint:** The 1×1 conv equals applying a `Linear` layer to each pixel's channel vector
(test numerically). The fast path matches the general path. `GlobalAvgPool` passes gradcheck;
compare with Part 1 of `checks/07-02_gap_depthwise_conv.txt`.

### Step 6: The residual block

Implement `BasicBlock(c_in, c_out, stride, shortcut)` with identity and projection shortcuts
(and option A if you like). The addition is just your autograd `add`. Make sure the gradient
flows into both branches.

✅ **Checkpoint:** Gradcheck a block at tiny shape (N = 2, C = 4, 6×6), both stride 1 identity
and stride 2 projection, in train-mode BN. A test: with the second BN's $\gamma$ set to 0, the
block computes exactly ReLU(shortcut(x)) (with that BN's $\beta$ at its initial 0). (Initializing that $\gamma$ to 0 is a known trick that
makes each block start as the identity. Try it in Step 9.) Compare with
`checks/07-02_basic_block_identity.txt` and `checks/07-02_basic_block_projection.txt`.

### Step 7: ResNet-{8,14,20} and their plain twins

Write `make_resnet(n, widths, residual = true)` producing depth $6n+2$. The plain version is the
same network with the shortcuts removed. Print summaries.

✅ **Checkpoint:** ResNet-20 with projection shortcuts has about **0.27M** parameters and about
**41M** multiply-adds per image, matching your derivation. Your Step-3 prediction for a full
45k epoch is probably several minutes. A realistic measured epoch time with a hand-written
`im2col` engine on this CPU is **several minutes to ~15 minutes**. Measure it, and decide your
epoch budget from it. The exact counts are in `checks/07-02_param_flop_counts.txt`.

### Step 8: The degradation experiment (at CPU scale)

Design the experiment so it can show the effect. Depths ≤ 20 with BN may show little
degradation (see the Background). Use **narrow widths (8-16-32)** on the **10k subset**, and go
deeper: plain and residual versions at depths 8, 20, 32 and 44 ($n$ = 1, 3, 5, 7). Use the same
optimizer, schedule and epoch budget for all (e.g. 15 epochs), no augmentation (you want to see
optimization, not generalization), and log **training** loss and error every epoch. Run the
eight trainings in parallel or overnight with `hparam`.

✅ **Checkpoint:** `out/degradation.ppm` has two panels (plain, residual) with training-error
curves per depth. Hypothesis to test: in the plain panel, deeper nets end with **higher training
error** past some depth, and in the residual panel, deeper is equal or better. Report what you
actually got. If plain nets don't degrade at your depths, push deeper or remove BN from the plain
nets (which makes them much harder to optimize), and say which you did.

### Step 9: Full ResNet-20 run (overnight)

Train ResNet-20 on the full 45k with augmentation: SGD momentum 0.9, weight decay 1e-4 to 5e-4,
batch 128, learning rate 0.1 with a short warm-up and cosine decay, 20–30 epochs. Checkpoint
every epoch (model + optimizer state + epoch + RNG; if your 05-03 `serialize` doesn't store
optimizer state yet, add it) and support `--resume`.

**Momentum convention.** The learning rates above (0.1 here, 0.05–0.1 in Step 4) are the
papers' values, which assume PyTorch/Caffe-style momentum $v \leftarrow \beta v + g$. Your
`optim` uses the course form $v \leftarrow \beta v + (1-\beta) g$ (05-02), whose steps are
$1-\beta = 0.1$ times smaller for the same α. So use a **peak α ≈ 1.0** with the course form
(or add a "PyTorch-style" flag to your momentum optimizer and keep 0.1). Apply weight decay as
L2 in the gradient (05-02's `weight_decay`, not the decoupled flag) so that λ keeps the papers'
meaning.

✅ **Checkpoint:** Kill the run mid-epoch, resume, and confirm the loss curve continues
smoothly. With a 20–30-epoch CPU budget, ResNet-20 with augmentation typically reaches roughly
**80–88%** dev accuracy. Much longer schedules (as in the paper) get to about 90%. Evaluate the
final model on test once, and compare with Step 4's VGG at a similar compute budget (if you
did Step 4; the 32-64-128 VGG-ish costs about 39M multiply-adds, almost the same as ResNet-20).

### Step 10: Inception bottleneck and depthwise-separable convolutions (optional)

Compute (with `model_summary`) the course's Inception bottleneck example (120M vs 12.4M).
Implement **depthwise conv** (`groups = C`): run each channel through its own $f\times f$
filter. Store the weight as `[C, 1, f, f]` (the general `[C_out, C_in/groups, f, f]` layout with
`groups = C`). Use per-channel `im2col` + a small matmul, or direct loops. Build a separable block
(depthwise 3×3 → BN → ReLU → pointwise 1×1 → BN → ReLU) and a MobileNet-v2-style inverted
residual block.

✅ **Checkpoint:** Depthwise conv passes gradcheck and matches a naive implementation (compare
with Part 2 of `checks/07-02_gap_depthwise_conv.txt`). Replace
ResNet-20's 3×3 convs by separable ones: parameters and multiply-adds drop by roughly the ratio
you derived. Measure the *time*, though. With your engine, depthwise convs are memory-bound and
the time saving is usually much smaller than the FLOP saving. Explain why. Train both on the
10k subset for the same number of epochs and compare accuracy.

### Step 11: The CIFAR-100 transfer task

Prepare the 10-class, 100-images-per-class task from The data section. Fix the dev and test
sets.

✅ **Checkpoint:** 1,000 train / 500 dev / 1,000 test images, 10 balanced classes, a grid image.
No class of the 10 is a CIFAR-10 class.

### Step 12: Three transfer strategies

Using your best CIFAR-10 ResNet (Step 9) as the backbone:

- **(a) From scratch:** a ResNet-8 or -14 trained on the 1,000 images, with augmentation.
- **(b) Frozen backbone + new softmax head.** Run the backbone up to global average pooling on
  every image once, **save the 64-d features to a binary file**, and train logistic regression
  / a softmax layer on the cached features (seconds per run). Because features are cached, no
  augmentation is possible. Optionally cache features of a few augmented copies.
- **(c) Fine-tune the last stage:** unfreeze stage 3 + new head, freeze the rest, smaller
  learning rate, with augmentation.

✅ **Checkpoint:** A results table (dev accuracy, training time) for (a), (b), (c). Hypothesis: (b)
and (c) beat (a) by a clear margin with only 100 images per class, and (c) ≥ (b) if you tune it
carefully. Report what you measured, then test the best one once. Plot dev accuracy vs images
per class (20, 50, 100, all 500) for (a) and (b) to see the gap close.

## Experiments

Answer these in `NOTES.md`:

1. **Augmentation.** Same ResNet-14, same epochs, with and without augmentation. Compare
   training/dev curves. Which gap (bias or variance, in 06-01's terms) did augmentation
   shrink?
2. **Degradation.** Interpret Step 8. Do residual connections help mostly the speed of training
   or the final training error? Look at the gradient norm of the first conv layer during
   training for plain vs residual (log it).
3. **Identity vs projection shortcuts** (option A vs B) on ResNet-14 / 10k subset: parameters,
   time, accuracy.
4. **FLOPs vs wall-clock.** For VGG-ish, ResNet-20 and the separable variant, plot measured epoch
   time against multiply-adds. Which models sit off the line, and why?
5. **Transfer.** Which CIFAR-100 classes benefit most from the CIFAR-10 backbone? Do classes
   visually similar to CIFAR-10 classes gain more?
6. **Width vs depth at fixed compute.** ResNet-8 at widths 32-64-128 vs ResNet-20 at 16-32-64
   (similar multiply-adds). Which wins on your budget?

## Common pitfalls

- **Normalization statistics from the whole dataset** (including dev/test). Compute them on
  train only.
- **Augmenting the dev/test data.** Augment in the training loader only.
- **Shortcut shape mismatches.** Stride and channel changes happen in the first block of a
  stage. Print shapes in a debug build.
- **BatchNorm in eval mode during fine-tuning**, or not, without thinking about it. Freezing a
  backbone should also freeze its BN running statistics (eval mode for those layers). Since
  `train()` recurses into sub-modules (05-01 Step 10), a plain `model.train()` would switch the
  frozen backbone's BN back to train mode; use the `frozen` flag on sub-modules that `train()`
  respects, and test that the backbone's running statistics are bit-identical after an epoch.
- **Weight decay on BN parameters and biases.** It's common to exclude them. Either way is
  fine, but be consistent across your comparisons.
- **Losing a night's run.** Checkpoint every epoch, write logs incrementally, and test
  `--resume` before the first long run.
- **Comparing models trained for different numbers of epochs** and attributing the difference
  to the architecture.
- **Thermal throttling.** If epoch times creep up during a run, the laptop is hot. Note it
  when comparing times.

## Stretch goals

- **ResNet-32/44 on the full dataset** (a few nights). Does accuracy keep improving with depth?
- **Pre-activation ResNet** (He et al., "Identity Mappings in Deep Residual Networks"):
  BN → ReLU → conv ordering. Compare with Step 8's deepest residual net.
- **Squeeze-and-excitation** channel attention in the residual block.
- **Mixed approach to transfer:** fine-tune all layers with layer-wise learning rates (smaller
  for earlier layers).
- **Test-time augmentation:** average predictions over the original and the flipped image. Is
  the gain worth twice the inference cost?

## Done when

- [ ] CIFAR-10/100 loading, splits, per-channel normalization, grids.
- [ ] Random crop + flip augmentation in the training loader; data pipeline timed.
- [ ] `model_summary` with params, multiply-adds and predicted epoch time; LeNet and ResNet-20 numbers check out.
- [ ] (optional) VGG-ish baseline trained with measured epoch time and dev accuracy.
- [ ] `GlobalAvgPool`, 1×1 fast path, `BasicBlock` (identity + projection), all gradchecked.
- [ ] Degradation experiment with plain vs residual training-error curves.
- [ ] Full ResNet-20 run with augmentation, checkpoint/resume tested, test accuracy reported once.
- [ ] (optional) Depthwise conv implemented and gradchecked; separable variant compared on params, FLOPs, time and accuracy.
- [ ] CIFAR-100 transfer task: scratch vs frozen+cached features vs fine-tune, with a table and a data-size plot.
- [ ] **Promote to `core/`:** `conv` (`BasicBlock`, `GlobalAvgPool`, 1×1 fast path, depthwise conv), `model_summary`, `augment::random_crop`, CIFAR-100 in `cifar`, optimizer-state checkpointing in `serialize`, feature caching helper (tensor ↔ binary file).

## Self-check quiz

**Before you start**

1. How many parameters and multiply-adds does a 3×3 conv from 16 to 32 channels have (no bias), and how many multiply-adds at a 16×16 output?
   <details><summary>Answer</summary>

   $16 \cdot 32 \cdot 9 = 4{,}608$ parameters, and $256 \cdot 4{,}608 \approx 1.18$M multiply-adds at 16×16 output.
   </details>

2. What does BatchNorm do differently in train and eval mode, and why does that matter for a frozen backbone?
   <details><summary>Answer</summary>

   Train mode normalizes with the current batch's statistics and updates the running averages; eval mode uses the stored running statistics. A frozen backbone left in train mode keeps changing its running stats (and its outputs depend on the batch), so it isn't really frozen.
   </details>

3. In 06-01's terms, which gap does data augmentation mainly target, and which does it tend to *increase* slightly?
   <details><summary>Answer</summary>

   It targets variance (train–dev gap) by making the training distribution richer. Training error usually rises a little, because the augmented training set is harder to fit.
   </details>

**After you finish**

1. Estimate ResNet-32's parameter count and multiply-adds at widths 16-32-64, using what you know about ResNet-20.
   <details><summary>Answer</summary>

   Each extra block per stage adds two convs: 2×2,304, 2×9,216 and 2×36,864 parameters, about 97k per $n$, and about 2×2.36M = 4.7M multiply-adds per stage, about 14M per $n$. From $n = 3$ to $n = 5$: roughly 0.47M parameters and 69M multiply-adds.
   </details>

2. Why is the degradation problem not overfitting, and which curve in your Step-8 plot proves it?
   <details><summary>Answer</summary>

   Overfitting means low training error and high dev error. Degradation shows up as *higher training error* for the deeper plain network, so the training-error curves (not dev curves) are the evidence: the optimizer fails to find a solution the shallower net's architecture already contains.
   </details>

3. Predict what happens to the residual network's behaviour at initialization if you set the last BN's $\gamma$ to 0 in every block.
   <details><summary>Answer</summary>

   Every block outputs ReLU(shortcut(x)), so the network starts as (nearly) a shallow stem + projections + head, and the gradient flows straight through the shortcuts. Deep residual nets then train as easily as shallow ones at first and "grow" their blocks as $\gamma$ moves away from 0.
   </details>

4. The separable ResNet-20 has about 6× fewer multiply-adds, yet its epoch time drops much less. Why?
   <details><summary>Answer</summary>

   Depthwise convs do only $f^2$ multiply-adds per loaded input value, so they are limited by memory traffic, not arithmetic, and they can't use your blocked `gemm` efficiently. Fixed per-layer overheads (BN, ReLU, im2col copies, autograd bookkeeping) also don't shrink with FLOPs.
   </details>

5. Why can you cache backbone features for strategy (b) but not for (c), and what do you lose by caching?
   <details><summary>Answer</summary>

   In (b) the backbone is a fixed function, so its output per image never changes; in (c) stage 3's weights change every step, so its features must be recomputed. Caching rules out on-the-fly augmentation, unless you cache several augmented copies.
   </details>

6. Why compute the per-channel normalization statistics on the 45k training images only?
   <details><summary>Answer</summary>

   Anything computed from dev or test leaks information about them into the model's preprocessing. The effect is tiny for means and stds, but the habit matters, and it is the same rule as "fit the scaler on train" from 01-02.
   </details>

7. With 100 images per class, the frozen-feature softmax head has 650 parameters while ResNet-8 from scratch has about 78k. Which do you expect to win, and when does the answer change?
   <details><summary>Answer</summary>

   The frozen head usually wins at 100 per class: it fits a few hundred parameters on features learned from 45k images, while scratch training overfits 1,000 images. As images per class grow toward 500, scratch (and fine-tuning) catch up because the target data alone becomes enough to learn useful features.
   </details>

## Further reading

- Andrew Ng, *Convolutional Neural Networks* (DeepLearning.AI), Week 2: "Classic Networks", "ResNets", "Why ResNets Work?", "Networks in Networks and 1x1 Convolutions", "Inception Network Motivation", "Inception Network", "MobileNet", "MobileNet Architecture", "Transfer Learning", "Data Augmentation", "State of Computer Vision".
- Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun, "Deep Residual Learning for Image Recognition" (CVPR 2016), arXiv:1512.03385. Section 4.2 covers the CIFAR-10 experiments you scale down.
- Kaiming He et al., "Identity Mappings in Deep Residual Networks" (ECCV 2016), arXiv:1603.05027.
- Alex Krizhevsky, Ilya Sutskever, Geoffrey Hinton, "ImageNet Classification with Deep Convolutional Neural Networks" (NeurIPS 2012).
- Karen Simonyan, Andrew Zisserman, "Very Deep Convolutional Networks for Large-Scale Image Recognition" (2014), arXiv:1409.1556.
- Min Lin, Qiang Chen, Shuicheng Yan, "Network In Network" (2013), arXiv:1312.4400.
- Christian Szegedy et al., "Going Deeper with Convolutions" (CVPR 2015), arXiv:1409.4842.
- Andrew Howard et al., "MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications" (2017), arXiv:1704.04861. Mark Sandler et al., "MobileNetV2: Inverted Residuals and Linear Bottlenecks" (CVPR 2018), arXiv:1801.04381.
- Alex Krizhevsky, "Learning Multiple Layers of Features from Tiny Images" (tech report, 2009). The CIFAR-10/100 datasets.
