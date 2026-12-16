# 07-04: Face Verification & Neural Style Transfer

> Two projects that use a CNN differently from classification. In **Part A** the network
> doesn't output classes at all. It outputs an **embedding**, a point on a 64-d sphere, trained
> with the **triplet loss** so that photos of the same person land close together. That lets
> you verify and recognize people the network has **never seen**, from a single photo
> (one-shot learning). You test it on held-out identities of the AT&T faces and compare it with
> your eigenfaces from 03-03. In **Part B** you look inside your CIFAR network from 07-02 to see
> what its units respond to, and then use it as a frozen feature extractor for **neural style
> transfer**, optimizing the *pixels* of an image by gradient descent. Expect results well below
> the famous VGG-19 examples. Understanding why is part of the project.

**Syllabus coverage:** DL4 module 4 (face verification vs recognition, one-shot learning, Siamese networks, triplet loss, verification as binary classification, what deep ConvNets learn, content and style cost functions) · **Prerequisites:** 07-01 (`conv`), 07-02 (trained CIFAR-10 ResNet, `model_summary`, `serialize`), 03-03 (`eig`, eigenfaces), 06-01 (`metrics` ROC/AUC), 06-02 (`augment`) · **Dataset:** AT&T faces (`data/att_faces/`), CIFAR-10 (`data/cifar-10-batches-bin/`), your own photos + a public-domain painting (converted to PPM) · **New in core/:** L2-normalize op, triplet loss, P×K batch sampler, pairwise-distance matrix, Gram matrix op, input-gradient optimization helper, receptive-field calculator · **Estimated time:** 1.5–2 weeks of evenings · **Core path:** ~18 h (all steps except 9, 15); full: ~23 h

## What you will learn

- **Verification** (1:1, "is this person who they claim to be?") vs **recognition** (1:K,
  "who is this, if anyone?"), and the **one-shot learning** problem.
- **Siamese networks** and **learning a similarity function** $d(x_1, x_2)$ instead of a
  classifier.
- The **triplet loss**, its margin, why **triplet selection** matters, and how to mine
  semi-hard triplets within a mini-batch.
- Verification framed as **binary classification** on pairs of embeddings.
- Evaluating **on unseen identities**: ROC curves, AUC, threshold choice on a validation split,
  one-shot recognition accuracy.
- **What CNN units learn** (Zeiler & Fergus-style visualizations) and receptive fields.
- **Neural style transfer**: content cost, Gram-matrix style cost, and optimizing an image
  (gradients with respect to the input).

## Background

### Verification, recognition, one-shot learning

A recognition system for a building with 100 employees must work after seeing **one photo per
person**, and must handle new employees without retraining. A softmax classifier with 100
outputs fails on both counts. Instead, learn a **similarity function**:

$$d(x^{(1)}, x^{(2)}) = \big\| f(x^{(1)}) - f(x^{(2)}) \big\|_2^2,$$

where $f$ is a CNN encoder. Then: verification = "is $d \le \tau$?", and recognition = "find the
database entry with the smallest $d$; if it's $\le \tau$, that's the person, else unknown".
Running the **same** encoder (shared weights) on both inputs is a **Siamese network** (Taigman
et al., DeepFace, 2014). Recognition is much harder than verification: with K people, a
verifier that's 99% accurate per pair makes many more mistakes over K comparisons.

### Triplet loss

Take an **anchor** A, a **positive** P (same person) and a **negative** N (different person).
You want $\|f(A) - f(P)\|^2 + \alpha \le \|f(A) - f(N)\|^2$ with a margin $\alpha > 0$. The margin
prevents the trivial solution $f \equiv 0$ and pushes the pairs apart:

$$\mathcal{L}(A, P, N) = \max\Big(\|f(A)-f(P)\|^2 - \|f(A)-f(N)\|^2 + \alpha,\ 0\Big).$$

FaceNet (Schroff, Kalenichenko, Philbin, 2015) **L2-normalizes** embeddings onto the unit sphere
(so squared distances are in [0, 4]) and uses $\alpha = 0.2$. Training needs several images per
person. **Triplet choice:** if A, P, N are random, most triplets satisfy the constraint easily,
the loss is 0 and nothing is learned. Choose **hard** triplets where
$d(A,P) \approx d(A,N)$. **Semi-hard** negatives satisfy $d(A,P) < d(A,N) < d(A,P) + \alpha$:
they still violate the margin but aren't so hard that they destabilize training. Mine them
**inside each mini-batch** by sampling **P identities × K images** per batch and computing all
pairwise distances.

**Exercise (derive):** (1) For $y = x / \|x\|$, derive $\partial L/\partial x$ given
$\partial L/\partial y$. (2) For an active triplet, derive the gradients of $\mathcal{L}$ with
respect to $f(A), f(P), f(N)$. (3) For L2-normalized embeddings, express $\|u - v\|^2$ in terms
of $u \cdot v$.

<details><summary>Check your derivation</summary>

(1) $\frac{\partial L}{\partial x} = \frac{1}{\|x\|}\Big(\frac{\partial L}{\partial y} - y\,\big(y \cdot \frac{\partial L}{\partial y}\big)\Big)$:
the component of the upstream gradient along $y$ is removed, because changing the length of $x$
doesn't change $y$. Use $\|x\| + \epsilon$ in code.
(2) $\partial\mathcal{L}/\partial f(A) = 2\big(f(N) - f(P)\big)$,
$\partial\mathcal{L}/\partial f(P) = 2\big(f(P) - f(A)\big)$,
$\partial\mathcal{L}/\partial f(N) = 2\big(f(A) - f(N)\big)$, and all are 0 for inactive triplets.
(3) $\|u - v\|^2 = 2 - 2\,u\cdot v$, so the whole pairwise distance matrix of a batch is
$2 - 2EE^\top$: one `gemm`.
</details>

### Verification as binary classification

Alternative to triplets: feed pairs and predict "same person?" with a logistic unit on the
element-wise difference of embeddings:

$$\hat y = \sigma\Big(\sum_k w_k \big|f(x^{(i)})_k - f(x^{(j)})_k\big| + b\Big).$$

The course's deployment tip: **precompute** the embeddings of the database images. Only the new
photo needs a forward pass.

### What do deep ConvNets learn?

Zeiler & Fergus (2014) visualized units by finding the image patches that **maximally activate**
them. First-layer units respond to edges and colour blobs. Deeper units respond to textures,
parts and eventually whole objects, over larger patches. The patch a unit "sees" is its
**receptive field**, computed layer by layer with

$$r_{\text{out}} = r_{\text{in}} + (f - 1)\, j_{\text{in}}, \qquad j_{\text{out}} = j_{\text{in}}\, s,$$

starting from $r = 1, j = 1$ at the input ($j$ is the cumulative stride, the "jump").

### Neural style transfer

Given a **content** image C and a **style** image S, find a **generated** image G minimizing

$$J(G) = \alpha\, J_{\text{content}}(C, G) + \beta\, J_{\text{style}}(S, G).$$

**Content cost** at a mid-level layer $l$, with activations $a^{[l]}$ of size
$n_H \times n_W \times n_C$:

$$J_{\text{content}} = \frac{1}{4\, n_H n_W n_C} \sum \big(a^{[l](C)} - a^{[l](G)}\big)^2 .$$

**Style** is captured by correlations between channels: the **Gram matrix**
$G^{[l]}_{kk'} = \sum_{i,j} a^{[l]}_{ijk}\, a^{[l]}_{ijk'}$. Reshape $a^{[l]}$ to
$A \in \mathbb{R}^{n_C \times n_H n_W}$, then $G = A A^\top$. Spatial arrangement is discarded and
only feature co-occurrence remains. Then

$$J^{[l]}_{\text{style}} = \frac{1}{(2\, n_H n_W n_C)^2} \sum_{k,k'} \big(G^{[l](S)}_{kk'} - G^{[l](G)}_{kk'}\big)^2, \qquad J_{\text{style}} = \sum_l \lambda^{[l]} J^{[l]}_{\text{style}} .$$

You optimize the **pixels of G**, not the weights. The network is frozen, and G is a leaf tensor
that requires grad. Gatys et al. used VGG-19 trained on ImageNet and L-BFGS. You'll use your own
CIFAR-10 network and Adam.

**Exercise (derive):** With $A$ as above and $J = c\,\|AA^\top - G^S\|_F^2$, show that
$\partial J / \partial A = 4c\,(AA^\top - G^S)\,A$. What is $\partial J_{\text{content}}/\partial a^{[l](G)}$?

<details><summary>Check your derivation</summary>

$\partial J/\partial G = 2c\,(G - G^S)$. With $G = AA^\top$,
$\partial J/\partial A = (\partial J/\partial G + (\partial J/\partial G)^\top) A = 4c\,(G - G^S)A$,
since $G - G^S$ is symmetric. Content:
$\partial J_{\text{content}}/\partial a^{(G)} = \frac{1}{2 n_H n_W n_C}\big(a^{(G)} - a^{(C)}\big)$.
Your autograd computes these automatically. Use them to check the Gram op by hand on a 2×3
example.
</details>

**A smaller network changes the picture.** Your CIFAR network was trained on 32×32 images, so
its receptive fields are small and its features are tuned to tiny, blurry objects. Applied to a
128×128 image it still works, because convolutions are size-agnostic. But it captures style only
at fine scales (local colour and texture), and its features are far less rich than VGG-19's.
Ustyuzhaninov et al. (ICLR 2017) showed that even **random-weight** shallow networks can
synthesize convincing textures, so the comparison with a random network in Step 15 is a real
experiment, not a formality.

## The data

**AT&T (ORL) faces** (`data/att_faces/s1/1.pgm` … `s40/10.pgm`): 40 subjects × 10 grayscale
images, 92 wide × 112 high, binary PGM, with variations in pose, expression, glasses and
lighting. Your 03-03 loader reads them. Downsample 2× to **46×56** (2×2 area averaging), giving
tensors of shape 1×56×46 in NCHW. Normalize with the mean/std of the training images.

**Split by identity** (fixed seed, saved). Never split by image: the evaluation is about **unseen
people**.

| Split | Identities | Images | Use |
| --- | --- | --- | --- |
| train | 25 | 250 | learning the encoder (and PCA for eigenfaces) |
| val | 5 | 50 | threshold choice, early stopping, mining choices |
| test | 10 | 100 | final ROC/AUC, verification and one-shot accuracy, once |

Test pairs: $\binom{100}{2} = 4{,}950$, of which 450 are same-person pairs (10 × 45). Report
results with that imbalance in mind.

**Style transfer images.** Convert a photo of your own to 128×128 PPM with ImageMagick, e.g.
`magick photo.jpg -resize 128x128^ -gravity center -extent 128x128 content.ppm`. For style,
download a **public-domain painting** from Wikimedia Commons (check the licence on the file's
page; many works by painters who died long ago are public domain) and convert it the same way.
Use **CIFAR-10** test images for the unit visualizations.

## Step-by-step

### Part A: Face verification

### Step 1: Load, downsample, split

Load all 400 faces, downsample to 46×56, and write the identity split. Render a grid of one row
per test identity.

✅ **Checkpoint:** 250/50/100 images with disjoint identity sets (assert it). The grid shows 10
recognizably distinct people, with pose and expression varying within each row.

### Step 2: The encoder and the L2-normalize op

Encoder: [conv3×3 → BN → ReLU → max-pool] with widths 16, 32, 64, then conv3×3 64 → BN → ReLU
→ `GlobalAvgPool` → `Linear` to 64 → **L2-normalize**. Add `l2_normalize` as an autograd op (or
compose it from existing ops; gradcheck it either way). Put ε **outside** the square root,
$y = x / (\|x\| + \varepsilon)$ with $\varepsilon = 10^{-12}$, per row, and use the matching
backward $(g - y\,(y \cdot g)) / (\|x\| + \varepsilon)$.

✅ **Checkpoint:** Gradcheck of `l2_normalize`, including a nearly-zero input (no NaN, thanks to
ε). Every output embedding has norm 1 to within 1e-5. `model_summary` shows a model of a few
tens of thousands of parameters and a few million multiply-adds per image. An epoch over 250
images takes seconds.

### Step 3: P×K sampler, pairwise distances and the triplet loss

Write a batch sampler that picks P identities and K images each (e.g. P = 8, K = 4). Compute the
batch distance matrix with one `gemm` ($D = 2 - 2EE^\top$; this equals
$\|e_i - e_j\|^2$ only for unit-norm rows, so compute it *after* `l2_normalize`). Implement the
**batch-all** triplet loss: valid triplets use **ordered** (A, P) pairs with A ≠ P (so (i, j) and
(j, i) both count) and any N of another identity, giving $PK(K-1)(P-1)K$ triplets. Divide the sum
of $\mathcal{L}$ by the number of **all** valid triplets, active or not, and also report the
**fraction of active triplets** (loss > 0).

✅ **Checkpoint:** Gradcheck the loss on a tiny batch (P = 2, K = 2, 4-d embeddings). With an
untrained encoder, the loss is close to α: all distances are similar, so $d(A,P) - d(A,N) \approx 0$.
The active fraction starts near 1. Compare with `checks/07-04_triplet_loss.txt` (format in
checks/README.md). Its `grad.X` (through the normalization) is the same whichever formula you
use for $D$; the key also lists $\partial/\partial E$ for both formulas, which differ.

### Step 4: The evaluation harness

Build it **before** training, so you can evaluate a random encoder too:

- all-pairs distances within a split, giving a score $-d$ and a label "same person?",
- **ROC curve and AUC** with your `metrics` from 06-01, plotted,
- **verification accuracy at the threshold τ chosen on val** (maximize balanced accuracy on val
  pairs, then apply the same τ to test), plus TPR at FPR = 1%,
- **one-shot recognition**: enroll one random image per identity, classify every remaining image
  by nearest enrolled embedding, average over 20 random enrollments (report mean ± std; chance
  is 1/10 on test).

✅ **Checkpoint:** On a random-init encoder, AUC is above 0.5 (random conv features are not
useless) but far from 1. Record it as the "untrained" baseline. Distances on the unit sphere are
in [0, 4].

### Step 5: Eigenfaces baseline in the same harness

Using your `eig` PCA from 03-03, fit PCA on the 250 **training** faces (same 46×56 resolution),
project every image onto the top k components (try k = 20, 50, 100), and use the Euclidean or
cosine distance in PCA space as $d$.

✅ **Checkpoint:** A table of AUC, verification accuracy and one-shot accuracy for eigenfaces
at each k. AT&T is a small, fairly easy dataset, so eigenfaces may already do well. These are the
numbers your CNN has to beat. Compare *relative* to them, not to published face-recognition
results.

### Step 6: Train with random triplets

Train with the batch-all loss (Adam, α = 0.2) for some hundreds of steps. Log the loss, the
active fraction and val AUC every few steps. Early-stop on val AUC.

✅ **Checkpoint:** The training loss falls, and the active fraction falls with it, so the useful
signal dries up. That's the course's "random triplets are too easy" point, visible in your log.
Val AUC improves over the untrained baseline. Compare it with eigenfaces on val.

### Step 7: Semi-hard and batch-hard mining

Variant 1, **semi-hard**: for each (A, P) in the batch, use only negatives with
$d(A,P) < d(A,N) < d(A,P) + \alpha$ (fall back to the hardest negative if none exist).
Variant 2, **batch-hard** (Hermans et al.): for each anchor, the farthest positive and the
closest negative.

✅ **Checkpoint:** Curves of val AUC vs step for batch-all, semi-hard and batch-hard on one plot.
Mining usually keeps the loss informative for longer. Whether it improves the final val AUC on
this small dataset is for you to measure. Watch for collapse with batch-hard (all embeddings
equal, loss stuck at α). If it happens, lower the learning rate or warm up with batch-all.

### Step 8: Augmentation

With only 250 training images, add `augment` transforms in the training loader: horizontal flip
(faces are roughly symmetric, so this is appropriate here, unlike for digits), shifts/crops of
±3 px, and small brightness/contrast changes.

✅ **Checkpoint:** Train/val gap shrinks. Report val AUC with and without augmentation. Then pick
your final configuration *on val* and evaluate **once on test**: ROC curve with the eigenfaces
curve on the same plot, AUC, verification accuracy at the val-chosen τ, one-shot accuracy.

### Step 9: Verification as binary classification (optional)

Train the same encoder (without the triplet loss) as a Siamese binary classifier: sample
balanced same/different pairs, compute $\sigma(w^\top|f_1 - f_2| + b)$, use BCE loss. Evaluate
with the same harness (score = $\hat y$).

✅ **Checkpoint:** A table comparing the triplet and binary approaches on val AUC and one-shot
accuracy. Discuss in NOTES.md which needs more careful pair/triplet sampling and which
generalized better to unseen identities in your runs.

### Part B: What CNNs learn, and style transfer

### Step 10: Receptive fields and maximally activating patches

Write a `receptive_field(model)` helper using the recurrence from the Background, and print $r$
and $j$ after every layer of your 07-02 ResNet. For selected channels in the stem, stage 1, stage
2 and stage 3, run the 10k CIFAR-10 test images, find the 9 (image, position) pairs with the
highest activation, and crop the corresponding receptive-field patch (pad with grey at borders).
Make one grid per layer: rows = units, columns = top-9 patches, upscaled.

✅ **Checkpoint:** Early-layer patches are small and show edges or colour blobs; deeper patches
are larger and more varied (textures, object parts, sometimes whole objects). For ResNet-20
the theoretical receptive field is 15 px after stage 1 and 37 px after stage 2, already more
than the whole 32×32 image, so deep "patches" become whole images. Note
that the *effective* receptive field of a residual network is smaller than the theoretical one.

### Step 11: Gradients with respect to the input

Load the 07-02 network, put it in **eval mode** (BN uses running statistics, which matters
because your batch is one image), and stop parameter gradients (`requires_grad = false` or
`no_grad` on parameters). Make the input image a **leaf tensor that requires grad**, with the
per-channel CIFAR normalization applied as the first (differentiable) op. Write a feature
extractor that returns the activations of chosen layers for a 128×128 input.

✅ **Checkpoint:** Gradcheck the input gradient of a tiny 2-layer conv net with respect to its
input. The 07-02 network runs on a 3×128×128 input and gives stage outputs of 16×128×128,
32×64×64 and 64×32×32. One forward + backward at 128×128 takes a fraction of a second to about a
second on this CPU. Time it, because it determines how many iterations you can afford.

### Step 12: Content reconstruction

Set β = 0. Start G from noise and minimize $J_{\text{content}}$ only, with Adam (learning rate
around 0.01–0.05 on [0, 1] pixels, clamped to [0, 1] after each step), for a few hundred
iterations, once for each layer (stem, stage 1, stage 2, stage 3).

✅ **Checkpoint:** A row of reconstructions. From shallow layers, G is close to the content
photo. From deeper layers, colours and fine detail drift while coarse layout survives. This shows
what each layer "keeps", and helps you pick the content layer.

### Step 13: The Gram matrix and texture synthesis

Implement the Gram matrix as an **unnormalized** op, $G = AA^\top$ (`gemm` on the reshaped
activations), and put the $1/(2 n_H n_W n_C)^2$ normalization inside the style cost. Precompute the style image's Gram matrices **once** and cache them. Set α = 0,
start from noise, and synthesize a texture from the painting using several layers with equal
λ.

✅ **Checkpoint:** Gradcheck the Gram op and the style cost on tiny tensors, and verify the
2×3 hand example from the exercise. Compare the Gram matrix, style cost, content cost and their
gradients with `checks/07-04_gram_style_content_tv.txt`. The synthesized image has the painting's colours and local
texture but no global layout. Using only shallow layers gives fine-grained texture; adding deep
layers gives larger structures, within the limits of your network's receptive fields.

### Step 14: Style transfer

Combine both, with G initialized from the content image plus a little noise. Sweep
β/α over a few orders of magnitude and save a grid (rows = β/α, columns = iteration
checkpoints). Try one or two different layer weightings.

✅ **Checkpoint:** A visible trade-off: small β/α gives the photo with a hint of the painting's
colours and textures; large β/α gives texture that swallows the content. A few hundred iterations
at 128×128 should take minutes, not hours (measure it). Be honest in NOTES.md: the results will
be far from the VGG-19 examples. Explain why using what you saw in Steps 10 and 12.

### Step 15: Random weights vs trained weights (optional)

Repeat Steps 13 and 14 with the **same architecture at random initialization** (He init; BN in
eval mode at its initial running stats is then close to the identity). Then try a "wide shallow
random" network: one conv layer with several hundred random 3×3/5×5 filters + ReLU, as in
Ustyuzhaninov et al.

✅ **Checkpoint:** Three texture syntheses and three style transfers side by side (trained,
random same-architecture, wide random). Describe what the trained features add, if anything. On
small networks the answer may be "less than you'd think", which is a legitimate finding.

## Experiments

Answer these in `NOTES.md`:

1. **Margin α.** Train with α ∈ {0.05, 0.2, 0.5}. How do AUC and the distance histograms
   (same-person vs different-person pairs, on one plot) change?
2. **Embedding size.** 16, 64 and 128 dimensions: is there a difference on 30 identities?
3. **Recognition vs verification.** Simulate a 1:K search with K = 10 and an "unknown" option
   (a test person whose photo isn't enrolled). What threshold trades false accepts against false
   rejects, and how does accuracy fall as K grows (use the 5 val + 10 test identities as the
   database)?
4. **Eigenfaces vs CNN by condition.** On the test identities, find pairs where eigenfaces fails
   and the CNN succeeds (and vice versa). Is there a pattern (glasses, pose, lighting)?
5. **Style layers.** Which layers' Gram matrices matter most for your painting? Ablate one layer
   at a time.
6. **Image size.** Run style transfer at 64×64, 128×128 and 256×256 (if time allows). How does
   the visual scale of the transferred texture change, and why?

## Common pitfalls

- **Splitting by image instead of identity.** That leaks people into the test set and inflates
  every number. Assert disjoint identity sets.
- **Choosing the threshold on test.** τ comes from val pairs only.
- **Forgetting L2 normalization** (or ε in it). Without it the margin is meaningless, because the
  network can scale embeddings up.
- **Embedding collapse.** If all embeddings end up identical, the loss sticks at α. Lower the
  learning rate, mine less aggressively, or check the sign of the loss.
- **BN in train mode during style transfer.** With one image the batch statistics are
  degenerate, and the features change meaning. Always use eval mode for the frozen network.
- **Updating the network's weights** during style transfer, or wasting time computing their
  gradients. Only the image is a parameter.
- **Unclamped pixels.** Adam happily drives pixels outside [0, 1]. Clamp after each step (or
  optimize in an unbounded space via a sigmoid).
- **Forgetting the CIFAR normalization** on the style transfer input. The network expects the
  same per-channel standardization it was trained with.
- **Recomputing the style Grams every iteration.** They're constants. Cache them.

## Stretch goals

- **Total-variation loss**: add
  $\gamma \big[\sum_{c}\sum_{i < H-1,\,j} (G_{c,i+1,j} - G_{c,i,j})^2 + \sum_{c}\sum_{i,\,j < W-1} (G_{c,i,j+1} - G_{c,i,j})^2\big]$
  (summed over the 3 channels, each neighbouring pair counted once, no normalization) to reduce
  high-frequency noise in G. Compare the results; the TV part of
  `checks/07-04_gram_style_content_tv.txt` checks it with γ = 1.
- **Train a bigger feature extractor.** A wider ResNet on CIFAR-10 at 64×64 upsampled inputs, or
  on a mix of CIFAR-10 and CIFAR-100. Do better classifiers make better style features?
- **Face verification on your own photos.** Convert a few photos of yourself and friends to
  grayscale 46×56 (ImageMagick) and enroll yourself. Expect a domain-mismatch drop (06-02).
- **Fast style transfer** (Johnson et al., 2016) in miniature: train a small feed-forward
  transform network to minimize the style transfer loss for one style, on CIFAR-sized images.
- **Deep-dream-like visualization**: maximize one unit's activation with respect to the input
  (with TV regularization) instead of finding patches.

## Done when

- [ ] Identity-based splits; disjointness asserted.
- [ ] Encoder with gradchecked `l2_normalize`; P×K sampler; triplet loss gradchecked.
- [ ] Evaluation harness: ROC/AUC, val-chosen threshold, verification accuracy, one-shot accuracy; untrained baseline recorded.
- [ ] Eigenfaces baseline evaluated in the same harness.
- [ ] Triplet training with batch-all and at least one mining strategy; augmentation; final test results once.
- [ ] (optional) Binary-classification Siamese variant compared.
- [ ] Receptive-field calculator and top-9 patch grids for several layers.
- [ ] Input-gradient optimization with a frozen, eval-mode network; content reconstructions per layer.
- [ ] Gram/style cost gradchecked; texture synthesis; style transfer with a β/α sweep.
- [ ] (optional) Random-weight comparison done and discussed honestly.
- [ ] **Promote to `core/`:** `l2_normalize` op, triplet losses and P×K sampler, pairwise-distance helper, Gram matrix op, `receptive_field`, and a small "optimize an input tensor" helper (leaf image + clamping + Adam loop).

## Self-check quiz

**Before you start**

1. In 03-03's eigenfaces, how do you compare two faces, and what is the main weakness of that representation?
   <details><summary>Answer</summary>

   Project both onto the top-k principal components and compare the coefficient vectors (Euclidean or cosine distance). PCA keeps directions of largest pixel variance, which are often lighting and pose rather than identity.
   </details>

2. A ROC curve plots which two rates against each other as the threshold moves, and what does AUC = 0.5 mean?
   <details><summary>Answer</summary>

   True-positive rate vs false-positive rate. AUC = 0.5 means the scores rank a random positive above a random negative only half the time, i.e. no better than chance.
   </details>

3. In your autograd engine, what has to be true of a tensor for you to get its gradient after `backward()`, and how do you stop gradients flowing into a network's weights?
   <details><summary>Answer</summary>

   It must be a leaf that requires grad (or have its gradient retained). For the weights, set `requires_grad = false` on the parameters (or exclude them from the graph with `no_grad`), so only the input image gets a gradient.
   </details>

**After you finish**

1. Estimate: how many valid triplets (A, P, N) does one P×K batch with P = 8 identities and K = 4 images contain?
   <details><summary>Answer</summary>

   Anchors: 32. Positives per anchor: 3. Negatives per anchor: 28. Total $32 \times 3 \times 28 = 2{,}688$ triplets, all from one `gemm`-computed distance matrix.
   </details>

2. Why does the loss of an untrained encoder start near $\alpha$, and what does it mean when it falls to near 0 with random triplets?
   <details><summary>Answer</summary>

   Initially all distances are similar, so $d(A,P) - d(A,N) \approx 0$ and each triplet costs about $\alpha$. A loss near 0 means almost all random triplets already satisfy the margin, so they produce no gradient, which is why you mine harder ones.
   </details>

3. Predict what happens if you remove the L2 normalization but keep the margin $\alpha = 0.2$.
   <details><summary>Answer</summary>

   The network can satisfy the margin by scaling all embeddings up: multiplying $f$ by a constant multiplies every squared distance, so a fixed margin becomes negligible without the embedding getting any better. Distances are no longer comparable across training and the threshold τ drifts.
   </details>

4. Why must the train/val/test split be by identity, and what number would a split by image inflate?
   <details><summary>Answer</summary>

   The task is recognizing people the network has never seen. Splitting by image puts other photos of test people into training, so the network can memorize them, which inflates AUC and one-shot accuracy.
   </details>

5. Estimate: with the content cost normalized by $4 n_H n_W n_C$ and the style cost by $(2 n_H n_W n_C)^2$, how does the *relative* weight of style vs content change if you double the image side from 128 to 256 (same layers)?
   <details><summary>Answer</summary>

   $n_H n_W$ grows 4×. Content: squared differences sum over 4× more entries and are divided by 4× more, so it stays about the same. Gram entries are sums over positions, so they grow about 4×, their squared differences about 16×, divided by 16× more: also about the same. So β/α keeps roughly the same meaning, but the texture's visual scale shrinks relative to the image, because receptive fields stay the same size in pixels.
   </details>

6. Why does the network have to be in eval mode for style transfer, even though you never update its weights?
   <details><summary>Answer</summary>

   In train mode BatchNorm normalizes with the statistics of the current batch (one image), which changes what every feature means and makes them depend on G itself. Eval mode uses the fixed running statistics, so the features are a fixed function of the pixels.
   </details>

7. For ResNet-20, the theoretical receptive field after stage 3 is far larger than 32 px. Why is the *effective* receptive field much smaller, and how does that limit style transfer on 128×128 images?
   <details><summary>Answer</summary>

   Most of the gradient flows through the centre of the receptive field and through short paths (the shortcuts), so outer pixels barely influence a unit. Your style features therefore describe small patches (roughly CIFAR-object scale), so the transferred style is fine-grained texture rather than large brush strokes.
   </details>

## Further reading

- Andrew Ng, *Convolutional Neural Networks* (DeepLearning.AI), Week 4: "What is Face Recognition?", "One Shot Learning", "Siamese Network", "Triplet Loss", "Face Verification and Binary Classification", "What is Neural Style Transfer?", "What are deep ConvNets learning?", "Cost Function", "Content Cost Function", "Style Cost Function", "1D and 3D Generalizations".
- Yaniv Taigman, Ming Yang, Marc'Aurelio Ranzato, Lior Wolf, "DeepFace: Closing the Gap to Human-Level Performance in Face Verification" (CVPR 2014).
- Florian Schroff, Dmitry Kalenichenko, James Philbin, "FaceNet: A Unified Embedding for Face Recognition and Clustering" (CVPR 2015), arXiv:1503.03832.
- Alexander Hermans, Lucas Beyer, Bastian Leibe, "In Defense of the Triplet Loss for Person Re-Identification" (2017), arXiv:1703.07737. P×K batches and batch-hard mining.
- Matthew Turk, Alex Pentland, "Eigenfaces for Recognition" (Journal of Cognitive Neuroscience, 1991).
- Matthew Zeiler, Rob Fergus, "Visualizing and Understanding Convolutional Networks" (ECCV 2014), arXiv:1311.2901.
- Leon Gatys, Alexander Ecker, Matthias Bethge, "A Neural Algorithm of Artistic Style" (2015), arXiv:1508.06576, and "Image Style Transfer Using Convolutional Neural Networks" (CVPR 2016).
- Ivan Ustyuzhaninov, Wieland Brendel, Leon Gatys, Matthias Bethge, "What does it take to generate natural textures?" (ICLR 2017).
- Justin Johnson, Alexandre Alahi, Li Fei-Fei, "Perceptual Losses for Real-Time Style Transfer and Super-Resolution" (ECCV 2016), arXiv:1603.08155.
- Aravindh Mahendran, Andrea Vedaldi, "Understanding Deep Image Representations by Inverting Them" (CVPR 2015), arXiv:1412.0035. Feature inversion and total-variation regularization.
- Ferdinando Samaria, Andy Harter, "Parameterisation of a stochastic model for human face identification" (IEEE Workshop on Applications of Computer Vision, 1994). The ORL/AT&T database.
