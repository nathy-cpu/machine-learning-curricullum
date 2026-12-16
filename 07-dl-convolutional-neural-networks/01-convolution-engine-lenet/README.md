# 07-01: Convolution Engine & LeNet

> Fully connected layers treat an image as a bag of 784 unrelated numbers. Convolutions use
> what you know about images: nearby pixels belong together, and a feature that matters in
> one place matters everywhere. In this project you build `Conv2d` from the definition
> (forward and backward, with padding and stride), verify it with gradient checks, speed it
> up by an order of magnitude or so with `im2col` + your `gemm`, add pooling and 2-D
> BatchNorm, and train a LeNet-5-style network on MNIST and Fashion-MNIST. You finish by
> looking inside it: learned filters and feature maps.

**Syllabus coverage:** DL4 module 1 (convolution, padding, stride, pooling, convolutions over volume, one ConvNet layer, why convolutions) · **Prerequisites:** 04-01 (`gemm`), 04-03 (`tensor`, `autograd`, `nn`), 05-01 (`gradcheck`, `init`), 05-02 (`optim`, `data`), 05-03 (`BatchNorm`, `Sequential`, `serialize`), 06-01 (`eval`) · **Dataset:** MNIST (`data/mnist/`), Fashion-MNIST (`data/fashion-mnist/`) · **New in core/:** `conv` (`Conv2d` naive + `im2col`, `MaxPool2d`, `AvgPool2d`, `Flatten`, `BatchNorm2d`), filter/feature-map grids in `image` · **Estimated time:** 1.5–2 weeks of evenings · **Core path:** ~22 h (all steps except 12); full: ~25 h

## What you will learn

- The convolution operation (strictly, **cross-correlation**) and its vocabulary: filter,
  padding ("valid" vs "same"), stride, channels, and the course's notation
  $n_H, n_W, n_C, f, p, s$.
- How to **derive the backward pass** of a convolution, and why the input gradient is a
  "full" convolution with the flipped kernel.
- **`im2col`**: turning a convolution into one matrix multiply, and its adjoint `col2im`.
- Max and average **pooling**, and how gradients route through them.
- **BatchNorm for conv layers** (per-channel statistics).
- **Why convolutions work**: parameter sharing, sparse connections, translation
  equivariance, and the parameter counts that prove it.
- Habits: gradcheck every new op, compare optimized against naive, overfit a tiny batch,
  measure before optimizing.

## Background

### Convolution in deep learning

For a single-channel input $X$ ($n \times n$) and filter $K$ ($f \times f$), the
"convolution" used in deep learning is

$$Y[i,j] = \sum_{u=0}^{f-1}\sum_{v=0}^{f-1} K[u,v]\; X[s\,i + u - p,\; s\,j + v - p],$$

with zero **padding** $p$ (out-of-range reads are 0) and **stride** $s$. Mathematicians would
call this *cross-correlation*, because true convolution flips the kernel. Since the kernel is
learned, the flip doesn't matter, and deep-learning libraries all compute the formula above.
The output size is

$$n_{\text{out}} = \left\lfloor \frac{n + 2p - f}{s} \right\rfloor + 1 .$$

**Valid** convolution means $p = 0$. **Same** convolution means $p = (f-1)/2$ for $s = 1$ and
odd $f$, so the output keeps the input size. Padding also stops border pixels from being used
less than central ones.

**Over volumes:** the input has shape $n_H \times n_W \times n_C$ and each filter is
$f \times f \times n_C$, summing over all channels. With $n_C'$ filters you get
$n_H' \times n_W' \times n_C'$ outputs. **One conv layer** in the course's notation is
$a^{[l]} = g\big(\text{conv}(a^{[l-1]}, W^{[l]}) + b^{[l]}\big)$, with
$W^{[l]}$ of shape $f^{[l]} \times f^{[l]} \times n_C^{[l-1]} \times n_C^{[l]}$ and one bias per
output channel. Your engine uses **NCHW** (batch, channel, height, width) memory order, and
weights as $(C_{\text{out}}, C_{\text{in}}, f, f)$.

### Edge detection

The course's vertical edge detector $\begin{bmatrix}1&0&-1\\1&0&-1\\1&0&-1\end{bmatrix}$
responds to bright-to-dark transitions from left to right. The **Sobel** filter weights the
centre row by 2; the **Scharr** filter uses 3, 10, 3. Transposing gives horizontal edges.
Hand-designed filters like these were the state of the art before networks learned their own.

### Pooling

**Max pooling** with window $f$ and stride $s$ takes the maximum of each window (usually
$f = s = 2$, which halves height and width). **Average pooling** takes the mean. Pooling has
hyperparameters but **no learned parameters**, and works on each channel independently. Its
output size uses the same formula (usually with $p = 0$).

### Why convolutions?

**Parameter sharing:** a feature detector that's useful in one part of the image is probably
useful elsewhere. **Sparse connections:** each output depends on only $f \times f \times n_C$
inputs. The course's example maps a $32\times32\times3$ input to $28\times28\times6$ with
$5\times5$ filters: $6 \times (5\cdot5\cdot3 + 1) = 456$ parameters, compared with about 14
million ($3072 \times 4704$) for a fully connected layer. Convolution is also **translation
equivariant**: shifting the input shifts the output. Pooling then adds a little
shift-*invariance*.

### Backward pass: derive it yourself

Write the forward pass with explicit indices, for one image, a padded input $X_p$, and
stride $s$:

$$Y[k,i,j] = b_k + \sum_{c,u,v} W[k,c,u,v]\; X_p[c,\; s i + u,\; s j + v].$$

**Exercise (derive):** Given $\partial L/\partial Y$ (call it $dY$, same shape as $Y$), derive
$dW[k,c,u,v]$, $db_k$, and $dX_p[c,h,w]$. Then show that for $s = 1$, $dX_p$ is a **"full"
convolution** of $dY$ (zero-padded by $f-1$) with the kernel **rotated by 180°** and with input
and output channel roles swapped. What do you have to do to $dY$ first when $s > 1$? Finally,
how do you get $dX$ from $dX_p$?

<details><summary>Check your derivation</summary>

- $dW[k,c,u,v] = \sum_{i,j} dY[k,i,j]\, X_p[c, s i + u, s j + v]$: a cross-correlation of the
  input with $dY$ (summed over the batch too).
- $db_k = \sum_{i,j} dY[k,i,j]$ (and over the batch).
- $dX_p[c,h,w] = \sum_{k}\sum_{(i,u):\, s i + u = h}\;\sum_{(j,v):\, s j + v = w} dY[k,i,j]\, W[k,c,u,v]$.
  For $s = 1$ substitute $u = h - i$: $dX_p[c,h,w] = \sum_k \sum_{i,j} dY[k,i,j]\,W[k,c,h-i,w-j]$,
  a true convolution of $dY$ with $W$. Equivalently, a cross-correlation of $dY$ padded by
  $f-1$ with $W$ rotated 180°, summing over $k$ (the output channels become the inputs).
- For $s > 1$, first **dilate** $dY$: insert $s-1$ zeros between neighbouring elements. Then
  proceed as for $s = 1$.
- $dX$ is $dX_p$ with the padding border **cropped**. Rows/columns of the input that no window
  covered (when $(n + 2p - f)$ is not divisible by $s$) get zero gradient.
</details>

### `im2col`

For one image, gather every receptive field into a column. `cols` has shape
$(C f f) \times (H_{\text{out}} W_{\text{out}})$, and reshaping $W$ to $C_{\text{out}} \times (C f f)$
gives

$$Y = W_{\text{mat}} \cdot \text{cols} \quad\in \mathbb{R}^{C_{\text{out}} \times H_{\text{out}} W_{\text{out}}}.$$

Backward: $dW_{\text{mat}} = dY \cdot \text{cols}^\top$, $d\text{cols} = W_{\text{mat}}^\top \cdot dY$,
and $dX = \text{col2im}(d\text{cols})$, which **scatter-adds** each column back to its pixels.
Overlapping windows accumulate. `col2im` is the **adjoint** (transpose) of `im2col`:
$\langle \text{im2col}(x), y\rangle = \langle x, \text{col2im}(y)\rangle$ for all $x, y$. That
one-line identity makes an excellent test.

**Exercise (derive):** For LeNet's second conv layer below (input $6\times14\times14$, 16
filters of $5\times5$, valid), give the shape of `cols` and $W_{\text{mat}}$ and the number of
multiply-adds per image. Compare that with the memory `cols` needs at batch size 64.

<details><summary>Check your derivation</summary>

Output $16\times10\times10$. `cols`: $(6\cdot25) \times 100 = 150 \times 100$.
$W_{\text{mat}}$: $16 \times 150$. Multiply-adds: $16\cdot150\cdot100 = 240{,}000$ per image.
`cols` for 64 images: $64 \cdot 15{,}000 = 960{,}000$ floats, about 3.8 MB. `im2col` inflates
memory by about $f^2$; this is cheap here but matters for wide layers at 32×32 and above.
</details>

### LeNet-5 (modernized)

LeCun et al. (1998) used 32×32 inputs, tanh/sigmoid activations and average pooling. A
modern variant for 28×28 inputs:

| Layer | Output | Params |
| --- | --- | --- |
| input | 1×28×28 | n/a |
| conv 5×5, 6 filters, p=2, ReLU | 6×28×28 | 156 |
| max-pool 2×2, s=2 | 6×14×14 | 0 |
| conv 5×5, 16 filters, p=0, ReLU | 16×10×10 | 2,416 |
| max-pool 2×2, s=2 | 16×5×5 | 0 |
| flatten → FC 120, ReLU | 120 | 48,120 |
| FC 84, ReLU | 84 | 10,164 |
| FC 10 (softmax-CE) | 10 | 850 |

Total: **61,706** parameters. Notice the pattern the course points out: $n_H, n_W$ shrink
while $n_C$ grows, and most parameters sit in the FC layers while most compute sits in the
convs.

## The data

MNIST and Fashion-MNIST through your `idx` loader (02-01): 60k train / 10k test, 1×28×28.
Use the course-wide split convention (docs/CONVENTIONS.md): a seeded 50k train / 10k dev
split of the official training set (for Fashion-MNIST, reuse the exact saved indices from
04-03–06-01 so the comparison with your MLP is fair), and the official test set reported once. Normalize to [0, 1], then optionally standardize with the
train mean/std (one scalar each for grayscale). For the edge-detection demo, use any image:
a digit, a CIFAR image converted to grayscale, or your own photo converted to PPM with
ImageMagick.

## Step-by-step

### Step 1: Shapes and notation

Write `conv_out_size(n, f, p, s)` and a shape-inference helper for a `Conv2d` layer. Throw a
message that prints all values if the output would be ≤ 0.

✅ **Checkpoint:** Tests: (6, 3, 0, 1) → 4; (7, 3, 0, 2) → 3; (28, 5, 2, 1) → 28; (32, 3, 1, 2)
→ 16; (6, 3, 0, 2) → 2 (the last row and column are unused). Compute the LeNet table above by
hand and check every shape with the helper.

### Step 2: Naive Conv2d forward

Implement forward with explicit loops over batch, output channel, output row/col, input
channel and kernel row/col, with bias, padding and stride, in NCHW. Handle padding
by bounds checks, not by materializing a padded copy. This version is the reference that
everything faster gets compared against, so keep it simple.

✅ **Checkpoint:** The course's example: a 6×6 image whose left three columns are 10 and right
three columns are 0, convolved with the vertical edge detector, gives a 4×4 output whose two
middle columns are 30 and outer columns are 0. Also test a 1×1 kernel with value 1 (identity)
and an input of all ones with p = 1 (border outputs are smaller than central ones; check the
exact values on paper).

### Step 3: Edge detection on a real image

Convolve a grayscale image with vertical and horizontal Sobel filters, compute the gradient
magnitude $\sqrt{G_x^2 + G_y^2}$, and write four images: input, $G_x$, $G_y$, magnitude.
Signed outputs need a **diverging colour map** (e.g. blue for negative, white for 0, red for
positive). Add this to `plot`/`image`.

✅ **Checkpoint:** $G_x$ lights up vertical edges with opposite signs on the two sides of a
stroke, and $G_y$ does the same for horizontal edges. The magnitude image looks like an outline
drawing. Swapping the filter's sign flips the colours, as you'd expect.

### Step 4: Backward pass, naive

Derive the backward pass on paper (Background exercise), then implement `dX`, `dW`, `db`
with loops. Hook the layer into `autograd` as an op with saved input.

✅ **Checkpoint:** Before gradcheck, test one case by hand: a 3×3 input, 2×2 kernel, s = 1,
p = 0, and $dY$ = all ones. Then $dW[u,v]$ is the sum of the input's corresponding 2×2
sub-block, and $dX$ counts how many windows covered each pixel, weighted by the kernel.

### Step 5: Gradient checking

Use your `gradcheck` from 05-01 on tiny shapes, built against the double variant of `core`
(`real = double`) that you set up in 05-01: N = 2, C_in = 3, C_out = 4, H = W = 5 or
6, f ∈ {1, 3}, s ∈ {1, 2}, p ∈ {0, 1}, including a case where $(n+2p-f)$ is not divisible by
$s$. Check $dX$, $dW$ and $db$.

✅ **Checkpoint:** All relative errors are around 1e-7 or better in double (around 1e-3 in
float with a careful ε). If only the stride-2 cases fail, revisit the dilation of $dY$. If only
the padding cases fail, revisit the cropping. Compare with `checks/07-01_conv2d_stride1_valid.txt`,
`checks/07-01_conv2d_stride2_pad1.txt` and `checks/07-01_conv2d_stride2_valid_uncovered.txt`
(format in checks/README.md).

### Step 6: `im2col` / `col2im` + `gemm`

Implement `im2col` and `col2im` for one image, then forward and backward with your `gemm`
(batch loop outside, or one big `cols` for the whole batch; measure both). Keep the naive
version for tests.

```cpp
void im2col(const float* x, int C, int H, int W, int f, int p, int s, float* cols); // (C*f*f) x (Ho*Wo)
void col2im(const float* cols, int C, int H, int W, int f, int p, int s, float* dx); // accumulates into dx
```

✅ **Checkpoint:** (1) The adjoint test $\langle \text{im2col}(x), y\rangle = \langle x, \text{col2im}(y)\rangle$
holds to float precision on random tensors for several (f, p, s). (2) The `im2col` forward and
backward match the naive ones to within about 1e-4 relative error on random inputs at LeNet and
CIFAR-like shapes. (3) Gradcheck passes on the fast version too. Compare your `cols` row/column
order with `checks/07-01_im2col_col2im.txt` (rows $c f^2 + u f + v$, columns $i W_o + j$).

### Step 7: Benchmark naive vs `im2col`

Time forward + backward for a few layer shapes at batch 64: LeNet conv1 (1→6, 28×28, f = 5),
LeNet conv2 (6→16, 14×14, f = 5), a CIFAR-style layer (16→16, 32×32, f = 3, p = 1) and a wider
one (64→64, 8×8, f = 3, p = 1). Report milliseconds and effective GFLOP/s
(2 × multiply-adds / time).

✅ **Checkpoint:** A table in NOTES.md. `im2col` is typically an order of magnitude or more
faster than the naive loops for the larger shapes. The gain is smaller for conv1 (only one input
channel: the matrix is skinny). Your effective GFLOP/s is well below your `gemm`'s large-square
peak. Explain why (small and oddly shaped matrices, `im2col` memory traffic). Write down the
measured throughput: the course README's epoch-time formula needs it.

### Step 8: Pooling layers

Implement `MaxPool2d` (forward stores the argmax index per output; backward routes $dY$ to that
index) and `AvgPool2d` (backward spreads $dY/f^2$ evenly over each window, accumulating
when windows overlap).

✅ **Checkpoint:** Gradcheck both, using inputs with **distinct** values for max-pooling (ties and
near-ties make the numerical gradient ill-defined). Test the course's 4×4 example with f = s = 2
by hand. Also test the overlapping case f = 3, s = 2. Compare with `checks/07-01_pooling.txt`.

### Step 9: Flatten and BatchNorm2d

`Flatten` is a reshape (N, C, H, W) → (N, C·H·W) that shares storage; its backward is the
reverse reshape. `BatchNorm2d` normalizes **per channel** over N, H and W, with learnable
$\gamma_c, \beta_c$ and running mean/variance for inference. You can reuse 05-03's 1-D BN by
permuting to (N·H·W, C) and back, or write it directly. Choose the one you can test more
easily.

✅ **Checkpoint:** In training mode, the output of each channel has mean ≈ 0 and variance ≈ 1
over (N, H, W). Gradcheck in training mode. In eval mode, the output uses the running
statistics and is deterministic per example (it doesn't depend on the other examples in the
batch). Compare with `checks/07-01_batchnorm2d.txt`.

### Step 10: Assemble LeNet-5 and overfit a tiny batch

Build the network from the Background table with `Sequential`. Print a per-layer summary
(output shape, parameter count) and the total.

✅ **Checkpoint:** The total is **61,706** parameters. Training on 100 MNIST images reaches 100%
training accuracy and a loss close to 0 within a few hundred steps. If it doesn't, something is
broken. Find it now, not after a 20-minute run.

### Step 11: Train on MNIST

Use mini-batches of 64–128, Adam (or SGD + momentum) and He init (05-01). Log loss and accuracy
per epoch to CSV, time every epoch, and save checkpoints.

✅ **Checkpoint:** Dev accuracy reaches roughly **98.8–99.2%** within about 10 epochs; test it
once at the end. With `im2col`, an epoch should take on the order of a minute or less on this
CPU, but measure yours and compare it with the formula: (multiply-adds per image ≈ 0.42M) × 3 ×
50k ÷ your measured throughput. Explain the gap (pooling, activations, BN, data handling).

### Step 12: Fashion-MNIST, compared with your MLP (optional)

Train the same architecture on Fashion-MNIST and compare with your best 05-03 MLP. Then try a
wider version (e.g. 32 and 64 filters, with BatchNorm2d after each conv).

✅ **Checkpoint:** LeNet-5 reaches roughly **89–91%**, comparable to or slightly better than
your MLP, with about a tenth of the parameters. The wider BN version usually reaches into the
low 90s. Report test once per final model. Regenerate 06-01's confusion heatmap: did the
"tops" block shrink?

### Step 13: Visualize filters and feature maps

Write conv1's 6 filters (5×5) as an upscaled image grid (normalize each filter to [0, 1]
separately, nearest-neighbour ×10). For one test image, write the 6 conv1 feature maps
(28×28) and the 16 conv2 feature maps (10×10) as grids. Do this for MNIST (and Fashion-MNIST if
you did Step 12).

✅ **Checkpoint:** Some first-layer filters look like oriented edge or stroke detectors, similar
to your Step-3 Sobel filters (they won't be as clean). Feature maps for a "1" vs a "0" differ in
interpretable ways. Write one sentence per filter about what it seems to respond to.

## Experiments

Answer these in `NOTES.md`:

1. **Parameter counts.** Compare LeNet-5 (61,706) with your best 05-03 MLP. How many
   parameters would a single FC layer from 1×28×28 to 6×28×28 need? Where do LeNet's parameters
   actually sit?
2. **Translation.** Shift MNIST test images by 1–4 pixels (`augment::shift` from 06-02). Plot
   accuracy vs shift for LeNet and your MLP. Which degrades faster, and why?
3. **Max vs average pooling, and stride-2 conv instead of pooling.** Same budget, three
   variants. Compare accuracy and epoch time.
4. **Is batch-level `im2col` worth the memory?** Compare per-image `im2col` with whole-batch
   `im2col` for speed and peak memory.
5. **Filter sizes.** Replace each 5×5 conv by two 3×3 convs (same receptive field). Compare
   parameter count, multiply-adds and accuracy.

## Common pitfalls

- **NCHW index arithmetic.** Write one inline `index(n,c,h,w)` helper and use it everywhere.
  Most conv bugs are a swapped H/W or C/N.
- **Forgetting to zero `dX` before `col2im`**, or overwriting instead of accumulating where
  windows overlap.
- **Flipping the kernel in forward.** Deep-learning "convolution" doesn't flip. Only the input
  gradient involves a flip.
- **Max-pool ties in gradcheck.** Use random distinct inputs, or move away from ties by more
  than ε.
- **BN in the wrong mode at eval time**, and BN statistics computed over C instead of per C.
- **Benchmarking a Debug build**, or a cold first iteration.
- **Oversubscribing threads**: parallelizing over the batch *and* inside `gemm` at the same
  time usually makes things slower.

## Stretch goals

- **Winograd or FFT convolution**, implemented for 3×3 as a curiosity. Compare it with
  `im2col`.
- **Direct convolution with a register-blocked inner loop** (no `im2col` memory), vectorized
  with `-march=native`. Can you beat `im2col` for the 1-channel conv1?
- **Original LeNet-5.** Tanh, average pooling, 32×32 padded input. How much do the modern
  choices buy you?
- **USPS revisit.** Redo 06-02's mismatch ladder with LeNet.

## Done when

- [ ] `conv_out_size` and shape helpers with tests.
- [ ] Naive `Conv2d` forward/backward with padding and stride; course examples reproduced.
- [ ] Sobel edge-detection demo with diverging colour map.
- [ ] Gradcheck passes for conv (incl. stride 2, padding, non-divisible sizes), max/avg pooling and BatchNorm2d.
- [ ] `im2col`/`col2im` with the adjoint test; fast conv matches naive; benchmark table with GFLOP/s.
- [ ] LeNet-5 with 61,706 parameters overfits a tiny batch, then trains on MNIST (~99%); (optional) Fashion-MNIST (~90%).
- [ ] Filter and feature-map grids, interpreted in NOTES.md.
- [ ] **Promote to `core/`:** `conv` (`Conv2d` with naive + `im2col` paths, `MaxPool2d`, `AvgPool2d`, `Flatten`, `BatchNorm2d`, `im2col`/`col2im`), diverging colour map and tensor-to-grid helpers in `image`/`plot`. Keep the naive conv as a test oracle.

## Self-check quiz

**Before you start**

1. For $Y = XW^\top$ with $X$ of shape $m \times n$ and $W$ of shape $k \times n$, what are $\partial L/\partial X$ and $\partial L/\partial W$ given $dY$?
   <details><summary>Answer</summary>

   $dX = dY\,W$ ($m \times n$) and $dW = dY^\top X$ ($k \times n$). The conv backward in `im2col` form is the same pattern with `cols` playing the role of $X$.
   </details>

2. In row-major NCHW storage, what is the flat index of element $(n, c, h, w)$ in a tensor of shape $(N, C, H, W)$?
   <details><summary>Answer</summary>

   $((n \cdot C + c)\cdot H + h)\cdot W + w$. Writing this once as a helper avoids most conv indexing bugs.
   </details>

3. Your gradcheck uses central differences. Why does it run in `double`, and what relative error would you accept there?
   <details><summary>Answer</summary>

   In `float`, rounding error in $f(x\pm\varepsilon)$ is comparable to the difference itself, so numerical gradients are only good to about 1e-3. In `double` you can expect relative errors around 1e-7 or better for a correct op.
   </details>

**After you finish**

1. Estimate: how many parameters does a fully connected layer from 1×28×28 to 6×28×28 need, compared with conv1's 156?
   <details><summary>Answer</summary>

   $784 \times 4{,}704 \approx 3.7$M weights (plus 4,704 biases), about 24,000 times more than the 156 of a 5×5 conv with 6 filters. That is parameter sharing and sparse connectivity in one number.
   </details>

2. What output size does a 3×3 conv with stride 2 and no padding produce on a 16×16 input, and which input rows get zero gradient?
   <details><summary>Answer</summary>

   $\lfloor (16 - 3)/2 \rfloor + 1 = 7$. The windows start at rows 0, 2, …, 12 and cover rows 0–14, so row 15 (and column 15) never enters any window and gets exactly zero gradient, because $(n + 2p - f) = 13$ is not divisible by 2.
   </details>

3. Why is the input gradient of a convolution a "full" convolution with the 180°-rotated kernel, while the forward pass doesn't flip anything?
   <details><summary>Answer</summary>

   Each input pixel contributed to output $(i, j)$ through kernel entry $(h - i, w - j)$, so collecting its gradient sums $dY[i,j]\,W[h-i, w-j]$, which is a true convolution (kernel index runs opposite to the output index). Expressed as a cross-correlation, that is the rotated kernel over $dY$ padded by $f-1$.
   </details>

4. Predict what happens to the gradient check of `MaxPool2d` if the input contains two equal values in one window.
   <details><summary>Answer</summary>

   The numerical gradient is ill-defined: nudging either tied value by $+\varepsilon$ makes it the max, so finite differences give a different (split or shifted) answer from your analytic routing, and the check fails even though the code may be correct. Use distinct random values.
   </details>

5. LeNet's conv2 costs 240k multiply-adds and its first FC layer 48k, yet the FC layer has about 20× more parameters. Explain the asymmetry.
   <details><summary>Answer</summary>

   A conv weight is reused at every output position (100 positions for conv2), so few weights do a lot of work. An FC weight is used exactly once per image, so parameters and multiply-adds are equal.
   </details>

6. Why is `im2col` much faster than the naive six-nested-loop convolution, even though it does the same arithmetic plus a copy?
   <details><summary>Answer</summary>

   It turns the work into one large matrix multiply, which your cache-blocked, multithreaded `gemm` executes at a high fraction of peak. The naive loops have poor memory locality and no blocking, and the extra copy is cheap by comparison except for very skinny shapes like conv1.
   </details>

7. Why must BatchNorm2d compute statistics per channel over (N, H, W) rather than per (C, H, W) position?
   <details><summary>Answer</summary>

   A channel is one feature detector applied everywhere, so all its positions share one distribution and one $\gamma, \beta$. Per-position statistics would break translation equivariance and give each pixel only N samples, which makes the estimates noisy.
   </details>

## Further reading

- Andrew Ng, *Convolutional Neural Networks* (DeepLearning.AI), Week 1: "Edge Detection Example", "More Edge Detection", "Padding", "Strided Convolutions", "Convolutions Over Volume", "One Layer of a Convolutional Network", "Simple Convolutional Network Example", "Pooling Layers", "CNN Example", "Why Convolutions?".
- Yann LeCun, Léon Bottou, Yoshua Bengio, Patrick Haffner, "Gradient-Based Learning Applied to Document Recognition" (Proc. IEEE, 1998). LeNet-5.
- Vincent Dumoulin, Francesco Visin, "A guide to convolution arithmetic for deep learning" (2016), arXiv:1603.07285. Output-size arithmetic for every padding/stride case, with diagrams.
- Kumar Chellapilla, Sidd Puri, Patrice Simard, "High Performance Convolutional Neural Networks for Document Processing" (2006). The unrolling (`im2col`) idea.
- Ian Goodfellow, Yoshua Bengio, Aaron Courville, *Deep Learning* (MIT Press, 2016), Chapter 9 "Convolutional Networks".
