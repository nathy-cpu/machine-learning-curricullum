# 04-01: Vectorization & Logistic Regression as a Neural Net

> Deep learning is mostly matrix multiplication. Part A: you write the single kernel that
> decides how fast everything in courses 04–08 trains. That is a single-precision `gemm`, taken
> from a textbook triple loop to a cache-blocked, packed, multithreaded routine, measured
> against your CPU's theoretical peak. Part B: you revisit logistic regression (which
> you already built in 01-03) through the deep-learning lens. It becomes a one-neuron network
> on a computation graph, vectorized over thousands of 3072-dimensional CIFAR-10 images, on a
> "cat vs. non-cat" task. You will find out what a linear model can and cannot do with raw pixels.

**Syllabus coverage:** DL1 modules 1 (introduction) and 2 (logistic regression as a NN,
vectorization) · **Prerequisites:** 01-01 (`plot`, `rng`), 01-03 (logistic regression,
decision boundaries), 02-02 (multi-series curves), 03-01 (`image` grids) · **Dataset:**
CIFAR-10 binary (`data/cifar-10-batches-bin/`) · **New in core/:** `gemm` (+ thread pool),
`cifar` · **Estimated time:** 20–30 h (about 2/3 of it on `gemm`) · **Core path:** ~16–24 h
(all steps except 4, 8, 14); full: ~20–30 h

## What you will learn

- What "vectorization" actually means for performance: SIMD lanes, FMA units, caches and
  threads. It is not about whether a `for` loop appears in your source.
- How to measure performance honestly (GFLOPS, medians, warm-up, the roofline idea), and how
  to read compiler vectorization reports.
- Loop ordering, data packing, cache blocking, register blocking and row-block parallelism
  for matrix multiplication.
- The DL vocabulary: neuron, activation, forward/backward propagation, computation graph,
  cost vs. loss, learning rate as a hyperparameter.
- Logistic regression as a single sigmoid neuron, with gradients derived on a computation graph
  and vectorized over $m$ examples.
- The layout convention you will use for the rest of the curriculum (examples as rows).

## Background

### Why deep learning, why now (module 1)

A neural network is a composition of simple units. Each one computes a weighted sum of its
inputs plus a bias and passes it through a nonlinearity. In Andrew Ng's housing example,
"size", "#bedrooms", "zip code" and "wealth" feed hidden units that might learn concepts like
"family size" or "walkability". The point is that you do **not** design those features: the
network learns whatever intermediate features help predict $y$.

Most of deep learning's economic value so far comes from **supervised learning**: learning a
mapping $x \to y$ from labelled pairs. Standard (fully connected) networks handle *structured*
data (tables). Convolutional nets (course 07) handle images. Recurrent nets and
Transformers (course 08) handle sequences. *Unstructured* data (pixels, audio, text) is where
deep nets clearly beat classical methods.

Why did it take off in the 2010s? Ng's plot: as the amount of labelled data grows, classical
algorithms plateau, while larger neural networks keep improving. Three drivers made those
large networks practical:

- **data**: digitization produced huge labelled datasets;
- **compute**: GPUs, and for you a carefully written `gemm`;
- **algorithms**: for example replacing sigmoid with ReLU, so gradients don't vanish
  in the flat tails. Faster training means faster iteration around the
  *idea → code → experiment* loop.

This project focuses on the compute leg.

### Floating-point throughput of your CPU

A matmul $C \mathrel{+}= AB$ with $A \in \mathbb{R}^{M\times K}$ and $B \in \mathbb{R}^{K \times N}$
performs $MNK$ multiply-adds, which is $2MNK$ floating-point operations (FLOPs). Performance is
reported in GFLOPS $= 2MNK / (\text{seconds} \cdot 10^9)$.

Theoretical peak per core is
$$\text{FLOP/cycle} = (\#\text{FMA units}) \times (\text{lanes per vector}) \times 2,$$
because one fused multiply-add ($a \leftarrow a + b\cdot c$, a single instruction with a single
rounding) counts as two FLOPs. For `float`: a 256-bit AVX2 register holds 8 lanes and a 512-bit
AVX-512 register holds 16.

Your i7-1165G7 (Tiger Lake) supports AVX-512. On Intel's *client* cores of this generation,
the two 256-bit FMA units are generally documented to fuse into **one** 512-bit FMA unit.
That would give about 32 FP32 FLOP/cycle per core either way (2 × 8 × 2 with AVX2, or
1 × 16 × 2 with AVX-512), so AVX-512 would not double the peak here. Check this
yourself in Intel's optimization manual or a microarchitecture reference rather than trusting
this paragraph. Multiply by the clock (all-core turbo is roughly 4 GHz on paper and lower
under sustained vector load and laptop thermals) and by 4 cores. That gives a **paper peak on
the order of 400–500 GFLOPS**, and what you can sustain is lower. Do the calculation yourself in
`NOTES.md` and treat it as a ceiling, not a target. Getting a good fraction of it (even 30–50%)
from hand-written C++ is a real achievement.

### Memory hierarchy (per core unless noted)

| Level | Size on this CPU | Rough latency | What it means for you |
| --- | --- | --- | --- |
| Registers | 16 ymm (AVX2) / 32 zmm (AVX-512) | 0 | the micro-kernel's accumulators live here |
| L1d | 48 KB | ~5 cycles | a few small panels of A and B |
| L2 | 1.25 MB | ~15 cycles | a packed block of A |
| L3 | 12 MB shared | ~40+ cycles | a packed block of B |
| DRAM | 15 GB | ~100 ns | bandwidth-bound tens of GB/s |

Matmul does $O(n^3)$ arithmetic on $O(n^2)$ data, so in principle each loaded value can be
reused $O(n)$ times. A naive loop throws that reuse away by streaming through memory in the
wrong order. **Blocking** splits the matrices into tiles that fit a cache level, so a tile is
loaded once and reused many times before it is evicted. **Packing** copies a tile into a
contiguous buffer in exactly the order the inner kernel reads it, which gives unit-stride
loads and no TLB or cache-associativity surprises. **Register blocking** computes a small
$m_r \times n_r$ block of $C$ (e.g. $6\times16$ or $4\times 32$) entirely in registers, so
each loaded element of A and B feeds several FMAs.

Elementwise ops ($y = \sigma(x)$, $y = ax + y$) do $O(1)$ FLOPs per element loaded, so they are
**memory-bound**: their speed is set by bandwidth, not by FMA units. The **roofline model**
expresses this as attainable GFLOPS $= \min(\text{peak},\ \text{bandwidth} \times
\text{arithmetic intensity})$. Keep it in mind when you decide what is worth optimizing.

### "Avoid explicit for-loops", translated to C++

In the course, vectorizing NumPy code gives ~300× speedups because each Python-level loop
iteration costs microseconds of interpreter overhead, while `np.dot` runs optimized compiled
code. In C++ a loop is already compiled, so the lesson becomes: **express the computation as
whole-array operations on contiguous data, and hand those to a few well-optimized kernels**
(`gemm`, fused elementwise loops). The kernels are full of `for` loops. What matters is that
they are SIMD-friendly, cache-friendly and threaded, and that you call them once per *batch*,
not once per *example*. Expect a much smaller gap between "per-example loops" and
"vectorized" than in Python. Measuring that gap is part of this project.

### Logistic regression as a neural network (module 2)

Notation (course): one example $x \in \mathbb{R}^{n_x}$, label $y \in \{0,1\}$, $m$ training
examples. The single neuron computes
$$z = w^\top x + b,\qquad a = \hat y = \sigma(z) = \frac{1}{1+e^{-z}},$$
and the **loss** for one example is the binary cross-entropy
$\mathcal{L}(a, y) = -\big(y\log a + (1-y)\log(1-a)\big)$. The **cost** is the average over the
training set, $J(w,b) = \frac1m\sum_i \mathcal{L}(a^{(i)}, y^{(i)})$. ("Loss" is per example,
"cost" is per training set. Ng is strict about this.) $J$ is convex in $(w,b)$, which is why
squared error is *not* used here: combined with the sigmoid it gives a non-convex cost.

**Computation graph.** Write the forward pass as a chain of nodes:
$x, w, b \to z \to a \to \mathcal{L}$. Backprop walks the graph right-to-left, multiplying local
derivatives (chain rule). Course notation: `dz` means $\partial \mathcal{L}/\partial z$ (or
$\partial J/\partial z$ in the vectorized form), and likewise for `dw`, `db`.

*Exercise (on paper):* derive $\frac{\partial\mathcal{L}}{\partial a}$, $\frac{\partial a}{\partial z}$,
then $dz$, $dw$, $db$ for one example. Then vectorize over $m$ examples in **both** layouts
below, checking every shape.

<details><summary>Check your derivation</summary>

$\frac{\partial\mathcal{L}}{\partial a} = -\frac{y}{a} + \frac{1-y}{1-a}$, $\sigma'(z) = a(1-a)$, so
$dz = a - y$. Then $dw = x\,dz$, $db = dz$.

Course layout (examples are columns, $X \in \mathbb{R}^{n_x \times m}$):
$Z = w^\top X + b$ ($1\times m$), $A = \sigma(Z)$, $dZ = A - Y$, $dw = \frac1m X dZ^\top$,
$db = \frac1m \sum_i dZ^{(i)}$.

Row layout (examples are rows, $X \in \mathbb{R}^{m \times n_x}$, weights as a $1\times n_x$ row
$W$): $Z = XW^\top + b$ ($m\times 1$), $A = \sigma(Z)$, $dZ = A - Y$,
$dW = \frac1m dZ^\top X$ ($1 \times n_x$), $db = \frac1m\sum_i dZ_i$.
</details>

### The layout convention for this curriculum

The course stacks examples as **columns**. You will stack them as **rows** (batch-first),
because that is how PyTorch, your loaders, and later `N×C×H×W` image batches work, and because
one example is then a contiguous row in memory. Weight matrices keep the course shape
$n_{\text{out}} \times n_{\text{in}}$, so every course formula translates by transposing
activations:

| Quantity | Course (examples in columns) | Here (examples in rows) |
| --- | --- | --- |
| Input batch | $X: n_x \times m$ | $X: m \times n_x$ |
| Weights | $W: n_{\text{out}} \times n_{\text{in}}$ | same |
| Pre-activation | $Z = WA_{\text{prev}} + b$ | $Z = A_{\text{prev}}W^\top + b^\top$ (bias broadcast over rows) |
| Weight gradient | $dW = \frac1m dZ\,A_{\text{prev}}^\top$ | $dW = \frac1m dZ^\top A_{\text{prev}}$ |
| Bias gradient | sum $dZ$ over columns | sum $dZ$ over rows |
| Upstream gradient | $dA_{\text{prev}} = W^\top dZ$ | $dA_{\text{prev}} = dZ\,W$ |

Notice that the forward pass needs $A B^\top$, the weight gradient needs $A^\top B$, and the
input gradient needs $AB$. Your `gemm` therefore needs transpose flags, and its packing
step is where transposes get handled.

## The data

CIFAR-10 binary version (`data/cifar-10-batches-bin/` after unpacking; see `data/README.md`):

- `data_batch_1.bin` … `data_batch_5.bin` (10,000 images each) and `test_batch.bin` (10,000).
  `batches.meta.txt` lists the class names: airplane, automobile, bird, **cat (label 3)**, deer,
  dog, frog, horse, ship, truck.
- Each record is 3073 bytes: 1 label byte, then 1024 red, 1024 green, 1024 blue bytes, each
  plane row-major 32×32. That is **planar (CHW)**, not interleaved. Each file is therefore
  exactly 30,730,000 bytes, so validate that, and validate labels < 10.
- Keep CHW in your loader (it matches the NCHW layout you will use for CNNs). Convert to your
  HWC `Image` (03-01) only for display.

**Task construction (binary, balanced).** Training: all 5,000 training cats plus 5,000 non-cats
sampled uniformly at random (seeded) from the other 45,000. Test: the 1,000 test cats plus
1,000 random test non-cats. Flatten each image to 3072 values and scale by $1/255$. The
balance makes accuracy meaningful (50% = chance). Without it, "always non-cat" scores 90%.

Note that a "non-cat" class made of 9 very different classes is hard for a linear model. Dogs in
particular look like cats at 32×32. Also note that this is the course's cat classifier on a
harder, more varied dataset than the course's small 64×64 set.

## Step-by-step

### Step 1: Benchmark harness

**Goal:** a timing utility you trust before you optimize anything.

Build a `Timer` on `std::chrono::steady_clock`, plus a `benchmark(fn, min_repeats, min_seconds)`
helper that runs a warm-up call, then repeats until both limits are met and returns the
**median** time. Print GFLOPS and keep a CSV of `(variant, M, N, K, seconds, gflops)` so you can
plot later.

Hints: make sure the compiler cannot delete the work. Consume the result, e.g. by summing a
few entries of $C$ into a value you print. Fill inputs with seeded random values in $[-1,1]$,
not zeros: some CPUs handle zeros and denormals at different speeds.

✅ **Checkpoint:** timing the same call 10 times gives a spread of a few percent (more if the
laptop is on battery; note this). Your CSV writer round-trips through your `csv` reader.

### Step 2: Reference matmul and the correctness harness

**Goal:** a slow but obviously correct reference, plus tests every later variant must pass.

Write `matmul_ref` that accumulates in `double`. Write a test that compares a candidate kernel
against it for many shapes, **including odd and prime sizes** (1, 2, 3, 7, 17, 31, 33, 63, 65,
100, 127, 129, 255, 257) and non-square combinations ($M\neq N\neq K$). Compare with a
relative error such as $\max|C - C_{\text{ref}}| / \max|C_{\text{ref}}|$.

✅ **Checkpoint:** the naive `float` ijk loop passes with relative errors around $10^{-7}$–$10^{-6}$.
The error grows slowly with $K$, because float rounding accumulates along the dot product.
Pick a tolerance like $10^{-5}$ and justify it in `NOTES.md`.

### Step 3: Naive vs. reordered loops; compiler flags

**Goal:** see the first big wins and learn to read the compiler's vectorization report.

1. Naive **ijk** (`C[i][j] += A[i][k]*B[k][j]`): the inner loop walks a *column* of B with
   stride $N$, so nearly every access misses cache at large $N$.
2. **ikj**: hoist `A[i][k]`, and the inner loop streams a row of B and a row of C with unit
   stride. It is trivially vectorizable.

Build both at `-O0`, `-O2`, `-O3`, and `-O3 -march=native`. Compile with
`-fopt-info-vec-optimized` (and `-fopt-info-vec-missed`) and find the line that says your
inner loop was vectorized and with what vector width. GCC may prefer 256-bit vectors on this
CPU even with `-march=native`. Try `-mprefer-vector-width=512` and measure; don't assume it helps.

✅ **Checkpoint:** ijk is around 1 GFLOPS or less and collapses at 1024+ (cap naive runs at
1024, since 2048 can take minutes). ikj with `-O3 -march=native` is several times to ~10×+
faster, roughly several to ~20 GFLOPS single-threaded. Your numbers will differ. Record them.

### Step 4: Transposed B and the reassociation lesson (optional)

**Goal:** understand why "dot-product form" doesn't vectorize by default.

Implement $C = A B^\top$ directly (both operands read row-wise, so the inner loop is a dot
product). Check the vectorization report. A float sum reduction is **not** auto-vectorized
under strict IEEE semantics, because vectorizing reorders additions. Try `-ffast-math` (or the
narrower `-fassociative-math -fno-signed-zeros -fno-trapping-math`) on this one file, measure,
and check that results change in the last bits. Alternatively, keep several independent partial
sums by hand.

✅ **Checkpoint:** you can explain in two sentences why the reduction loop didn't vectorize
and what you traded to make it vectorize. Do **not** turn on `-ffast-math` globally. It breaks
`std::isnan` checks and can change the numerics in your loss functions.

### Step 5: Packing, cache blocking and a register micro-kernel

**Goal:** the main single-thread kernel.

Structure (Goto/BLIS style, simplified):

```text
for jc in 0..N step NC:            # B block (KC x NC) -> fits L3
  for pc in 0..K step KC:          # pack B[pc:pc+KC, jc:jc+NC] into panels of NR columns
    for ic in 0..M step MC:        # pack A[ic:ic+MC, pc:pc+KC] into panels of MR rows -> fits L2
      for jr in 0..NC step NR:     # one B panel (KC x NR) -> stays in L1
        for ir in 0..MC step MR:
          micro_kernel(KC, packedA_panel, packedB_panel, C block MR x NR)
```

The micro-kernel keeps an `MR × NR` accumulator tile (e.g. `float acc[MR][NR]`) and, for each
$k$, does an outer-product update with one column of the A panel and one row of the B panel. It
is plain C++ that the compiler can vectorize along `NR`, and at `-O3` the accumulators often
stay in registers. Choose `NR` as a multiple of the vector width (16 or 32 floats) and `MR` so
that `MR × NR / lanes` accumulators fit the register file with room to spare (e.g. 6×16 with
AVX2 is 12 ymm registers).

Starting block sizes to tune from: `KC = 256`, `MC = 64–128`, `NC = 1024–4096`. Sanity-check them
against the cache table: a B panel of `KC × NR` floats is 16 KB (fits L1), and an A block
`MC × KC` is 64–128 KB (fits L2).

Packing handles **edges** (pad partial panels with zeros) and **transposes** (read A or B
transposed while packing), so the micro-kernel only ever sees one layout. This is the design
that makes the transpose flags in Step 7 nearly free.

✅ **Checkpoint:** passes all Step 2 shapes. Single-threaded it beats ikj at 512+ by a clear
margin, typically reaching a few tens of GFLOPS on one core. Look at the assembly
(`objdump -d` or `-S`) of the micro-kernel and confirm it contains `vfmadd…ps` instructions on
`ymm`/`zmm` registers.

### Step 6: Threads and a tiny thread pool

**Goal:** use all 4 cores without spending the gain on thread start-up.

First, the simple version: split the `ic` loop (row blocks of C) across `std::thread`s. Each
thread writes disjoint rows of $C$, so no locking is needed, but each thread needs its own A
packing buffer. Measure 1, 2, 4 and 8 threads. Hyper-threads (8) usually help little for
FMA-bound code.

Then the reusable version: a `ThreadPool` with persistent workers and a
`parallel_for(begin, end, fn)` that splits a range into chunks and blocks until all are done.
Creating threads per call costs tens of microseconds, which is fine for one 2048³ matmul but
not for the thousands of small matmuls per training epoch you will run later.

```cpp
class ThreadPool {
public:
    explicit ThreadPool(unsigned n_threads);
    unsigned size() const;
    // Calls fn(chunk_begin, chunk_end) on worker threads; returns when all chunks are done.
    void parallel_for(std::size_t begin, std::size_t end,
                      const std::function<void(std::size_t, std::size_t)>& fn);
};
ThreadPool& default_pool();   // process-wide, size configurable (you'll need that in 05-03)
```

Hints: C++20 gives you `std::jthread`, `std::latch` (wait for N chunks), and
`std::condition_variable` (wake workers). Add a size threshold so tiny matmuls run on the
calling thread. Make the number of threads settable at runtime, with a per-thread override
(e.g. `thread_local`) so one trial can say "use 1 thread". In 05-03 you will run parallel
hyperparameter trials, and nested parallelism will oversubscribe the cores. Also make
`parallel_for` called from *inside* a pool worker run inline on that worker: otherwise a nested
call waits for workers that are all busy waiting, and the program deadlocks.

✅ **Checkpoint:** tests pass with 1–8 threads (run them under `-fsanitize=thread` once). On
4 threads, large sizes get roughly 3–4× the single-thread throughput if the laptop isn't
throttling, so expect tens of GFLOPS, possibly 100+. Thermal throttling during long runs is
normal: watch for decreasing GFLOPS over consecutive repeats.

### Step 7: The `gemm` API, benchmark sweep and peak comparison

**Goal:** the final, reusable interface plus a performance report.

Expose a BLAS-like signature (row-major):

```cpp
// C = alpha * op(A) * op(B) + beta * C,  op(X) = X or X^T
// op(A) is M x K, op(B) is K x N, C is M x N; lda/ldb/ldc are row strides.
void gemm(bool trans_a, bool trans_b, int M, int N, int K,
          float alpha, const float* A, int lda, const float* B, int ldb,
          float beta, float* C, int ldc);
```

`beta = 1` (accumulate) is what backprop needs for gradient accumulation. `beta = 0` must
*ignore* the old contents of C, even NaNs. Consider writing the kernel as a template over the
scalar type (instantiate `float` and `double`). You will want a `double` engine for gradient
checking in 05-01, and the blocked C++ code works for both.

Test all four `(trans_a, trans_b)` combinations, `alpha/beta` values, non-trivial `ld*`
(sub-matrices), and the odd sizes. Then benchmark every variant for $N = 64, 128, 256, 512,
1024, 2048$ (square), plus a few DL-shaped cases such as $(M,N,K) = (128, 256, 784)$ and
$(256, 10, 128)$. Plot GFLOPS vs. size with your `plot` module (one line per variant; use
$\log_2 N$ on the x-axis by hand, since proper log axes arrive in 05-03), with a horizontal line
at your computed peak.

✅ **Checkpoint:** your `gemm` reproduces `checks/04-01_gemm.txt` exactly (all four transpose
combinations, padded `ld*`, `beta = 0` with NaN in C; format: `checks/README.md`).
`out/gemm_gflops.ppm` shows a clear ladder: naive ≪ ikj < blocked < blocked +
threads. Small sizes (64) are far below peak for every variant, because there is too little
work to amortize packing and threading. `NOTES.md` states your best GFLOPS and the fraction of
paper peak, hedged with the clock speed you think you were running at.

### Step 8: Elementwise kernels and memory bandwidth (optional)

**Goal:** learn which operations are compute-bound and which are memory-bound.

Benchmark over array sizes from 4 KB to 256 MB:

- `saxpy` ($y \leftarrow \alpha x + y$): report GB/s moved ($3 \times 4$ bytes per element:
  two reads, one write).
- sigmoid over an array: a scalar loop with `std::exp` vs. the same loop compiled with
  `-fno-math-errno` (lets GCC call glibc's vectorized math routines; check the report). Also try
  a split version (compute `exp` into a temp array, then the division).
- strided access: sum every $s$-th element for $s = 1, 2, 4, …, 64$.

Plot GB/s vs. array size. You should see steps where the working set leaves L1 (48 KB), L2
(1.25 MB) and L3 (12 MB).

✅ **Checkpoint:** in-cache `saxpy` is many times faster than from DRAM. DRAM-sized runs reach
a bandwidth in the tens of GB/s (measure; don't expect the LPDDR4x spec number). You can explain
with the roofline why a fused `bias + ReLU` pass is worth more than optimizing `exp`.

### Step 9: CIFAR-10 loader

**Goal:** `core/cifar`: a validated loader for the binary format.

```cpp
struct CifarSet { std::vector<float> images;  // N x 3 x 32 x 32, CHW per image, raw 0..255
                  std::vector<std::uint8_t> labels; std::size_t n; };
CifarSet load_cifar10(const std::filesystem::path& file);          // one batch file
CifarSet load_cifar10_train(const std::filesystem::path& dir);     // all 5 batches
```

Validate file size (multiple of 3073), label range, and fail with a message naming the file.
Write `to_image(const CifarSet&, i)` that converts CHW to your HWC `Image`.

✅ **Checkpoint:** a 10×10 grid (`image` from 03-01, upscaled 2–3× with nearest-neighbour)
with one row per class shows recognizable planes, cars, cats… in the right colours. If they look
like tinted static, you interleaved the planes. Label counts are 5,000 per class in train and
1,000 in test.

### Step 10: The cat vs. non-cat dataset

Build the balanced subsets described in *The data* with a seeded RNG (your `rng` sampling
without replacement). Produce $X_{\text{train}}$ ($10000 \times 3072$, row-major, scaled to
$[0,1]$) and $Y_{\text{train}}$ ($10000 \times 1$), and the same for test.

✅ **Checkpoint:** 50/50 label balance in both sets. A grid of 20 random "cats" and 20 random
"non-cats" looks right. Pixel mean is roughly 0.45–0.5. Memory for $X_{\text{train}}$ is about
123 MB in float.

### Step 11: Loop implementation (the "unvectorized" baseline)

**Goal:** a direct transcription of the per-example math, as in the course's first version.

Implement one gradient-descent iteration with explicit loops: for each example $i$, compute
$z^{(i)}$ with a loop over features, then $a^{(i)}$, accumulate the loss, and accumulate
$dw_j \mathrel{+}= x^{(i)}_j\,dz^{(i)}$ in a loop over features. Initialize $w = 0$, $b = 0$
(fine for logistic regression: there is no symmetry to break with a single neuron; 04-02
explains why this fails for hidden layers).

✅ **Checkpoint:** with $w=0, b=0$, the initial cost is exactly $\ln 2 \approx 0.6931$. After one
step the cost decreases (for a small learning rate like 0.005).

### Step 12: Vectorized implementation

**Goal:** the same iteration as whole-array operations.

Forward: $Z = XW^\top + b$ via your `gemm` (a matrix-vector product here), then a fused
sigmoid pass. Backward: $dZ = A - Y$, $dW = \frac1m dZ^\top X$ (another `gemm` with `trans_a`),
$db = \text{mean}(dZ)$. Compute the cost with a numerically safe log, e.g. clamp $a$ to
$[\epsilon, 1-\epsilon]$, or better, compute from $z$ directly:
$\mathcal{L} = \max(z,0) - zy + \log(1+e^{-|z|})$ (derive why this is equal and stable).

✅ **Checkpoint:** starting from the same $w, b$, one loop step and one vectorized step give
$w$ vectors that agree to ~$10^{-6}$ relative. Time 100 iterations of each: the vectorized
version is faster. The factor is probably single digits to tens (threads + SIMD + memory
order), not the ~300× of NumPy. Note that with one output neuron this is matrix-*vector* work,
which is memory-bound (Step 8), so your fancy blocking matters less here than for real layers.

### Step 13: Train, evaluate, compare learning rates

Train with batch gradient descent for ~2,000 iterations at $\alpha = 0.005$. Log the cost every
100 iterations and the train/test accuracy at the end (threshold $a > 0.5$). Then repeat with learning rates
$\{0.0005, 0.001, 0.005, 0.01, 0.05\}$ and plot all cost curves on one chart (multi-series from
02-02).

✅ **Checkpoint:** test accuracy lands roughly in the **65–70%** range: above chance, far from
useful. (Computed on this recipe with two different seeded subsets: about 68% test at
$\alpha = 0.005$–$0.01$ after 2,000 iterations, cost ≈ 0.59–0.60.) Training accuracy is only
about a point higher: at this point the model is limited by bias (one linear template), not
yet by variance. The cost curve for a too-large rate oscillates or plateaus high ($\alpha = 0.05$
jumps to a cost above 2 and ends below 60% accuracy). For a too-small rate it is still
dropping when training ends. A full 2,000-iteration run should take seconds to a
minute or so, not hours. If it's slow, profile.

### Step 14: Error analysis and weight visualization (optional)

1. Render a grid of the 32 most confidently *wrong* test images (highest $|a - y|$) with true
   label annotated (text from your `plot`).
2. Reshape $W$ (3072 values) back to $3 \times 32 \times 32$, rescale to $[0,1]$ by min/max, and
   view it upscaled. This is the single "template" the model correlates every image with.

✅ **Checkpoint:** the weight image looks like a blurry, smooth colour blob: mostly a colour and
brightness prior (e.g. a centre-vs-background or colour-channel contrast), not a cat. Mistakes
cluster on dogs and on images whose colour distribution resembles typical cats. This is
why the linear model tops out below 70%: it can only score images by one global pixel template.
`NOTES.md` explains this in your own words.

## Experiments

1. **Thread scaling:** GFLOPS for 1, 2, 3, 4, 6, 8 threads at $N=1024$. Where does it stop
   scaling, and why might 8 not beat 4?
2. **Block-size tuning:** grid-search `KC` and `MC` at $N=1024$. Does the best `KC × NR` panel
   fit in L1 as predicted?
3. **Transposes:** do all four `(trans_a, trans_b)` combinations run at similar speed for
   $N=1024$? If one is slower, is the packing step the culprit?
4. **DL-shaped matmuls:** for $(M,N,K)=(64, 256, 784)$ and $(64, 10, 128)$, what fraction of peak
   do you get? What does that predict for training small MLPs with small mini-batches?
5. **Input scaling:** train cat-vs-non-cat with raw $[0,255]$ inputs at the same learning rate.
   What happens and why? Then try per-feature mean subtraction (computed on train only) on top of
   $/255$. Does it converge faster? (Preview of "normalizing inputs" in 05-01.)
6. **Data size:** train on 1,000 / 3,000 / 10,000 examples. How do train and test accuracy move?
   Connect to the bias/variance diagnostics of 02-02.

## Common pitfalls

- Benchmarking a Debug build, or with the CPU in power-saving mode. Always print the build type
  at program start.
- Letting the optimizer remove the work you are timing (results never used).
- Forgetting that `beta = 0` must overwrite C. Uninitialized memory then produces random NaNs
  only sometimes.
- Data races from sharing one packing buffer across threads. Each worker needs its own
  (`thread_local` or per-chunk).
- Interleaving CIFAR as RGBRGB… when it is planar RRR…GGG…BBB.
- Computing $\log(1-a)$ when $a$ rounds to exactly 1.0f: the cost becomes `inf`, then gradients NaN.
- Evaluating on the training subset by accident (test cats are in `test_batch.bin` only).
- Comparing a learning-rate sweep with different random subsets. Fix the seed.

## Stretch goals

- **Explicit SIMD:** write the micro-kernel with intrinsics from `<immintrin.h>` (that is a
  compiler-provided header, not a library, so it is within the rules). Compare `__m256` (AVX2)
  and `__m512` (AVX-512) variants. Keep the portable C++ kernel as a fallback.
- Pack B once and reuse it across calls when the same weight matrix is multiplied repeatedly.
- Add a fast path for matrix-vector products.
- A roofline plot: put each of your kernels as a point (arithmetic intensity, GFLOPS) under the
  peak/bandwidth roof.

## Done when

- [ ] `gemm` passes correctness tests on odd sizes, all transpose combinations, alpha/beta, and
      strided sub-matrices, for 1–8 threads.
- [ ] `out/gemm_gflops.ppm` compares all variants, and `NOTES.md` contains your peak calculation
      and best measured fraction of it.
- [ ] (Optional, Step 8) Bandwidth-vs-size plot shows the cache steps.
- [ ] `cifar` loader validates its input and renders a correct class grid.
- [ ] Loop and vectorized logistic regression agree numerically. Timing comparison recorded.
- [ ] Cost curves for ≥ 4 learning rates and test accuracy reported. (Optional, Step 14)
      misclassified grid and weight image saved, with a written explanation of the
      below-70% ceiling.
- [ ] **Promote to `core/`:** `gemm` (+ `ThreadPool`/`default_pool()`, `Timer`/`benchmark`)
      and `cifar`, each with tests.

## Self-check quiz

**Before you start**

1. In the naive `ijk` loop `C[i][j] += A[i][k]*B[k][j]` on row-major arrays, which operand does the innermost loop read with a large stride, and what stride?

   <details><summary>Answer</summary>

   B: the inner loop over `k` walks down a column of B, so consecutive reads are $N$ elements apart. A's row and C's element are accessed with unit stride or not at all.

   </details>

2. For one example of logistic regression with $a = \sigma(z)$ and binary cross-entropy loss, what is $\partial\mathcal L/\partial z$?

   <details><summary>Answer</summary>

   $a - y$. The $\frac{1}{a(1-a)}$ from the loss cancels the sigmoid's derivative $a(1-a)$.

   </details>

3. How many bytes does a $1000\times1000$ `float` matrix take, and does it fit in this CPU's 1.25 MB L2 cache?

   <details><summary>Answer</summary>

   $10^6 \times 4$ B = 4 MB, so no. It doesn't fit in L2 and only a third of it fits in the 12 MB L3 alongside anything else. This is why blocking works on tiles, not whole matrices.

   </details>

**After you finish**

1. Quick estimate: at a sustained 100 GFLOPS, how long does one $2048^3$ matmul take?

   <details><summary>Answer</summary>

   $2 \cdot 2048^3 \approx 1.7\times10^{10}$ FLOPs, so about 0.17 s. If yours takes 2 s, you are near 9 GFLOPS.

   </details>

2. Why are the transpose flags of your `gemm` nearly free once packing exists?

   <details><summary>Answer</summary>

   Packing copies each tile into the exact order the micro-kernel reads. Reading the source row-wise or column-wise only changes the packing loop, and the micro-kernel always sees the same layout. The extra cost is a strided read during an $O(n^2)$ copy that is amortized over $O(n^3)$ work.

   </details>

3. Predict what happens if your `beta = 0` path computes `C = alpha*AB + 0*C` instead of ignoring C.

   <details><summary>Answer</summary>

   If C holds uninitialized memory containing NaN or Inf, `0*NaN = NaN` and `0*Inf = NaN`, so random entries of the result become NaN, but only sometimes, depending on what was in memory. That is the hardest kind of bug to reproduce.

   </details>

4. Why is the forward pass of one-neuron logistic regression on $10000\times3072$ inputs memory-bound, while a $1024^3$ matmul is compute-bound?

   <details><summary>Answer</summary>

   $XW^\top$ with one output is a matrix-vector product: each 4-byte element of X is loaded once for 2 FLOPs (0.5 FLOP/byte), so bandwidth limits it. A square matmul reuses each loaded element $O(n)$ times, so the FMA units limit it.

   </details>

5. With $w = 0, b = 0$, why is the initial cost exactly $\ln 2$?

   <details><summary>Answer</summary>

   Every $z = 0$, so every $a = 0.5$ and every example's loss is $-\ln 0.5 = \ln 2$, whatever the label. The average is also $\ln 2 \approx 0.6931$.

   </details>

6. Predict what happens if you train on raw $[0,255]$ pixels with the same $\alpha = 0.005$ that worked for $[0,1]$ inputs.

   <details><summary>Answer</summary>

   The gradient $dW = \frac1m dZ^\top X$ is 255× larger, and each weight change moves $z$ by 255× more per unit of weight, so the effective step on $z$ is about $255^2 \approx 65{,}000$× larger. The cost jumps, saturates (huge $|z|$) and oscillates instead of decreasing. You need a learning rate about $10^4$–$10^5$ times smaller, or you rescale the inputs.

   </details>

7. Why do 8 threads on this 4-core/8-thread CPU usually not beat 4 threads for a well-blocked `gemm`?

   <details><summary>Answer</summary>

   Two hyper-threads on one core share its FMA units and caches. A good micro-kernel already keeps the FMA units busy from one thread, so a second thread adds cache contention without adding arithmetic throughput.

   </details>

8. Why does logistic regression on raw pixels top out below 70% on cat vs. non-cat even with more data?

   <details><summary>Answer</summary>

   It scores every image by one fixed pixel template $w^\top x$. A cat can be anywhere, in any pose and colour, and many dogs match the same template, so no single linear template separates the classes. More data reduces variance but not this bias.

   </details>

## Further reading

- Deep Learning Specialization, Course 1, Weeks 1–2: "What is a Neural Network?", "Why is Deep
  Learning taking off?", "Logistic Regression Cost Function", "Computation Graph",
  "Vectorization", "Broadcasting in Python".
- K. Goto and R. van de Geijn, "Anatomy of High-Performance Matrix Multiplication", *ACM TOMS*,
  2008. The packing and blocking scheme used here.
- F. Van Zee and R. van de Geijn, "BLIS: A Framework for Rapidly Instantiating BLAS
  Functionality", *ACM TOMS*, 2015. The micro-kernel idea.
- S. Williams, A. Waterman, D. Patterson, "Roofline: An Insightful Visual Performance Model for
  Multicore Architectures", *CACM*, 2009.
- U. Drepper, "What Every Programmer Should Know About Memory", 2007.
- Intel® 64 and IA-32 Architectures Optimization Reference Manual (for FMA port counts of your
  core generation).
- A. Krizhevsky, "Learning Multiple Layers of Features from Tiny Images", tech. report, 2009
  (the CIFAR-10 paper).
