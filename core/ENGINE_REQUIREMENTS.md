# Engine Requirements: What `tensor`, `autograd` and `nn` Must Support (04-03 → 09-02)

## 1. Purpose and how to use this document

You build the deep-learning engine in 04-03 and extend it through courses 05–08 and 09-02.
Each guide adds ops when it needs them, so it is easy to design 04-03 for MLPs and discover in
course 07 or 08 that the tensor layout, graph or module system can't take what's needed without
a rewrite. This document lists everything the later guides ask of the engine.

- **Before 04-03:** read Section 2 and Section 4. Items marked **[plan now]** are cheap to get
  right in 04-03 and expensive to retrofit. Skim the Section 3 tables.
- **At the start of 05, 07 and 08:** reread that course's entry in Section 4 and the matching
  tables, and add the ops (each with a `gradcheck` test) before the first project needs them.
- `07-03 Step 9` means the guide step that first needs the feature. "Gap" marks a feature no
  earlier guide tells you to build (Section 5).

You don't have to implement all of this in 04-03. You need a design that can **accept** it later.

## 2. Design decisions to make in 04-03

### 2.1 Storage, shape, strides, offset **[plan now]**

Use 04-03's `TensorImpl` (shared storage, `int64_t` shape and strides in elements, offset) and
make `reshape`, `transpose(d0, d1)`, `permute(dims)`, `slice(dim, start, end)` on **any** axis
and `expand` (stride 0) all views. Put a version counter on the storage (2.10).

```cpp
struct Storage { std::vector<real> data; std::uint64_t version = 0; };
struct TensorImpl {
    std::shared_ptr<Storage> storage;           // shared by all views
    std::vector<std::int64_t> shape, strides;   // stride 0 = broadcast dimension
    std::int64_t offset = 0;
    bool requires_grad = false, retains_grad = false;
    std::shared_ptr<TensorImpl> grad;           // leaves (and retain_grad non-leaves)
    std::shared_ptr<Node> grad_fn;              // null for leaves
};
```

**Forced by:** mini-batch slices (04-03 Step 10); `Flatten` (07-01 Step 9); BN2d via
`(N·H·W, C)` (07-01 Step 9); the YOLO head `(N, A(5+C), S, S)` → `(N, S, S, A, 5+C)` plus
slicing `tx, ty, tw, th, obj, cls` off the last axis (07-03 Step 9); gate slicing (08-01 Step 9);
`[B,C,T] ↔ [B,T,C]` (08-04 Step 7); head split `[B,T,d] → [B,h,T,dk]` (08-05 Step 3). If views
only work on axis 0, each of these becomes a hand-written copy op with its own gradcheck.

### 2.2 Contiguity: when to materialize

- Kernels call `contiguous()` on entry (04-03's rule), so stride-walking code lives only in
  views and `contiguous()`.
- **Exception [plan now]:** `matmul` accepts any operand whose last two dims have one unit
  stride and maps it to `gemm`'s `trans`/`ld` arguments. Transposed views are then free
  (04-03 Step 5, 07-04 Step 3 `EE^T`), and the head-split view `[B,h,T,dk]` (strides of the
  last two dims `h·dk, 1`) feeds `gemm` with `lda = h·dk` without a copy (08-05 Step 1).
- Merging heads (`transpose` then `reshape`) must copy. Measure it (08-05 Step 8).

### 2.3 Broadcasting and its gradient **[plan now]**

Implement general NumPy broadcasting in 04-03 (it's a stretch goal there): right-align shapes,
expand size-1 or missing dims via stride-0 views, one strided elementwise loop plus a fast path
for equal contiguous shapes. Every binary op's backward is `sum_to(grad, input_shape)`. None of
these fits 04-03's four allowed patterns:

| Pattern | Where |
| --- | --- |
| `[1,3,H,W] - [3,1,1]` (per-channel normalization inside the graph) | 07-04 Step 11 |
| `[B,B,1] - [B,1,B]` (triplet margins, if built by broadcasting) | 07-04 Step 3 |
| `[B,T,H] * [B,T,1]` (masked mean) | 08-02 Step 12 |
| `[B,Tx,Dh] + [B,1,Dh]` (additive-attention energies) | 08-03 Step 5 |
| `[B,h,Tq,Tk] + [B,1,1,Tk]` or `+ [Tq,Tk]` (masks) | 08-05 Steps 2 and 12 |
| `[B,T,d] + [T,d]` (positional encodings) | 08-05 Step 7 |

### 2.4 Scalar type and the double build **[plan now]**

`using real = float;` in one header, switched by `-DML_REAL=double` (05-01 Step 1). Never write
`float` in the engine; template `gemm` on the scalar (04-01 Step 7). Don't template `Tensor` or
add a runtime dtype: one `real` per build keeps kernels simple. Accumulate reductions in
`double` anyway. Serialized files carry a dtype code (05-03 Step 5) so a float checkpoint loads
into the double build; 05-01 Step 1 already compares "identical (converted) weights".

### 2.5 Integer data and masks **[plan now]**

Keep `Tensor` real-only and add one small non-differentiable index type for labels, token ids,
gather indices and argmax results. Masks are `real` tensors: 0/1 multiplicative, or 0/−1e9
additive (CONVENTIONS).

```cpp
struct Index { std::vector<std::int64_t> shape; std::vector<std::int32_t> data; };
Tensor softmax_cross_entropy(const Tensor& logits, const Index& labels,
                             const Tensor* row_weights = nullptr);     // mask or weights
Tensor index_select(const Tensor& x, int dim, const Index& idx);       // backward: scatter-add
Tensor embedding(const Tensor& weight, const Index& ids);              // [V,d],[B,T] -> [B,T,d]
```

Float-coded labels are a 04-03 pitfall, and later you need shaped integers: per-pixel labels
`[N,H,W]` (07-03 Step 12), token ids `[B,T]` (08-01 Step 6), lengths (08-02 Step 12),
max-pool argmax (07-01 Step 8). A full dtype system costs far more than this struct.

### 2.6 Graph ownership, accumulation, `retain_graph`

- Nodes hold strong handles to inputs, outputs hold `grad_fn`, the loss owns the graph,
  modules own parameters. Closures that need the output capture its **storage**, never the
  `TensorImpl` (04-03 Step 6). Iterative topological sort (08-01 graphs are long). Free each
  node's closure and inputs right after its backward runs. Live counters are `std::atomic`
  (05-03 Step 10).
- **[plan now]** Give `Node` a per-input `needs_grad` flag so VJPs skip work: no `dW` for frozen
  layers (06-02 Step 11 expects frozen fine-tuning to be "noticeably faster"), `dX` but no `dW`
  in style transfer (07-04 Step 11).
- Gradients **accumulate** into leaves across `backward()` calls (04-03 Step 4).
- **No guide needs `retain_graph` or double backward.** Multi-term losses are summed before one
  backward (06-03 Step 7, 07-03 Step 9, 07-04 Step 14); style targets are computed once under
  `no_grad` (07-04 Steps 12–13); gradcheck is one backward plus forward-only perturbations
  (05-01 Step 2); beam-search scoring is forward-only (08-03 Step 9). Skip higher-order grads.

### 2.7 `requires_grad`, leaves, freezing, `detach`, `no_grad`, `retain_grad` **[plan now]**

- Any leaf can require grad, not just parameters. `attach` records a node only if grad mode is
  on **and** some input requires grad. An image leaf with `requires_grad` under a frozen
  network (07-04 Step 11) is then a normal case.
- **Freezing** = `requires_grad = false`, honoured by autograd (no nodes upstream of the first
  trainable tensor) and by the optimizer (skip empty grads, 05-02 Step 2): 06-02 Step 11,
  07-02 Step 12, 07-04 Step 11, 08-02 Step 12. A frozen backbone also keeps its BN in eval mode
  (07-02 pitfalls), but `train()` recurses (05-01 Step 10), so add a `frozen` flag it respects.
- `NoGradGuard` uses a `thread_local` flag (05-03 Step 10). `detach()` shares storage and drops
  `grad_fn`: TBPTT (08-01 Step 10), constant targets (07-04 Steps 12–13).
- `retain_grad()` (08-01 Step 12): backward already keeps intermediate grads in a map keyed by
  `TensorImpl*`; a retaining tensor copies its entry into `impl->grad`. Keep that map reachable.

### 2.8 In-place ops

Allow in-place writes only under `no_grad`, on leaves or buffers, and throw otherwise. That
covers every guide: optimizer updates (05-02 Step 2), BN running stats (05-03 Step 3), gradcheck
perturbation (05-01 Step 2), early-stopping restore (05-01 Step 11), init (05-01 Step 4), loading
checkpoints (05-03 Step 5), FC weights copied into conv kernels (07-03 Step 6), pixel clamping
(07-04 Step 12). The storage `version` is cheap insurance: ops that save an input record its
version, and backward throws if it changed (an optimizer step between forward and backward).

### 2.9 Modules **[plan now]**

- `register_parameter`, `register_buffer` (05-03 Step 3) and `register_module`, all with dotted
  names (04-03 Step 8), plus `named_children()`. Walking children replaces forward hooks for
  `model_summary` (07-02 Step 3), per-layer statistics (05-01 Step 6), feature maps (07-01
  Step 13) and feature extraction (07-04 Step 11).
- `replace_module(name, m)`: transfer learning swaps the head (06-02 Step 11, 07-02 Step 12).
- `parameters()` deduplicates by `TensorImpl*`, so tied weights (08-05 stretch) step once.
- Recursive `train()`/`eval()` with the `frozen` exception (2.7).
- `Linear` takes `[..., in]` by flattening leading dims (08-03 Step 5, 08-04 Step 8, 08-05 Step 3).

### 2.10 Optimizer state, parameter groups, schedules **[plan now]**

05-02 Step 2's `Optimizer(std::vector<Tensor>, lr)` can't express no weight decay on
biases/BN/LN/embeddings (05-03 and 07-02 pitfalls, 08-05 Step 9), layer-wise learning rates
(07-02 stretch) or name-keyed state for resuming (07-02 Step 9). Schedules indexed by epoch
(05-02 Step 5) can't express a 100–200-step warm-up (08-05 Step 9, 07-02 Step 9).

```cpp
struct ParamGroup { std::vector<std::pair<std::string, Tensor>> params;
                    double lr_scale = 1.0, weight_decay = 0.0; };
class Optimizer { public:
    Optimizer(std::vector<ParamGroup> groups, double lr);
    virtual void step() = 0;                         // per-element state keyed by param name
    StateDict state_dict() const; void load_state_dict(const StateDict&); };
using Schedule = std::function<double(std::int64_t step)>;   // multiplier on base lr
Schedule warmup_cosine(std::int64_t warmup, std::int64_t total, double min_ratio = 0.0);
```

### 2.11 Data pipeline **[plan now]**

05-02 Step 6's `Dataset::get(i, real* x_out, int& label)` returns one input and one integer.
Later datasets return multi-hot vectors (06-03 Step 5), YOLO targets and masks (07-03 Step 8),
label maps (07-03 Step 12), variable-length sequences (08-01 Step 7, 08-03 Step 2) and label
strips (08-04 Step 5). Separate sampling from collation:

```cpp
struct Example { Tensor x; std::vector<Tensor> targets; Index ints; };
struct Batch   { Tensor x; std::vector<Tensor> targets; Index ints; Tensor mask; };
class Dataset  { public: virtual std::int64_t size() const = 0; virtual Example get(std::int64_t) const = 0; };
class Sampler  { public: virtual std::vector<std::int64_t> epoch_order(std::uint64_t epoch) = 0; };
using Collate = std::function<Batch(std::span<const Example>)>;   // stack, pad, build masks
```

Samplers cover shuffling (05-02), `MixedSampler` (06-02 Step 3), P×K batches (07-04 Step 3)
and contiguous streams (08-01 Step 8). Shuffles derived from `(seed, epoch)` make resume exact.

### 2.12 Serialization

Versioned, little-endian, name → (dtype, shape, data) (05-03 Step 5). Plan for parameters
**and** buffers (05-03); optimizer state by parameter name, step counter, scheduler step, epoch
and RNG state (07-02 Step 9, and the course 07 README asks for it every epoch); `strict = false`
partial loads that list missing and unexpected names (pretrained backbone + new head: 06-02
Step 12, 07-02 Step 12); dtype conversion (2.4); and a tensor ↔ file helper for caches (06-01
Step 1, 07-02 Step 12, 08-04 Step 6). Make your `Rng` state serializable.

### 2.13 Threads

| Concern | Rule | Forced by |
| --- | --- | --- |
| Grad mode, live counters | `thread_local` flag; `std::atomic` counters | 05-03 Step 10 |
| Scratch buffers | per worker (`gemm` packing, `im2col` columns), never `static` | 04-01 Step 6, 07-01 Step 6 |
| Pool re-entrancy **[plan now]** | `parallel_for` from inside a pool worker runs inline, else nested calls can deadlock | 05-03 Step 10 |
| Thread count | runtime setting with a `thread_local` override (1 thread per trial, single-image latency) | 05-03 Step 10, 06-01 Step 4 |
| Parallel trials | own `std::jthread`s, each with its own model, optimizer, RNGs, loader | 05-03 Step 9 |
| Hogwild word2vec | outside autograd: raw `real*` into storage, its own threads | 08-02 Step 4 |
| Background data thread | produces graph-free tensors; any storage pool must be thread-safe | 08-04 Step 6, 07-02 Step 2 |
| One parallel level | inside `gemm` only, never also over batch elements | course 07 README |

### 2.14 Performance hot spots

- **`gemm`** dominates 04–08. Keep the small-size threshold: many matmuls are skinny (per-step
  RNN matmuls in 08-01, single images in 06-01 Step 4). Add a FLOP/time counter (08-05 Step 8).
- **Conv:** `im2col` + `gemm` (07-01 Step 6), 1×1 without `im2col` (07-02 Step 5), per-image vs
  batch `cols` memory (07-01 Exp 4); depthwise conv is memory-bound (07-02 Step 10).
- **Batched matmul:** loop `gemm` over leading dims with pointer offsets (08-05 Step 1).
- **Fused ops** with hand-written VJPs: softmax-CE/BCE (04-03 Step 7), BatchNorm (05-03 Step 2),
  LayerNorm (08-05 Step 4), fused gate matmul (08-01 Step 9), bias+ReLU (04-01 Step 8).
- **Per-op overhead** (nodes, `std::function`, allocations) dominates small batches: 05-02 Step 7
  profiles `B = 1`, 08-01 Step 10 names "autograd node overhead". **[plan now]** Route all
  storage allocation through one function so a size-bucketed free list is a one-file change.
- **Elsewhere:** dense Adam on a 30k×100 embedding (08-02 pitfalls), `contiguous()` copies in
  attention (08-05 Step 8), augmentation cost in the loader (07-02 Step 2).

## 3. Inventory tables

### 3.1 Tensor creation and views

| Op / feature | Forward | Backward notes | First needed in | Also used in |
| --- | --- | --- | --- | --- |
| `zeros/ones/full/from_vector/randn` | allocate contiguous | leaves | 04-03 Step 2 | everywhere |
| `clone` | deep copy | identity | 05-01 Step 11 | 08-03 Step 8 (beam states) |
| `reshape` | view if contiguous, else copy | reshape back | 04-03 Step 2 | 07-01 Step 9, 08-04 Step 8, 08-05 Step 3 |
| `transpose(d0, d1)` | stride swap | transpose back | 04-03 Step 2 | 08-04 Step 7, 08-05 Step 3 |
| `permute(dims)` | stride permutation | inverse permutation | 04-03 | 07-01 Step 9, 07-03 Step 9 |
| `slice` on axis 0 | view | grad into zeros of input shape | 04-03 Step 2 | 04-03 Step 10, 05-02 Step 6 |
| `slice`/`split` on any axis | views | as above | 04-03 | 07-03 Step 9, 08-01 Step 9, 08-05 Step 3, 07-04 TV stretch |
| `index_select` by `Index` | copy rows | scatter-add | 04-03 Step 10 | 08-01 Step 6, 08-02 Step 12, 09-02 Step 8 |
| `concat(list, dim)` | copy | slice per input | 04-03 | 07-03 Step 13, 08-01 Steps 9 and 13, 08-03 Step 6 |
| `stack(list, dim)` | new axis + copy | unbind | 04-03 | 08-01 Step 10, 08-02 Step 12, 08-03 Step 5, 08-04 Step 8 |
| `expand`/`broadcast_to` | stride-0 view | `sum_to` | 04-03 Step 3 | 07-04 Step 11, 08-03 Step 5, 08-05 Steps 2, 7 |
| `contiguous` | copy if strided | identity | 04-03 Step 2 | every kernel |
| `detach` | same storage, no `grad_fn` | none | 04-03 Step 4 | 08-01 Step 10, 07-04 Step 12 |
| reverse along time | reverse `vector<Tensor>` | reverse grads | 08-01 Step 13 (length-aware) | 08-03 Step 6 |
| constant `pad` | copy into zeros | slice | 07-02 Step 6 option A (optional) | conv pads inside its kernel |
| `one_hot(Index)` | no grad | none | 08-01 Step 6 | 04-03 tests |
| element access, raw pointer | read/write | none | 04-03 Step 2 | 05-01 Step 2, 08-02 Step 4 |
| tensor ↔ file, tensor ↔ `Matrix` | copy | none | 06-01 Step 1 | 07-02 Step 12, 08-02 Step 7 (PCA) |

### 3.2 Elementwise ops

| Op / feature | Forward | Backward notes | First needed in | Also used in |
| --- | --- | --- | --- | --- |
| `add/sub/mul/div` (+ scalar) | broadcasting (2.3) | `sum_to` each input | 04-03 Step 3 | everywhere |
| `neg`, `exp`, `log` | | `-g`, `g·Y`, `g/X` | 04-03 Step 3 | 05-02 Step 4 |
| `relu`, `leaky_relu` | | mask from input | 04-03 Step 3 | 07-04 Step 3 (hinge) |
| `sigmoid` (stable), `tanh` | branch on sign | uses output: capture storage | 04-03 Step 3 | 08-01 Step 9 |
| `sqrt`, `square`/`pow` | | | 05-03 Step 1 | 08-05 Step 4 |
| `rsqrt` | | | 08-05 Step 4 | |
| `abs` | | `sign(x)` | 04-03 | 07-04 Step 9, 05-01 L1 stretch |
| `clamp` | under `no_grad` | not needed | 07-04 Step 12 | |
| `gelu` (optional) | tanh approximation | | 08-05 Step 1 | |
| dropout mask | Bernoulli, scale `1/(1-p)` | same mask | 05-01 Step 10 | 08-01 Step 13, 08-04 Step 8, 08-05 Step 6 |
| `masked_fill` / additive mask | add 0 or −1e9 | zero where masked | 08-03 Step 5 | 08-05 Steps 1–2 |

### 3.3 Reductions along axes

| Op / feature | Forward | Backward notes | First needed in | Also used in |
| --- | --- | --- | --- | --- |
| `sum`/`mean` over a set of axes, `keepdim` | accumulate in `double` | broadcast back | 04-03 Step 3 | 07-01 Step 9 (0,2,3), 07-02 Step 5 (2,3) |
| `max` along axis | keep argmax | grad to argmax (first on ties) | 04-03 Step 3 | 07-04 Step 7 (batch-hard) |
| `min` along axis | `-max(-x)` | as `max` | 07-04 Step 7 | |
| `argmax` → `Index` | no grad | none | 04-03 Step 10 | 07-04 Step 10, 08-03 Step 4 |
| `var` (biased) | composed or fused | | 05-03 Step 1 | 07-01 Step 9, 08-05 Step 4 |
| `logsumexp` along axis | max-shifted | softmax | 04-03 Step 7 | 08-01 Step 4, 08-03 Step 9 |
| global grad norm | no grad | none | 05-02 Step 5 | 08-01 Step 7, 07-02 Exp 2 |

### 3.4 Matrix ops

| Op / feature | Forward | Backward notes | First needed in | Also used in |
| --- | --- | --- | --- | --- |
| 2-D `matmul` via `gemm` | `trans`/`ld` flags, no copies | `dA = dY·Bᵀ`, `dB = Aᵀ·dY` via flags | 04-03 Step 3 | everywhere |
| `matmul` on transposed views | stride detection (2.2) | same | 04-03 Step 5 | 07-04 Steps 3, 13 |
| `Linear` on `[..., in]` | flatten leading dims | | 04-03 | 08-01 Step 10, 08-03 Step 5, 08-04 Step 8, 08-05 Step 3 |
| batched `matmul` `[...,m,k]×[...,k,n]` | loop `gemm` | per-batch flags | 08-05 Step 1 | 08-03 Step 5 (optional) |
| Gram matrix `A·Aᵀ` | reshape + matmul | autograd | 07-04 Step 13 | |
| pairwise squared distances | `2 − 2·E·Eᵀ` | autograd | 07-04 Step 3 | 07-04 Step 4 |

### 3.5 NN functions: activations, softmax, losses, dropout

| Op / feature | Forward | Backward notes | First needed in | Also used in |
| --- | --- | --- | --- | --- |
| `ReLU/LeakyReLU/Tanh/Sigmoid` modules | stateless | | 04-03 Step 8 | everywhere |
| `softmax` along axis, forward only | max-subtracted | | 04-03 Step 7 | 08-01 Step 3 |
| `softmax` along axis, differentiable | max-subtracted | `P⊙(dP − rowsum(dP⊙P))` | 08-03 Step 5 | 08-05 Step 1 |
| `log_softmax` | log-sum-exp | | 08-01 Step 4 | 08-03 Step 8 |
| `softmax_cross_entropy` `[M,C]` + `Index` | fused mean | `(p − onehot)/M` | 04-03 Step 7 | everywhere |
| CE with per-row weights or mask | divide by weight sum | rows scaled | 07-03 Step 4 | 08-01 Step 7, 07-03 Step 9, 06-01 Step 5 |
| CE with class weights, ignore label | | | 07-03 Step 13 (optional) | 07-03 Exp 6, Pet stretch |
| per-pixel CE (class axis 1) | permute to `[NHW, K]` | | 07-03 Step 13 | |
| `bce_with_logits` | stable form | `(σ(z) − y)/m` | 04-03 Step 7 | 07-04 Step 9 |
| masked BCE | divide by mask sum; empty mask safe | | 06-03 Step 6 | 07-03 Step 9 |
| positive-weighted BCE | `w₊` on positive terms | | 08-04 Step 8 | |
| `mse`; masked MSE | mean; per-row mask | | 04-03 Step 7; 07-03 Step 4 | 07-03 Step 9, 07-04 Step 12 |
| triplet: batch-all, semi-hard, batch-hard | distances + masks + `relu` + masked mean | autograd | 07-04 Step 3 | 07-04 Step 7 |
| `l2_normalize` | `x / (norm(x) + ε)` | `(g − y(y·g)) / norm(x)` | 07-04 Step 2 | |
| `Dropout(p)` module | inverted, train only | same mask | 05-01 Step 10 | 08-01, 08-04, 08-05 |
| `l2_penalty(module)` | skip biases by name | | 05-01 Step 9 | |
| content and style costs | composed | autograd | 07-04 Steps 12–13 | |
| Huber, focal, CTC, gradient reversal | not needed on the core path | | stretches (07-03, 09-02, 06-02) | |

### 3.6 Indexing

| Op / feature | Forward | Backward notes | First needed in | Also used in |
| --- | --- | --- | --- | --- |
| integer labels (`Index`) | validate `[0, C)` | none | 04-03 (data gotcha) | every classifier |
| `Embedding` `[B,T] → [B,T,d]` | gather rows | scatter-add; repeated ids accumulate | 08-01 Step 6 | 08-02, 08-03, 08-05 Steps 5, 7 |
| `Embedding::from_pretrained(freeze)` | copy + flag | | 08-02 Step 12 | |
| lazy Adam on touched rows | optional | | 08-02 pitfalls | |
| gather last real step by length | per-row time index | scatter | 08-02 Step 12 | 08-03 Step 3 |
| `sequence_mask`, `masked_mean` | real 0/1 mask | autograd | 08-02 Step 12 | 08-01 Step 7 |
| max-pool argmax routing | indices kept in closure | scatter to argmax | 07-01 Step 8 | |
| YOLO targets + positive mask | built under `no_grad` | | 07-03 Step 8 | 07-03 Step 9 |
| triplet index lists | `Index` of (a, p, n) | via `index_select` | 07-04 Step 3 | 07-04 Step 7 |
| temperature / top-k sampling | no grad | | 08-01 Step 3 | 08-05 Step 10 |

### 3.7 Convolution family and normalization

| Op / feature | Forward | Backward notes | First needed in | Also used in |
| --- | --- | --- | --- | --- |
| `conv_out_size`, shape inference | `(n + 2p − f)/s + 1` | | 07-01 Step 1 | |
| naive `Conv2d` (test oracle) | loops, bounds-checked padding | dilate `dY` for stride, crop pad | 07-01 Steps 2, 4 | all conv tests |
| `im2col`/`col2im` + `gemm` | `W_mat · cols` | `col2im` scatter-adds | 07-01 Step 6 | 07-02, 07-03, 08-04, 09-02 |
| `groups` (depthwise) | per-channel filters | | 07-02 Step 10 | 07-02 Step 3 (MACs `/groups`) |
| 1×1 fast path | input viewed `C × HW` | | 07-02 Step 5 | |
| `MaxPool2d`, `AvgPool2d` (overlap allowed) | | argmax routing; `dY/f²` spread | 07-01 Step 8 | 07-02 Step 4 |
| `Flatten` | view | reshape back | 07-01 Step 9 | |
| `BatchNorm1d` (fused) + running buffers | biased var, ε = 1e-5 | compact derived VJP | 05-03 Steps 1–3 | 06-03 Step 7 |
| `BatchNorm2d` | per channel over (N, H, W) | | 07-01 Step 9 | 07-02 onward |
| BN on `[B,C,T]` and `[B,T,H]` | per channel over (B, T) | | 08-04 Steps 7–8 | |
| `GlobalAvgPool` | mean over (H, W) | `dY/(HW)` broadcast | 07-02 Step 5 | 07-04 Step 2 |
| `BasicBlock` | autograd `add` | grad to both branches | 07-02 Step 6 | 07-02 Steps 7–9 |
| FC-as-conv weight copy | in-place under `no_grad` | | 07-03 Step 6 | 09-02 stretch |
| `ConvTranspose2d`, weight `[C_in, C_out, f, f]` | `gemm` with `Wᵀ` + `col2im` | `im2col` + `gemm` | 07-03 Step 13 | 07-03 Step 14 |
| bilinear upsampling | fixed weights | transpose of interpolation | 07-03 Step 15 (optional) | |
| `Conv1d` on `[B,C,T]` | 1-D `im2col` or `1×K` Conv2d | | 08-04 Step 7 | |
| `model_summary` (shapes, params, MACs) | walk `named_children` | | 07-02 Step 3 | 07-03, 07-04 |
| `receptive_field`; intermediate activations | walk children | | 07-04 Step 10; 05-01 Step 6 | 07-01 Step 13, 07-04 Step 11 |

### 3.8 Sequence models

| Op / feature | Forward | Backward notes | First needed in | Also used in |
| --- | --- | --- | --- | --- |
| `RNNCell`, `unroll` | one matmul on `[a_prev; x]` | autograd through time | 08-01 Step 6 | 08-01 Step 7 |
| `GRUCell`, `LSTMCell` | fused gate matmul + `slice` | | 08-01 Step 9 | 08-02, 08-03, 08-04 |
| TBPTT state carry | `detach()` per chunk | graph freed per chunk | 08-01 Step 10 | |
| `retain_grad` on hidden states | | | 08-01 Step 12 | |
| `Stacked` (+ dropout), `Bidirectional` | concat per step | | 08-01 Step 13 | 08-03 Step 6 |
| padding mask in the loss | masked CE (3.5) | | 08-01 Step 7 | 08-03 |
| length-aware reversal | reverse each row within its length | | 08-01 Step 13 | 08-03 Step 6, 08-02 stretch |
| teacher forcing, greedy, beam search | decode under `no_grad`; clone state per hypothesis | | 08-03 Steps 3, 4, 8 | 08-05 Step 12 |
| per-timestep `Linear` | `[B·T, H]` view | | 08-04 Step 8 | |
| single-step streaming (`GRUCell::step`) | state kept across calls | | 08-04 Step 12 | 08-04 live stretch |

### 3.9 Attention and Transformers

| Op / feature | Forward | Backward notes | First needed in | Also used in |
| --- | --- | --- | --- | --- |
| `AdditiveAttention` (precomputed keys, mask) | `vᵀ tanh(W_s s + W_a a)`, softmax over `Tx` | masked positions get ~0 grad | 08-03 Step 5 | 08-03 Step 6 |
| scaled dot-product attention | `softmax(QKᵀ/√dk + M)·V` on `[B,h,T,dk]` | composed | 08-05 Step 2 | 08-05 Steps 3, 6 |
| `causal_mask`, `padding_mask` | additive −1e9, broadcast over heads | no NaN on fully masked rows | 08-05 Steps 2, 12 | |
| `MultiHeadAttention` | fused `Linear(d, 3d)`, split/merge heads | | 08-05 Step 3 | 08-05 Steps 6, 12 |
| `LayerNorm` (last axis) | biased var, ε = 1e-5 | composed or fused | 08-05 Step 4 | 05-03 stretch |
| sinusoidal / learned positions | constant table / `Embedding(T_max, d)` | | 08-05 Step 5 | 08-05 Step 7 |
| encoder/decoder blocks, pre-/post-LN | residual `add` + LN + FFN | causality test | 08-05 Step 6 | 08-05 Steps 7, 12 |
| weight tying, KV cache, fused attention | stretch | dedupe tied params (2.9) | 08-05 stretches | |

### 3.10 Optimizers and utilities

| Op / feature | Forward | Backward notes | First needed in | Also used in |
| --- | --- | --- | --- | --- |
| `sgd_step`; live counters | in place under `no_grad`; atomic | | 04-03 Steps 6, 8 | 05-03 Step 10 |
| `gradcheck` (double build) | central differences, per group | deterministic `loss_fn`, fixed dropout mask | 05-01 Steps 1–3 | every new op |
| `init` (zeros, normal, Xavier, He) | fans for 2/3/4-D weights | | 05-01 Step 4 | 07-03 Step 13 (transposed fans), 08-01 Step 9 (forget bias), 08-05 Step 7, 07-02 Step 6 (γ = 0) |
| `train()`/`eval()`; early-stop restore | recursive flag; `clone` + copy | | 05-01 Steps 10–11 | everywhere |
| `SGD/Momentum/RMSprop/Adam` + decay | per-element state | | 05-02 Steps 2–3 | |
| epoch schedules; per-step warm-up + cosine | | | 05-02 Step 5 | 08-05 Step 9 |
| `clip_grad_norm`; clip by value | | | 05-02 Step 5; 08-01 Step 7 | 08-04 Step 9, 08-05 Step 9 |
| parameter groups, decay exclusion | | | 05-02 | 08-05 Step 9, 07-02 Step 4, layer-wise LR stretch |
| `Dataset`, `DataLoader`, `Subset`, `random_split` | | | 05-02 Step 6 | everywhere |
| general examples + collate (2.11) | | | 05-02 | 06-03 Step 5, 07-03 Steps 8, 12; 08-01 Step 7; 08-03 Step 2 |
| `ConcatDataset`, `MixedSampler`; P×K sampler | | | 06-02 Step 3; 07-04 Step 3 | 06-02 Step 10 |
| loader augmentation; background producer | | | 05-01 Step 12; 08-04 Step 6 | 07-02 Step 2 |
| buffers, `Sequential`, `summary` | | | 05-03 Steps 3–4 | |
| `serialize` params + buffers | | | 05-03 Step 5 | 06-01 Step 1 |
| + optimizer state, epoch, RNG, resume | | | 07-02 Step 9 | 07-03, 08-01, 08-04, 08-05 |
| partial load, replace head, freezing | `strict = false`, `frozen` | | 06-02 Step 11 | 07-02 Step 12, 07-04 Step 11, 08-02 Step 12 |
| `hparam` parallel trials, per-thread `gemm` | | | 05-03 Steps 9–10 | 06-01 Step 4, 07-02 Step 8 |
| input optimization (leaf image, clamp, Adam) | | | 07-04 Steps 11–12 | 07-04 Steps 13–15 |
| feature cache (tensor ↔ file) | | | 07-02 Step 12 | 08-04 Step 6 |

## 4. Recommended build order

| When | Add | Plan now (cheap now, costly later) |
| --- | --- | --- |
| 04-03 | views (`reshape`, `transpose`, `permute`, any-axis `slice`, `expand`), `contiguous`; general broadcasting + `sum_to`; ops of 3.2 rows 1–4 and 3.3; stride-aware 2-D `matmul`; fused CE/BCE/MSE; autograd core; `Module`, `Linear` | **[plan now]** strides/offset views, broadcasting, `real` alias, `Index` type with optional loss weights, `Node::needs_grad`, `retain_grad` map, version counter, `named_children`/`replace_module`/deduped `parameters()`, buffer registry stub, N-d `Linear`, single allocation function |
| Start of 05 | double build + `gradcheck`, `init`, `Dropout`, `train()`/`eval()`, `optim`, `data`, `BatchNorm1d`, buffers, `Sequential`, `serialize`, `hparam` | **[plan now]** parameter groups + name-keyed optimizer state, per-step schedules, `Dataset`/`Sampler`/`Collate`, `frozen` flag, dtype + `strict` in `serialize`, pool re-entrancy, per-thread `gemm` thread count |
| Start of 06 | masked BCE (06-03); freezing and the generalized dataset are already in place from 05-01/05-02 | |
| Start of 07 | masked/weighted CE and MSE (07-03); conv with `groups`; pooling; `BatchNorm2d`; `GlobalAvgPool`; `ConvTranspose2d`; bilinear upsampling (optional); `model_summary` | |
| Start of 08 | `Embedding` (on top of 04-03's `index_select`), `sequence_mask`, `masked_mean`, length-aware reversal, differentiable `softmax`/`log_softmax` on any axis, batched `matmul`, `masked_fill`, `LayerNorm`, `rsqrt`, optional `gelu` | Hogwild word2vec stays outside the engine |

## 5. Gaps found and how they were resolved

The first version of this inventory found 15 places where a guide used an engine feature
that no earlier guide had built. All of them have since been fixed in the guides:

| # | Gap | Resolution |
| --- | --- | --- |
| 1 | General broadcasting was only a stretch goal | core step in 04-03 (stride-0 `expand` + `sum_to`) |
| 2 | `slice` on any axis and `permute` arrived too late for the YOLO head | built in 04-03; 07-03 Step 9 now does reshape → `permute` → `contiguous()` |
| 3 | Masked/weighted softmax-CE and masked MSE never built | weighted/masked loss family in 07-03 Step 4, reused by 08-01 |
| 4 | Bilinear upsampling op with backward | `upsample_bilinear2x` in 07-03 Step 15 (optional) |
| 5 | `stack` missing for `[T,B,H]` sequences | built in 04-03; 08-01 stacks `unroll` output |
| 6 | Per-step warm-up + cosine schedule | core in 05-02 (schedules are step-indexed) |
| 7 | Parameter groups / no weight decay on biases | 05-02 parameter groups + `decay_groups` helper |
| 8 | Dataset interface too narrow | 05-02 `Dataset::get` returns an `Example` struct; collate stacks or pads + masks |
| 9 | Bidirectional RNN started on `<pad>` | 08-01's `Bidirectional` takes lengths; 08-03 passes them |
| 10 | `abs` op | added to 04-03 |
| 11 | Positive-weighted BCE | built, gradchecked and promoted in 08-04 Step 8 |
| 12 | Mini-batch gather | `index_select` with scatter-add backward in 04-03 |
| 13 | `Linear` on 3-D input | 04-03's `Linear` accepts `[..., in]` |
| 14 | Frozen BatchNorm vs recursive `train()` | 05-01 adds recursive `train()`/`eval()` with a `frozen` flag |
| 15 | 08-01 fused gates used `[x; a_prev]` | now `[a_prev; x]` with `kH × (H + d_in)` weights, per CONVENTIONS |

If you find a new one while working through the guides, add a row here and fix the guide
that should have introduced the feature.
