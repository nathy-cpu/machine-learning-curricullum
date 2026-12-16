# 04-03: Autograd Engine & Deep L-Layer Networks

> In 02-01 and 04-02 you derived backprop by hand for one fixed architecture. Every new layer
> meant a new derivation. In this project you write that derivation process once, as
> software: an N-d `Tensor` whose operations record a computation graph, and a reverse-mode
> autodiff engine that walks the graph backwards and applies the chain rule for you. You start
> with a 100-line scalar version to understand the idea, then build the real tensor engine,
> test every op against finite differences, wrap it in a small `nn` module system, and use it
> to train deep fully connected networks on MNIST, Fashion-MNIST and CIFAR cat-vs-non-cat. Every
> later project (CNNs, RNNs, Transformers) runs on this engine, so design matters here more
> than anywhere else in the curriculum.

**Syllabus coverage:** DL1 module 4 (deep L-layer networks, forward/backward in deep nets,
matrix dimensions, why deep representations, parameters vs. hyperparameters), completing
module 3 (backprop in general) · **Prerequisites:** 04-01 (`gemm`, `cifar`, layout), 04-02
(manual shallow net to compare against), 02-01 (`idx`, MNIST baseline) · **Dataset:** MNIST
(`data/mnist/`), Fashion-MNIST (`data/fashion-mnist/`), CIFAR-10 (`data/cifar-10-batches-bin/`)
· **New in core/:** `tensor`, `autograd`, `nn` · **Estimated time:** 35–50 h · **Core path:**
~32–46 h (all steps except 13); full: ~35–50 h

## What you will learn

- Reverse-mode automatic differentiation: computation graphs, vector-Jacobian products,
  topological ordering, gradient accumulation for reused values.
- How to design a tensor type: contiguous storage, shape and strides, views vs. copies,
  broadcasting and its backward ("sum-to-shape").
- Ownership of a dynamic graph in C++: who keeps what alive, how to avoid `shared_ptr` cycles,
  how to free the graph after backward.
- Numerically stable fused losses (log-sum-exp softmax-cross-entropy, BCE-with-logits).
- L-layer network notation, the dimension-checking discipline, why depth helps, and the
  difference between parameters and hyperparameters.

## Background

### Deep network notation (course)

$L$ = number of layers (not counting the input), $n^{[l]}$ = units in layer $l$, $n^{[0]} = n_x$.
For $l = 1..L$: $Z^{[l]} = W^{[l]}A^{[l-1]} + b^{[l]}$, $A^{[l]} = g^{[l]}(Z^{[l]})$ (column
layout). Backward for each layer: given $dA^{[l]}$, compute
$dZ^{[l]} = dA^{[l]}\odot g^{[l]\prime}(Z^{[l]})$, then $dW^{[l]}$, $db^{[l]}$, $dA^{[l-1]}$
using the same formulas as the shallow net. Each layer is a building block with a forward
function that caches what it needs and a backward function that consumes that cache. Autograd
turns that idea into a general mechanism.

**Getting your matrix dimensions right**, in your row layout with batch size $m$:

| Quantity | Shape |
| --- | --- |
| $A^{[l-1]}$ (input to layer $l$) | $m \times n^{[l-1]}$ |
| $W^{[l]}$, $dW^{[l]}$ | $n^{[l]} \times n^{[l-1]}$ |
| $b^{[l]}$, $db^{[l]}$ | $n^{[l]}$ (broadcast over rows) |
| $Z^{[l]}, A^{[l]}, dZ^{[l]}, dA^{[l]}$ | $m \times n^{[l]}$ |

A gradient always has the same shape as the quantity it differentiates. That single rule catches
most backprop bugs.

**Parameters vs. hyperparameters.** Parameters ($W^{[l]}, b^{[l]}$) are learned by gradient
descent. Hyperparameters control *how* they are learned and what the model looks like: learning
rate $\alpha$, number of iterations/epochs, $L$, $n^{[l]}$, activation choices, later mini-batch
size, momentum, regularization. Choosing them is empirical (*idea → code → experiment*), and
course 05 is largely about doing that well.

**Why deep?** Intuition 1 (hierarchical features): early layers detect simple things (edges),
later layers compose them (parts, then objects). The same pattern appears in audio (sounds →
phonemes → words). Intuition 2 (circuit theory): some functions that a small *deep* network
computes need *exponentially* many units if you restrict yourself to a shallow one. Ng's example
is the parity (XOR) of $n$ bits: $O(\log n)$ depth with $O(n)$ gates, vs. on the order of $2^n$
units with one hidden layer. **Is it like the brain?** Only loosely. A sigmoid or ReLU unit is
a caricature of a neuron, and nobody knows whether the brain does anything like backprop. Ng
himself has moved away from the analogy.

### Reverse-mode autodiff

Any program built from differentiable primitives defines a directed acyclic graph (DAG) from
inputs to a scalar loss $J$. For each node $y = f(x_1, \dots, x_k)$, the **backward rule** is a
vector-Jacobian product (VJP): given $\bar y = \partial J/\partial y$ (same shape as $y$), compute
$\bar x_i = (\partial y/\partial x_i)^\top \bar y$ (same shape as $x_i$). You never build the
Jacobian. For elementwise ops it's diagonal, and for matmul it's a matmul. Running the VJPs in
**reverse topological order** guarantees that every node's $\bar y$ is complete (all
consumers have contributed) before it is propagated further. If a value feeds several
consumers, its adjoint is the **sum** of their contributions (multivariate chain rule). That is
why gradients *accumulate*.

Cost: one backward pass costs a small constant times the forward pass, independent of the
number of parameters. That's why reverse mode (and not forward mode or finite differences)
trains networks.

*Exercises (derive the VJP for each; you will implement them):*

1. $Y = A B$ (matmul), $A: m\times k$, $B: k\times n$.
2. $Y = X + b$ where $b$ ($n$) is broadcast over the rows of $X$ ($m\times n$).
3. $y = \text{sum}(X)$ and $y = \text{mean}(X)$ (scalar outputs).
4. $Y = \text{relu}(X)$, $\sigma(X)$, $\tanh(X)$, $\exp(X)$, $\log(X)$ (elementwise).
5. Softmax-cross-entropy fused: logits $Z$ ($m\times C$), integer labels $y$,
   $J = -\frac1m\sum_i \log \text{softmax}(Z_i)_{y_i}$.
6. BCE-with-logits: $J = \frac1m\sum_i \big[\max(z_i,0) - z_iy_i + \log(1 + e^{-|z_i|})\big]$.

<details><summary>Check your derivation</summary>

1. $\bar A = \bar Y B^\top$, $\bar B = A^\top \bar Y$.
2. $\bar X = \bar Y$, $\bar b = \sum_{\text{rows}} \bar Y$ (sum over the broadcast axis). In general,
   broadcasting in forward = summing in backward.
3. $\bar X = \bar y\cdot\mathbf{1}$ (shape of $X$), and $\bar X = \frac{\bar y}{N}\mathbf 1$ for the mean over $N$ elements.
4. $\bar X = \bar Y \odot g'(X)$: $\mathbb{1}[X>0]$; $Y(1-Y)$; $1-Y^2$; $Y$; $1/X$.
5. $\bar Z = \frac{\bar J}{m}(\text{softmax}(Z) - \text{onehot}(y))$. Compute softmax with the max
   subtracted per row, and the loss as $\text{logsumexp}(Z_i) - Z_{i,y_i}$.
6. $\bar z_i = \frac{\bar J}{m}(\sigma(z_i) - y_i)$.
</details>

### Engine design (opinionated, because you will live with it through course 08)

**Tensor = cheap handle to shared state.**

```cpp
struct TensorImpl {
    std::shared_ptr<std::vector<real>> storage;   // shared by views
    std::vector<std::int64_t> shape, strides;     // strides in elements
    std::int64_t offset = 0;
    bool requires_grad = false;
    std::shared_ptr<TensorImpl> grad;             // same shape, allocated lazily
    std::shared_ptr<Node> grad_fn;                // null for leaves
};
class Tensor { std::shared_ptr<TensorImpl> impl_; /* API */ };
```

Copying a `Tensor` copies the handle (like PyTorch/NumPy references). Make deep copies explicit
(`clone()`).

**Layout.** Row-major, contiguous by default. Batch-first: dense activations are `[N, F]`,
images (course 07) `[N, C, H, W]`, sequences (course 08) `[N, T, F]` or `[T, N, F]` (decide
there). Strides exist so that `reshape`, `transpose`/`permute`, slicing on **any** axis and
`expand` (stride 0, used by broadcasting) can be views. Courses 07–08 lean on all of them
(YOLO heads, gate slicing, attention heads), so build them now. **Rule: every
compute kernel requires contiguous input and calls `.contiguous()` (which copies only when
needed).** That keeps kernels simple, and you only write stride-aware code in `contiguous()`
and a few view ops. Use `std::int64_t` for sizes and indices. A Fashion-MNIST batch won't
overflow `int`, but an `im2col` buffer later might.

**Graph nodes.** A `Node` stores the *inputs* (strong `Tensor` handles to its parents) and a
backward function:

```cpp
struct Node {
    std::vector<Tensor> inputs;
    // Given dJ/d(output), return dJ/d(input_i) for each input (empty Tensor if not needed).
    std::function<std::vector<Tensor>(const Tensor& grad_out)> backward;
    const char* name;     // "matmul", "relu"... invaluable when debugging
};
```

Ownership flows **from the loss backwards**: loss → its `grad_fn` → that node's input tensors
→ their `grad_fn`s → … → leaves (parameters). When the loss tensor goes out of scope, the whole
graph is freed automatically. Parameters survive because the `Module` owns them.

**The cycle trap.** If a backward closure captures its own *output* tensor (sigmoid, tanh and exp
want $Y$ for their derivative), you get output → node → closure → output, a `shared_ptr` cycle
that leaks one graph per training step. Fixes: capture the output's **storage** (the
`shared_ptr<vector>`), not the `TensorImpl`, or capture a `std::weak_ptr`. Count live
`TensorImpl`s with a static counter so a test can catch leaks.

**Registering an op.** Each op is a free function: compute the forward result with plain loops
or `gemm`, then, if grad mode is on and any input requires grad, attach a node:

```cpp
Tensor relu(const Tensor& x) {
    Tensor y = /* forward kernel */;
    if (needs_grad({x}))
        attach(y, "relu", {x}, [mask = /* x>0 */](const Tensor& g) { return std::vector{g * mask}; });
    return y;
}
```

One helper (`attach`) sets `requires_grad`, creates the node, and fills inputs. Adding conv,
pooling, LSTM gates or attention later is then "write forward, write VJP, register, gradcheck".
Prefer **fused ops with hand-written VJPs** for hot or numerically delicate operations
(softmax-CE, later BatchNorm and conv) and composition of primitives for everything else.

**`backward()`.** On a scalar loss: (1) collect nodes reachable from the loss with an
*iterative* DFS (recursion will overflow on long RNN graphs in course 08) and produce a
topological order; (2) seed $\bar J = 1$; (3) for each node in reverse order, call `backward`
with its accumulated output-gradient, and *add* each returned gradient into the corresponding
input's buffer (a `std::unordered_map<TensorImpl*, Tensor>` for intermediates; `impl->grad` for
leaves with `requires_grad`); (4) after a node has run, release its closure and inputs
(`node->backward = nullptr; node->inputs.clear();`) unless `retain_graph` is set. Run the
whole backward pass under `no_grad`. You don't need higher-order gradients.

**Grad mode.** A `thread_local bool grad_enabled = true;` plus an RAII `NoGradGuard`. Make it
`thread_local` from the start: in 05-03 you'll train several models concurrently on different
threads.

**Leaves and parameters.** *Any* leaf can have `requires_grad = true`, not only parameters (an
input image you optimize in 07-04 is a leaf too), and a parameter with `requires_grad = false`
is frozen: `attach` records a node only if some input requires grad, and the node remembers
*which* inputs do, so backward skips VJPs nobody needs (no `dW` for frozen layers in 06-02).
`zero_grad()` resets `grad` (to zeros or null). Gradients
**accumulate** across `backward()` calls by design. Forgetting `zero_grad` is the classic bug.
Updating a parameter (`W -= lr * W.grad`) must happen under `no_grad` and **in place** on the
storage, so the `Module` keeps pointing at the same tensor.

**Broadcasting (general, NumPy rules).** Right-align the two shapes; each pair of dimensions
must be equal or contain a 1 (a missing leading dimension counts as 1). The result takes the
larger size. Implement it once: `expand` each input to the result shape as a stride-0 view, run
one strided elementwise loop, and add a fast path for equal contiguous shapes (the common
case). The backward of every binary op is one helper, `sum_to(grad, input_shape)`, which sums
over the broadcast axes. Throw on incompatible shapes with both shapes in the message. Later
guides need patterns like `[B,T,H] * [B,T,1]` (masked means), `[B,T,d] + [T,d]` (positional
encodings) and `[1,3,H,W] - [3,1,1]` (per-channel normalization), so the "bias-only" subset
is not enough.

**Integer indices.** Keep `Tensor` real-valued and add one small non-differentiable index type
for labels, gather indices and argmax results, e.g.
`struct Index { std::vector<std::int64_t> shape; std::vector<std::int32_t> data; };`.
Per-pixel labels (07-03) and token ids (08-01) are shaped integer arrays, so give it a shape.

## The data

- **MNIST** (`data/mnist/`) and **Fashion-MNIST** (`data/fashion-mnist/`): load with your 02-01
  `idx` loader, flatten to 784, scale by $1/255$. 60,000 train / 10,000 test each. Carve a
  seeded **10,000-example validation set** out of the 60,000 training images and monitor it
  during training. Touch the test set once at the end. For Fashion-MNIST, this is the
  course-wide split reused through 06-01 (50,000 train / 10,000 dev): fix the seed now and
  write it down. (05-01 formalizes the validation set as the dev set.)
- **CIFAR cat vs. non-cat**: the balanced 10k/2k subsets from 04-01, built the same way with
  the same seed, so numbers are comparable.

Gotcha: integer labels for softmax-CE should be an `Index` (see *Engine design*) rather than
floats. Validate that they are in $[0, C)$.

## Step-by-step

### Step 1: Scalar autograd (`Value`)

**Goal:** the whole idea in ~100 lines before the real thing.

A `Value` holds `data`, `grad`, its parents, and a `std::function<void()> backward_fn`, behind a
`shared_ptr`. Operators `+ - * /`, `pow`, `exp`, `log`, `tanh`, `relu`. `backward()` does the
topological sort and runs the closures in reverse.

✅ **Checkpoint:** for $f(a,b,c) = \tanh(a b + c)$ and for $f = (a + b)\cdot(a - b) + a^2$
(where $a$ is used three times), gradients match finite differences to ~1e-6 (use `double`
here). Building the same expression twice and calling `backward` twice without zeroing doubles
the gradients. Make sure you understand why. Train a 2-4-1 tanh net of `Value`s on 4 XOR points
to near-zero loss. It's slow, and that's the point: scalars don't scale. Throw `Value` away
afterwards (or keep it in a test). Answer key: `checks/04-03_scalar_value_autograd.txt`
(format: `checks/README.md`).

### Step 2: `Tensor` storage, shape, strides, views

Build construction (`zeros`, `ones`, `full`, `from_vector`, `randn(shape, rng, std)`), `numel`,
`shape`, element access for tests, `is_contiguous`, `contiguous()` (materializes a strided view
into a fresh contiguous tensor, and returns `*this` if already contiguous), `reshape` (view if
contiguous, else copy), `transpose(d0, d1)` and `permute(dims)` (views with permuted strides),
`slice(dim, start, end)` on **any** axis (view with an offset), `expand(shape)` (stride-0 view
for broadcasting), and `to_string` for small tensors.

✅ **Checkpoint:** tests: `transpose(transpose(x)) == x` element-wise; `x.transpose(0,1).contiguous()`
matches a hand-written transpose; `x.permute({2,0,1}).permute({1,2,0}) == x` for a 3-D `x`;
`slice` on the last axis of a `[2,3,5]` tensor, then `contiguous()`, matches a hand-written
copy; reshape of a non-contiguous tensor copies and is correct; a view shares storage
(modifying through it changes the original). Shape errors throw with both shapes in the message.

### Step 3: Forward kernels: elementwise, broadcasting, reductions

Without gradients first: `add/sub/mul/div` (with general broadcasting and scalar
overloads), `neg`, `abs`, `exp`, `log`, `relu`, `leaky_relu`, `sigmoid` (stable: branch on sign),
`tanh`, `sum`/`mean` (all elements, and along an axis with `keepdim`), `max` and `argmax`
(returns an `Index`) along an axis, and `matmul` for 2-D via `gemm` (pass transpose flags
instead of materializing transposes where you can).

Then the shape-combining ops: `concat(tensors, dim)`, `stack(tensors, dim)` (new axis),
`split(x, sizes, dim)` (views via `slice`), and `index_select(x, 0, idx)` (gather rows by an
`Index`: mini-batch gathering, and later embedding lookup).

Hint: accumulate reductions in `double`, because summing 10⁶ floats naively loses digits.

✅ **Checkpoint:** each op tested on small hand-computed cases, including broadcasting
`[3,4] + [4]`, `[3,4] * [3,1]`, `[2,1,4] + [3,1]` (→ `[2,3,4]`), and reductions with
`keepdim`. `[3,4] + [3]` throws with both shapes in the message. `sigmoid(-100)` and
`sigmoid(100)` return finite values without overflow warnings. `split` undoes `concat`, and
`stack` of three `[2,4]` tensors on dim 1 has shape `[2,3,4]`. `index_select` with repeated
indices returns repeated rows.

### Step 4: The autograd core

Add `requires_grad`, `grad`, `grad_fn`, `Node`, `attach`, `backward()`, `zero_grad()`,
`NoGradGuard`, and `detach()` (same storage, no graph). Implement it for `add` and `mul` only.

✅ **Checkpoint:** for $y = \text{sum}(a \cdot b + a)$, $\bar a = b + 1$, $\bar b = a$. Reusing a
tensor twice accumulates correctly. Under `NoGradGuard`, results have no `grad_fn`. A
diamond graph ($c = a+a$, $d = c \cdot c$) gives $\bar a = 8a$. Calling `backward` twice
without `zero_grad` doubles leaf gradients. In $y = \text{sum}(a \cdot b)$ with
`b.requires_grad = false`, `b` gets no gradient (and the VJP for `b` is never computed: count
calls in a test); if neither input requires grad, no node is recorded at all.

### Step 5: Backward for every op, each tested with finite differences

Add the VJPs from your derivations for all ops in Step 3, plus `sum_to` for broadcasting
(it sums over every broadcast axis, for any pair of shapes). View and shape ops need VJPs too:
`reshape`/`transpose`/`permute` apply the inverse view to the gradient; `slice` writes the
gradient into a zero tensor of the input's shape; `concat`/`split`/`stack` slice or concatenate
the gradient; `index_select`'s backward is a **scatter-add** into a zero tensor (repeated
indices must accumulate); `abs` uses $\operatorname{sign}(x)$.
Write a test helper: given a function `Tensor f(std::vector<Tensor>)` returning a scalar and
some random inputs, compare autograd gradients with central differences. In `float`, use
$\varepsilon\approx10^{-3}$, accumulate in `double`, and accept relative error ~$10^{-3}$.
(05-01 replaces this with a `double` gradcheck with tight thresholds.)

Hints: for `relu`, keep inputs away from 0 in tests (the kink makes finite differences
meaningless there). For `log`, use positive inputs. Wrap non-scalar outputs as
`sum(f(x) * R)` with a fixed random `R`, so every output element gets a different weight.

✅ **Checkpoint:** a test table with one passing line per op, including broadcast `add`/`mul`
in both argument orders (and a two-sided case such as `[2,1,4] * [3,1]`), `matmul` with
transposed views as inputs, `mean` along each axis, `slice` on a non-leading axis, `permute`,
`concat`/`stack`/`split`, and `index_select` with a repeated index (its rows' gradients add).
Also compare with the answer keys `checks/04-03_linear_broadcast_backward.txt`,
`checks/04-03_reductions_backward.txt` and `checks/04-03_composite_graph_reuse.txt`.

### Step 6: Lifetime and memory

Add a static live-count to `TensorImpl` and `Node`. Write a test that runs 100 forward/backward
iterations of a small MLP and checks the counts return to a constant baseline after each
iteration.

✅ **Checkpoint:** no growth across iterations. Then deliberately capture the output `Tensor`
in `sigmoid`'s closure and watch the count grow. Fix it and keep the test. Run the suite under
AddressSanitizer with leak detection.

### Step 7: Fused losses

`softmax_cross_entropy(logits [m,C], labels)`, `bce_with_logits(z [m,1], y [m,1])`,
`mse(pred, target)`, each returning a scalar mean, each with a hand-written VJP. Define
`mse` as $\operatorname{mean}((\hat y - y)^2)$ over all elements, **without** the $\frac12$
(PyTorch's form; the $\frac12$ lived only in the 01–03 cost $J$), so its gradient is
$2(\hat y - y)/N$. Add a separate forward-only `softmax` for predictions.

✅ **Checkpoint:** finite-difference tests pass. With logits like `{1000, 0, -1000}` the loss is
finite and correct (≈0 if the label is class 0, ≈1000 if class 1). With all-zero logits and $C$
classes the loss is exactly $\ln C$. Answer key: `checks/04-03_fused_losses_extreme_logits.txt`.

### Step 8: `nn` modules

```cpp
class Module {
public:
    virtual ~Module() = default;
    virtual Tensor forward(const Tensor& x) = 0;
    std::vector<Tensor> parameters();                 // recursive over submodules
    std::vector<std::pair<std::string, Tensor>> named_parameters();
    void zero_grad();
protected:
    Tensor& register_parameter(std::string name, Tensor t);
    template <class M> std::shared_ptr<M> register_module(std::string name, std::shared_ptr<M> m);
};
```

Add `Linear(in, out)` (weight `[out, in]`, bias `[out]`, forward $XW^\top + b$, the 04-01
convention; accept `[..., in]` inputs by flattening the leading dims, which sequence models in
course 08 need), stateless `ReLU`, `LeakyReLU`, `Tanh`, `Sigmoid` modules, and an `sgd_step(params, lr)`
free function (the real optimizers arrive in 05-02). Store names now ("fc1.weight"), because
05-03's serializer will need them. Leave room for a `train()`/`eval()` flag (05-01 adds it for
dropout).

Initialization for now: $W \sim \mathcal{N}(0, 2/n_{\text{in}})$ for layers followed by ReLU,
$\mathcal{N}(0, 1/n_{\text{in}})$ otherwise, $b = 0$. This is what the course's deep-network
assignment does. 05-01 explains why and builds `init`.

✅ **Checkpoint:** `Linear(3,2)` has 8 parameters with names `weight`, `bias`. A two-layer
module reports 4 named parameters with dotted prefixes. `Linear` on a batch of 5 returns
`[5, 2]`.

### Step 9: Rebuild 04-02 with autograd and compare gradients

Implement the 04-02 network (2 → 4 tanh → 1 sigmoid, BCE) with `Linear`, `Tanh` and
`bce_with_logits`. Copy the exact same initial weights into both implementations (mind the
layout: your 04-02 `W1` is `n_h × n_x`, same as `Linear.weight`).

✅ **Checkpoint:** for the same batch, the autograd gradients match your hand-written
`backward` to float tolerance (relative error ~$10^{-6}$; they compute the same thing in a
slightly different order). Training both for 1,000 steps gives nearly identical cost curves
and decision boundaries.

### Step 10: Reproduce 02-01 on MNIST

Same architecture as your 02-01 `nn_basic` model, softmax-CE, mini-batches of 64–128 (a simple
seeded shuffle of indices plus `index_select` on the shuffled indices is enough. The `data`
module comes in 05-02), plain SGD.

✅ **Checkpoint:** test accuracy in the same ~97–98% range as 02-01. Time per epoch is
competitive with or faster than 02-01 thanks to `gemm`, probably a few seconds on this CPU.
If it is 10× slower, profile: usually the culprit is allocation per op or non-contiguous
copies, not `gemm`.

### Step 11: First sanity habit: overfit a tiny batch

Take 32 Fashion-MNIST examples and train a 784-128-10 MLP on them alone for a few hundred
steps.

✅ **Checkpoint:** training loss → ~0 and accuracy 100% on those 32. If it can't overfit 32
examples, something is broken (learning rate, gradient flow, a detached tensor). Run this check
on every new model in every later project.

### Step 12: L-layer network

An `MLP` module from a vector of layer sizes and an activation choice:
[LINEAR→RELU]×(L−1)→LINEAR, with the output nonlinearity folded into the loss
(BCE-with-logits for binary, softmax-CE for multi-class). Print a dimension table at
construction (layer, W shape, b shape, #params) and the activation shapes for one batch.

✅ **Checkpoint:** the printed table for `{784, 256, 128, 10}` shows `256x784, 128x256, 10x128`
weights and 235,146 parameters in total (verify the arithmetic).

### Step 13: CIFAR cat vs. non-cat: 2-layer vs. 4-layer (optional)

Train a 2-layer net (e.g. 3072-7-1, the course's sizes, or 3072-64-1) and a 4-layer net (e.g.
3072-20-7-5-1, the course's, or wider) on the 04-01 subsets. Use full-batch or mini-batch GD,
with a learning rate around 0.005–0.05 (tune a little), for a few thousand iterations or tens of
epochs. Plot train cost and validation accuracy for both.

✅ **Checkpoint:** when tuned, both match or beat 04-01's logistic regression (about 68%), but
not by much. Expect test accuracy roughly in the **high 60s to low 70s %**. With plain SGD on
unnormalized $[0,1]$ pixels the curves are noisy, and accuracy can swing by several points
between epochs at a fixed learning rate, so pick the epoch by validation accuracy. Training
longer drives training accuracy much higher than test (the gap is overfitting, which 05-01
treats). Fully connected nets on raw pixels ignore spatial structure,
and course 07's CNNs fix that. If your 4-layer net trains worse than the 2-layer one, try more
iterations or a different learning rate before concluding anything.

### Step 14: Fashion-MNIST, 10 classes

784-256-128-10 with ReLU, softmax-CE, mini-batch 64–128, SGD with learning rate ≈ 0.05–0.1, ~20–30
epochs. Track train loss, train accuracy, and validation accuracy per epoch, and plot them.

✅ **Checkpoint:** test accuracy roughly **87–89%** (computed with this recipe: about 88% dev and
87.6–87.7% test after 25 epochs at $\alpha = 0.05$–$0.1$, batch 64; anything 86–90% means the
engine works).
Training accuracy keeps climbing past validation accuracy in later epochs. Each epoch takes
seconds, not minutes. Render a grid of misclassified test images labelled "true→pred"
(shirts vs. T-shirts vs. pullovers dominate).

## Experiments

Answer in `NOTES.md`:

1. **Depth vs. width at equal parameter count:** on Fashion-MNIST compare e.g. 784-512-10 vs.
   784-256-256-10 vs. 784-128-128-128-128-10 (roughly comparable sizes; compute them). Which
   trains fastest per epoch and which generalizes best?
2. **Activation:** sigmoid vs. tanh vs. ReLU hidden layers in a 5-hidden-layer MLP with the same
   learning rate. Which ones train at all? Keep the plot, because 05-01 explains it.
3. **Where does time go?** Time forward, backward and the parameter update separately per
   epoch. Which fraction is `gemm`? How does the answer change at batch size 16 vs. 256?
4. **Gradient flow check:** after one backward pass in a 6-layer ReLU net, print the norm of
   each layer's weight gradient. Are they of similar magnitude? (Preview of vanishing and
   exploding gradients in 05-01.)
5. **Your engine vs. manual:** count lines of code for the 04-02 manual backward vs. the
   autograd version of the same model. What did you gain? What would you lose if a VJP were wrong?

## Common pitfalls

- `shared_ptr` cycles through backward closures: memory grows every step. Use the live-count test.
- Forgetting `zero_grad()`, which accumulates gradients across steps and makes training explode.
- Updating parameters with an op that records graph nodes, or replacing the parameter
  tensor instead of writing into its storage. The module then trains a stale copy.
- Broadcast backward that forgets to reduce, so the bias gradient ends up with shape `[m, n]`.
- `transpose` returning a view that a kernel then reads as if contiguous. Always call
  `contiguous()` in kernels.
- Recursive topological sort overflowing the stack on long graphs.
- Applying `sigmoid` in the model *and* using `bce_with_logits`, which squashes twice. Logits go
  into the loss, and probabilities are only for prediction.
- Integer labels stored as float and compared with `==` after arithmetic.
- Evaluating with grad mode on, which builds graphs you never use. Wrap evaluation in `NoGradGuard`.

## Stretch goals

- An arena/pool allocator for intermediate tensors. Measure the effect at small batch sizes.
- `retain_graph` and calling `backward` with a non-scalar seed gradient.
- Graphviz-style text dump of the graph (`name`, shapes) for debugging. Print it, don't
  render it.
- A `Value`-style scalar graph vs. tensor graph speed comparison on the same small MLP.

## Done when

- [ ] Scalar `Value` autograd passes its finite-difference tests and learns XOR.
- [ ] `Tensor` with views (any-axis `slice`, `permute`, `expand`), contiguity, general
      broadcasting, `concat`/`stack`/`split`, `index_select`, and shape errors that print both shapes.
- [ ] Every op has a passing finite-difference test. Fused losses are stable for extreme logits.
- [ ] No graph leaks across iterations (live-count test).
- [ ] Autograd and manual 04-02 gradients agree to float tolerance.
- [ ] MNIST reproduces 02-01's accuracy. Fashion-MNIST MLP reaches roughly 87–89% test.
- [ ] (Optional, Step 13) CIFAR cat 2-layer vs. 4-layer comparison plotted and discussed.
- [ ] **Promote to `core/`:** `tensor` (incl. `Index`, views, `concat`/`stack`/`split`,
      `index_select`), `autograd` (incl. `NoGradGuard`, `detach`, live counters), `nn`
      (`Module`, `Linear`, activation modules, `softmax_cross_entropy`, `bce_with_logits`, `mse`,
      `MLP` if you like) and their tests. Keep `Value` in a test or delete it.

## Self-check quiz

**Before you start**

1. For $Y = AB$ with $A: m\times k$, $B: k\times n$ and upstream gradient $\bar Y$, what are $\bar A$ and $\bar B$?

   <details><summary>Answer</summary>

   $\bar A = \bar Y B^\top$ ($m\times k$) and $\bar B = A^\top \bar Y$ ($k\times n$). Check: each has the shape of the thing it differentiates.

   </details>

2. A `Linear` layer adds a bias $b$ of shape $[n]$ to $Z$ of shape $[m, n]$. What is the shape of $\bar b$, and how is it computed?

   <details><summary>Answer</summary>

   $[n]$: $\bar b = \sum_\text{rows} \bar Z$. Broadcasting in the forward pass becomes a sum in the backward pass.

   </details>

3. What is a `shared_ptr` reference cycle, and why does it leak?

   <details><summary>Answer</summary>

   Two (or more) objects own each other through `shared_ptr`s, so neither reference count ever reaches zero, even when nothing outside points at them. Their destructors never run and the memory is never freed.

   </details>

**After you finish**

1. Quick estimate: how many floats of activations does one forward pass of 784-256-128-10 store for a batch of 128, counting inputs, pre-activations and activations?

   <details><summary>Answer</summary>

   About $128 \times (784 + 2\cdot256 + 2\cdot128 + 10) \approx 200{,}000$ floats, under 1 MB. Activation memory is negligible for MLPs. It becomes the bottleneck for CNNs and long RNN unrolls in courses 07–08.

   </details>

2. Predict what happens if you forget `zero_grad()` in the training loop.

   <details><summary>Answer</summary>

   Each step's gradient is added to all previous ones, so the update after $t$ steps is roughly $t$ times the true gradient's size. The effective learning rate grows every step, and training soon oscillates or diverges.

   </details>

3. Why must `backward()` visit nodes in reverse topological order?

   <details><summary>Answer</summary>

   A node may only propagate its gradient once every consumer of its output has added its contribution. Reverse topological order guarantees that all consumers come first, so each node runs exactly once with a complete gradient.

   </details>

4. What is the result shape of `[2,1,4] + [3,1]`, and what shape and reduction does the second input's gradient need?

   <details><summary>Answer</summary>

   Right-aligned, `[3,1]` acts as `[1,3,1]`, so the result is `[2,3,4]`. The second input's gradient sums the upstream gradient over axes 0 and 2 (keepdim) back to `[3,1]`.

   </details>

5. Why must `index_select`'s backward *scatter-add* rather than scatter-assign?

   <details><summary>Answer</summary>

   The same row can be selected several times (a word appearing twice in a batch, or repeated indices). Each selection contributes a gradient, and the multivariate chain rule says they add. Assigning would keep only the last contribution.

   </details>

6. Predict what the live-tensor counter shows if `sigmoid`'s backward closure captures its output `Tensor` instead of its storage.

   <details><summary>Answer</summary>

   The count grows by a constant every iteration: output → node → closure → output is a cycle, so every step's graph stays alive. Memory grows until the process slows down or runs out.

   </details>

7. Why compute softmax-cross-entropy as one fused op instead of `log(softmax(z))`?

   <details><summary>Answer</summary>

   For large logit gaps, softmax underflows to exactly 0 and `log(0) = -inf`, giving NaN gradients. The fused form uses $\operatorname{logsumexp}(z) - z_y$, which stays finite, and its gradient is the simple $(p - \text{onehot}(y))/m$.

   </details>

8. Rough estimate: for the 235,146-parameter MLP, how many forward passes does one finite-difference gradient need, compared with autograd?

   <details><summary>Answer</summary>

   Central differences need 2 forward passes per parameter, about 470,000. Autograd needs one forward and one backward, the cost of roughly 3 forward passes. That is a factor of about $10^5$, and the reason reverse mode trains networks.

   </details>

## Further reading

- Deep Learning Specialization, Course 1, Week 4: "Deep L-layer Neural Network", "Forward
  Propagation in a Deep Network", "Getting your Matrix Dimensions Right", "Why Deep
  Representations?", "Building Blocks of Deep Neural Networks", "Parameters vs Hyperparameters",
  "What does this have to do with the brain?".
- A. Griewank and A. Walther, *Evaluating Derivatives*, 2nd ed., SIAM, 2008. The reference on
  automatic differentiation.
- A. G. Baydin, B. Pearlmutter, A. Radul, J. Siskind, "Automatic Differentiation in Machine
  Learning: a Survey", *JMLR*, 2018.
- D. Rumelhart, G. Hinton, R. Williams, "Learning representations by back-propagating errors",
  *Nature*, 1986.
- A. Paszke et al., "PyTorch: An Imperative Style, High-Performance Deep Learning Library",
  *NeurIPS*, 2019. The design you are imitating.
- A. Karpathy, *micrograd* (GitHub) and the "spelled-out intro to neural networks and
  backpropagation" lecture. The scalar engine of Step 1.
- H. Xiao, K. Rasul, R. Vollgraf, "Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine
  Learning Algorithms", arXiv:1708.07747, 2017.
- Goodfellow, Bengio, Courville, *Deep Learning*, 2016, §6.4 (architecture design, depth) and §6.5.
