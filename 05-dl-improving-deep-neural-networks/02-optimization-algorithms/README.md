# 05-02: Optimization Algorithms

> So far you have trained with plain gradient descent and a hand-rolled shuffle loop. In this
> project you build the two framework pieces every later project depends on: a `DataLoader` that
> serves shuffled mini-batches, and an `optim` module with SGD, Momentum, RMSprop and Adam,
> learning-rate schedules and gradient clipping. You start from the exponentially weighted
> average, the one idea behind all three "smart" optimizers, then watch the optimizers race
> across classic 2-D test functions drawn as contour plots, and finally compare them, and
> mini-batch sizes, on Fashion-MNIST, by epochs *and* by wall-clock time.

**Syllabus coverage:** DL2 module 2 (mini-batch gradient descent, exponentially weighted
averages, bias correction, momentum, RMSprop, Adam, learning-rate decay, local optima and
plateaus) · **Prerequisites:** 05-01 (`gradcheck`, `init`, train/dev split, `split_indices`),
04-03 (engine), 01-03 (contour plots) · **Dataset:** synthetic time series and 2-D test functions
(generated), Fashion-MNIST (`data/fashion-mnist/`) · **New in core/:** `optim` (SGD, Momentum,
RMSprop, Adam, AdamW, parameter groups, step-indexed LR schedules incl. warm-up + cosine,
gradient clipping), `data` (Dataset of sample structs, DataLoader with collate, splits) · **Estimated time:** 20–28 h · **Core path:** ~17–24 h (all steps
except 9, 10); full: ~20–28 h

## What you will learn

- Batch vs. stochastic vs. mini-batch gradient descent: noise, vectorization efficiency, and
  updates per epoch. Plus the vocabulary: iteration, epoch, mini-batch $X^{\{t\}}$.
- Exponentially weighted averages: the recurrence, the effective window $\approx 1/(1-\beta)$, and
  bias correction.
- Momentum, RMSprop and Adam as EWMAs of the gradient and of its square, and why they help on
  ill-conditioned problems.
- Learning-rate decay schedules (including warm-up + cosine), parameter groups, and gradient
  clipping.
- How the loss landscape of a high-dimensional network differs from 2-D intuition: saddle points
  and plateaus rather than bad local minima.

## Background

### Mini-batches

Split the $m$ training examples into mini-batches $X^{\{1\}}, \dots, X^{\{T\}}$ of size $B$ (shuffle
every epoch; the last batch may be smaller). One **iteration** is one parameter update on one
mini-batch; one **epoch** is one pass over the training set ($\lceil m/B\rceil$ iterations).

- $B = m$: batch GD. Smooth cost, but one update per epoch, which is slow on big data.
- $B = 1$: stochastic GD. Very noisy, no vectorization benefit, never settles exactly.
- In between (typically 32–512, powers of 2 by tradition): the gradient is a decent estimate,
  `gemm` has enough work, and you get many updates per epoch. The cost curve is noisy but trends
  down. If it does not trend down, look for a bug or too large an $\alpha$.

### Exponentially weighted averages (EWMA)

$$v_t = \beta v_{t-1} + (1-\beta)\theta_t,\qquad v_0 = 0.$$
Unrolled, $v_t = (1-\beta)\sum_{k\le t}\beta^{t-k}\theta_k$: weights decay geometrically.
Since $\beta^{1/(1-\beta)} \approx 1/e$, the average "remembers" about $1/(1-\beta)$ steps
($\beta = 0.9$ → ~10, $0.98$ → ~50). Because $v_0 = 0$, early values are biased toward 0.
**Bias correction** divides by $1 - \beta^t$.

*Exercise:* show that the weights $(1-\beta)\beta^{t-k}$ for $k=1..t$ sum to $1-\beta^t$, which
justifies the correction.

### The optimizers

With gradient $g = dW$ (and the same for $b$), learning rate $\alpha$, step counter $t$ (from 1):

| Optimizer | State update | Parameter update |
| --- | --- | --- |
| SGD | — | $W \leftarrow W - \alpha g$ |
| Momentum | $v \leftarrow \beta v + (1-\beta) g$ | $W \leftarrow W - \alpha v$ |
| RMSprop | $s \leftarrow \beta_2 s + (1-\beta_2) g^2$ | $W \leftarrow W - \alpha\, g/(\sqrt{s} + \varepsilon)$ |
| Adam | $v \leftarrow \beta_1 v + (1-\beta_1)g$, $s \leftarrow \beta_2 s + (1-\beta_2)g^2$, $\hat v = v/(1-\beta_1^t)$, $\hat s = s/(1-\beta_2^t)$ | $W \leftarrow W - \alpha\,\hat v/(\sqrt{\hat s} + \varepsilon)$ |

Defaults: $\beta = \beta_1 = 0.9$, $\beta_2 = 0.999$ (for both RMSprop and Adam; PyTorch's RMSprop
default is 0.99), $\varepsilon = 10^{-8}$; $\alpha$ still needs tuning (Adam's common starting
point is $10^{-3}$). Squares and roots are elementwise. RMSprop has no bias correction.

Intuition: on a long narrow valley, gradients oscillate across the valley and point weakly along
it. **Momentum** averages the oscillations away and accumulates the consistent direction (a ball
with velocity and friction). **RMSprop** divides each coordinate by its recent RMS gradient, which
damps steep directions and boosts flat ones. **Adam** = momentum + RMSprop + bias correction.

Conventions differ. PyTorch's SGD momentum uses $v \leftarrow \beta v + g$ (no $1-\beta$), which
rescales the effective learning rate by ~$1/(1-\beta)$. Pick the course's form, but know the
other when comparing hyperparameters with papers.

**Weight decay in adaptive optimizers.** In `optim`, the `weight_decay` option $\lambda$ means
**L2-in-gradient**: $g \leftarrow g + \lambda W$ before the optimizer's update (05-01's L2 with
$\lambda_{05\text{-}01}/m$ folded into $\lambda$). For SGD that is exactly the course's L2. Adam
then rescales the added $\lambda W$ by $1/\sqrt{\hat s}$, so heavily-updated weights are decayed
less. *Decoupled* weight decay (**AdamW**, a separate optimizer or flag) feeds the raw $g$ into
Adam and applies $W \leftarrow W - \alpha\lambda W$ separately (with $W$ from before the
step). Support both and compare them in Experiment 5.

### Learning-rate decay and clipping

Schedules (epoch $e$ starting at 0): $\alpha = \frac{\alpha_0}{1 + \text{decay}\cdot e}$;
exponential $\alpha = \gamma^{e}\alpha_0$ (e.g. $\gamma = 0.95$); $\alpha = \frac{k}{\sqrt{e+1}}\alpha_0$;
step / "fixed interval scheduling" $\alpha = \frac{\alpha_0}{1 + \text{decay}\cdot\lfloor e/\text{interval}\rfloor}$
(or halve every $N$ epochs). Rationale: big steps early make fast progress, and small steps late
let the noisy mini-batch iterates settle closer to the minimum.

The course indexes schedules by epoch, but implement them as functions of the **optimizer step**
$t$ (with $e = t / \text{steps\_per\_epoch}$ when you want the course's form). Course 07 and the
Transformers in 08-05 need a schedule that changes within an epoch: **linear warm-up + cosine
decay**, $\alpha_t = \alpha_0\, t/T_w$ for $t < T_w$, then
$\alpha_t = \alpha_{\min} + \tfrac12(\alpha_0 - \alpha_{\min})\big(1 + \cos(\pi\,\tfrac{t - T_w}{T - T_w})\big)$
up to the last step $T$. Warm-up keeps the first steps small while Adam's second-moment
estimate and BatchNorm statistics are still unreliable.

**Gradient clipping by global norm:** if $\lVert g\rVert_2 = \sqrt{\sum_{\text{all params}} \lVert g_p\rVert^2} > c$,
scale every $g_p$ by $c/\lVert g\rVert_2$ (exactly that factor, no $+10^{-6}$ in the
denominator), and return the norm measured *before* clipping, which is the number worth logging.
This keeps the direction and bounds the step. It's
essential for RNNs (08-01), and harmless to have now.

### Local optima, saddle points, plateaus

In 2-D pictures, gradient descent gets trapped in bad local minima. In a network with millions of
parameters, a critical point ($\nabla J = 0$) is a local minimum only if the curvature is
positive in *every* direction, which becomes very unlikely. Most critical points are **saddle
points**. The practical problem is **plateaus**: long regions where gradients are tiny and
plain GD crawls. Momentum and Adam help to cross them.

## The data

- **Synthetic time series** for EWMA: e.g. 365 "days" of
  $\theta_t = 10 + 8\sin(2\pi t/365) + \mathcal{N}(0, 3^2)$ (a stand-in for Ng's London temperatures).
- **2-D test functions** (you write $f$ with your tensor ops so that autograd gives the gradient):
  - ill-conditioned quadratic $f = \tfrac12(x^2 + 50y^2)$, start $(-4, 1)$; minimum $(0,0)$;
  - Rosenbrock $f = (1-x)^2 + 100(y - x^2)^2$, start $(-1.5, 2)$; minimum $(1,1)$ in a curved, flat valley;
  - Beale $f = (1.5 - x + xy)^2 + (2.25 - x + xy^2)^2 + (2.625 - x + xy^3)^2$, start $(1, 1.5)$ or similar; minimum $(3, 0.5)$;
  - saddle $f = x^2 - y^2$, start $(-1, 10^{-3})$ (unbounded below; stop after a fixed number of steps).
- **Fashion-MNIST:** the course-wide 50k/10k/10k split. Inputs scaled to $[0,1]$ (or standardized).

## Step-by-step

### Step 1: EWMA and bias correction

Generate the series, compute EWMAs with $\beta \in \{0.5, 0.9, 0.98\}$, with and without bias
correction, and plot them over the scatter of raw points.

✅ **Checkpoint:** $\beta=0.98$ is smooth but lags behind the seasonal curve (shifted right).
$0.5$ is noisy. $0.9$ is in between. Without correction, the $0.98$ curve starts near 0 and needs
on the order of 100–150 steps to catch up (after 50 steps it has only reached
$1 - 0.98^{50} \approx 64\%$ of the corrected value; after 150 steps, 95%). With correction it
starts on the data. Answer key for a short series: `checks/05-02_ewma_bias_correction.txt`
(format: `checks/README.md`). Your numerical check: average of
the last 10 values for $\beta=0.9$ is close to $v_t$ (not equal; explain why).

### Step 2: The `Optimizer` interface and SGD

```cpp
struct ParamGroup { std::vector<std::pair<std::string, Tensor>> params;   // named
                    double weight_decay = 0.0, lr_scale = 1.0; };
class Optimizer { public:
    Optimizer(std::vector<ParamGroup> groups, double lr);
    virtual ~Optimizer() = default;
    virtual void step() = 0;   // reads p.grad(), updates p in place under no_grad
    void zero_grad();
    double lr;                 // schedules write this
protected: std::vector<ParamGroup> groups_; std::int64_t t_ = 0;  // t_: Adam's step counter
};
```

**Parameter groups** let different parameters use different settings. The one every later
course needs: weight decay on weight matrices only, never on biases or normalization
parameters (05-03's BatchNorm, 08-05's LayerNorm). Write a helper
`decay_groups(module, weight_decay)` that splits `named_parameters()` into a decayed group
(names ending in `weight` of `Linear`/conv layers) and a non-decayed group (biases, norm gains
and shifts). A plain overload taking `std::vector<Tensor>` (one group) keeps simple scripts simple.

Per-parameter state (velocity, squared-gradient average) is allocated lazily with each
parameter's shape. Key it by parameter name rather than by position so it can be saved and
restored later (07-02 resumes training from checkpoints). Skip parameters whose `grad` is empty
(frozen parameters, 05-01). Updates must be in place on the parameter's storage. 04-03's
"replace the tensor" bug comes back here if you're not careful.

✅ **Checkpoint:** `SGD` reproduces 04-03's `sgd_step` training of the Fashion-MNIST MLP
bit-for-bit with the same seed. A test with `decay_groups`, zero gradients and weight decay > 0:
after one step the weights shrink and the biases are bit-identical.

### Step 3: Momentum, RMSprop, Adam (+ weight decay)

Implement all three with the course's formulas and defaults, plus `weight_decay`
(L2-in-gradient, $g \leftarrow g + \lambda W$, per parameter group) and AdamW (decoupled,
$W \leftarrow W - \alpha\lambda W$).

✅ **Checkpoint:** unit tests on a single scalar parameter with a hand-computed gradient
sequence (e.g. $g = 1, 2, -1$): your updates match a hand/spreadsheet calculation to 1e-6. In
particular, Adam's *first* step moves each parameter by almost exactly $\alpha$ in the direction of
$-\text{sign}(g)$, whatever the gradient's magnitude. Explain why from the formulas. All six
variants (SGD, Momentum, RMSprop, Adam, Adam + L2, AdamW) match the trajectories in
`checks/05-02_optimizer_steps.txt`, including the $g = 0$ entry (no $0/0$).

### Step 4: The 2-D optimizer playground

Represent $(x, y)$ as a 2-element parameter tensor, write each test function with tensor ops,
and drive it with your optimizers (`zero_grad`, forward, `backward`, `step`), recording the
trajectory. Draw each function's contours (marching squares from 01-01/01-03; use log-spaced
levels for Rosenbrock and Beale) and overlay one coloured trajectory per optimizer with a legend.
Tune each optimizer's $\alpha$ roughly (a few values each) and say so on the plot.

✅ **Checkpoint:** on the ill-conditioned quadratic, SGD zig-zags across the narrow axis (or
diverges if $\alpha > 2/50$; verify this threshold) while momentum and Adam head down the
valley. On Rosenbrock, all reach the valley quickly. Progress *along* it is slow for SGD and
faster for momentum/Adam. On the saddle, SGD started at $y = 10^{-3}$ creeps away from the saddle
very slowly (the $y$ component grows geometrically from a tiny value), while Adam escapes much
sooner (its per-coordinate normalization enlarges the tiny $y$ gradient). Plot $f$ vs. iteration
for each optimizer next to the contour plots.

### Step 5: Schedules and clipping

Schedules indexed by optimizer step, e.g. `using Schedule = std::function<double(std::int64_t
step)>;` returning a multiplier on the base $\alpha$: inverse-time decay, exponential,
inverse-sqrt and step decay (all in the course's per-epoch form via `steps_per_epoch`), plus
`warmup_cosine(warmup_steps, total_steps, min_ratio)`. The training loop sets
`opt.lr = base_lr * schedule(step)` before each `step()`.
`clip_grad_norm(params, max_norm) → double total_norm`.

✅ **Checkpoint:** a plot of $\alpha$ vs. step for the five schedules (the per-epoch ones are
staircases or smooth curves depending on how you map steps to epochs). `warmup_cosine(100, 1000,
0)` gives multiplier 0 at step 0, 0.5 at step 50, 1 at step 100, 0.5 at step 550 and 0 at step
1000 (the step counter starts at 0). The per-epoch schedules match
`checks/05-02_lr_schedules.txt` (epochs count from 0). A test: gradients with total norm 10
clipped to 1 have norm 1 (to 1e-6) and unchanged direction (cosine similarity 1). Gradients below
the threshold are untouched, and the returned value is the pre-clip norm. Compare with
`checks/05-02_clip_grad_norm.txt`.

### Step 6: The `data` module

```cpp
struct Example { Tensor x; std::vector<Tensor> targets; Index ints; };   // one sample
struct Batch   { Tensor x; std::vector<Tensor> targets; Index ints; Tensor mask; };
class Dataset { public: virtual std::int64_t size() const = 0;
                        virtual Example get(std::int64_t i) const = 0; };
using Collate = std::function<Batch(std::span<const Example>)>;  // default: stack everything
class DataLoader { public: DataLoader(const Dataset&, std::int64_t batch_size, bool shuffle,
                                      std::uint64_t seed, bool drop_last = false, Collate = {});
                   /* begin()/end() iterating Batches; reshuffles at the start of each epoch */ };
```

A sample is a struct of tensors, not one image plus one `int`, because later datasets return
multi-hot labels (06-03), YOLO targets and label maps (07-03) and variable-length sequences
(08-01, 08-03). `Example::ints` holds integer labels (a 0-d or 1-d `Index`). The default collate
`stack`s every field along a new batch axis. A padding collate pads variable-length `x` to the
longest in the batch and fills `mask` (1 = real, 0 = padding). Keep the order of examples
(the sampler) separate from collation, so 06-02 can add a mixing sampler.

Provide an in-memory `TensorDataset` (wraps an `[N, …]` tensor + an `Index` of labels) and a
`Subset` view (indices into another dataset), and move 05-01's `split_indices` here as
`random_split`. Shuffle with a seed derived from `(seed, epoch)` so runs are reproducible and
epochs differ. Batches are gathered into a fresh contiguous tensor. For an in-memory
`TensorDataset`, a fast path that `index_select`s the whole batch at once avoids per-example
copies.

✅ **Checkpoint:** tests: with $N = 10$, $B = 4$: batches of 4, 4, 2 (or 4, 4 with `drop_last`);
every index appears exactly once per epoch; two epochs give different orders; the same seed
gives the same orders in a new run. A `random_split` of 60,000 into 50,000/10,000 has no overlap.
A toy dataset of sequences with lengths 3, 5, 2 and the padding collate gives `x` of shape
`[3, 5, …]` and a mask whose row sums are 3, 5, 2.

### Step 7: Mini-batch size on Fashion-MNIST

MLP 784-256-128-10 (ReLU, He init), plain SGD. Train for a fixed budget (e.g. 10 epochs) with
$B \in \{1, 32, 64, 256, 1024, 50000\}$, scaling $\alpha$ sensibly (larger batches tolerate larger
$\alpha$; a couple of quick tries per size). Plot (a) train loss vs. epoch, (b) train loss vs.
wall-clock seconds, (c) dev accuracy vs. wall-clock. For $B=1$ you can cap the run at 1 epoch,
or a subset, since it is slow.

✅ **Checkpoint:** batch GD ($B=50000$) improves smoothly but very slowly *per epoch* (only 10
updates in 10 epochs). $B=1$ gets many updates per epoch, but each step is dominated by framework
overhead (graph construction, allocation), so its wall-clock per epoch is huge, likely minutes vs.
seconds. Measure it, then profile one $B=1$ step to see where the time goes. Mid-size batches
(roughly 32–256) win on the wall-clock plot. Explain the two plots together in `NOTES.md`.

### Step 8: Optimizer comparison on Fashion-MNIST

Same MLP, $B = 64$, 15–20 epochs, 3 seeds: SGD ($\alpha \approx 0.05$–$0.1$), Momentum (same order
of $\alpha$ in the course's form), RMSprop ($\alpha \approx 10^{-3}$), Adam ($\alpha = 10^{-3}$).
Do a small $\alpha$ sweep for each (3–4 values) and plot the best of each: train loss and dev
accuracy vs. epoch.

✅ **Checkpoint:** Adam typically gets the lowest training loss in the first few epochs with its
default-ish $\alpha$. Momentum is faster than plain SGD. Final dev accuracies end up close (often
within ~1 point) once each is reasonably tuned. Well-tuned SGD+momentum can match or beat
Adam on dev accuracy. Don't overclaim a winner from small differences: compare against the seed
spread. Expect dev accuracy in the high 80s for all of them.

### Step 9: Learning-rate decay (optional)

Take your best SGD+momentum and Adam settings and add (a) inverse-time decay and (b) step decay
(e.g. ÷10 at 2/3 of training). Plot dev accuracy and train loss vs. epoch with and without.

✅ **Checkpoint:** with decay, the late-training loss curve gets smoother and slightly lower, and
dev accuracy often ends a bit higher or at least more stable from epoch to epoch. The effect is
modest on this problem. Report it honestly, even if it's within noise.

### Step 10: Saddle points and plateaus in a real network (optional)

Train a deep, narrow network that starts in a plateau: e.g. 784-[32]×8-10 with sigmoid hidden
units and small init (std 0.01). Track the loss and the global gradient norm per iteration for SGD
and Adam.

✅ **Checkpoint:** SGD's loss stays near $\ln 10 \approx 2.30$ for a long stretch with a
tiny gradient norm (a plateau), possibly for the whole run. Adam leaves it much sooner.
Relate this to the course's "problem of plateaus" in `NOTES.md`.

## Experiments

Answer in `NOTES.md`:

1. **β sweep for momentum:** $\beta \in \{0, 0.5, 0.9, 0.99\}$ on the quadratic and on Fashion-MNIST.
   What does $\beta = 0.99$ do on the quadratic (overshoot/spiral)? Why?
2. **Adam without bias correction:** what changes in the first ~100 steps, on the 2-D functions
   and on Fashion-MNIST? Look at the first step's size.
3. **Adam's ε:** try $10^{-8}$, $10^{-4}$, $10^{-1}$. At what ε does Adam behave like momentum SGD?
4. **Linear scaling rule:** when you double the batch size, does doubling $\alpha$ keep the
   per-epoch curve roughly the same (for SGD)? Up to which batch size?
5. **L2 vs. decoupled weight decay** with Adam on the 1k Fashion-MNIST testbed from 05-01: which
   gives the better dev accuracy at its best λ?
6. **Clipping:** set the SGD learning rate deliberately too high so training diverges. Does
   clipping at norm 1–5 rescue it? What does the log of the pre-clip norm look like?

## Common pitfalls

- Forgetting to reshuffle each epoch, or shuffling X and y with different permutations.
- Step counter $t$ starting at 0 in Adam's bias correction, which divides by zero on the first step.
- Creating optimizer state with the wrong shape (e.g. a scalar per tensor instead of per element).
- Building a graph inside `step()`: run updates under `no_grad`, or memory grows every step.
- Keeping optimizer state across experiments by reusing the object. Create a fresh optimizer per run.
- Constructing the optimizer *before* replacing a model's parameters (e.g. reinitializing by
  assignment). The optimizer then updates orphaned tensors.
- Comparing optimizers at one shared learning rate. Each needs its own.
- Wall-clock comparisons with other programs running or with thermal throttling. Repeat and take medians.
- Dividing the loss by the dataset size instead of the batch size, which makes $\alpha$ depend on $m$.

## Stretch goals

- **Nesterov momentum** and **AdaGrad**, added to the playground.
- **Learning-rate range test:** increase $\alpha$ exponentially over one epoch, plot loss vs. $\alpha$,
  and pick $\alpha$ from the curve.
- **Cosine annealing with warm restarts** (SGDR), building on Step 5's `warmup_cosine`.
- **Animated trajectories:** write one frame per N steps for the playground.
- A background-thread **prefetching DataLoader** (only if profiling shows data loading matters,
  which it probably won't for in-memory datasets).

## Done when

- [ ] EWMA plot with three β values, with/without bias correction.
- [ ] SGD, Momentum, RMSprop, Adam (+ weight decay options) pass hand-computed unit tests.
- [ ] Playground: contour + trajectory plots for all four test functions and all optimizers.
- [ ] Schedules plotted, clipping tested.
- [ ] `DataLoader` tests pass (coverage, partial batch, reproducibility).
- [ ] Fashion-MNIST: batch-size study (epochs and wall-clock) and optimizer comparison with
      seeds, discussed in `NOTES.md` (plus the LR-decay and plateau experiments if you did the
      optional Steps 9–10).
- [ ] `decay_groups` test (biases untouched by weight decay) and the warm-up + cosine schedule test pass.
- [ ] **Promote to `core/`:** `optim` (`Optimizer` with `ParamGroup`s, `SGD`, `Momentum`,
      `RMSprop`, `Adam`, `AdamW`, `decay_groups`, step-indexed schedules incl. `warmup_cosine`,
      `clip_grad_norm`) and `data` (`Example`/`Batch`, `Dataset`, `TensorDataset`, `Subset`,
      `random_split`, `DataLoader` with default and padding collate), with tests. The 2-D test functions can stay project-local.

## Self-check quiz

**Before you start**

1. For $f(x,y) = \tfrac12(x^2 + 50y^2)$, what is $\nabla f$ at the start point $(-4, 1)$?

   <details><summary>Answer</summary>

   $(x, 50y) = (-4, 50)$. The gradient points mostly across the narrow valley, not towards the minimum.

   </details>

2. Roughly how many recent values does an EWMA with $\beta = 0.98$ average over?

   <details><summary>Answer</summary>

   About $1/(1-\beta) = 50$ values, because $0.98^{50} \approx 1/e$.

   </details>

3. With 50,000 training examples and batch size 64, how many iterations make one epoch?

   <details><summary>Answer</summary>

   $\lceil 50000/64 \rceil = 782$ (the last batch has 16 examples unless you use `drop_last`).

   </details>

**After you finish**

1. What is the largest learning rate for which plain gradient descent converges on $\tfrac12(x^2 + 50y^2)$, and why?

   <details><summary>Answer</summary>

   $\alpha < 2/50 = 0.04$. The $y$ coordinate is multiplied by $(1 - 50\alpha)$ each step, which has magnitude below 1 only for $0 < \alpha < 0.04$. Above $1/50$ it already flips sign each step (zig-zag).

   </details>

2. Estimate: for course-form momentum with $\beta = 0.9$ on the same quadratic, roughly where is the divergence threshold for $\alpha$?

   <details><summary>Answer</summary>

   The course form is heavy-ball momentum with step $\alpha(1-\beta)$ and momentum $\beta$, which is stable while $\alpha(1-\beta)\lambda_\max < 2(1+\beta)$. That gives $\alpha < 2\cdot1.9/(0.1\cdot50) = 0.76$, about 19 times SGD's limit (a quick simulation confirms that 0.74 converges and 0.78 diverges).

   </details>

3. Why does Adam's very first step move each parameter by almost exactly $\alpha$?

   <details><summary>Answer</summary>

   At $t = 1$, $\hat v = g$ and $\hat s = g^2$, so the step is $\alpha\, g/(|g| + \varepsilon) \approx \alpha\,\operatorname{sign}(g)$, whatever the gradient's size. If $|g|$ is comparable to $\varepsilon$, the step is visibly smaller.

   </details>

4. Predict what happens if Adam's step counter starts at $t = 0$ in the bias correction.

   <details><summary>Answer</summary>

   $1 - \beta^0 = 0$, so $\hat v$ and $\hat s$ divide by zero on the first step. The parameters become Inf or NaN immediately.

   </details>

5. A weight's gradient has a large variance. Under Adam with L2-in-gradient ($g \leftarrow g + \lambda W$), is it decayed more or less than under AdamW?

   <details><summary>Answer</summary>

   Less. The $\lambda W$ term is divided by $\sqrt{\hat s}$, which is large for that weight, while AdamW subtracts $\alpha\lambda W$ directly, independent of the gradient statistics.

   </details>

6. Quick estimate: what multiplier does `warmup_cosine(100, 1000, 0)` give at step 325?

   <details><summary>Answer</summary>

   $(325-100)/900 = 0.25$ of the cosine phase: $\tfrac12(1 + \cos(\pi/4)) \approx 0.85$.

   </details>

7. Why does global-norm clipping keep the update direction while clipping each element to $[-c, c]$ does not?

   <details><summary>Answer</summary>

   Global-norm clipping multiplies every gradient entry by the same factor $c/\lVert g\rVert$. Per-element clipping caps large entries and leaves small ones alone, which changes their ratios and therefore the direction.

   </details>

8. Why is $B = 1$ so slow per epoch in your framework, even though it does the same number of FLOPs as $B = 64$?

   <details><summary>Answer</summary>

   Each step pays a fixed overhead (graph nodes, `std::function`s, allocations, thread-pool dispatch) that $B = 64$ amortizes over 64 examples. A $1\times784$ by $784\times256$ matmul also can't use blocking or threads effectively.

   </details>

## Further reading

- Deep Learning Specialization, Course 2, Week 2: "Mini-batch Gradient Descent", "Understanding
  Mini-batch Gradient Descent", "Exponentially Weighted Averages", "Bias Correction in Exponentially
  Weighted Averages", "Gradient Descent with Momentum", "RMSprop", "Adam Optimization Algorithm",
  "Learning Rate Decay", "The Problem of Local Optima".
- D. Kingma and J. Ba, "Adam: A Method for Stochastic Optimization", *ICLR*, 2015.
- I. Loshchilov and F. Hutter, "Decoupled Weight Decay Regularization", *ICLR*, 2019.
- I. Sutskever, J. Martens, G. Dahl, G. Hinton, "On the importance of initialization and momentum
  in deep learning", *ICML*, 2013.
- T. Tieleman and G. Hinton, Lecture 6.5 "rmsprop", *Neural Networks for Machine Learning*
  (Coursera), 2012. The usual citation for RMSprop.
- Y. Dauphin et al., "Identifying and attacking the saddle point problem in high-dimensional
  non-convex optimization", *NIPS*, 2014.
- S. Ruder, "An overview of gradient descent optimization algorithms", arXiv:1609.04747, 2016.
- Goodfellow, Bengio, Courville, *Deep Learning*, 2016, Ch. 8 (Optimization for Training Deep Models).
