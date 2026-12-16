# 05-03: BatchNorm, Hyperparameter Search & Framework Polish

> This project finishes the first version of your framework. You add batch normalization (deriving
> its backward pass, which is a classic exercise), `Sequential` models with named parameters and
> buffers, and checkpoints you can save and reload. Then you stop guessing hyperparameters:
> a random-search harness samples learning rates and momentum terms on the right (logarithmic)
> scales, runs trials in parallel on your 4 cores, and writes everything to CSV. You plot the
> results on log axes, zoom in coarse-to-fine, and tune a Fashion-MNIST MLP to roughly 89–90% test
> accuracy. The course's TensorFlow module becomes a short write-up: your engine is your
> TensorFlow, so compare the two honestly.

**Syllabus coverage:** DL2 module 3 (tuning process, appropriate scale for hyperparameters,
pandas vs. caviar, batch normalization at train and test time, softmax regression, deep-learning
frameworks / TensorFlow) · **Prerequisites:** 05-01 (`gradcheck`, `init`, `Dropout`, train/eval
mode), 05-02 (`optim`, `data`), 04-01 (`ThreadPool`, `gemm`) · **Dataset:** Fashion-MNIST
(`data/fashion-mnist/`) · **New in core/:** `BatchNorm1d`, module buffers, `Sequential`,
`serialize`, `hparam`, log-scale axes in `plot` · **Estimated time:** 22–30 h · **Core path:**
~20–27 h (all steps except 13); full: ~22–30 h

## What you will learn

- Batch normalization: the forward computation, a hand-derived backward, running statistics for
  test time, where to place it, and why it helps.
- Which hyperparameters matter most, why random search beats grid search, and how to sample on
  log scales (including for $\beta$ near 1).
- Coarse-to-fine search, and the "pandas vs. caviar" choice under a compute budget.
- Running parallel experiments without oversubscribing the CPU.
- Model persistence: a versioned binary format, buffers vs. parameters, round-trip testing.
- How your engine relates to TensorFlow/PyTorch: eager vs. graph execution, tapes, modules,
  optimizers.

## Background

### Batch normalization

For a mini-batch of pre-activations $Z \in \mathbb{R}^{m\times n}$ (rows = examples), per feature $j$:
$$\mu_j = \frac1m\sum_i Z_{ij},\quad \sigma_j^2 = \frac1m\sum_i (Z_{ij} - \mu_j)^2,\quad
\hat Z_{ij} = \frac{Z_{ij} - \mu_j}{\sqrt{\sigma_j^2 + \varepsilon}},\quad \tilde Z_{ij} = \gamma_j\hat Z_{ij} + \beta_j.$$
$\gamma, \beta$ are learned (don't confuse this $\beta$ with momentum's). With
$\gamma = \sqrt{\sigma^2+\varepsilon}$, $\beta = \mu$ BN can represent the identity, so it
restricts nothing. $\varepsilon \approx 10^{-5}$. The course places BN **between the linear
part and the activation**: $Z = A W^\top$ (the bias $b$ is now redundant because $\beta$ replaces
it, so drop it), $\tilde Z = \text{BN}(Z)$, $A = g(\tilde Z)$.

**Why it helps (intuition, per the course):** (1) like input normalization, but for every layer's
inputs, which keeps the optimization landscape better conditioned and allows larger learning
rates; (2) it reduces "covariate shift" of a layer's inputs as earlier layers change, so later
layers see a more stable distribution; (3) a slight regularization effect, because each
example's normalization depends on the random mini-batch it is in (noise, like dropout but
weaker). Don't use it *as* a regularizer. Whether (2) is the true mechanism is debated in later
research (see *Further reading*). The empirical benefit is not in doubt.

**Test time:** a single example has no batch statistics. During training keep exponentially
weighted averages (05-02!) of $\mu$ and $\sigma^2$ across mini-batches, and use those at test time.
Conventions: the course writes $\mu_{\text{run}} \leftarrow \beta\mu_{\text{run}} + (1-\beta)\mu$
with $\beta \approx 0.9$. PyTorch writes `momentum = 0.1` for the weight of the *new* value
(the same thing). PyTorch also stores the unbiased variance ($\frac{1}{m-1}$) in the running
estimate. **This curriculum's convention:** biased batch variance ($\frac1m$) both for
normalizing and in the running estimate, running-stat $\beta = 0.9$, $\varepsilon = 10^{-5}$.

*Exercise (on paper):* derive $\frac{\partial J}{\partial Z}$, $\frac{\partial J}{\partial\gamma}$,
$\frac{\partial J}{\partial\beta}$ given $\bar{\tilde Z} = \partial J/\partial\tilde Z$. Draw the
per-feature computation graph: $Z \to \mu$, $(Z,\mu)\to\sigma^2$, $(Z,\mu,\sigma^2)\to\hat Z$,
$\hat Z \to \tilde Z$. Note that $Z$ reaches $\hat Z$ through three paths. Simplify to a form
that needs only $\bar{\tilde Z}$, $\hat Z$, $\gamma$ and $\sigma^2$.

<details><summary>Check your derivation</summary>

Per feature (sums over the batch index $i$; $\bar{\hat Z} = \gamma\,\bar{\tilde Z}$):
$$\bar\beta = \sum_i \bar{\tilde Z}_i,\qquad \bar\gamma = \sum_i \bar{\tilde Z}_i\,\hat Z_i,$$
$$\bar Z_i = \frac{1}{m\sqrt{\sigma^2+\varepsilon}}\Big(m\,\bar{\hat Z}_i - \sum_k \bar{\hat Z}_k - \hat Z_i\sum_k \bar{\hat Z}_k\hat Z_k\Big).$$
Sanity properties: $\sum_i \bar Z_i = 0$ for every feature (exactly), and
$\sum_i \bar Z_i\hat Z_i = 0$ when $\varepsilon = 0$. BN's output is invariant to shifting its
input, and (for $\varepsilon = 0$) to scaling it, so the gradient has no component in those
directions. With $\varepsilon > 0$ the second sum equals
$\frac{\varepsilon}{\sigma^2+\varepsilon}\cdot\frac{1}{\sqrt{\sigma^2+\varepsilon}}\sum_i \bar{\hat Z}_i\hat Z_i$,
which is tiny for ordinary features but can reach ~$10^{-2}$ for a feature with very small
variance. Cache $\hat Z$ and $1/\sqrt{\sigma^2+\varepsilon}$ in forward.
</details>

### Hyperparameter tuning

Ng's rough priority order: **(1)** learning rate $\alpha$; **(2)** momentum $\beta$ (≈0.9),
mini-batch size, hidden units; **(3)** number of layers, learning-rate decay; and rarely
Adam's $\beta_1, \beta_2, \varepsilon$ (keep the defaults).

- **Random, not grid.** With a $5\times5$ grid over $(\alpha, \varepsilon)$ you try only 5 distinct
  values of the important one. 25 random points try 25. You rarely know in advance which
  hyperparameters matter.
- **Coarse to fine.** Sample broadly, find the region where good runs cluster, and sample densely there.
- **Appropriate scale.** Hidden units or layers: uniform (integers) is fine. $\alpha \in [10^{-4}, 10^{-1}]$:
  sample $r \sim \mathcal{U}(-4, -1)$, $\alpha = 10^r$, so each decade gets equal attention.
  $\beta \in [0.9, 0.999]$: sample $1-\beta = 10^r$ with $r\sim\mathcal{U}(-3,-1)$, because sensitivity
  explodes near 1 ($0.9990 \to 0.9995$ changes the averaging window from ~1000 to ~2000 steps,
  while $0.900 \to 0.9005$ barely matters). Same for $\lambda$ (log scale).
- **Pandas vs. caviar.** With little compute, babysit one model (panda: one baby, lots of
  attention), adjusting $\alpha$ by hand day by day. With plenty of compute, train many in parallel and
  pick the best (caviar: many eggs). Your 4-core laptop is a small caviar farm for MLPs, and
  a panda for CNNs later.
- **Re-evaluate occasionally.** Best settings go stale as data and code change.

### Softmax regression (revisited)

The $C$-class generalization of logistic regression: $Z = XW^\top + b$ ($m\times C$),
$\hat Y = \text{softmax}(Z)$ row-wise, loss $-\sum_c Y_c\log\hat Y_c$, and $dZ = \hat Y - Y$.
You've implemented it twice (02-01, 04-03's fused op). The new point here is to use it as a
**baseline**: a model with no hidden layer tells you how much the hidden layers buy.
*Exercise:* show that softmax with $C = 2$ is exactly logistic regression on $z_1 - z_0$.

## The data

Fashion-MNIST with the course-wide split (seeded 50,000 train / 10,000 dev from the 60,000
training images; official 10,000 test). Standardize or scale to $[0,1]$ consistently with 05-02.
**All tuning decisions use dev accuracy. Evaluate test exactly once**, for the final model, and
write that down. For fast search trials you may train on a 10,000–20,000 example subset of train
for a few epochs, then verify the winners on the full set.

## Step-by-step

### Step 1: BatchNorm composed from primitives (reference implementation)

Implement BN forward using existing ops: mean along axis 0 (`keepdim`), subtract (broadcast
`[1,n]`), square, mean, add ε, `sqrt` (add the op with its VJP if missing), divide, then scale and
shift. Autograd gives you the backward for free.

✅ **Checkpoint:** output columns have mean ≈ 0 and variance ≈ 1 (to ~1e-5) when $\gamma=1,\beta=0$.
`gradcheck` (double build) passes for $Z$, $\gamma$, $\beta$. Keep this as the test oracle.

### Step 2: Fused `batch_norm` op with your derived backward

One op, one node, with the compact formula from your derivation, caching $\hat Z$ and
$1/\sqrt{\sigma^2+\varepsilon}$.

✅ **Checkpoint:** `gradcheck` passes ($\lesssim 10^{-7}$ relative). The fused op's gradients match the
composite version on random inputs to float tolerance. The sanity sum $\sum_i\bar Z_i \approx 0$
holds for every feature; $\sum_i \bar Z_i\hat Z_i$ is ≈ 0 for features with variance ≫ ε
(see the derivation note for why it isn't exactly 0). Forward, backward, running-stat update
and eval forward match `checks/05-03_batchnorm1d.txt` (format: `checks/README.md`). The fused op is
noticeably faster and allocates fewer temporaries than the composite (measure on a `[256, 512]` batch).

### Step 3: `BatchNorm1d` module with buffers

Add `register_buffer(name, tensor)` to `Module` (buffers are saved with the model but are not
parameters: the optimizer never sees them, and `requires_grad` is false). `BatchNorm1d(n,
momentum, eps)` has parameters `weight` ($\gamma$, init 1) and `bias` ($\beta$, init 0), and
buffers `running_mean` (0) and `running_var` (1). In training mode: batch statistics +
update the running buffers (under `no_grad`). In eval mode: running statistics, no update. Give
`Linear` a `bias = false` option.

✅ **Checkpoint:** tests: after many training-mode forwards on data drawn from
$\mathcal{N}(3, 2^2)$, `running_mean` ≈ 3 and `running_var` ≈ 4 (precisely ≈ $4(m-1)/m$ with the
biased batch variance, e.g. 3.94 at $m = 64$). Eval-mode output on a batch
of 1 works and is deterministic. Eval mode does not change the buffers. `parameters()` doesn't
include the buffers.

### Step 4: `Sequential`, named parameters and buffers

`Sequential` holds an ordered list of child modules (registered as `"0"`, `"1"`, …) and chains
`forward`. `named_parameters()` and `named_buffers()` return dotted names
(`"3.running_mean"`). Add a `summary()` that prints layer, output shape (for a given input
shape) and parameter count.

✅ **Checkpoint:** a
`Sequential{Linear(784,256,false), BatchNorm1d(256), ReLU, Dropout(0.2), Linear(256,10)}` prints
the expected names and a parameter count you verify by hand. `train()`/`eval()` reach the
nested BN and Dropout.

### Step 5: `serialize`: save and load checkpoints

A small binary format, e.g.: magic `"MLCK"`, `uint32` version, `uint32` entry count, then per
entry: name length + bytes, `uint32` ndim, `int64` dims, `uint32` dtype code, raw data. Save
parameters **and** buffers. Assert little-endian with `std::endian` (C++20 `<bit>`). On load,
validate everything (magic, version, names present, shapes equal, file length) and throw
with a precise message on mismatch. Never trust the file. Two options later courses need: a
dtype code that lets a float checkpoint load into the double build (converting), and a
non-strict load (`strict = false`) that loads the matching names and returns the lists of
missing and unexpected names, for transfer learning with a new head (06-02, 07-02).

✅ **Checkpoint:** round-trip test: save a trained model, load into a freshly constructed model
of the same architecture, and get *bit-identical* eval-mode logits on the test set. Loading
into a model with a different hidden size fails with a message naming the tensor and both
shapes. A truncated file fails cleanly (test it). A non-strict load of a model whose last
layer was renamed reports exactly that layer's tensors as missing and unexpected.

### Step 6: Log-scale axes in `plot`

Extend your 01-01 `plot` axes with a log-10 option: transform coordinates, ticks at decades
(plus optional 2× and 5× minor ticks), and labels like `1e-3`.

✅ **Checkpoint:** a test plot of $y = x^2$ on log–log axes is a straight line with slope 2, and
ticks land exactly on decades.

### Step 7: Softmax regression baseline

Train 784-10 softmax regression (Adam, a few epochs) on Fashion-MNIST.

✅ **Checkpoint:** dev/test accuracy roughly in the low-to-mid 80s % (computed: about 85% dev
and 84% test after 5 epochs of Adam, $\alpha = 10^{-3}$, batch 64, inputs in $[0,1]$).
This is the number your hidden layers have to beat. Show the 10 learned weight rows as 28×28
images in a grid: they look like blurry class templates (trousers, bags, shoes are easy to spot).

### Step 8: Deep MLP with vs. without BatchNorm

An 8-hidden-layer MLP (width 256, ReLU, He init), with and without BN before each activation.
Same optimizer (SGD+momentum), same budget (e.g. 10 epochs), learning rates
$\{0.01, 0.05, 0.2, 1.0\}$, 2–3 seeds. Plot train loss vs. epoch (one panel per learning rate)
and dev accuracy at the end.

✅ **Checkpoint:** with BN, training loss falls faster per epoch, and larger learning rates remain
stable where the plain network diverges or stalls. Per-*epoch* time is somewhat higher with BN
(extra passes over activations). Check that the per-*wall-clock* advantage still holds. Also
verify eval mode on the BN model: dev accuracy computed in eval mode should be close to (often a bit
above) the train-mode accuracy on the same data. A large gap means the running stats are broken.

### Step 9: The `hparam` harness

```cpp
struct TrialConfig { std::map<std::string, double> values; std::uint64_t seed; };
double log_uniform(Rng&, double lo, double hi);            // 10^U(log10 lo, log10 hi)
double one_minus_log_uniform(Rng&, double lo, double hi);  // for beta in [lo, hi] near 1
struct TrialResult { TrialConfig cfg; double dev_acc, dev_loss, train_loss, seconds; };
std::vector<TrialResult> random_search(int n_trials, std::function<TrialConfig(Rng&)> sample,
                                       std::function<TrialResult(const TrialConfig&)> run,
                                       int n_parallel, const std::filesystem::path& csv_out);
```

Each trial builds its own model, optimizer and DataLoader from the config, with its own seed.
Append each finished trial to the CSV immediately (under a mutex) so a crash doesn't lose
results. Add early abort for diverged trials (NaN or loss above its initial value after an epoch).

✅ **Checkpoint:** histograms of 10,000 samples from `log_uniform(1e-4, 1e-1)` are flat on a log
x-axis (Step 6), and $1-\beta$ samples are flat in $\log_{10}$ over $[-3, -1]$. A 4-trial dry run
writes a valid CSV that your `csv` reader loads.

### Step 10: Parallel trials and oversubscription

Run 8 short trials (e.g. 2 epochs on a 10k subset) in three modes: (a) sequential, `gemm` with 4
threads; (b) 4 trials in parallel, each with `gemm` on 4 threads; (c) 4 trials in parallel, `gemm`
single-threaded. Measure total wall-clock time.

Before (b) and (c), audit thread safety: grad mode is `thread_local` (04-03), every trial owns its
RNGs, and the live-tensor counters are `std::atomic`. No other shared mutable state should
exist. Run once under `-fsanitize=thread`.

✅ **Checkpoint:** (b) is not faster than (a) or (c) and may be slower: 16 busy threads on 8
hardware threads thrash caches and contend for the pool. For small MLPs with small batches,
(c) usually gives the best throughput, because each trial's matmuls are too small to parallelize
well anyway. Your measurements decide. Make the per-thread `gemm` thread count configurable
(e.g. a `thread_local` override or a pool parameter) and record the policy you chose.

### Step 11: Coarse-to-fine search on Fashion-MNIST

Search space for an MLP with BN and dropout, trained with Adam or SGD+momentum: $\alpha$
(log-uniform $10^{-4}$–$10^{-1}$), $\beta$ or $\beta_1$ ($1-10^{U(-3,-1)}$), hidden units per layer
({64…1024}, log-uniform integers), number of hidden layers (1–4), λ for weight decay (log-uniform
$10^{-6}$–$10^{-2}$, or 0), dropout $p$ (0–0.5), batch size ({32, 64, 128, 256}).

Coarse: ~30–60 short trials. Plot dev accuracy vs. $\alpha$ on a log x-axis (scatter, colour by
another hyperparameter), and dev accuracy vs. hidden units. Fine: narrow the ranges around the
best region and run ~20–30 longer trials.

✅ **Checkpoint:** the coarse scatter shows a clear band of good $\alpha$ (likely one to two decades
wide) with steep fall-off outside it. Other hyperparameters show weaker trends. The best fine
trials reach dev accuracy around 89–90%. Note in `NOTES.md` which hyperparameters mattered and
whether that matches Ng's priority list.

### Step 12: Final model, checkpoint, test

Train the best configuration on the full training split (optionally train + dev, keeping
the epoch count fixed), for the full epoch budget. Save the checkpoint. In a *separate* program,
load it and evaluate on the test set once.

✅ **Checkpoint:** test accuracy roughly **89–90%**, close to the dev accuracy of that
configuration. The separate evaluation program reproduces the training program's final dev
accuracy exactly from the checkpoint (bit-identical logits). Record the config, seed, epochs,
and both numbers in `NOTES.md`.

### Step 13: "Your framework = your TensorFlow" (optional)

Write a 1–2 page section in `NOTES.md` comparing your engine with TensorFlow 2 / PyTorch:

- **Execution model:** your engine is *eager, define-by-run*. The graph is recorded as ops execute,
  like PyTorch autograd and TF2's `tf.GradientTape`. Contrast with TF1's static graphs and TF2's
  `tf.function`/XLA tracing: what does compiling the whole graph ahead of time allow (fusion,
  memory planning) and what does it cost (debuggability, dynamic control flow)?
- **Map your pieces:** `Tensor`/`autograd` ↔ `torch.Tensor` / `tf.Variable` + `GradientTape`;
  `Module`/`Sequential` ↔ `nn.Module` / `tf.keras.layers` and `Sequential`; `optim` ↔
  `torch.optim` / `tf.keras.optimizers` (`apply_gradients`); `DataLoader` ↔
  `torch.utils.data` / `tf.data`; `serialize` ↔ `state_dict` / checkpoints.
- **What you don't have**, and what it would take: GPUs, mixed precision, more dtypes, op fusion,
  higher-order gradients, distributed training, a model zoo.
- **What you learned that the course's "write the forward pass, the framework does the rest"
  hides:** pick three concrete examples from your own bugs.

✅ **Checkpoint:** the write-up exists, and for each comparison it names the specific file in your `core/`.

## Experiments

Answer in `NOTES.md`:

1. **BN placement:** before vs. after the activation in the 8-layer net. Any measurable difference?
2. **BN and batch size:** train the BN net with batch sizes 4, 16, 64, 256. What happens to
   training stability and to the train-mode vs. eval-mode gap at batch size 4? Why?
3. **BN momentum:** running-stat β of 0.5, 0.9, 0.99. Effect on eval accuracy after a short run?
4. **Grid vs. random:** with an equal budget of 16 trials, compare a 4×4 grid over $(\alpha, \lambda)$
   with 16 random samples. Which finds the better dev accuracy? How many distinct α values did each try?
5. **Seeds vs. hyperparameters:** rerun the top 3 configurations with 3 seeds each. Is the ranking
   stable? What does that say about the resolution of your search?
6. **Panda run:** take one configuration and babysit it by hand (adjust α between epochs based on
   the curves). Can you match the caviar result with fewer total epochs?

## Common pitfalls

- Using batch statistics in eval mode (or running stats in train mode). Test both modes explicitly.
- Updating running stats under grad mode, which builds a graph through the buffers.
- Forgetting buffers in `serialize`: the reloaded BN model then normalizes with mean 0 / var 1 and
  accuracy collapses.
- Keeping the `Linear` bias before BN: harmless but wasted, and it confuses L2 ("is this a weight?").
- Applying weight decay to BN's γ/β (usually not wanted; build the optimizer with 05-02's
  `decay_groups`).
- BN with a batch of size 1 in training mode: the variance is 0, so the output is all β. Guard or
  `drop_last` small final batches.
- Sampling β uniformly in [0.9, 0.999]: almost all samples are "far from 1".
- Oversubscription: parallel trials × multithreaded `gemm`.
- Selecting the final model by test accuracy, which leaks test information into model choice.

## Stretch goals

- **Optimizer state in checkpoints** (Adam's $v$, $s$, $t$) so training can resume exactly; test that
  resume gives bit-identical results to an uninterrupted run.
- **Successive halving / Hyperband-style** early stopping of poor trials.
- **LayerNorm** (normalize per example instead of per batch). You will need it in 08-05, so
  deriving it now is good practice.
- A parallel-coordinates plot of all trials (one polyline per trial, coloured by dev accuracy).
- **Batch renormalization** or **Ghost BN** to study the small-batch problem from Experiment 2.

## Done when

- [ ] Composite and fused BatchNorm both pass `gradcheck` and agree. The backward derivation is in `NOTES.md`.
- [ ] `BatchNorm1d` with running stats, train/eval behaviour tested, buffers not in `parameters()`.
- [ ] `Sequential` with named parameters/buffers and a `summary()`.
- [ ] `serialize` round-trip gives bit-identical logits. Malformed files fail cleanly.
- [ ] `plot` supports log axes.
- [ ] Deep MLP with vs. without BN comparison across learning rates.
- [ ] `hparam` random search with log-scale sampling, CSV output, parallel trials, and an
      oversubscription measurement.
- [ ] Coarse-to-fine search plots. Final tuned MLP around 89–90% test, evaluated once from a checkpoint.
- [ ] (Optional, Step 13) Framework comparison write-up.
- [ ] **Promote to `core/`:** `BatchNorm1d` (+ fused op), `register_buffer`/`named_buffers`,
      `Sequential`, `summary`, `serialize`, `hparam`, log axes in `plot`, with tests. Your `core/`
      is now a small, complete MLP framework. Course 07 adds convolutions on top of it.

## Self-check quiz

**Before you start**

1. Why does BatchNorm need running averages of $\mu$ and $\sigma^2$ at test time?

   <details><summary>Answer</summary>

   At test time you may predict a single example, which has no batch statistics, and predictions shouldn't depend on which other examples happen to share the batch. The running averages estimate the population statistics.

   </details>

2. If $\alpha = 10^r$ with $r \sim \mathcal U(-4, -1)$, what fraction of samples falls in $[10^{-4}, 10^{-3}]$?

   <details><summary>Answer</summary>

   One third: each decade gets an equal share of the samples.

   </details>

3. Softmax regression with $C = 2$ classes is equivalent to which model?

   <details><summary>Answer</summary>

   Logistic regression on $z_1 - z_0$: $\operatorname{softmax}(z)_1 = 1/(1 + e^{-(z_1 - z_0)}) = \sigma(z_1 - z_0)$.

   </details>

**After you finish**

1. Why is a `Linear` bias redundant directly before BatchNorm?

   <details><summary>Answer</summary>

   BN subtracts the per-feature batch mean, which removes any constant added to that feature, so the bias has no effect on the output (and always gets a zero gradient). BN's $\beta$ takes over its role.

   </details>

2. Predict what happens to dev accuracy if `serialize` saves parameters but not buffers, and you reload a BN model.

   <details><summary>Answer</summary>

   Running means reload as 0 and running variances as 1, so eval mode normalizes with the wrong statistics. Activations are shifted and scaled arbitrarily, and accuracy collapses, often towards chance.

   </details>

3. Predict the output and gradient of `BatchNorm1d` in training mode on a batch of size 1.

   <details><summary>Answer</summary>

   The batch variance is 0 and $\hat Z = 0$, so the output is exactly $\beta$ for every input, and the gradient with respect to $Z$ is 0. The layer has erased its input, so guard against it or use `drop_last`.

   </details>

4. Quick estimate: if you sample $\beta$ uniformly in $[0.9, 0.999]$, what fraction of samples has $\beta > 0.99$? With $1-\beta = 10^{U(-3,-1)}$?

   <details><summary>Answer</summary>

   Uniform: $(0.999 - 0.99)/0.099 \approx 9\%$. Log-scale: half, since $1 - \beta < 10^{-2}$ is one of the two decades. The sensitive region near 1 gets 5× more samples.

   </details>

5. Your fused BN passes `gradcheck`, but $\sum_i \bar Z_i\hat Z_i$ is about $10^{-2}$ for one feature. Is that a bug?

   <details><summary>Answer</summary>

   Probably not. That sum is exactly 0 only for $\varepsilon = 0$. With $\varepsilon > 0$ it is scaled by $\varepsilon/(\sigma^2+\varepsilon)$, which is not small for a feature whose variance is comparable to $\varepsilon$. $\sum_i \bar Z_i = 0$ must still hold exactly.

   </details>

6. Why can 4 parallel trials, each using a 4-thread `gemm`, be slower than running them one after another?

   <details><summary>Answer</summary>

   That is 16 busy threads on 8 hardware threads. They thrash each other's caches, contend for the pool, and get preempted in the middle of blocked kernels, so total throughput drops.

   </details>

7. With a $5\times5$ grid over $(\alpha, \varepsilon)$ versus 25 random samples, how many distinct values of $\alpha$ does each try, and why does it matter?

   <details><summary>Answer</summary>

   5 versus 25. If $\alpha$ matters and $\varepsilon$ barely does, the grid wastes 20 of its 25 runs re-testing the same 5 learning rates.

   </details>

8. Why should the final test set be evaluated exactly once?

   <details><summary>Answer</summary>

   Every decision made after looking at test accuracy (choosing a model, retuning) fits the test set a little, so its number stops being an unbiased estimate of performance on new data.

   </details>

## Further reading

- Deep Learning Specialization, Course 2, Week 3: "Tuning Process", "Using an Appropriate Scale to
  pick Hyperparameters", "Hyperparameters Tuning in Practice: Pandas vs. Caviar", "Normalizing
  Activations in a Network", "Fitting Batch Norm into a Neural Network", "Why does Batch Norm work?",
  "Batch Norm at Test Time", "Softmax Regression", "Training a Softmax Classifier", "Deep Learning
  Frameworks", "TensorFlow".
- S. Ioffe and C. Szegedy, "Batch Normalization: Accelerating Deep Network Training by Reducing
  Internal Covariate Shift", *ICML*, 2015.
- S. Santurkar, D. Tsipras, A. Ilyas, A. Madry, "How Does Batch Normalization Help Optimization?",
  *NeurIPS*, 2018. Argues smoothing of the landscape, not covariate shift.
- J. Bergstra and Y. Bengio, "Random Search for Hyper-Parameter Optimization", *JMLR*, 2012.
- L. Li, K. Jamieson, G. DeSalvo, A. Rostamizadeh, A. Talwalkar, "Hyperband: A Novel Bandit-Based
  Approach to Hyperparameter Optimization", *JMLR*, 2018.
- J. Ba, J. Kiros, G. Hinton, "Layer Normalization", arXiv:1607.06450, 2016.
- M. Abadi et al., "TensorFlow: A System for Large-Scale Machine Learning", *OSDI*, 2016; A. Paszke
  et al., "PyTorch: An Imperative Style, High-Performance Deep Learning Library", *NeurIPS*, 2019.
