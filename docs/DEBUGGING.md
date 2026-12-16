# Debugging ML code in C++

Most ML bugs don't crash. The model trains, the loss goes down, and the result is a few
points worse than it should be. Or it trains for an hour and then turns into NaN. This
guide is the checklist to reach for when something looks off, ordered from "the program is
broken" to "the model is mediocre".

Use it with [CONVENTIONS.md](CONVENTIONS.md) and the answer keys in [`checks/`](../checks/README.md).

---

## 1. Triage: what kind of problem is it?

| Symptom | Most likely layer | Go to |
| --- | --- | --- |
| Crash, garbage values, results change between runs with the same seed | C++ (memory, UB, threads) | §2 |
| Loss is NaN or inf | numerics | §3 |
| Gradient check fails / loss doesn't move at all | gradients | §4 |
| Loss moves but plateaus high, or diverges after a while | training dynamics | §5 |
| Training is great, dev is bad | generalization, data pipeline | §6 |
| Everything works but is slow | performance | §7 |

When in doubt, shrink the problem: fewer examples, smaller model, one thread, `double`.
A bug that shows up on 8 examples is ten times easier to find than one on 60,000.

---

## 2. C++-level bugs

**Build a debug configuration and use it on small inputs.**

```sh
cmake -B build-debug -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer -D_GLIBCXX_ASSERTIONS"
```

- **AddressSanitizer** catches out-of-bounds reads/writes and use-after-free, the classic
  result of a wrong stride or a dangling view into a tensor that was freed.
- **UBSan** catches signed overflow (index arithmetic on `int` with big tensors), misaligned
  loads and invalid shifts.
- **`-D_GLIBCXX_ASSERTIONS`** turns on bounds checks in `std::vector::operator[]` and friends
  (libstdc++). It's cheap enough to keep on in all debug builds.
- **ThreadSanitizer** (`-fsanitize=thread`, separate build, can't combine with ASan) finds
  data races in your thread pool, in parallel `gemm`, or in Hogwild word2vec (where races are
  intentional; suppress them there).

**Shape errors.** Every op that takes more than one tensor should check shapes and throw a
message that prints *both* shapes and the op name: `matmul: [32,784] x [128,784] (inner
dims 784 vs 128)`. You'll hit hundreds of these. A good message turns each one into a
ten-second fix.

**Index type.** Use `std::size_t` or `std::int64_t` for element counts and offsets. A
`int` offset overflows at about 2.1 billion elements, which sounds far away until you
compute an im2col buffer for a batch of CIFAR images.

**Nondeterminism.** Same seed, different results? Usual causes, in order:
uninitialized memory (ASan/valgrind memcheck finds it), a data race, a parallel reduction
whose partitioning depends on timing (floating-point addition isn't associative, so the
*order* of summation changes the result), iteration over an `unordered_map`. Make
reductions deterministic by giving each thread a fixed slice and combining the partial
sums in a fixed order.

**gdb in 30 seconds.** `gdb --args ./build-debug/prog args`, then `run`; on a crash `bt`
shows the stack; `frame N`, `print var`, `print *t.shape_.data()@4`. Add
`catch throw` to stop at the moment your shape check throws.

---

## 3. NaN and inf

**Find the first one, not the last.** NaNs spread: once one appears, everything downstream
is NaN. Two ways to find where it started:

1. **Debug-mode finite checks.** Add a flag that makes every op check its output with
   `std::isfinite` and throw with the op name. Slow, but it points straight at the culprit.
2. **Floating-point traps.** On glibc, `feenableexcept(FE_INVALID | FE_DIVBYZERO |
   FE_OVERFLOW)` (from `<fenv.h>`, a GNU extension, not standard C++) makes the CPU raise
   `SIGFPE` at the exact instruction. Run under gdb to get the line. Debug builds only.

**Usual suspects.**

| Cause | Fix |
| --- | --- |
| `exp` of a large logit in softmax | subtract the row max first (log-sum-exp) |
| `log(0)` in cross-entropy | compute CE from logits, never `log(softmax(z))` separately |
| `log(sigmoid(z))` for very negative $z$ | BCE from logits: $\max(z,0) - zy + \log(1+e^{-\lvert z\rvert})$ |
| division by a variance that is 0 | $\varepsilon$ inside the square root (BatchNorm, LayerNorm, feature scaling of a constant column) |
| learning rate too high | loss grows for a few steps, then inf; lower $\alpha$ by 10× and see if it goes away |
| exploding gradients in RNNs | clip by norm (05-02/08-01); check the gradient norm curve |
| `sqrt` of a slightly negative number | variance computed as $E[x^2] - E[x]^2$ in float; use the two-pass or Welford formula |
| uninitialized parameters | ASan won't catch reads of uninitialized heap memory. Fill new tensors explicitly |

**Know your float.** `float` has a machine epsilon of about $1.2 \times 10^{-7}$ (roughly
7 significant digits), `double` about $2.2 \times 10^{-16}$. Summing 60,000 floats naively
loses several digits; use `double` accumulators for losses, metrics and reductions, or
pairwise/Kahan summation. Avoid `-ffast-math` until everything works: it lets the compiler
assume there are no NaNs, which breaks your NaN checks.

---

## 4. Gradient bugs

**Gradient-check every op the day you write it** (05-01 builds `gradcheck`; before that, a
hand-rolled central difference). In `double`, with $h \approx 10^{-6}$, relative errors
around $10^{-8}$ or below are fine; $10^{-5}$ is suspicious; $10^{-3}$ or worse is a bug.
In `float` you can't get much below $10^{-3}$. That's why the curriculum keeps a double
build.

**Compare against the answer keys** in `checks/`. Gradient checking can't catch a forward
pass that's consistently wrong (a wrong formula can have a correct gradient). The answer
keys check the forward pass too.

**Classic gradient mistakes.**

- Forgetting to zero gradients between steps (they accumulate) or zeroing them in the
  middle of a backward pass.
- Overwriting instead of accumulating when a tensor is used twice (`grad = ...` instead of
  `grad += ...`).
- Broadcasting: the gradient of a broadcast operand must be **summed** over the broadcast
  dimensions (bias gradient = column sums of $dZ$).
- Dividing by the batch size twice (once in the loss, once in the layer).
- Using the *output* where the formula needs the *input* (sigmoid' = $a(1-a)$ uses the
  output; ReLU' needs the sign of the input or output, both fine; tanh' = $1 - a^2$).
- Transposes: for $Z = XW^\top + b$, $dW = dZ^\top X$ (shape $n_\text{out} \times n_\text{in}$)
  and $dX = dZ\,W$. Check every gradient's **shape** equals its parameter's shape.
- Gradient checking with dropout on, or at a ReLU kink (an input exactly at 0), or with
  BatchNorm in eval mode by accident.
- Regularization in the cost but not in the gradient (or vice versa).

**Isolate.** If the full network fails gradcheck, check layers one at a time, then ops one
at a time. Gradient-check with a random upstream gradient `dout` instead of a scalar loss:
compute $L = \sum (\text{out} \odot \text{dout})$ and check $\partial L/\partial\,\text{in}$.
This exercises every output element.

---

## 5. Training dynamics

Run these in order. Each takes minutes and rules out a whole class of bugs.

1. **Look at the data after loading.** Render 16 examples with their labels as an image
   grid. Off-by-one label alignment, transposed images (EMNIST!), wrong channel order and
   one-based labels are all invisible in the loss curve and obvious in a picture.
2. **Check the initial loss.** With small random weights, softmax over $C$ classes starts at
   $\ln C$ (2.303 for 10 classes); BCE on balanced data starts at $\ln 2 \approx 0.693$. Much
   higher means bad initialization scale or a wrong loss.
3. **Overfit one batch.** Take 8–32 examples and train on them only. The loss should reach
   nearly 0 and training accuracy 100%. If it can't, the bug is in the model, the loss or the
   optimizer, not in the data or the capacity.
4. **Sweep the learning rate.** Try $\alpha$ across powers of 10 for a few hundred steps.
   Too small: flat. Too big: noisy then divergent. Pick something a bit below the largest
   one that's stable.
5. **Plot, don't print.** Training loss per step (smoothed), training and dev metrics per
   epoch, gradient norm per layer, activation statistics per layer (mean, std, fraction of
   dead ReLUs). Your `plot` module exists for this.
6. **Compare against a baseline.** Logistic regression, the mean predictor, or the previous
   project's model. If your fancy model can't beat it, something is broken.

**Loss stuck from the start:** dead ReLUs (too large negative bias or learning rate), all-zero
initialization (symmetry), labels not matching inputs, gradients not reaching the
parameters (a missing `requires_grad`, a `no_grad` scope left on, `detach` in the wrong place),
the optimizer updating a copy of the parameters.

**Loss decreases then jumps:** learning rate too high for later training (use decay),
exploding gradients (clip), a bad batch (inspect it), numerical issues (§3).

**Loss fine, accuracy wrong:** an argmax over the wrong axis, comparing class indices with
one-hot vectors, evaluating in train mode (dropout on, BatchNorm using batch statistics).

---

## 6. Generalization and data-pipeline bugs

- **Leakage.** Normalization statistics, vocabularies, PCA bases and imputation values must
  be fit on the training set only. Duplicates across train/test (the Wine dataset has
  hundreds) inflate test scores. Speakers, faces or users must not cross splits when the
  task is about new speakers, faces or users.
- **Mode switches.** `model.eval()` before evaluating, `model.train()` after. Forgetting this
  with dropout or BatchNorm can cost several points or make dev results noisy.
- **Shuffling.** Shuffle training data every epoch. Never shuffle features and labels
  separately (shuffle indices instead).
- **The dev set is lying.** If you tuned dozens of hyperparameters on it, it's overfit too.
  That's what the test set is for. Look at it rarely.
- **Diagnose with the course recipe:** compare human-level, training, (train-dev,) dev and
  test error. See 02-02 and 06-01/06-02.

---

## 7. Performance

- **Measure first.** `std::chrono::steady_clock` around phases (data loading, forward,
  backward, optimizer). Report medians over several runs; the first run is always slower.
- **`perf`.** `perf stat ./prog` for IPC and cache misses, `perf record -g ./prog` then
  `perf report` to see which functions take the time. Usually it's `gemm` and `im2col`. If
  it isn't, you've found an unexpected hot spot (allocation, copies, a contiguous() call in
  a loop).
- **Allocation.** Allocating a new tensor for every intermediate in every step is fine at
  first, but can dominate for small models (RNN steps). Reuse buffers or add a simple pool
  once the profiler says so.
- **Vectorization.** `-O3 -march=native -fopt-info-vec-missed` tells you which loops
  didn't vectorize and why (aliasing, non-unit stride, function calls).
- **Threads.** Don't nest parallelism: parallel hyperparameter trials, each running a
  parallel `gemm`, oversubscribe the CPU and run slower than either alone. Set the gemm pool
  to 1 thread inside parallel trials.
- **Thermals.** A laptop throttles under sustained vector load. If GFLOPS drop over
  consecutive runs, that's the CPU, not your code.
- **Memory.** `/usr/bin/time -v ./prog` shows the peak resident memory. Keeping the whole
  graph of a long unrolled RNN alive is the usual memory hog; truncate BPTT and `detach`.

---

## 8. When you're stuck

1. Write down, in `NOTES.md`, what you expected, what you observed, and what you've ruled out.
2. Make the smallest input that still shows the problem.
3. Compare intermediate values against a hand calculation or an answer key, op by op.
4. Change one thing at a time. Keep a log of runs (config + result), even an informal one.
5. Take a break. A surprising share of ML bugs are found by re-reading the code the next morning.
