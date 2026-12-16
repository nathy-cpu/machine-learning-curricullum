# 08-01: Character-Level Language Models with RNN, GRU and LSTM

> You teach a network to spell. First it learns to invent plausible first names from 32,000
> real ones, then to write pseudo-Shakespeare one character at a time. Along the way you do
> backpropagation through time by hand once, check it against autograd, and see vanishing
> gradients on a plot. You also build the GRU and LSTM cells that the rest of this course
> relies on, and measure whether their gates are worth the cost.

**Syllabus coverage:** Course 5, module 1 (RNNs, BPTT, language models and sampling, vanishing
gradients, GRU, LSTM, deep and bidirectional RNNs) · **Prerequisites:** 04-03, 05-01, 05-02,
05-03, 06-01 · **Dataset:** `data/names/names.txt`, `data/shakespeare/input.txt` · **New in
core/:** `text`, `rnn` (`Embedding`, `RNNCell`, `GRUCell`, `LSTMCell`, unroll helpers,
stacking, length-aware `Bidirectional`), `optim` clip-by-value ·
**Estimated time:** 2 weeks ·
**Core path:** ~31 h (all steps except 12); full: ~35 h

## What you will learn

- Sequence notation ($x^{\langle t \rangle}$, $T_x$, $T_y$) and the main sequence-model
  shapes (many-to-many, many-to-one, one-to-many).
- What a language model is, how it is trained (next-token prediction with cross-entropy),
  and how it is evaluated (negative log-likelihood per character, perplexity).
- Count-based bigram models as a baseline every neural model must beat.
- The vanilla RNN forward pass and **backpropagation through time** (BPTT), derived and
  coded by hand.
- Why gradients vanish or explode through time, and the two standard remedies: clipping
  for explosion and gating (GRU, LSTM) for vanishing.
- Truncated BPTT with hidden-state carry-over, which is how you train on long text.
- Sampling: temperature, and why low temperature gives repetitive text.
- Deep (stacked) and bidirectional RNNs.

## Background

### Notation and the language-modelling task

A training example is a sequence $x^{\langle 1 \rangle}, \dots, x^{\langle T_x \rangle}$ with
targets $y^{\langle 1 \rangle}, \dots, y^{\langle T_y \rangle}$. Example $i$'s $t$-th element
is $x^{(i)\langle t \rangle}$. Tokens come from a **vocabulary** of size $V$. Each token is an
integer index, which you can think of as a one-hot vector $o_j \in \{0,1\}^V$.

A **language model** assigns a probability to a sequence by the chain rule:

$$P(y^{\langle 1 \rangle}, \dots, y^{\langle T \rangle}) = \prod_{t=1}^{T} P(y^{\langle t \rangle} \mid y^{\langle 1 \rangle}, \dots, y^{\langle t-1 \rangle}).$$

You train it by feeding the sequence shifted by one ($x^{\langle t \rangle} = y^{\langle t-1 \rangle}$)
and minimizing the average cross-entropy $-\frac{1}{T}\sum_t \log \hat{y}^{\langle t \rangle}_{y^{\langle t \rangle}}$.
Report this as **nats per character** (natural log). Two reference points: a uniform guess
over $V$ symbols costs $\ln V$ nats; perplexity is $e^{\text{loss}}$, the effective number of
choices per step. Always print $\ln V$ next to your loss so you know what "learned nothing"
looks like.

For names you add a **boundary token** `.` that marks both start and end: the name `emma`
becomes the input `.emma` with target `emma.`. Generation starts from `.` and stops when
`.` is sampled.

### Bigram baseline

The simplest model predicts the next character from the current one only:
$P(c_{t} \mid c_{t-1}) = N[c_{t-1}, c_t] / \sum_k N[c_{t-1}, k]$, where $N$ counts
character pairs in the training set. **Add-$k$ smoothing** ($N + k$) prevents zero
probabilities on unseen pairs. The training-set NLL of this model is the maximum-likelihood
bigram NLL. No neural bigram can beat it on training data, because both have the same
function class.

### The vanilla RNN

With the course's notation (column vectors):

$$a^{\langle t \rangle} = \tanh\!\left(W_{aa} a^{\langle t-1 \rangle} + W_{ax} x^{\langle t \rangle} + b_a\right), \qquad
\hat{y}^{\langle t \rangle} = \operatorname{softmax}\!\left(W_{ya} a^{\langle t \rangle} + b_y\right),$$

with $a^{\langle 0 \rangle} = 0$. The same weights are used at every time step (**parameter
sharing**), so the model handles any sequence length. The course often writes
$W_a = [W_{aa} \mid W_{ax}]$ acting on the stacked vector $[a^{\langle t-1 \rangle}; x^{\langle t \rangle}]$,
which is also the efficient implementation: one matmul per step.

**Exercise (derive before coding).** Let $z^{\langle t \rangle}$ be the pre-activation inside the
tanh and $L = \sum_t L^{\langle t \rangle}$ with $L^{\langle t \rangle} = -\log \hat{y}^{\langle t \rangle}_{y^{\langle t \rangle}}$.
Derive the gradients of $L$ with respect to $W_{ya}, b_y, W_{aa}, W_{ax}, b_a$ by walking
backward from $t = T$ to $t = 1$. Carry a running term `da_next` that represents
$\partial L / \partial a^{\langle t \rangle}$ coming from the future.

<details><summary>Check your derivation</summary>

For $t = T, T-1, \dots, 1$ (with $da_{\text{next}} = 0$ initially):

- $dy^{\langle t \rangle} = \hat{y}^{\langle t \rangle} - o_{y^{\langle t \rangle}}$ (softmax + cross-entropy)
- $dW_{ya} \mathrel{+}= dy^{\langle t \rangle} a^{\langle t \rangle\top}$, $\quad db_y \mathrel{+}= dy^{\langle t \rangle}$
- $da^{\langle t \rangle} = W_{ya}^\top dy^{\langle t \rangle} + da_{\text{next}}$
- $dz^{\langle t \rangle} = (1 - a^{\langle t \rangle} \odot a^{\langle t \rangle}) \odot da^{\langle t \rangle}$
- $dW_{ax} \mathrel{+}= dz^{\langle t \rangle} x^{\langle t \rangle\top}$, $\quad dW_{aa} \mathrel{+}= dz^{\langle t \rangle} a^{\langle t-1 \rangle\top}$, $\quad db_a \mathrel{+}= dz^{\langle t \rangle}$
- $da_{\text{next}} = W_{aa}^\top dz^{\langle t \rangle}$

With row-major batches ($a$ of shape $B \times n_a$) every product transposes:
$dW_{aa} \mathrel{+}= dz^\top a_{\text{prev}}$ if you store $W_{aa}$ as $n_a \times n_a$ and compute $a_{\text{prev}} W_{aa}^\top$.
Pick one convention and write it at the top of your file.

These are gradients of the **sum** $L = \sum_t L^{\langle t \rangle}$. The loss you report
(Step 4) is the **mean** per character, $L/T$; if you backpropagate the mean, every gradient
is divided by $T$.
</details>

### Vanishing and exploding gradients

Unrolling the recursion, $\partial a^{\langle t \rangle} / \partial a^{\langle k \rangle} = \prod_{j=k+1}^{t} \operatorname{diag}(1 - (a^{\langle j \rangle})^2)\, W_{aa}$.
A product of $t - k$ Jacobians shrinks or grows roughly geometrically, depending on the
singular values of $W_{aa}$ and how saturated the tanh is. **Exploding** gradients show up
as sudden loss spikes or NaNs. Fix them with **gradient clipping**: either by value
(clamp every element to $[-c, c]$, as the course's assignment does with $c = 5$) or by
global norm (rescale all gradients by $\min(1, c / \lVert g \rVert)$ with no $\varepsilon$,
which keeps the direction). **Vanishing** gradients are silent: the model just cannot learn dependencies
more than a few steps back. That is what the gates fix.

### GRU

The course's full GRU (memory cell $c = a$):

$$\begin{aligned}
\Gamma_r &= \sigma(W_r[c^{\langle t-1 \rangle}; x^{\langle t \rangle}] + b_r) && \text{relevance gate}\\
\Gamma_u &= \sigma(W_u[c^{\langle t-1 \rangle}; x^{\langle t \rangle}] + b_u) && \text{update gate}\\
\tilde{c}^{\langle t \rangle} &= \tanh(W_c[\Gamma_r \odot c^{\langle t-1 \rangle}; x^{\langle t \rangle}] + b_c)\\
c^{\langle t \rangle} &= \Gamma_u \odot \tilde{c}^{\langle t \rangle} + (1 - \Gamma_u) \odot c^{\langle t-1 \rangle}, \qquad a^{\langle t \rangle} = c^{\langle t \rangle}
\end{aligned}$$

Intuition: when $\Gamma_u \approx 0$ the cell copies its memory forward unchanged, and the
gradient flows through that copy with a factor near 1. (PyTorch's GRU swaps the roles of
$u$ and $1-u$ and applies $\Gamma_r$ after the matmul. These are equivalent up to
reparametrization. Use the course's form.)

### LSTM

$$\begin{aligned}
\tilde{c}^{\langle t \rangle} &= \tanh(W_c[a^{\langle t-1 \rangle}; x^{\langle t \rangle}] + b_c)\\
\Gamma_u, \Gamma_f, \Gamma_o &= \sigma(W_{u,f,o}[a^{\langle t-1 \rangle}; x^{\langle t \rangle}] + b_{u,f,o})\\
c^{\langle t \rangle} &= \Gamma_u \odot \tilde{c}^{\langle t \rangle} + \Gamma_f \odot c^{\langle t-1 \rangle}, \qquad
a^{\langle t \rangle} = \Gamma_o \odot \tanh(c^{\langle t \rangle})
\end{aligned}$$

The LSTM decouples "keep" ($\Gamma_f$) from "write" ($\Gamma_u$) and adds an output gate.
The cell state $c$ is an additive highway. Initialize $b_f$ to 1 so the cell starts in
"remember" mode (Jozefowicz et al. 2015).

**Exercise.** Compute $\partial c^{\langle t \rangle} / \partial c^{\langle t-1 \rangle}$ for
the LSTM (ignoring the indirect paths through $a^{\langle t-1 \rangle}$) and compare it with the
RNN's Jacobian. Explain in one sentence why this helps long-range credit assignment.

<details><summary>Check your derivation</summary>

Along the direct path, $\partial c^{\langle t \rangle} / \partial c^{\langle t-1 \rangle} = \operatorname{diag}(\Gamma_f^{\langle t \rangle})$:
an elementwise gate, with no weight-matrix multiplication and no tanh derivative. If the
forget gates stay near 1, the product over many steps stays near 1 instead of shrinking
geometrically.
</details>

### Deep and bidirectional RNNs

A **deep RNN** stacks layers: $a^{[l]\langle t \rangle} = g(W_a^{[l]}[a^{[l]\langle t-1 \rangle}; a^{[l-1]\langle t \rangle}] + b_a^{[l]})$.
Two or three layers is already "deep" for RNNs, because each layer is also deep in time.
A **bidirectional RNN** runs one RNN forward and one backward over the input and predicts
from both: $\hat{y}^{\langle t \rangle} = g(W_y[\overrightarrow{a}^{\langle t \rangle}; \overleftarrow{a}^{\langle t \rangle}] + b_y)$.
It needs the whole sequence before it can predict, so it **cannot** be used for
left-to-right generation. It is the default encoder when the full input is available.
08-03 uses it.

### Truncated BPTT

Tiny Shakespeare is about 1.1M characters. You cannot backpropagate through all of it.
Instead, cut the text into chunks of $T$ = 64–128 steps, backpropagate within each chunk,
and **carry the final hidden state into the next chunk but detach it** from the graph. The
state still carries context forward, but gradients stop at the chunk boundary. For this to
make sense, row $b$ of batch $k+1$ must continue exactly where row $b$ of batch $k$ ended.
Split the text into $B$ contiguous streams and walk them in parallel.

### Sampling and temperature

To generate text, sample $x^{\langle t+1 \rangle} \sim \hat{y}^{\langle t \rangle}$ and feed it
back. With temperature $\tau$, sample from $\operatorname{softmax}(z / \tau)$. $\tau < 1$
sharpens the distribution (safer, more repetitive) and $\tau > 1$ flattens it (more
creative, more typos). $\tau \to 0$ is greedy argmax.

## The data

- **`data/names/names.txt`**: 32,033 lowercase first names, one per line, only `a`–`z`.
  Vocabulary: 26 letters + `.` = 27. Shuffle the names with a fixed seed, then split
  80/10/10 into train/dev/test **by name**, not by character.
- **`data/shakespeare/input.txt`**: about 1.1M characters of plays, 65 distinct characters
  (letters, punctuation, space, newline). Split **contiguously**: first 90% train, last 10%
  validation. A random character-level split would leak context. Build the vocabulary from
  the whole file, and check that the validation part has no unseen characters.
- Gotchas: the file is ASCII, but treat it as bytes and fail loudly on anything ≥ 128. The
  names file may or may not end with a newline. Don't create an empty "name".

## Step-by-step

### Step 1: Character vocabulary and encoding (`text`)

Build `text::CharVocab`: build from a corpus, `encode(string) -> vector<int>`,
`decode(vector<int>) -> string`, `size()`, and optional special tokens (the boundary `.`
here). Keep the mapping sorted so indices are deterministic.

```cpp
struct CharVocab {
  static CharVocab build(std::string_view corpus, std::string_view specials = "");
  int id(char c) const;                 // throws on unknown char
  char ch(int id) const;
  std::vector<int> encode(std::string_view s) const;
  std::string decode(std::span<const int> ids) const;
  int size() const;
};
```

✅ **Checkpoint:** names: 32,033 names, vocab size 27, `decode(encode(s)) == s` for every
name. Print the min, mean and max name length (2, about 6.12, 15). Shakespeare: 1,115,394
characters, vocab size 65, round-trip of the whole file is exact.

### Step 2: Bigram baseline

Count the 27×27 matrix $N$ on the training names. Render it as a heatmap with character
tick labels (your 06-01 heatmap) and look at it: which rows are most peaked? Turn counts into
probabilities with add-$k$ smoothing, compute NLL per character on train and dev, and sample
20 names.

✅ **Checkpoint:** uniform model: $\ln 27 \approx 3.30$ nats. The bigram model lands at
about 2.45 nats/char on train (2.454 on the whole file with $k = 1$), with dev within about
0.01 of it (the exact dev value depends on your shuffle seed). Sweep $k \in \{0.01, 0.1, 1, 10\}$
and pick the best on dev: $k$ between 0.1 and 1 is typically best, and $k = 10$ is visibly
worse (about +0.01). Samples should be name-shaped but mostly not real names. Keep the
dev number: it is the line every model below must beat. Compare your counting, smoothing and
NLL code with `checks/08-01_bigram.txt` (a hand-made corpus; format: checks/README.md).

### Step 3: Temperature sampling (`text`)

Write `sample(logits, temperature, rng) -> int`. Subtract the max logit before
exponentiating, and treat temperature 0 as argmax. Add `sample_sequence(...)` later once
you have a model interface.

✅ **Checkpoint:** a unit test with logits $(1, 2, 3)$: at $\tau = 1$, the empirical
frequencies over $10^5$ draws match the softmax within about 0.01. At $\tau = 0$ you always
get index 2. At $\tau = 100$ the frequencies are nearly uniform. Compare the probability
vectors with `checks/08-01_sampling_clipping.txt`.

### Step 4: Vanilla RNN forward, by hand

Without autograd (plain `Tensor` math or `Matrix` in double), implement the RNN forward for
one name. Store $a^{\langle t \rangle}$ and $\hat{y}^{\langle t \rangle}$ for all $t$; you need
them for BPTT. Compute log-softmax via log-sum-exp, never `log(softmax)`. Initialize
$W_{aa}, W_{ax}, W_{ya}$ with small random normals (std ≈ 0.01, like the course) or Xavier
(your `init`), and biases with zeros.

✅ **Checkpoint:** at initialization the mean loss per character is within about 0.01 of
$\ln 27 \approx 3.30$. If it's much higher, your initial logits are too large.

### Step 5: BPTT by hand + numerical gradient check

Implement the backward pass you derived. Then gradient-check it in `double` on a tiny RNN
($n_a = 5$, a 6-character name) with central differences over **every** parameter element.

✅ **Checkpoint:** relative error $\lVert g_{\text{num}} - g_{\text{bptt}} \rVert / (\lVert g_{\text{num}} \rVert + \lVert g_{\text{bptt}} \rVert)$
below about $10^{-7}$ in double. A common bug is a $W_{aa}$ gradient that is right for the
last step only, because `da_next` was not carried. Compare forward values and every gradient
with `checks/08-01_rnn_bptt.txt` (summed loss, nonzero $a^{\langle 0 \rangle}$).

### Step 6: `Embedding` and `RNNCell` with autograd (`rnn`)

`Embedding(V, d)` is a lookup: row $j$ of a $V \times d$ matrix $E$. That equals
$o_j^\top E$ (the course writes $E \cdot o_j$ with $E$ stored as $d \times V$), but without
the $V$-wide one-hot product. Backward is a **scatter-add** into the rows that were used.
Repeated indices must accumulate. 04-03's `gather` already does this, so `Embedding` is a
small `Module` that owns $E$ and calls it. Then write `RNNCell` as a `Module` whose
`forward(x_t, a_prev)` returns `a_t`, and a free `unroll` helper that loops over time and
returns all hidden states.

```cpp
struct RNNCell : Module {
  RNNCell(int input_size, int hidden_size, Rng& rng);
  Tensor forward(const Tensor& x_t, const Tensor& a_prev);   // [B,in],[B,H] -> [B,H]
};
std::vector<Tensor> unroll(RNNCell& cell, std::span<const Tensor> xs, Tensor a0);
```

**Layout (docs/CONVENTIONS.md).** A step input is `[B, n]`, and a whole sequence is
**time-major** `[T, B, n]`. `unroll` returns one `[B, H]` tensor per step; turn that list
into a `[T, B, H]` tensor with 04-03's `stack(list, 0)` whenever a later op needs the whole
sequence (the output head in Step 10, masked pooling in 08-02, attention keys in 08-03).
The step-$t$ input is a slice on axis 0 of a `[T, B, n]` tensor. Batchers may hand out
token ids as `[B, T]`; transpose the (cheap, integer) id tensor to `[T, B]` before the
embedding lookup (04-03's `gather`), so the embedded sequence comes out as `[T, B, d]`. The
rest of this course uses this layout for RNN sequences.

Copy the weights from Step 5 into the autograd version (input = one-hot, or an `Embedding`
initialized to $W_{ax}^\top$) and compare the gradients.

✅ **Checkpoint:** `gradcheck` passes for `Embedding` (with repeated indices in the batch)
and for `RNNCell`. Autograd and manual BPTT gradients for the same weights and name agree to
a relative error of about $10^{-5}$ in float. You now trust autograd through time.

### Step 7: Train the RNN on names

Batch names by padding to the longest name in the batch and **masking** padded positions
out of the loss (divide by the number of real tokens, not $B \cdot T$). Use the masked
softmax-CE from 07-03 (per-row weights 0/1), and let your 05-02 `Dataset`'s samples carry
the lengths. Use Adam (lr around
$10^{-3}$ to $3\cdot10^{-3}$) and $n_a$ = 64–128. Add **clip-by-value** to `optim` now
(course-style, $[-5, 5]$) next to 05-02's `clip_grad_norm`, which you reuse for global-norm
clipping. Log the global gradient norm every step. Compare both clipping functions with
`checks/08-01_sampling_clipping.txt`.

✅ **Checkpoint:** a plot of train and dev loss vs. step with the bigram dev loss as a
horizontal line. The RNN should end clearly below the bigram, by a few tenths of a nat. It
won't beat a strong model by much, because names are short and give little context to use.
Samples at $\tau = 1$ should look like plausible names, and some will be real names that
appear in the training set (check this). Training should take minutes, not hours.

### Step 8: Tiny Shakespeare pipeline

Split the text 90/10 contiguously. Build a batcher that cuts the training text into $B$
equal contiguous streams and yields consecutive `[B, T+1]` windows (input = first $T$,
target = last $T$). Also compute the bigram baseline on Shakespeare.

✅ **Checkpoint:** a unit test that concatenating row $b$ of consecutive batches
reproduces stream $b$ exactly. Uniform loss $\ln 65 \approx 4.17$. A unigram model gets
about 3.35 nats on validation, and the bigram about 2.48 (train about 2.45; $k$ barely
matters here).

### Step 9: `GRUCell` and `LSTMCell`

Implement both cells with autograd, using **one fused matmul** of $[a_{\text{prev}}; x]$
(state first, as in the equations and docs/CONVENTIONS.md) against a weight of shape
$kH \times (H + d_{\text{in}})$ ($k$ = 4 for LSTM; stored $n_\text{out} \times n_\text{in}$ and
applied as $Z = [a_{\text{prev}}, x]\, W^\top + b$ on row-major batches). Then slice out
the gates along the last axis (04-03's `slice` on any axis, or `split`). For the GRU,
$\tilde{c}$ needs $\Gamma_r \odot c_{\text{prev}}$ *before* its matmul, so fuse only
$\Gamma_r, \Gamma_u$ and do $\tilde{c}$ separately. Initialize the LSTM forget-gate bias
to 1. Fix the gate order inside the fused weight and write it down: for example, LSTM row
blocks $[\tilde c; \Gamma_u; \Gamma_f; \Gamma_o]$ (rows $0..H{-}1$ produce $\tilde c$, the next
$H$ rows $\Gamma_u$, and so on) and GRU row blocks $[\Gamma_r; \Gamma_u]$ plus a separate
$W_c$. The answer keys use separate per-gate weights $W_c, W_u, W_f, W_o$, each
$H \times (H + d_{\text{in}})$ with state columns first; your fused weight is their vertical
stack in your chosen order.

```cpp
struct LSTMState { Tensor a, c; };
struct LSTMCell : Module {
  LSTMCell(int input_size, int hidden_size, Rng& rng);
  LSTMState forward(const Tensor& x_t, const LSTMState& prev);
};
```

✅ **Checkpoint:** `gradcheck` passes for both cells over 3 unrolled steps with $B = 2$,
$H = 4$. With $\Gamma_u$ forced to 0 (bias −30), the GRU state is copied unchanged. With
$\Gamma_f = 1$ and $\Gamma_u = 0$, the LSTM cell state is copied unchanged. Compare one step
forward and backward with `checks/08-01_gru_step.txt` and `checks/08-01_lstm_step.txt`.

### Step 10: Truncated BPTT training loop

Write one training program for all three cell types: embedding (dim 32–64) → cell →
`Linear(H, V)` → softmax-CE. Apply the head once to the stacked `[T, B, H]` sequence rather
than once per step: 04-03's `Linear` already accepts `[..., in]` (it flattens the leading
dimensions to `[T·B, H]` and reshapes the result back to `[T, B, V]`). If yours doesn't yet,
add it now; 08-03, 08-04 and 08-05 all rely on it. Carry the state across chunks with 04-03's `detach()` (same data, no parent). Reset the state at the start of each epoch.
Validate by running through the whole validation text with $B = 1$ (or a few streams) under
`no_grad`, carrying state. Save checkpoints with `serialize`.

Before the real run, **overfit**: train on a single fixed `[4, 64]` batch.

✅ **Checkpoint:** the single batch is memorized (loss well below 0.5) within a few hundred
steps. On the real run, initial loss ≈ 4.17. Measure the time per step for an LSTM with
$H = 256$, $B = 32$, $T = 64$ in a Release build, multiply by your planned step count, and
write the estimate in `NOTES.md`. With your threaded `gemm` this should be a fraction of a
second per step. If it is several seconds, profile: autograd node overhead and unfused gates
are the usual culprits.

### Step 11: RNN vs GRU vs LSTM at matched parameter count

Write down the parameter count of each model as a formula of $H$, embedding dim $E$ and $V$,
and choose hidden sizes so all three have about the same count (the RNN gets the largest
$H$). Train each for the same number of steps (a few thousand) with the same optimizer and
schedule, and plot all validation curves on one chart. Sample 500 characters from each at
$\tau \in \{0.5, 0.8, 1.0, 1.2\}$.

✅ **Checkpoint:** all three get well below the bigram baseline. GRU and LSTM should reach a
lower validation loss than the vanilla RNN for the same parameters. Small CPU-trained models
like these typically land somewhere around 1.5–2.0 nats/char, depending on size and
training time. Samples show character names in capitals, line breaks and mostly real words
at $\tau \approx 0.8$.

### Step 12: Vanishing-gradient experiment (optional)

Take a sequence of length 100. Compute the loss at the **last** step only and backpropagate,
then record $\lVert \partial L^{\langle T \rangle} / \partial a^{\langle t \rangle} \rVert$ for every
$t$. Your autograd must let you read `.grad` of non-leaf tensors; add a `retain_grad()` flag
if needed. Plot it against the distance $T - t$ on a log y-axis for the RNN and the LSTM
(both $a$ and $c$), at initialization and after training.

✅ **Checkpoint:** the RNN curve falls roughly as a straight line on the log plot
(exponential decay) and hits float noise within a few dozen steps. The LSTM decays much
more slowly, especially through $c$. Describe the shapes in `NOTES.md` instead of chasing
exact slopes, which depend on initialization.

### Step 13: Deep and bidirectional RNNs

Add a `Stacked` helper (layer $l$ reads the hidden sequence of layer $l-1$, optionally with
dropout between layers) and a `Bidirectional` wrapper. The wrapper runs a forward cell on
the sequence, a second cell on the reversed sequence, re-reverses the second output, and
concatenates per step: output dim $2H$.

Make the wrapper take the **lengths** of a padded batch. Reversing the whole padded
sequence would start the backward cell on `<pad>`. Instead, reverse each sequence **within
its own length** (row $b$: steps $L_b - 1, \dots, 0$, then the padding), run the cell, and
un-reverse the same way. An equivalent alternative: reverse the whole padded sequence but
mask the state update on pad steps,
$a_t = m_t \odot \text{cell}(x_t, a_{t-1}) + (1 - m_t) \odot a_{t-1}$ (and the same for an
LSTM's $c$), so the backward state stays at $a_0$ until the first real token. Test that a
padded sequence gives the same outputs at its real positions as the same sequence alone.
**08-03 depends on this, so it is part of the core deliverable, not a stretch.**

Test it on a toy task that only a bidirectional model can solve: random sequences over 10
symbols, target $y^{\langle t \rangle} = x^{\langle t+1 \rangle}$ (predict the *next* input; the
last position has no target, so mask it out of the loss).

✅ **Checkpoint:** on the toy task a unidirectional GRU stays near chance (about
$\ln 10 \approx 2.3$ nats), while the bidirectional GRU drives the loss toward 0. The
padded-vs-alone test passes for `Bidirectional` with mixed lengths in one batch. A 2-layer
LSTM on Shakespeare trains without NaNs. Whether it beats the 1-layer model at equal
compute is an experiment question.

### Step 14: Promote to `core/`

Promote to `core/`: `text` (`CharVocab`, `sample` with temperature), `rnn` (`Embedding`,
`RNNCell`, `GRUCell`, `LSTMCell`, `unroll`, `Stacked`, length-aware `Bidirectional`),
`optim` clip-by-value, and autograd `retain_grad` (if you did
Step 12).
Each gets a test in `core/tests/`, including a gradcheck for every cell.

✅ **Checkpoint:** the core test suite passes. Your names and Shakespeare programs build
against `core/` with no project-local copies of these classes.

## Experiments

Answer these in `NOTES.md` with plots:

1. **Clipping.** Train the vanilla RNN on Shakespeare with a high learning rate and no
   clipping, then with clip-by-value 5, then with clip-by-norm 1. Plot loss and gradient norm.
   Which recovers from spikes better, and why does clip-by-value change the gradient's
   direction?
2. **Chunk length.** LSTM with $T \in \{16, 64, 128\}$ at equal total characters seen. Does
   longer truncation help validation loss? What does it cost per step?
3. **State carry.** Train once with the state reset to zero at each chunk and once with
   carry-over. Compare validation loss, and explain the gap.
4. **Temperature.** For your best model, estimate the fraction of generated words (split on
   spaces) that appear in the training text, at each $\tau$. Plot it against $\tau$.
5. **Names.** Does a GRU/LSTM beat the vanilla RNN on names? Relate your answer to the
   length of the dependencies in that dataset.
6. **Depth.** 1 vs 2 layers at equal parameter count.

## Common pitfalls

- **Off-by-one shift.** Inputs and targets must be offset by exactly one. A model that
  "predicts" its own input gets near-zero loss instantly. Distrust anything below about 1.0
  nats early in training.
- **Forgetting `detach`.** Without it, the graph grows across chunks until memory runs out,
  or BPTT silently runs through the whole epoch.
- **Mean over padding.** Averaging the loss over padded positions biases the gradient and
  inflates or deflates the reported loss. Mask, and divide by the count of real tokens.
- **Wrong batch layout for state carry.** If batches are random windows, carrying state is
  meaningless (and harmful).
- **Validation with dropout on.** Use eval mode and `no_grad`.
- **Sampling from softmax(logits) without subtracting the max.** Overflow at low
  temperatures.
- **GRU conventions mixed up.** Copying PyTorch's equations while following the course's
  diagrams gives a cell that works but doesn't match your derivations or tests.
- **Comparing models at different parameter counts or step counts** and drawing conclusions
  about architecture.

## Stretch goals

- **Hand-written LSTM backward.** Derive and implement BPTT for the LSTM cell like you did for
  the RNN, and compare it against autograd. Then compare its speed to the autograd version.
- **Fused cell op.** Implement the LSTM step as a single autograd node with a hand-written
  backward. Measure the speedup.
- **Dropout between layers** (Zaremba et al. 2014) on a 2-layer LSTM with a larger hidden size.
- **Character-level "creative" filtering:** generate 1,000 names and report how many are novel
  (not in train), with their mean log-probability under the model.
- **Learning-rate finder:** sweep the LR exponentially over 200 steps and plot loss vs LR.

## Done when

- [ ] `CharVocab` round-trips both datasets, and the sampling unit test passes.
- [ ] The bigram baseline is computed with smoothing tuned on dev, and the count heatmap is saved.
- [ ] Manual BPTT passes a double-precision gradient check and matches autograd.
- [ ] `Embedding`, `RNNCell`, `GRUCell`, `LSTMCell` pass gradcheck.
- [ ] The names RNN beats the bigram dev loss, with samples in `NOTES.md`.
- [ ] Shakespeare: RNN/GRU/LSTM validation curves at matched parameter counts are on one plot.
- [ ] (Optional) The vanishing-gradient plot (RNN vs LSTM, log scale) is done and explained.
- [ ] `Bidirectional` solves the next-input toy task; `Stacked` works.
- [ ] Code is promoted to `core/` with tests; the experiment answers are in `NOTES.md`.

## Self-check quiz

**Before you start**

1. What is the gradient of the fused softmax + cross-entropy loss with respect to the logits,
   for one example with true class $y$?
   <details><summary>Answer</summary>

   $\hat p - o_y$: the predicted probabilities minus the one-hot target (divided by $m$ when
   the loss is averaged over a batch). Your 04-03 fused loss already computes it.
   </details>
2. If $a = \tanh(z)$, what is $da/dz$ written in terms of $a$, and what is its largest value?
   <details><summary>Answer</summary>

   $1 - a^2$, which is at most 1 (at $z = 0$) and close to 0 when the unit saturates. That
   factor appears once per time step in the RNN Jacobian product.
   </details>
3. In your autograd, a parameter tensor is used by three different ops in one forward pass.
   What must its `.grad` be after `backward()`?
   <details><summary>Answer</summary>

   The **sum** of the three contributions. An unrolled RNN uses $W_{aa}$ once per step, so
   BPTT is just this accumulation rule applied $T$ times.
   </details>

**After you finish**

1. Your Shakespeare model reaches 1.6 nats/char on validation. What is its perplexity, and
   how many bits per character is that?
   <details><summary>Answer</summary>

   Perplexity $e^{1.6} \approx 5.0$ (about five equally likely choices per character), and
   $1.6 / \ln 2 \approx 2.3$ bits/char, compared with $\ln 65 \approx 4.17$ nats (about 6 bits)
   for a uniform guess.
   </details>
2. Why can no neural model that sees only the previous character beat the count-based
   bigram's *training* NLL?
   <details><summary>Answer</summary>

   Both define one categorical distribution per previous character, and normalized counts
   are the maximum-likelihood solution for that family. A network can only match it on
   train. It can differ on dev, through smoothing-like effects.
   </details>
3. Estimate: an LSTM layer with $E = 64$, $H = 256$ has about how many weights, and what
   hidden size would a vanilla RNN need for the same count?
   <details><summary>Answer</summary>

   LSTM: $4H(H + E) + 4H = 4 \cdot 256 \cdot 320 + 1024 \approx 329\text{k}$. RNN:
   $H(H + 64) + H \approx 329\text{k}$ gives $H \approx 540$. That's why the RNN gets the
   largest $H$ in Step 11.
   </details>
4. Predict what happens if you forget `detach()` on the carried state in truncated BPTT.
   <details><summary>Answer</summary>

   The graph keeps growing across chunks: each step gets slower and memory grows until you run
   out, or backward silently runs through the whole epoch so far. The loss may look fine at
   first, which is why the bug is easy to miss.
   </details>
5. Predict the output of sampling 20 names at $\tau = 0$ from your trained names model.
   <details><summary>Answer</summary>

   Twenty copies of the same name. Greedy decoding from the fixed start token `.` is
   deterministic, so every sample follows the same argmax path (often a short, very common
   name).
   </details>
6. Why does a GRU with $\Gamma_u \approx 0$ preserve gradients over long spans, while a
   vanilla RNN does not?
   <details><summary>Answer</summary>

   With $\Gamma_u \approx 0$, $c^{\langle t \rangle} \approx c^{\langle t-1 \rangle}$, so the
   Jacobian along that path is close to the identity. The RNN multiplies by
   $\operatorname{diag}(1 - a^2)\, W_{aa}$ at every step, which shrinks (or grows) geometrically.
   </details>
7. Clip-by-value with $c = 5$ is applied to a gradient $(100, 1)$. What comes out, and why is
   this worse than clip-by-norm?
   <details><summary>Answer</summary>

   $(5, 1)$: the direction rotated from almost pure $x$ to a mix. Clip-by-norm with $c = 5$
   gives about $(5.0, 0.05)$: same direction, bounded length.
   </details>
8. Why can't a bidirectional RNN be used to generate text left to right?
   <details><summary>Answer</summary>

   Its prediction at step $t$ depends on the backward RNN, which has read the inputs after
   $t$. During generation those characters don't exist yet. On the "predict the next input"
   toy task this is exactly what lets it cheat.
   </details>

## Further reading

- Deep Learning Specialization, Course 5, Week 1: Recurrent Neural Networks (all videos and
  the "Dinosaur Island" and "Jazz improvisation with LSTM" assignments).
- Bengio, Simard & Frasconi (1994), *Learning long-term dependencies with gradient descent is
  difficult*.
- Hochreiter & Schmidhuber (1997), *Long Short-Term Memory*.
- Gers, Schmidhuber & Cummins (2000), *Learning to Forget: Continual Prediction with LSTM*.
- Schuster & Paliwal (1997), *Bidirectional Recurrent Neural Networks*.
- Bengio, Ducharme, Vincent & Jauvin (2003), *A Neural Probabilistic Language Model*.
- Pascanu, Mikolov & Bengio (2013), *On the difficulty of training recurrent neural networks*
  (gradient clipping).
- Cho et al. (2014), *Learning Phrase Representations using RNN Encoder–Decoder for
  Statistical Machine Translation* (introduces the GRU).
- Chung, Gulcehre, Cho & Bengio (2014), *Empirical Evaluation of Gated Recurrent Neural
  Networks on Sequence Modeling*.
- Jozefowicz, Zaremba & Sutskever (2015), *An Empirical Exploration of Recurrent Network
  Architectures* (forget-gate bias of 1).
- Zaremba, Sutskever & Vinyals (2014), *Recurrent Neural Network Regularization*.
- Goodfellow, Bengio & Courville (2016), *Deep Learning*, chapter 10 (Sequence Modeling).
- Karpathy (2015), *The Unreasonable Effectiveness of Recurrent Neural Networks* (blog post,
  the origin of the Tiny Shakespeare dataset):
  <https://karpathy.github.io/2015/05/21/rnn-effectiveness/>
- Olah (2015), *Understanding LSTM Networks*:
  <https://colah.github.io/posts/2015-08-Understanding-LSTMs/>
