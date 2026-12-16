# 08-05: Transformers from Scratch

> You build the architecture behind modern language models from its parts: scaled dot-product
> attention, multi-head attention, layer normalization, positional encodings, residual blocks.
> You check each part by hand or with gradcheck. Then you train two Transformers on your
> laptop: a small decoder-only GPT that writes Shakespeare one character at a time (compared
> head-to-head with your LSTM from 08-01), and an encoder–decoder Transformer that solves the
> date-translation task from 08-03, with cross-attention maps for every head.

**Syllabus coverage:** Course 5, module 4 (Transformer intuition, self-attention,
multi-head attention, the Transformer network: positional encoding, add & norm, masked
attention, encoder and decoder) · **Prerequisites:** 08-01 (Shakespeare pipeline, LSTM
baseline), 08-03 (date generator, `attention`, beam search), 05-02 (`optim`), 05-03
(`serialize`) · **Dataset:** `data/shakespeare/input.txt`; the synthetic dates from 08-03 ·
**New in core/:** `attention` (scaled dot-product attention, masks, `MultiHeadAttention`,
`LayerNorm`, sinusoidal and learned positional encodings, `TransformerEncoderBlock`,
`TransformerDecoderBlock`), `text` (top-k sampling; BPE stretch) · **Estimated time:**
2–3 weeks · **Core path:** ~40 h (all steps except 11); full: ~45 h

## What you will learn

- **Self-attention** as a differentiable, content-based lookup: queries, keys, values.
- Why the scores are scaled by $1/\sqrt{d_k}$.
- **Masking**: causal masks for autoregressive decoding, padding masks for batches.
- **Multi-head attention** as parallel attention in lower-dimensional subspaces, implemented
  with reshapes and transposes rather than loops.
- **LayerNorm** vs BatchNorm, and its backward pass.
- **Positional encodings**: why attention needs them, sinusoidal vs learned.
- The Transformer block: residual connections, position-wise FFN, **post-LN vs pre-LN**.
- **Decoder-only** (GPT-style) language modelling vs **encoder–decoder** with
  **cross-attention**.
- Estimating training cost in FLOPs before you run anything.
- Sampling with temperature and top-k.

## Background

### Scaled dot-product attention

Given queries $Q \in \mathbb{R}^{T_q \times d_k}$, keys $K \in \mathbb{R}^{T_k \times d_k}$ and values
$V \in \mathbb{R}^{T_k \times d_v}$,

$$\operatorname{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + M\right) V,$$

where the softmax is row-wise and $M$ is a mask with $0$ for allowed and $-\infty$ (in practice
a large negative number) for forbidden positions. Each output row is a weighted average of value
rows, weighted by query–key similarity. In 08-03 the scores came from a small network
(additive attention). Here they are dot products, so the whole operation is two matmuls and
a softmax, which suits your `gemm`. In **self-attention**, $Q, K, V$ are all linear projections
of the same sequence $X$: $Q = XW^Q$, $K = XW^K$, $V = XW^V$. That is the paper's notation
($W^Q$ is $d \times d_k$); with our `Linear`, whose weight is stored $n_\text{out} \times n_\text{in}$
(docs/CONVENTIONS.md), the same thing reads $Q = X W_q^\top + b_q$, i.e. $W_q = (W^Q)^\top$.

**Why $\sqrt{d_k}$?** If the entries of $q$ and $k$ are independent with mean 0 and variance
1, then $q^\top k$ has variance $d_k$. Without scaling, large $d_k$ pushes the softmax into
saturation, where gradients vanish.

**Causal mask.** For language modelling, position $t$ may attend only to positions $\le t$.
$M$ is $-\infty$ strictly above the diagonal and 0 elsewhere (in code, $-10^9$; see
docs/CONVENTIONS.md). One forward pass then trains all $T$ next-token
predictions in parallel, which an RNN can't do.

**Exercise.** With $S = QK^\top/\sqrt{d_k} + M$, $P = \operatorname{softmax}(S)$ and $O = PV$, derive
$dQ, dK, dV$ from $dO$. If you compose attention from existing autograd ops you don't need
this to run, but you need it to understand the cost of the backward pass.

<details><summary>Check your derivation</summary>

- $dV = P^\top dO$
- $dP = dO\, V^\top$
- $dS = P \odot \big(dP - \operatorname{rowsum}(dP \odot P)\big)$ (row-wise softmax backward;
  masked entries have $P = 0$ and so get zero gradient)
- $dQ = dS\, K / \sqrt{d_k}$, $\quad dK = dS^\top Q / \sqrt{d_k}$

The backward pass costs about twice the forward matmuls, and the $T_q \times T_k$ matrix $P$
must be stored: attention memory grows as $T^2$.
</details>

### Multi-head attention

Instead of one attention with $d_{\text{model}}$-dimensional keys, use $h$ heads with
$d_k = d_v = d_{\text{model}}/h$:

$$\operatorname{MultiHead}(X) = \operatorname{Concat}(\text{head}_1, \dots, \text{head}_h)\, W^O, \qquad
\text{head}_i = \operatorname{Attention}(XW_i^Q, XW_i^K, XW_i^V).$$

Each head can attend to something different (the previous character, the start of the word,
a matching bracket). The cost is about the same as one full-width head. Implementation: one
`Linear(d, 3d)` gives $Q, K, V$ for all heads: output features $0..d{-}1$ are $Q$,
$d..2d{-}1$ are $K$, $2d..3d{-}1$ are $V$ (so $W_q$ is rows $0..d{-}1$ of the fused weight).
Reshape `[B, T, d]` → `[B, T, h, d_k]`, so head $i$ uses features $[i\,d_k, (i+1)\,d_k)$,
transpose to `[B, h, T, d_k]`, run batched attention, transpose back, reshape to `[B, T, d]`,
and apply $W^O$.

### LayerNorm

For each token vector $x \in \mathbb{R}^d$ (not across the batch):
$\mu = \frac{1}{d}\sum_i x_i$, $\sigma^2 = \frac{1}{d}\sum_i (x_i - \mu)^2$,
$\hat x = (x - \mu)/\sqrt{\sigma^2 + \varepsilon}$, $y = \gamma \odot \hat x + \beta$. Unlike
BatchNorm it has no running statistics and behaves identically in training and inference,
and it doesn't depend on the batch size or the sequence length. That's why sequence models
use it.

**Exercise.** Derive $\partial L / \partial x$ for LayerNorm in terms of $dy$, $\gamma$, $\hat x$
and $\sigma$.

<details><summary>Check your derivation</summary>

With $\hat\sigma = \sqrt{\sigma^2 + \varepsilon}$ and $d\hat x = dy \odot \gamma$:

$$dx = \frac{1}{\hat\sigma}\left(d\hat x - \operatorname{mean}(d\hat x) - \hat x \odot \operatorname{mean}(d\hat x \odot \hat x)\right),$$

with means over the $d$ features of that token. Also $d\gamma = \sum dy \odot \hat x$ and
$d\beta = \sum dy$, summed over all tokens in the batch.
</details>

### Positional encodings

Attention is permutation-equivariant: shuffle the input tokens and the outputs shuffle the
same way. To use order, add a position signal to the token embeddings. **Sinusoidal**
(Vaswani et al. 2017):

$$PE_{(pos, 2i)} = \sin\!\big(pos / 10000^{2i/d}\big), \qquad PE_{(pos, 2i+1)} = \cos\!\big(pos / 10000^{2i/d}\big).$$

Each dimension pair is a sinusoid with its own wavelength, from $2\pi$ to $10000 \cdot 2\pi$.
For any fixed offset $k$, $PE_{pos+k}$ is a linear function (a rotation per pair) of $PE_{pos}$.
**Learned** positional embeddings are just an `Embedding(T_max, d)`. They're simpler, work
as well at a fixed context length, and can't extrapolate past $T_{\max}$.

### The block, residuals, post-LN vs pre-LN

A Transformer block has two sublayers, each wrapped in a residual connection:
multi-head self-attention and a **position-wise FFN**
$\operatorname{FFN}(x) = W_2\, \operatorname{ReLU}(W_1 x + b_1) + b_2$ with inner width $4d$
(GELU is a common alternative). Where the LayerNorm goes matters:

- **Post-LN** (original paper, the course's diagrams): $x \leftarrow \operatorname{LN}(x + \operatorname{Sublayer}(x))$.
- **Pre-LN** (GPT-2 and most modern models): $x \leftarrow x + \operatorname{Sublayer}(\operatorname{LN}(x))$,
  plus a final LN before the output head.

In pre-LN, the residual stream is an unnormalized highway from input to output, much like
the LSTM's cell state, and training is much less sensitive to learning rate and warmup
(Xiong et al. 2020). **Use pre-LN for your main runs.** Compare post-LN in an experiment.

### Decoder-only vs encoder–decoder

- **Decoder-only (GPT):** token + position embedding → $N$ causal self-attention blocks → LN →
  `Linear(d, V)`. Trained by next-token prediction, exactly like your char-RNN, but all
  positions at once.
- **Encoder–decoder (original Transformer):** the encoder applies non-causal self-attention to
  the input (with a padding mask). Each decoder block has **masked self-attention** over the
  output prefix, then **cross-attention** whose queries come from the decoder and whose
  keys/values come from the encoder output, then the FFN. This is the course's "Transformer
  network" slide, and the direct successor of your 08-03 attention model.

### Cost estimate

For a model with $N_p$ non-embedding parameters, a training step costs roughly
$6 N_p$ FLOPs per token (2 for forward, 4 for backward), plus attention's
$\approx 12\, n_{\text{layers}}\, T\, d$ per token. For 4 layers, $d = 128$, context 128 and
batch 32: $N_p \approx 0.8$M, 4,096 tokens/step, so about 20 GFLOP/step plus a few GFLOP of
attention. At the 10–40 GFLOP/s your engine probably sustains end-to-end (with non-matmul
overheads), that's roughly **0.5–2 s per step**. A few thousand steps takes tens of minutes
to a couple of hours. **Measure your own number** before you plan runs.

## The data

- **Shakespeare:** exactly the 08-01 pipeline. The same `CharVocab` (65 symbols), the same 90/10
  contiguous split, and the same validation loss definition, so the numbers are comparable.
  Batches are random windows of length $T + 1$; there is no state carry, because a
  Transformer has no recurrent state. Each window is an independent example.
- **Dates:** the 08-03 generator and TSV files. The input is padded to $T_x = 30$ with a padding
  mask, and the output is `<s>` + 10 characters, as in 08-03. Use the same test set, so the
  accuracies are comparable.

## Step-by-step

### Step 1: Tensor ops you will need

Check that your `tensor`/`autograd` has these, each with a gradcheck: **batched matmul** over
leading dimensions (`[..., m, k] × [..., k, n]`; looping over the batch and calling `gemm`
is fine), **general broadcasting** with its sum-to-shape backward (04-03; you need
`[B, h, Tq, Tk] + [B, 1, 1, Tk]` and `+ [Tq, Tk]` for masks and `[B, T, d] + [T, d]` for
positions), `transpose(dim_a, dim_b)`/`permute` plus `contiguous()`, `reshape`/`view`,
`Linear` on `[..., in]` (04-03), **softmax along the last axis** (stable, max-subtracted,
differentiable since 08-03), `masked_fill` (or adding a constant mask tensor), and `gelu`
if you want it. Add what's missing.

✅ **Checkpoint:** gradcheck passes for batched matmul with 4-D operands, softmax-last-axis,
the three broadcast patterns above, and a transpose → reshape → matmul chain. Softmax of a row containing $-10^9$ gives exactly 0
there, and no NaNs appear.

### Step 2: Scaled dot-product attention (`attention`)

Implement `scaled_dot_product_attention(Q, K, V, mask) -> (out, weights)` on
`[B, h, T, d_k]` tensors by composing autograd ops. Verify it on a hand-computable toy before
anything else: $d_k = 4$, $Q = K = \begin{pmatrix} 2&0&0&0 \\ 0&2&0&0 \end{pmatrix}$, $V = I_2$.

✅ **Checkpoint:** the scores are $\begin{pmatrix} 2 & 0 \\ 0 & 2 \end{pmatrix}$ after scaling, and
the weights (and outputs) are $\begin{pmatrix} 0.881 & 0.119 \\ 0.119 & 0.881 \end{pmatrix}$ without
a mask. With a causal mask the first row becomes $(1, 0)$ and the second is unchanged.
Gradcheck passes with a random mask. Changing a value row at a masked position doesn't
change the output. Compare forward and backward with `checks/08-05_attention_causal.txt`
(causal and padding cases; format: checks/README.md).

### Step 3: `MultiHeadAttention`

One fused `Linear(d, 3d)` for self-attention (separate Q and KV projections for
cross-attention), head split via reshape/transpose, attention, merge, and an output
projection. Return the attention weights `[B, h, Tq, Tk]` optionally, for plots.

```cpp
struct MultiHeadAttention : Module {
  MultiHeadAttention(int d_model, int n_heads, float dropout, Rng& rng);
  Tensor forward(const Tensor& x_q, const Tensor& x_kv, const Tensor& mask,
                 Tensor* weights_out = nullptr);   // x_q [B,Tq,d], x_kv [B,Tk,d]
};
```

✅ **Checkpoint:** gradcheck passes on a tiny instance ($d = 8$, $h = 2$, $T = 3$). With
$h = 1$, the module equals single-head attention with the same weights. A **permutation
test**: without positional encodings and masks, permuting the input tokens permutes the
outputs identically. Compare with `checks/08-05_mha.txt` (same fused layout and head split
as above).

### Step 4: `LayerNorm`

Either compose it from autograd ops (mean, subtract, square, mean, rsqrt, multiply) or write
a fused op with the backward you derived. Doing both and comparing is a good exercise.

✅ **Checkpoint:** gradcheck passes (in double, $\varepsilon = 10^{-5}$). The output of each token
has mean ≈ 0 and variance ≈ 1 before $\gamma, \beta$. The fused version, if you write one, is
faster than the composed version and matches it to float precision. Compare with
`checks/08-05_layernorm.txt` (one near-constant token tests where $\varepsilon$ goes).

### Step 5: Positional encodings

Implement the sinusoidal table and a learned `Embedding(T_max, d)` variant. Render the
sinusoidal table for 128 positions × 128 dimensions as a heatmap, and the matrix of dot
products $PE_i \cdot PE_j$.

✅ **Checkpoint:** the heatmap shows fast oscillation in the low dimensions and slow
oscillation in the high ones. The dot-product matrix is largest on the diagonal and depends
only on $|i - j|$. Prove that from $\sin a \sin b + \cos a \cos b = \cos(a - b)$. A unit
test checks that $PE_{pos+k}$ equals a fixed per-pair rotation of $PE_{pos}$. Compare the
table (interleaved sin/cos, positions from 0) with `checks/08-05_posenc.txt`.

### Step 6: Transformer blocks

Write `TransformerEncoderBlock` (self-attention + FFN) and `TransformerDecoderBlock`
(masked self-attention + cross-attention + FFN), each with a `pre_ln` flag, dropout on the
attention weights and on each sublayer's output, and residuals.

✅ **Checkpoint:** gradcheck passes on a tiny block. **Causality test** for a causal decoder
stack: change token $t$ and assert that the outputs at positions $< t$ don't change at all.
This is the single most important test in this project. Compare a pre-LN block (and the
post-LN variant) with `checks/08-05_preln_block.txt`.

### Step 7: The character GPT

Token embedding + positional encoding (learned by default) → 4 pre-LN blocks
($d = 128$, $h = 4$, FFN 512, context 128) → final LN → `Linear(128, 65)`. Initialize
`Linear` weights with $\mathcal{N}(0, 0.02^2)$ (the GPT-2 convention) and biases with 0.

✅ **Checkpoint:** the parameter count is printed and close to 0.8M. Derive the formula
($\approx 12 n_{\text{layers}} d^2$ + embeddings) and check it against the code. Exactly:
each block has $12d^2 + 13d = 198{,}272$ parameters (all `Linear`s with biases, two LNs), the
four blocks 793,088; with the final LN, a 65×128 token embedding, learned 128×128 positions
and an untied `Linear(128, 65)` head the total is 826,433 (810,049 with sinusoidal
positions), as in `checks/08-05_gpt_param_count.txt`. The initial loss is about
$\ln 65 \approx 4.17$.

### Step 8: Overfit, then benchmark

Overfit one fixed batch of 4 sequences. Then time 20 real training steps (batch 32 × 128) in
Release, and break the time down: matmuls (via `gemm` counters) vs everything else.

✅ **Checkpoint:** single-batch loss goes well below 0.1. Compare the measured seconds per step
with the FLOP estimate above and compute your effective GFLOP/s. If it's far below what your
`gemm` reaches alone, find the overhead (copies from `contiguous()`, softmax, LayerNorm,
autograd bookkeeping) and fix the worst one. Write the planned training time in `NOTES.md`.

### Step 9: Train on Tiny Shakespeare

Use AdamW (lr around $10^{-3}$ for this size, weight decay 0.01–0.1 on matrices only, not
on biases/LN/embeddings: use 05-02's optimizer **parameter groups**), linear warmup for
100–200 steps then cosine decay (05-02's per-step warm-up + cosine schedule),
clip-by-norm 1.0, and dropout 0–0.2. Evaluate validation loss every few hundred steps on a
fixed set of windows, and checkpoint each time.

✅ **Checkpoint:** a validation curve with the bigram (≈ 2.48) and LSTM (your 08-01 number)
lines drawn on it. The validation loss should fall well below the bigram and land roughly
in the 1.5–1.9 range for a model this size after a few thousand steps. Watch for the
train/val gap opening up (1M characters is small), and add dropout if it does.

### Step 10: Sampling and the LSTM comparison

Add **top-k** filtering to `text`'s sampler (keep the $k$ largest logits and renormalize).
Generate 1,000 characters at a few $(\tau, k)$ settings. For a fair comparison, retrain (or
reuse) an 08-01 LSTM with about the same parameter count. Compare validation loss at equal
**tokens seen** and at equal **wall-clock time** on one plot each.

✅ **Checkpoint:** samples have the play format (speaker names, line breaks) with mostly real
words at $\tau \approx 0.8$. The comparison plots exist and `NOTES.md` states plainly which
model won under which budget. Don't assume the Transformer wins at this tiny scale; report
what you measured.

### Step 11: Post-LN vs pre-LN (optional)

Train both variants with the same settings for a short run (e.g. 1,000 steps), with and
without warmup, at two learning rates.

✅ **Checkpoint:** a 2×2×2 grid of curves (LN placement × warmup × LR). Typically, post-LN
without warmup at the higher LR trains badly or diverges, while pre-LN is much more robust.
Report what actually happens with your code.

### Step 12: Encoder–decoder Transformer on dates

Encoder: embedding + positions → 2 encoder blocks with a padding mask. Decoder: embedding +
positions → 2 decoder blocks (causal self-attention mask; cross-attention with the encoder
padding mask) → LN → `Linear`. Use $d = 64$, $h = 4$, FFN 256. Train with teacher forcing.
Decode greedily and with your 08-03 `beam_search`. Its step function can simply rerun the
decoder on the whole prefix, since 10 steps make caching unnecessary.

✅ **Checkpoint:** single-batch overfit works. On the 08-03 test set, exact-match accuracy is
comparable to your RNN attention model (near-perfect on this task once trained). Compare the
training time to reach 95% dev accuracy for both models in a table.

### Step 13: Cross-attention maps per head

For 4 test examples, plot the cross-attention weights of each head in the last decoder layer
as labelled heatmaps (your 08-03 `plot` extension): input characters on x, output characters
on y, one panel per head.

✅ **Checkpoint:** at least some heads show sharp alignments similar to your 08-03 maps
(year output digits ↔ year input digits). Other heads look diffuse or positional. Describe
the patterns per head in `NOTES.md` without over-interpreting them.

### Step 14: Promote to `core/`

Promote to `core/`: `attention` (`scaled_dot_product_attention`, `causal_mask`,
`padding_mask`, `MultiHeadAttention`, `LayerNorm`, `sinusoidal_positions`,
`TransformerEncoderBlock`, `TransformerDecoderBlock`), `text` top-k sampling, and the tensor
ops from Step 1.

✅ **Checkpoint:** core tests include the toy attention numbers, the MHA permutation test, the
causality test, the LayerNorm gradcheck and the PE rotation test.

## Experiments

1. **Positional encodings:** sinusoidal vs learned vs **none**. What does "none" do to
   validation loss and samples? (With a causal mask a model can still infer some position
   information; check whether yours does.)
2. **Heads:** $h \in \{1, 2, 4, 8\}$ at fixed $d = 128$. Does more heads help at this scale?
3. **Depth vs width** at roughly equal parameters: 2 layers × $d = 180$ vs 4 × 128 vs 8 × 92
   (about 0.78M, 0.79M and 0.81M in the blocks; with $h = 4$, $d$ must be divisible by 4, so
   not 8 × 90).
4. **Context length:** 32 vs 64 vs 128 vs 256. Validation loss vs time per step. Where does
   the $T^2$ attention cost become visible in your profile?
5. **Remove the $1/\sqrt{d_k}$ scaling** and see what happens to training. Plot the attention
   entropy over training with and without it.
6. **Dates:** train data size 2k / 10k / 50k for the Transformer vs the 08-03 RNN attention
   model. Which is more data-efficient on this small task?

## Common pitfalls

- **A causal mask with an off-by-one** (a position can see itself plus one future token).
  Training loss looks amazing and samples are garbage. The causality test in Step 6 catches it.
- **Transposes without `contiguous()`** fed to a `gemm` that assumes row-major contiguous
  data: wrong numbers, no crash.
- **Softmax over the wrong axis** (keys vs queries). Test that rows sum to 1.
- **$-\infty$ in a fully-masked row** produces NaN (0/0). Use a large finite negative, or make
  sure no row is fully masked (watch padded *query* rows in cross-attention too).
- **Weight decay on LayerNorm gains and biases:** slowly breaks normalization.
- **Dropout left on during evaluation and sampling.**
- **Comparing with the LSTM at unequal budgets** and declaring a winner.
- **Using post-LN with a high learning rate and no warmup**, then concluding that
  Transformers don't train.
- **Forgetting the final LayerNorm** in a pre-LN stack: the residual stream's scale grows with
  depth and the output head sees unnormalized inputs.

## Stretch goals

- **KV-cache** for generation: store each layer's keys and values for the prefix, so each new
  token costs $O(T)$ instead of recomputing $O(T^2)$. Measure the speedup when generating 1,000
  characters. Plug it into `beam_search` through the `DecoderState` interface from 08-03.
- **Weight tying** (Press & Wolf 2017): share the token-embedding matrix with the output
  projection. Compare validation loss and parameter count.
- **BPE tokenizer** (Sennrich et al. 2016) trained on Shakespeare, added to `text`. Train the GPT
  on BPE tokens with a vocabulary of a few hundred to ~1,000. Compare in **bits per character**
  (convert the per-token loss using the average characters per token), not per-token loss.
- **Attention-head visualizations** for the GPT: for a fixed passage, plot the attention of each
  head in each layer and look for "previous character" heads, "start of word" heads, and
  newline/speaker heads.
- **Fused attention op** with a hand-written backward (from your derivation) as a single
  autograd node. Measure speed and memory.
- **Rotary positional embeddings** (Su et al. 2021) as an alternative to adding position vectors.

## Done when

- [ ] Batched matmul, softmax-last-axis and masking ops pass gradcheck.
- [ ] Scaled dot-product attention matches the hand-computed toy; MHA passes gradcheck and the
      permutation test.
- [ ] LayerNorm is derived and gradchecked; the sinusoidal PE heatmap is saved.
- [ ] The causality test passes for the decoder stack.
- [ ] The character GPT is trained on Shakespeare: validation curve vs bigram and LSTM,
      samples with temperature/top-k.
- [ ] The step-time measurement and FLOP estimate are compared in `NOTES.md`.
- [ ] (Optional) The post-LN vs pre-LN experiment is done.
- [ ] The encoder–decoder Transformer solves dates; it's compared with the 08-03 model;
      per-head cross-attention maps are saved.
- [ ] The `attention` module is promoted to `core/` with tests; experiments are answered.

## Self-check quiz

**Before you start**

1. What shape does a batched matmul of `[B, h, T, d_k]` with `[B, h, d_k, T]` give, and how
   many multiply-adds does it cost?
   <details><summary>Answer</summary>

   `[B, h, T, T]`, at $B \cdot h \cdot T^2 \cdot d_k$ multiply-adds. That $T^2$ is why attention
   gets expensive for long contexts.
   </details>
2. BatchNorm (05-03) normalizes each feature over the batch. What does LayerNorm normalize
   over, and why does that make it behave the same in training and inference?
   <details><summary>Answer</summary>

   Over the $d$ features of each single token. Its statistics never involve other examples,
   so there is nothing to keep as running statistics and no batch dependence.
   </details>
3. Compute $\operatorname{softmax}(2, 0)$.
   <details><summary>Answer</summary>

   $e^2/(e^2 + 1) \approx 0.881$ and $1/(e^2 + 1) \approx 0.119$, the numbers in the Step 2
   toy.
   </details>

**After you finish**

1. How many parameters does one pre-LN block with $d = 128$ and FFN width 512 have?
   <details><summary>Answer</summary>

   $12d^2 = 196{,}608$ weights, plus $13d = 1{,}664$ biases and LN parameters: 198,272.
   Embeddings and the head add little at $V = 65$.
   </details>
2. Estimate the memory for the attention weights $P$ alone in one training step with
   $B = 32$, $h = 4$, $T = 128$ and 4 layers. What happens at $T = 256$?
   <details><summary>Answer</summary>

   $32 \cdot 4 \cdot 128^2 \cdot 4 \approx 8.4\text{M}$ floats, about 34 MB (more with the
   pre-softmax scores and dropout masks kept for backward). Doubling $T$ multiplies it by 4.
   </details>
3. Why the $1/\sqrt{d_k}$? With $d_k = 32$ and unit-variance entries, what is the standard
   deviation of an unscaled score?
   <details><summary>Answer</summary>

   $\sqrt{32} \approx 5.7$. Scores that spread out that much push the softmax towards one-hot
   rows, where its gradient almost vanishes. Scaling restores unit variance.
   </details>
4. Predict what you see if the causal mask lets each position also see the next token.
   <details><summary>Answer</summary>

   Training loss drops far below anything plausible (near 0 quickly), because the model
   copies the answer. Generated samples are garbage, since at sampling time the "next token"
   isn't there. The causality test in Step 6 catches it.
   </details>
5. Predict what happens to validation loss if you drop positional encodings from the GPT.
   <details><summary>Answer</summary>

   It gets worse, but the model still learns something: the causal mask leaks some position
   information (for example, how many tokens a position can attend to). Without a mask, an
   encoder would see the input as a bag of tokens.
   </details>
6. Why does a Transformer train on all $T$ next-token predictions in one pass, while an RNN
   can't?
   <details><summary>Answer</summary>

   Each Transformer position depends only on the inputs (masked), not on the previous
   position's *output* state, so all positions are computed by the same few big matmuls. The
   RNN's $a^{\langle t \rangle}$ needs $a^{\langle t-1 \rangle}$ first, which forces $T$
   sequential steps.
   </details>
7. Why is pre-LN less sensitive to learning rate and warmup than post-LN?
   <details><summary>Answer</summary>

   In pre-LN the residual stream is an identity path from input to output, so gradients reach
   early layers without passing through a LayerNorm at every block. In post-LN each block's
   output is renormalized, and at initialization the gradients near the output are large,
   which needs warmup to stay stable (Xiong et al. 2020).
   </details>

## Further reading

- Deep Learning Specialization, Course 5, Week 4: Transformer Network (Transformer network
  intuition, self-attention, multi-head attention, Transformer network; the "Transformers
  Architecture with TensorFlow" assignment).
- Vaswani et al. (2017), *Attention Is All You Need*.
- Ba, Kiros & Hinton (2016), *Layer Normalization*.
- He, Zhang, Ren & Sun (2016), *Deep Residual Learning for Image Recognition* (residual
  connections; you met them in 07-02).
- Radford et al. (2018), *Improving Language Understanding by Generative Pre-Training*, and
  Radford et al. (2019), *Language Models are Unsupervised Multitask Learners* (GPT, GPT-2:
  decoder-only, pre-LN).
- Xiong et al. (2020), *On Layer Normalization in the Transformer Architecture* (pre-LN vs
  post-LN, warmup).
- Kaplan et al. (2020), *Scaling Laws for Neural Language Models* (the $6N$ FLOPs-per-token
  estimate).
- Hendrycks & Gimpel (2016), *Gaussian Error Linear Units (GELUs)*.
- Press & Wolf (2017), *Using the Output Embedding to Improve Language Models*.
- Sennrich, Haddow & Birch (2016), *Neural Machine Translation of Rare Words with Subword
  Units*.
- Loshchilov & Hutter (2019), *Decoupled Weight Decay Regularization* (AdamW).
- Su et al. (2021), *RoFormer: Enhanced Transformer with Rotary Position Embedding*.
- Alammar (2018), *The Illustrated Transformer*:
  <https://jalammar.github.io/illustrated-transformer/>
