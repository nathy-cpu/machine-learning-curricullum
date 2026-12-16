# 08-02: Word Embeddings and Sentiment Classification

> You turn 17 million words of Wikipedia into 100-dimensional vectors where
> *king − man + woman* lands near *queen*. You do it with a multithreaded word2vec trainer
> whose gradients you derive yourself. Then you look inside the vectors: nearest neighbours,
> analogies, a 2-D map, and a gender direction that you measure and partly remove. Finally
> you put the embeddings to work on 50,000 IMDb movie reviews and compare them against a
> bag-of-words baseline that is harder to beat than you'd expect.

**Syllabus coverage:** Course 5, module 2 (word representations, embedding matrix,
word2vec, negative sampling, GloVe, analogies, sentiment classification, debiasing) ·
**Prerequisites:** 08-01, 03-03 (`eig`), 05-02 · **Dataset:** `data/text8/text8`,
`data/text8/questions-words.txt`, `data/aclImdb/` · **New in core/:** `text` (word
tokenizer, counted vocabulary, word-vector save/load, cosine k-NN), `rnn` (padding masks,
masked mean pooling, pretrained/frozen `Embedding`) · **Estimated time:** 2 weeks ·
**Core path:** ~30 h (all steps except 4, 7); full: ~35 h

## What you will learn

- Why one-hot word representations generalize poorly, and what a **featurized
  representation** (embedding) buys you.
- The **embedding matrix** $E$ and the equivalence $E \cdot o_j = e_j$ with a lookup.
- **Skip-gram** word2vec, why the full softmax over 70k words is too expensive, and how
  **negative sampling** turns it into binary logistic regressions.
- Frequent-word **subsampling** and the unigram$^{3/4}$ noise distribution.
- **Hogwild** lock-free parallel SGD, and what it means in the C++ memory model.
- Evaluating embeddings intrinsically (similarity, analogies) and extrinsically (a
  downstream task).
- **Transfer learning** with embeddings: frozen vs fine-tuned.
- Bias in embeddings, and the course's **neutralize/equalize** algorithm.
- Text-classification plumbing: tokenization, vocabulary caps, padding, truncation, masking.

## Background

### From one-hot to embeddings

With one-hot vectors $o_j \in \{0,1\}^V$, every pair of words is equally far apart. Nothing
learned about "orange juice" transfers to "apple juice". An **embedding** maps word $j$
to a dense vector $e_j \in \mathbb{R}^d$ ($d \approx 50$–$300$), stored as the columns of an
**embedding matrix** $E \in \mathbb{R}^{d \times V}$, so that $e_j = E\, o_j$. In code you never
multiply by the one-hot vector. You index the column, exactly like your `Embedding` layer
from 08-01. Similar words end up with nearby vectors because they appear in similar
contexts ("you shall know a word by the company it keeps").

### Skip-gram with negative sampling (SGNS)

Skip-gram samples (context $c$, target $t$) pairs: pick a word $c$ in the corpus, and pick a
target $t$ within a window of $\pm w$ words. The original model predicts $t$ from $c$ with a
softmax $P(t \mid c) = \exp(\theta_t^\top e_c) / \sum_{j=1}^{V} \exp(\theta_j^\top e_c)$, which
costs $O(V d)$ per pair. **Negative sampling** replaces it with a binary task: given $(c, t)$,
is it a real pair ($y=1$), or $t$ drawn from a noise distribution ($y=0$)? For each real pair
you draw $k$ negatives $n_1, \dots, n_k$ (k = 5–20 for small data, 2–5 for large) and
minimize

$$L = -\log \sigma(\theta_t^\top e_c) - \sum_{i=1}^{k} \log \sigma(-\theta_{n_i}^\top e_c).$$

There are two parameter matrices: "input" vectors $e$ (what you keep as embeddings) and
"output" vectors $\theta$. Each update touches only $k + 2$ vectors of size $d$.

**Exercise.** Derive $\partial L / \partial e_c$, $\partial L / \partial \theta_t$ and
$\partial L / \partial \theta_{n_i}$. Use $\frac{d}{dx}\log\sigma(x) = 1 - \sigma(x)$.

<details><summary>Check your derivation</summary>

Let $g_t = \sigma(\theta_t^\top e_c) - 1$ and $g_i = \sigma(\theta_{n_i}^\top e_c)$
(each is "prediction minus label"). Then

- $\partial L / \partial \theta_t = g_t\, e_c$
- $\partial L / \partial \theta_{n_i} = g_i\, e_c$
- $\partial L / \partial e_c = g_t\, \theta_t + \sum_i g_i\, \theta_{n_i}$

The original word2vec code computes all $\theta$ updates using the *old* $e_c$,
accumulates $\partial L / \partial e_c$ in a buffer, and applies it to $e_c$ last. Do the same.
</details>

**Noise distribution.** Draw negatives from $P_n(w) \propto f(w)^{3/4}$, where $f$ is the
unigram count. The 3/4 power is a heuristic between uniform (too many rare words) and
unigram (too many "the").

**Subsampling.** Very frequent words ("the", "of") carry little information and dominate the
pairs. Discard each occurrence of word $w$ with probability $1 - \sqrt{t / \hat f(w)}$, where
$\hat f$ is the relative frequency and $t \approx 10^{-5}$ (Mikolov et al. 2013b; the released C
code uses a slightly different formula, and either is fine). Subsample once per epoch, before
forming windows. That widens the effective window too.

**Why no autograd here.** A pair update is about $(k+2)\cdot d$ multiply-adds, roughly a
thousand flops. Building and walking a graph for it would cost more than the arithmetic.
Your engine is built for large batched tensor ops, and this workload is billions of tiny
sparse updates. Hand-derived gradients in a tight loop are the right tool.

**Hogwild.** Run $P$ threads, each on its own slice of the corpus, all updating the shared
$e$ and $\theta$ without locks (Recht et al. 2011). Collisions are rare because updates are
sparse, and the occasional lost update is just noise. Caveat for C++: concurrent
non-atomic writes to the same `float` are a data race, which is **undefined behaviour** in
the C++ memory model, and ThreadSanitizer will flag it. The C word2vec does it anyway. A
conforming alternative is `std::atomic_ref<float>` with `memory_order_relaxed` loads and
stores (C++20), which costs nothing on x86 for plain loads/stores but may block
auto-vectorization. Pick one, measure it, and write your reasoning in `NOTES.md`.

**Learning rate.** Linear decay from $\alpha_0 = 0.025$ to $\alpha_0 \cdot 10^{-4}$ over all
training words, driven by a shared atomic progress counter.

### GloVe (for the stretch goal)

GloVe fits $\theta_i^\top e_j + b_i + b'_j \approx \log X_{ij}$ by weighted least squares over
nonzero co-occurrence counts $X_{ij}$, with weight $f(X_{ij}) = \min(1, (X_{ij}/x_{\max})^{0.75})$.
The weight means rare co-occurrences don't dominate and zero counts are skipped.

### Evaluating embeddings

- **Similarity:** cosine $\cos(u, v) = u^\top v / (\lVert u \rVert \lVert v \rVert)$. Normalize all vectors
  once; then cosine is a dot product, and nearest neighbours for one word is a
  matrix-vector product with $E^\top$.
- **Analogies (3CosAdd):** "$a$ is to $b$ as $c$ is to ?" → $\arg\max_{w \notin \{a,b,c\}} \cos(e_w, e_b - e_a + e_c)$.
  Build the query from the **unit-normalized** vectors, $q = \hat e_b - \hat e_a + \hat e_c$
  (the word2vec convention; raw vectors give different scores and sometimes different
  answers). Excluding the three query words is essential, because otherwise the answer is
  often $b$ or $c$.

### Debiasing (Bolukbasi et al. 2016, course version)

1. **Bias direction:** $g$ = the average of $e_{\text{woman}} - e_{\text{man}}$,
   $e_{\text{mother}} - e_{\text{father}}$, $e_{\text{girl}} - e_{\text{boy}}$, ... (the paper uses PCA
   of such differences). Compute it from the **raw** (unnormalized) vectors and don't
   normalize $g$; the formulas below divide by $\lVert g \rVert^2$.
2. **Neutralize** words that should be gender-neutral (e.g. occupations): remove their
   projection onto $g$, applied to the raw vector.
3. **Equalize** pairs that should differ only in gender ("actor"/"actress"): make them
   symmetric around the neutral subspace, so a neutral word is equidistant from both.

**Exercise.** Write the neutralize step as a formula. For equalize, read the course's
description and write formulas assuming unit-norm vectors.

<details><summary>Check your derivation</summary>

Neutralize: $e^{\text{bias}} = \dfrac{e \cdot g}{\lVert g \rVert^2} g$, $\quad e^{\text{debiased}} = e - e^{\text{bias}}$.

Equalize a pair $(w_1, w_2)$, all vectors unit-normalized first:

- $\mu = (e_{w_1} + e_{w_2})/2$, $\quad \mu_B = \dfrac{\mu \cdot g}{\lVert g \rVert^2} g$, $\quad \mu_\perp = \mu - \mu_B$
- $e_{w_i B} = \dfrac{e_{w_i} \cdot g}{\lVert g \rVert^2} g$ for $i = 1, 2$
- $e_{w_i B}^{\text{corr}} = \sqrt{\lvert 1 - \lVert \mu_\perp \rVert^2 \rvert}\; \dfrac{e_{w_i B} - \mu_B}{\lVert e_{w_i B} - \mu_B \rVert}$
- $e_{w_i} \leftarrow e_{w_i B}^{\text{corr}} + \mu_\perp$

(The course notebook writes the denominator as $\lVert (e_{w_i} - \mu_\perp) - \mu_B \rVert$,
which differs slightly when the two words' orthogonal parts differ. With the version above,
the results have exactly unit norm. Test both and note the difference.) Afterwards both
words share the same component orthogonal to $g$ and have equal and opposite components
along $g$.
</details>

### Sentiment classification and the course's "Emojify" idea

The course's Emojify-v1 averages the word vectors of a sentence and feeds the average to a
softmax. Emojify-v2 feeds the sequence of vectors to an LSTM. The averaging model ignores
word order ("not good" ≈ "good not"), and the LSTM can in principle model it. Both
start from embeddings trained elsewhere. That is **transfer learning**: the embeddings saw
17M words, while the classifier sees a few thousand labelled examples. You'll check whether
that holds when the labelled set is 25k reviews and the embedding corpus is a different
domain (Wikipedia vs movie reviews).

## The data

- **`data/text8/text8`**: a single line, about 100M characters, about 17M words of lowercase
  Wikipedia text (letters and spaces only, numbers spelled out). Read it with a streaming
  tokenizer: the "line" is 100 MB. Exactly 17,005,207 tokens; with `min_count = 5` the
  vocabulary has 71,290 words, covering about 98.3% of the tokens.
- **`data/text8/questions-words.txt`**: 19,544 analogy questions in 14 sections. Lines
  starting with `:` are section headers (e.g. `: capital-common-countries`, `: gram3-comparative`).
  Words are capitalized (`Athens Greece Baghdad Iraq`), so **lowercase them** to match text8.
  Questions with any word missing from your vocabulary are **skipped**. Report coverage
  (how many questions were answerable) next to accuracy, or the number means little. With
  the `min_count = 5` vocabulary, 17,827 questions (91.2%) are answerable.
- **`data/aclImdb/`**: `train/{pos,neg}/*.txt` and `test/{pos,neg}/*.txt`, 12,500 files each,
  one review per file. File names are `<id>_<rating>.txt`. There is also `train/unsup/` with
  50k unlabelled reviews (useful for in-domain word2vec). Reviews contain HTML line breaks
  `<br />`, and some contain non-ASCII bytes (UTF-8 accents); decide whether to keep them as
  opaque bytes or drop them. Hold out 5,000 training reviews (balanced, fixed seed) as
  **dev**, and touch `test/` only for final numbers.

## Step-by-step

### Step 1: Word vocabulary for text8 (`text`)

Write a streaming whitespace tokenizer and a `WordVocab` with counts, `min_count`
filtering, frequency-sorted ids (id 0 = most frequent), and an `<unk>` policy (for word2vec,
simply drop out-of-vocabulary tokens). Encode the corpus once as `std::vector<int32_t>` and
cache it in a binary file.

✅ **Checkpoint:** 17,005,207 tokens. Vocabulary 71,290 words at `min_count = 5`. The
top words are `the`, `of`, `and`, `one`, `in`... (numbers are spelled out in text8, so
`one` and `zero` rank high). A log–log plot of count vs rank (your `plot` log axes)
is roughly a straight line (Zipf's law). Reloading the cache is near-instant.

### Step 2: Subsampling and the noise table

Compute per-word keep probabilities with $t = 10^{-5}$ and print the expected fraction of
tokens kept. Build a sampler for $P_n \propto f^{3/4}$: either a large int table (the
word2vec way: $10^7$–$10^8$ entries, each word repeated in proportion to its probability)
or binary search on the CDF. Make it a function of your RNG so each thread can own one.

✅ **Checkpoint:** the most frequent words are kept only a small fraction of the time, and
rare words are always kept. A large share of all tokens is discarded; print the number. With
the paper's formula and $t = 10^{-5}$ only about 28% of text8's tokens survive (about 33% with
the C code's variant). Over
$10^6$ draws, the empirical frequency of the top 10 words matches $P_n$ within about 1%
relative error.

### Step 3: Single-threaded SGNS on a slice

Implement the inner loop for one (center, window) position. Sample an effective window
size uniformly in $[1, w]$ (as word2vec does, which weights nearer words more), then
for each target do the positive and $k$ negative updates. Initialize $e$ uniformly in
$[-0.5/d, 0.5/d]$ and $\theta$ with zeros. Before training, gradient-check the per-pair loss
$L$ in double against your hand gradients for a random $d = 8$ example.

```cpp
// one (context c, target t) pair with k negatives; returns the loss for logging
float sgns_pair(float* e_c, float* theta, int t, std::span<const int> negs,
                float lr, float* grad_e_c /* accumulated, applied by the caller */);
```

Train on the first 1M tokens with $d = 100$, $w = 5$, $k = 5$.

✅ **Checkpoint:** the gradient check agrees to about $10^{-8}$ relative error. The average
pair loss (log it every 100k pairs) falls from about $(k+1)\ln 2 \approx 4.2$ (all
$\sigma = 0.5$ at init, since $\theta = 0$) to well below. Even on 1M tokens, the neighbours of
a few frequent words (`king`, `france`, `three`) start to make sense.
Compare the loss, gradients and one word2vec-order update with `checks/08-02_sgns.txt`
(format: checks/README.md).

### Step 4: Hogwild with linear LR decay (optional)

On the core path, skip the threads but keep the linear LR decay: a single thread trains
text8 too, just several times slower (measure one epoch and decide).

Split the token stream into $P$ contiguous slices, one thread each, with a shared
`std::atomic<int64_t>` word counter driving the linear LR decay. Use per-thread RNGs with
distinct seeds. Report words/second.

✅ **Checkpoint:** a plot of throughput vs thread count for 1, 2, 4, 8 threads. Expect
near-linear scaling up to 4 and a smaller gain from hyperthreads. A full epoch over text8
should take somewhere between tens of seconds and a few minutes with 8 threads (measure; it
depends heavily on your inner loop and on whether it auto-vectorizes). Train 3–5 epochs.

### Step 5: Save, load, nearest neighbours (`text`)

Save vectors in the word2vec text format (`V d` header, then `word v1 ... vd` per line) so
that you can inspect them with any tool, plus a fast binary twin. Write
`nearest(word, k)` using pre-normalized vectors.

✅ **Checkpoint:** neighbours of `france` include other countries; `paris` neighbours
include other capitals or French cities; `three` neighbours are numbers; `computer`
neighbours are computing terms. Rare words have noisier neighbours. Note a few examples
in `NOTES.md`. Compare cosines and neighbours with `checks/08-02_cosine_analogy.txt`.

### Step 6: Analogies

Implement 3CosAdd with exclusion of the three query words. Restricting candidate answers to
the 30k most frequent words is common practice and speeds things up. Report accuracy per
section, overall, and separately for the semantic sections (the first five) and the syntactic
(`gram*`) ones.

✅ **Checkpoint:** `king − man + woman` returns `queen` or something close in the top 3.
For 100-d vectors trained on text8, overall accuracy is roughly 25–40% on the covered
questions, depending on epochs, window and subsampling. Capital–country questions usually
score well; some syntactic sections score poorly. If you are below 10%, suspect missing
exclusion, unnormalized vectors, or a bug in the $e_c$ update order. The 3CosAdd scores, with
and without exclusion, are in `checks/08-02_cosine_analogy.txt`.

### Step 7: 2-D map of word space (optional)

Pick about 60 words in clusters (countries, capitals, numbers, animals, verbs in different
tenses, gendered pairs). Run PCA with your `eig` from 03-03. Center the vectors, form the
$d \times d$ covariance, and take the top 2 eigenvectors (convert `Tensor` → `Matrix`). Plot
the projections with word labels using `plot` text.

✅ **Checkpoint:** clusters are visible, and pairs like (`man`, `woman`), (`king`, `queen`) show
roughly parallel offsets. PCA is a lossy 2-D view, so some structure will be squashed. Report
the variance explained by the two components.

### Step 8: Debiasing

Compute $g$ from about 10 gendered pairs. Print $\cos(e_w, g)$ for a list of names and
occupations (sorted), then neutralize the occupation words and equalize a few pairs
(`actor`/`actress`, `boy`/`girl`, `grandfather`/`grandmother`, `he`/`she`).

✅ **Checkpoint:** before neutralizing, some occupations have clearly nonzero projections
on $g$ in both signs (inspect which ones; don't assume). After neutralizing, every neutralized
word has $\lvert\cos(e_w, g)\rvert$ below about $10^{-5}$ in float (float rounding of a
100-d dot product sets that floor; in double it is near $10^{-15}$). After equalizing, the
pair's cosines with $g$ are equal and opposite, and any neutralized word is equidistant from both members. Discuss in
`NOTES.md` what this procedure does **not** fix (Gonen & Goldberg 2019 is a good read).
Compare $g$, neutralize and both equalize versions with `checks/08-02_debias.txt`.

### Step 9: IMDb loading and tokenization

Read all review files with `std::filesystem`. Tokenize: lowercase, replace `<br />` with a
space, split punctuation off as separate tokens or drop it (keep `!` and `?`; they are
informative), and split on whitespace. Optionally keep `n't` as its own token. Build a word
vocabulary on **train only**, capped at the 20k–30k most frequent words, plus `<pad>` = 0
and `<unk>` = 1. Cache the encoded dataset.

✅ **Checkpoint:** 25k train (20k after the dev split) / 25k test, balanced. Plot a
histogram of review lengths in tokens. With a tokenizer like the one above, the median is
about 175 tokens, the mean about 235, the 90th percentile about 460 and the longest review
about 2,500, so the tail is long. A fixed length of 200 covers only about 58% of reviews
fully, and 400 about 87%. Report the `<unk>` rate on dev (about 2% with a 30k vocabulary).

### Step 10: Bag-of-words logistic regression baseline

Features: binary presence (or log(1 + count)) of each vocabulary word, stored as a sparse
list of indices per review. Train logistic regression with L2 regularization using SGD or
Adam on sparse inputs (only touch the weights of words present). Tune the L2 strength on dev.

✅ **Checkpoint:** dev and test accuracy roughly 87–89% (binary presence features, 30k
vocabulary and a tuned L2 give about 89% dev and 88% test). This is a strong baseline, so
don't be surprised if your neural models struggle to beat it. Print the 20 most positive
and most negative weights. They should read like a sentiment lexicon.

### Step 11: Averaged word2vec → logistic regression

Represent each review as the mean of its text8 word vectors (skip words without a vector),
then train logistic regression on those $d$ features.

✅ **Checkpoint:** accuracy is noticeably below bag-of-words, roughly 75–85%. Report the
fraction of review tokens that have a text8 vector. Explain in `NOTES.md` why averaging
general-domain vectors loses to sparse in-domain features (word order, domain mismatch,
"not", and the dilution of a few strong sentiment words by many neutral ones).

### Step 12: Embedding → GRU/LSTM classifier

Model: `Embedding(V, d)` → GRU or LSTM (hidden 64–128) → pooled representation →
`Linear(H, 1)` → sigmoid, with BCE loss. Implement two pooling choices with **masks**:

- **last state:** take the hidden state at each sequence's true last token (gather by length),
  or left-pad so the last step is always real;
- **masked mean:** $\sum_t m_t a^{\langle t \rangle} / \sum_t m_t$ with $m_t \in \{0, 1\}$.

Initialize the embedding from your text8 vectors for words they cover (others random small),
and train with the embedding (a) frozen, (b) fine-tuned, (c) randomly initialized. Truncate
reviews to about 200 tokens (keep the **end**? the **start**? That's an experiment). Start
on a 5k-review subset to tune the pipeline, then scale up.

```cpp
Tensor sequence_mask(std::span<const int> lengths, int T);        // [T,B] of 0/1
Tensor masked_mean(const Tensor& seq /*[T,B,H]*/, const Tensor& mask /*[T,B]*/); // -> [B,H]
```

Sequences are time-major `[T, B, H]` as in 08-01 (docs/CONVENTIONS.md): `stack` the
per-step GRU outputs, and the mask is `[T, B]` too. `masked_mean` is a broadcast multiply by
the mask viewed as `[T, B, 1]`, a sum over axis 0 and a division by the lengths, all
existing 04-03 ops. 08-03's attention, which is batch-first, transposes the mask to `[B, T]`.

✅ **Checkpoint:** you can overfit 64 reviews to 100% train accuracy. On the full set,
expect roughly 85–88% dev accuracy with patience (several epochs). Each epoch with
$T = 200$, $H = 64$–$128$ is CPU-heavy; measure and expect minutes to tens of minutes. A
frozen embedding should train faster but plateau lower than fine-tuned. If accuracy is
stuck at 50%, check that the loss decreases on the tiny-overfit test and that padding isn't
leaking into the pooled state.

### Step 13: Promote to `core/`

Promote to `core/`: `text` (`WordVocab` with counts and `min_count`, word tokenizer
helpers, word-vector save/load, cosine k-NN), `rnn` (`sequence_mask`, `masked_mean`,
last-state gather, `Embedding::from_pretrained(matrix, freeze)`). Keep the word2vec trainer
and the debiasing code in the project. They are applications, not library code.

✅ **Checkpoint:** tests for masked pooling (padding never changes the result: append
padding and compare), for gather-by-length, and for vector I/O round-trips.

## Experiments

1. **word2vec hyperparameters:** window 2 vs 5 vs 10 and $k$ = 2 vs 5 vs 15. How do the
   semantic and syntactic analogy accuracies move? (A common finding: smaller windows favour
   syntactic similarity, larger ones topical similarity. Check whether you see it.)
2. **Subsampling on/off:** effect on training speed and on analogy accuracy.
3. **Input vs output vectors:** evaluate analogies with $e$, with $\theta$, and with $e + \theta$.
4. **Hogwild vs atomic_ref** (needs Step 4): throughput and final accuracy. Is the race visible in the results?
5. **Transfer learning curve:** train the GRU classifier on 1k, 5k and 20k labelled reviews with
   (a) random and (b) text8-initialized embeddings. Where does pretraining help most?
6. **Truncation side:** keep the first 200 tokens vs the last 200. Reviews often end with a
   verdict.
7. **Error analysis (06-01 style):** read 50 misclassified dev reviews from your best model
   and tag them (sarcasm, mixed review, negation, plot summary, other). Put the tag counts in
   a table.

## Common pitfalls

- **Analogy evaluation without excluding the query words:** accuracy collapses.
- **Not lowercasing `questions-words.txt`:** coverage drops to almost nothing.
- **Normalizing vectors before training finishes,** or saving normalized vectors and then
  fine-tuning them. Keep raw vectors for training and a normalized copy for evaluation.
- **Updating $e_c$ before computing the $\theta$ gradients** for the same pair: subtle
  degradation.
- **Shared RNG across threads:** a data race in the generator itself, plus correlated samples.
- **Tokenizing test data with a vocabulary built on train + test:** leakage.
- **Mean pooling over padding:** the "average" includes `<pad>` vectors and changes with the
  padding length.
- **Dense Adam on a 30k × 100 embedding every step:** correct but wasteful. Either accept it
  (measure it), or apply updates only to the rows that appeared in the batch (sparse/lazy
  Adam). Write down which one you chose.
- **Treating dev results as test results:** you tuned on dev, so report test once at the end.

## Stretch goals

- **In-domain embeddings:** train word2vec on IMDb `train/` + `train/unsup/` (about 75k reviews,
  about 17.7M tokens, similar in size to text8) and redo Steps 11–12. Does domain beat generality?
- **GloVe on text8:** build the sparse co-occurrence matrix (window 10, $1/\text{distance}$
  weighting), then train with AdaGrad on the weighted least-squares objective. Compare
  analogy accuracy with SGNS at equal dimension.
- **3CosMul** (Levy & Goldberg 2014) for analogies; compare it with 3CosAdd.
- **Bidirectional GRU** classifier using your 08-01 `Bidirectional` wrapper.
- **t-SNE** from scratch for the 2-D map (it's a nice gradient-descent exercise) and a
  comparison with PCA.

## Done when

- [ ] text8 vocabulary, subsampling and noise table are implemented and tested.
- [ ] The SGNS gradient is derived, gradient-checked and trained with LR decay (Hogwild threads optional).
- [ ] Nearest neighbours and analogy accuracy (with coverage) are in `NOTES.md` (plus the
      PCA plot if you did Step 7).
- [ ] Debiasing: projections before and after neutralize/equalize are reported.
- [ ] IMDb: BoW baseline, averaged-vector model and GRU/LSTM model all reported on dev,
      then once on test.
- [ ] Frozen vs fine-tuned vs random embeddings are compared.
- [ ] Masking utilities are promoted to `core/` with tests; experiments are answered.

## Self-check quiz

**Before you start**

1. What are $\frac{d}{dx}\log\sigma(x)$ and $\frac{d}{dx}\log\sigma(-x)$?
   <details><summary>Answer</summary>

   $1 - \sigma(x)$ and $-\sigma(x)$. Together they give the "prediction minus label" form of
   the SGNS gradients.
   </details>
2. If every row of a matrix $E$ is normalized to unit length, how do you get the cosine
   similarity of one word with all words at once?
   <details><summary>Answer</summary>

   One matrix-vector product $E\,\hat u$ with the normalized query $\hat u$: cosine reduces to
   a dot product once both sides have unit norm.
   </details>
3. After PCA on centred data with eigenvalues $\lambda_1 \ge \lambda_2 \ge \dots$ (your 03-03
   `eig`), what fraction of the variance do the first two components explain?
   <details><summary>Answer</summary>

   $(\lambda_1 + \lambda_2) / \sum_i \lambda_i$. Eigenvalues of the covariance are the
   variances along the eigenvectors.
   </details>

**After you finish**

1. Estimate the work in one SGNS epoch on text8: about 28% of 17M tokens survive
   subsampling, the effective window is uniform in $[1, 5]$ per side, $k = 5$, $d = 100$.
   <details><summary>Answer</summary>

   About $4.8\text{M}$ centres $\times$ 6 targets on average (3 per side) $\approx 29\text{M}$
   pairs, each with $k + 1 = 6$ dot products and updates of length 100: roughly
   $29\text{M} \cdot 6 \cdot 100 \cdot 6 \approx 10^{11}$ flops. That's seconds to minutes
   depending on threads and vectorization, which is why no GPU is needed.
   </details>
2. Why is $\theta$ initialized to zero but $e$ randomly? What happens if both start at zero?
   <details><summary>Answer</summary>

   With both at zero, $\partial L/\partial \theta = g\, e_c = 0$ and
   $\partial L/\partial e_c = \sum g\, \theta = 0$, so nothing ever moves. Random $e$ gives
   $\theta$ a nonzero first gradient, and $e$ starts moving one step later.
   </details>
3. Predict your analogy accuracy if you forget to exclude the three query words.
   <details><summary>Answer</summary>

   It collapses towards zero: $e_b - e_a + e_c$ is usually closest to $e_b$ or $e_c$ itself,
   so the "answer" is one of the inputs.
   </details>
4. Why does averaging general-domain word vectors lose to bag-of-words logistic regression
   on IMDb?
   <details><summary>Answer</summary>

   The average dilutes a few decisive words ("awful", "7/10") among hundreds of neutral ones,
   ignores word order and negation, and uses vectors trained on Wikipedia, where sentiment
   words are not what drives similarity. BoW gives each word its own learned weight.
   </details>
5. After neutralizing `doctor`, is it equidistant from `he` and `she`? What else is needed?
   <details><summary>Answer</summary>

   Not necessarily: `he` and `she` may still differ in their components orthogonal to $g$.
   Equalizing the pair gives them the same orthogonal part and opposite $g$ parts, and only
   then is every neutralized word equidistant from both.
   </details>
6. Predict what happens to a review's mean-pooled representation if you forget the mask and
   the batch's longest review grows from 200 to 400 tokens.
   <details><summary>Answer</summary>

   Shorter reviews get more padding steps averaged in, so their pooled vector drifts towards
   the "padding" state. The same review gets a different prediction depending on what it
   was batched with.
   </details>
7. With 1k labelled reviews, do you expect text8-initialized embeddings to help more or less
   than with 20k? Why?
   <details><summary>Answer</summary>

   More. With little labelled data, the classifier can't learn good vectors for most of the
   vocabulary from scratch, so the transferred ones matter. With 20k reviews, in-domain
   training catches up and the gap shrinks, as transfer-learning curves usually show.
   </details>

## Further reading

- Deep Learning Specialization, Course 5, Week 2: Natural Language Processing & Word
  Embeddings (including the "Operations on word vectors – Debiasing" and "Emojify"
  assignments).
- Mikolov, Chen, Corrado & Dean (2013a), *Efficient Estimation of Word Representations in
  Vector Space*.
- Mikolov, Sutskever, Chen, Corrado & Dean (2013b), *Distributed Representations of Words and
  Phrases and their Compositionality* (negative sampling, subsampling).
- Goldberg & Levy (2014), *word2vec Explained: Deriving Mikolov et al.'s Negative-Sampling
  Word-Embedding Method*.
- Levy & Goldberg (2014), *Neural Word Embedding as Implicit Matrix Factorization*, and
  *Linguistic Regularities in Sparse and Explicit Word Representations* (3CosMul).
- Levy, Goldberg & Dagan (2015), *Improving Distributional Similarity with Lessons Learned
  from Word Embeddings*.
- Pennington, Socher & Manning (2014), *GloVe: Global Vectors for Word Representation*.
- Recht, Re, Wright & Niu (2011), *Hogwild!: A Lock-Free Approach to Parallelizing Stochastic
  Gradient Descent*.
- Bolukbasi, Chang, Zou, Saligrama & Kalai (2016), *Man is to Computer Programmer as Woman is
  to Homemaker? Debiasing Word Embeddings*.
- Gonen & Goldberg (2019), *Lipstick on a Pig: Debiasing Methods Cover up Systematic Gender
  Biases in Word Embeddings But do not Remove Them*.
- Maas et al. (2011), *Learning Word Vectors for Sentiment Analysis* (the IMDb dataset).
- Jurafsky & Martin, *Speech and Language Processing*, the chapter on vector semantics and
  embeddings.
