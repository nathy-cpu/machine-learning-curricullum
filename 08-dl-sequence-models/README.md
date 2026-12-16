# DL 5 – Sequence Models

The last course of the Deep Learning Specialization is about data that comes in order:
characters, words, audio frames, dates. You add recurrence, embeddings, attention and finally
the Transformer to the engine you built in 04–07, and you train all of it from scratch on
your CPU.

## Syllabus modules covered

From the specialization syllabus, Course 5 "Sequence Models":

1. **Recurrent neural networks**: RNNs, backpropagation through time, language models and
   sampling, vanishing gradients, GRUs and LSTMs, deep and bidirectional RNNs.
2. **Natural language processing and word embeddings**: word representations, word2vec and
   negative sampling, GloVe, analogies, sentiment classification, debiasing embeddings.
3. **Sequence models and the attention mechanism**: sequence-to-sequence models, beam search
   and its error analysis, BLEU, attention, speech recognition and trigger-word detection.
4. **Transformer networks**: self-attention, multi-head attention, positional encodings,
   the encoder–decoder Transformer.

Course 5 has four modules but this folder has **five projects**. Module 3 is split in two:
seq2seq with attention (08-03) needs text machinery (vocabularies, decoders, beam search,
BLEU), while trigger-word detection (08-04) needs a signal-processing stack (WAV parsing,
FFT, spectrograms, 1-D convolution). Each deserves its own project.

## Projects

| # | Project | Syllabus modules | Added to `core/` | Estimated time |
| --- | --- | --- | --- | --- |
| 08-01 | [Character-level language models: RNN, GRU, LSTM](01-character-language-models-rnn-gru-lstm/README.md) | 1 | `text` (char vocab, encoding, temperature sampling), `rnn` (`Embedding`, `RNNCell`, `GRUCell`, `LSTMCell`, unrolling, stacking, length-aware `Bidirectional`), `Linear` on `[..., in]`, `optim` clip-by-value | 2 weeks |
| 08-02 | [Word embeddings & sentiment](02-word-embeddings-and-sentiment/README.md) | 2 | `text` (word tokenizer, counted vocab, word-vector I/O, cosine k-NN), `rnn` (padding masks, masked pooling, frozen/pretrained `Embedding`) | 2 weeks |
| 08-03 | [Seq2seq with attention: date translation](03-seq2seq-attention-date-translation/README.md) | 3 | `attention` (additive attention), `text` (beam search, BLEU), `plot` (labelled attention heatmaps) | 2 weeks |
| 08-04 | [Trigger word detection](04-trigger-word-detection/README.md) | 3 | `audio` (WAV I/O, FFT, STFT, log-mel, mixing), `conv` (`Conv1d`), `nn` (positive-weighted BCE), `rnn` (streaming step API) | 2 weeks |
| 08-05 | [Transformers from scratch](05-transformers-from-scratch/README.md) | 4 | `attention` (scaled dot-product, masks, `MultiHeadAttention`, `LayerNorm`, positional encodings, encoder/decoder blocks), `text` (top-k sampling; BPE stretch) | 2–3 weeks |

Do them in order. 08-03 reuses the bidirectional wrapper from 08-01, 08-04 reuses the GRU,
and 08-05 reuses the Shakespeare pipeline from 08-01 and the date generator from 08-03.

## Core path and fast track

Steps marked **(optional)** in the guides are not needed by later projects; everything else
is the core path. Within this course, 08-03 needs 08-01's `Bidirectional` and `Stacked`,
08-04 needs the GRU, and 08-05 needs the Shakespeare pipeline, the LSTM baseline (08-01
Steps 8–11), the date generator, `beam_search` and the labelled heatmap (08-03 Steps 1, 7
and 8). Outside this course, nothing depends on 08 except optional stretch goals in 09-02.

| Project | Core path | Optional | Core / full |
| --- | --- | --- | --- |
| 08-01 | Steps 1–11, 13–14 | Step 12 (vanishing-gradient plot) | ~31 h / ~35 h |
| 08-02 | Steps 1–3, 5–6, 8–13 | Step 4 (Hogwild threads; keep the LR decay), Step 7 (PCA map) | ~30 h / ~35 h |
| 08-03 | Steps 1–10, 12 | Step 11 (numbers ↔ words, bottleneck plot) | ~28 h / ~35 h |
| 08-04 | Steps 1–10, 12 | Step 11 (chime finale); log-mel in Step 3 | ~30 h / ~33 h |
| 08-05 | Steps 1–10, 12–14 | Step 11 (post-LN vs pre-LN grid) | ~40 h / ~45 h |

Compute-saving notes for the fast track:

- **08-01:** train names models first (minutes). For Step 11, use $H pprox 128$-ish models
  and 2,000–3,000 steps per cell type; keep the best LSTM checkpoint for 08-05.
- **08-02:** train word2vec for 2–3 epochs. Tune the IMDb GRU on a 5k-review subset, and
  use $T = 200$ for the final full run.
- **08-03:** 20k training dates are usually enough; the attention model converges quickly.
- **08-04:** cache 40-band log-mel features (6× smaller than 257 bins), start from about
  2,000 synthesized train clips, and scale up only once the event metrics move.
- **08-05:** measure the step time first (Step 8). If it's above 1 s, use context 64 or
  $d = 96$ for the GPT and say so when comparing with the LSTM. The date Transformer is
  small and fast.

## What you will have built by the end

- A character-level language model that writes fake names and fake Shakespeare, in three
  recurrent flavours plus a small GPT, all trained by you.
- word2vec embeddings trained on 17M words of Wikipedia with a multithreaded,
  hand-differentiated trainer, plus analogy tests, a 2-D map of word space and a debiasing tool.
- A sentiment classifier for movie reviews, with honest baselines.
- An attention-based translator with beam search, BLEU, and attention heatmaps you can read.
- An audio pipeline (WAV, FFT, spectrograms) and a wake-word detector that marks "marvin" in
  10-second clips with a chime.
- An encoder–decoder Transformer and a decoder-only GPT. At that point `core/` is a small
  PyTorch-like framework that you wrote line by line.

## Prerequisites

- All of 04 and 05 (tensor, autograd, `nn`, `gradcheck`, `init`, `optim`, `data`, `serialize`).
- 06-01 (`plot` heatmaps, `eval` tools), 07-01 (`conv` / im2col), 03-03 (`eig` for PCA).
- Comfort with the chain rule through time. 08-01 makes you do backpropagation through time
  by hand once before you let autograd do it.

## Course-specific notes: living with a CPU

Sequence models are the most expensive thing in this curriculum relative to model size,
because recurrence is sequential and creates many small ops. These habits keep it tractable:

- **Measure first.** Before every long run, time 20 training steps and multiply. Write the
  estimate in `NOTES.md`, then compare it with reality.
- **Small models, short sequences.** Hidden sizes 64–256, truncated BPTT of 64–128 steps,
  `d_model` ≤ 128. The guides give sizes that fit; scale up only after everything works.
- **Overfit a tiny batch first.** Every model in this course should drive training loss
  near zero on 1–8 examples within a few hundred steps. If it can't, there is a bug.
- **Fuse the gate matmuls.** One `[x, a] · W` matmul producing all 3 (GRU) or 4 (LSTM) gate
  pre-activations is much faster than separate matmuls per gate. Autograd overhead per op
  matters at these sizes.
- **Cache features.** Spectrograms (08-04) and tokenized datasets (08-02) should be
  computed once and stored in a simple binary file next to the project's `out/` folder.
- **Checkpoint everything.** Save model and optimizer state every few minutes with your
  `serialize` module (05-03) so an overnight run survives a crash or a closed laptop lid.
- **Overnight runs are fine** for the final comparisons (08-01 Step 11, 08-05 Steps 9–10).
  Plug in the charger, and run `Release` builds with `-O3 -march=native`.
- **Use your threads.** Your `gemm` thread pool (04-01) parallelizes big matmuls. The
  word2vec trainer (08-02) uses Hogwild threads directly. Don't oversubscribe: one pool,
  at most 8 threads.
