# 08-04: Trigger Word Detection

> You build a tiny "Hey Siri" for the word **"marvin"**. First you write the signal-processing
> stack: a WAV parser, an FFT checked against a naive DFT, and spectrograms. Then you
> synthesize thousands of 10-second training clips by mixing spoken words into background
> noise, train a Conv1d + GRU network that fires right after the trigger word, and evaluate it
> the way keyword spotters are evaluated: recall vs false alarms per hour. The finale writes
> WAV files with a chime wherever your model heard "marvin".

**Syllabus coverage:** Course 5, module 3 (speech recognition, audio data and spectrograms,
trigger-word detection) · **Prerequisites:** 08-01 (`GRUCell`, `rnn`), 07-01 (`conv`,
im2col, `BatchNorm2d`), 05-03 (`BatchNorm1d`), 06-01 (heatmaps, `metrics` curves) · **Dataset:**
`data/speech_commands/` (Speech Commands v0.02) · **New in core/:** `audio` (WAV read/write,
radix-2 FFT, STFT, log-mel, mixing & gain), `conv` (`Conv1d`), `nn` (positive-weighted BCE),
`rnn` (single-step streaming API) · **Estimated time:** 2 weeks ·
**Core path:** ~30 h (all steps except 11); full: ~33 h

## What you will learn

- How audio is stored (PCM samples, sample rate, RIFF containers) and why models consume
  **spectrograms** instead of raw samples.
- The discrete Fourier transform, the Cooley–Tukey FFT, windowing, and the short-time
  Fourier transform (STFT). Optionally the mel scale.
- **Data synthesis** as a strategy for building a labelled dataset when you have none,
  which is a theme from Course 3 (06-02) applied for real.
- A **sequence-labelling** architecture: Conv1d front end (downsampling in time) + GRU +
  per-timestep sigmoid.
- **Class imbalance** in per-timestep labels, and why per-frame accuracy is a misleading
  metric.
- **Event-level evaluation:** recall, false alarms per hour, the threshold trade-off.
- Why a streaming detector must be **unidirectional**.

## Background

### From waves to spectrograms

A microphone signal is sampled at $f_s$ = 16,000 samples/s here, as 16-bit signed integers.
One second is 16,000 numbers, too many and too redundant to feed a model directly. Speech is
better described by *which frequencies are present when*. The **DFT** of a length-$N$ frame
$x_n$ is

$$X_k = \sum_{n=0}^{N-1} x_n\, e^{-2\pi i kn/N}, \qquad k = 0, \dots, N-1,$$

and for real input only $k = 0 \dots N/2$ are unique (bin $k$ ↔ frequency $k f_s / N$).
Computing it directly is $O(N^2)$. The radix-2 **Cooley–Tukey FFT** splits even- and
odd-indexed samples recursively:

$$X_k = E_k + e^{-2\pi i k/N} O_k, \qquad X_{k+N/2} = E_k - e^{-2\pi i k/N} O_k,$$

giving $O(N \log N)$. The iterative version first permutes the input into **bit-reversed
order**, then runs $\log_2 N$ stages of butterflies in place.

**Exercise.** Derive the butterfly above from the definition by splitting the sum into
even and odd $n$, and show why $E$ and $O$ (both length $N/2$) are periodic with period
$N/2$.

<details><summary>Check your derivation</summary>

$X_k = \sum_{m} x_{2m} e^{-2\pi i k (2m)/N} + \sum_m x_{2m+1} e^{-2\pi i k(2m+1)/N} = E_k + W_N^k O_k$
with $W_N = e^{-2\pi i/N}$, $E_k = \sum_m x_{2m} e^{-2\pi i km/(N/2)}$, and similarly for $O_k$.
Since $e^{-2\pi i (k + N/2) m/(N/2)} = e^{-2\pi i km/(N/2)}$, $E$ and $O$ repeat with period
$N/2$, and $W_N^{k+N/2} = -W_N^k$, which gives the minus sign in the second half.
</details>

The **STFT** slides a window along the signal: frames of 25 ms (400 samples), a hop of
10 ms (160 samples), each frame multiplied by a **Hann window**
$w_n = 0.5 - 0.5\cos(2\pi n / (L-1))$ (to reduce spectral leakage from the frame edges),
zero-padded **at the end** to $n_{\text{fft}} = 512$, and FFT'd (no normalization). You keep
$512/2 + 1 = 257$ bins of **log power** $\ln(|X_k|^2 + \varepsilon)$ with the natural log and
$\varepsilon = 10^{-10}$. The signal itself is not padded: frame $f$ covers samples
$160f \dots 160f + 399$. The result is a 2-D image: time × frequency.

**Log-mel (optional, recommended).** Human pitch perception is roughly logarithmic above about
1 kHz. The mel scale $m = 2595 \log_{10}(1 + f/700)$ spaces 40 triangular filters evenly in mel
between 0 and 8 kHz: 42 edge frequencies equally spaced in mel, and filter $m$ is a
continuous triangle (HTK style) rising from edge $m$ to a **peak of 1** at edge $m+1$ and
falling to 0 at edge $m+2$, evaluated at the bin frequencies $31.25k$ Hz (no area
normalization). Applying them to the power spectrum and taking $\ln(\cdot + 10^{-10})$ gives
40 features per frame instead of 257: about 6× less input and smaller caches. Course 5 uses a plain spectrogram; try both.

### The trigger-word model (course architecture, scaled down)

Input: a 10 s clip → about 1000 frames × $F$ features ($F$ = 257 or 40).

- **Conv1d** (kernel 15, stride 4, 64–128 filters) over time, treating the $F$ features as
  input channels. It extracts local patterns and **downsamples** time by 4, so the GRUs run
  about 4× fewer steps.
- BatchNorm → ReLU → Dropout.
- **GRU** (64–128 units, unidirectional) → Dropout → BatchNorm.
- **GRU** (64–128 units) → Dropout → BatchNorm.
- **Per-timestep** `Linear(H, 1)` → sigmoid: the probability that the trigger word *just
  ended* at that output step.

With $T_x$ input frames, the output length is $T_y = \lfloor (T_x - 15)/4 \rfloor + 1$.
Consecutive output steps are 4 frames × 10 ms = 40 ms apart. A 10 s clip gives 998 frames
(Step 3) and $T_y = \lfloor 983/4 \rfloor + 1 = 246$ output steps.

**Labels.** The course sets $y = 1$ for 50 output steps immediately after each positive word
ends. Its model has 1375 output steps per 10 s, so 50 steps ≈ 0.36 s. **At your resolution
(≈ 246 steps per 10 s, 40 ms each) the same duration is about 9–10 steps.** Use about 10.
Copying "50" literally would label 2 seconds after every "marvin".

**Imbalance.** With 0–4 positives per clip and about 10 positive steps each, only a few
percent of the labels are 1. A model that always outputs 0 gets above 95% frame accuracy.
Use **weighted BCE**: $L = -\frac{1}{T_y}\sum_t \big[w_+\, y_t \log \hat y_t + (1 - y_t)\log(1 - \hat y_t)\big]$
with $w_+$ around the negative/positive ratio (tune it), and evaluate at the **event** level.
Compute it from the logits, like every BCE in this curriculum (docs/CONVENTIONS.md):
$\log \hat y = -\operatorname{softplus}(-z)$, $\log(1 - \hat y) = -\operatorname{softplus}(z)$.

**Why unidirectional?** A bidirectional GRU would need the future of the audio to decide
about the present. A wake-word detector must decide within a fraction of a second, so it
can only look backwards. The Conv1d's 15-frame kernel adds about 150 ms of look-ahead
within its window, which is acceptable latency.

## The data

`data/speech_commands/` (Speech Commands v0.02, from the download in data/README.md):

- `<word>/<speaker>_nohash_<n>.wav`: about 105k one-second clips of 35 words. `marvin/` has
  2,100 clips (`sheila/` 2,022). The speaker id is the hash before `_nohash_`.
- `validation_list.txt`, `testing_list.txt`: relative paths of clips in the dev and test
  splits. Everything not listed is train. **Use these lists**: they keep each speaker in
  exactly one split, so your test set measures generalization to new voices.
- `_background_noise_/`: six longer WAVs plus a README: `doing_the_dishes.wav` (95 s),
  `dude_miaowing.wav` (62 s), `exercise_bike.wav` (61 s), `running_tap.wav` (61 s),
  `pink_noise.wav` and `white_noise.wav` (60 s each), about 6.7 minutes in total. **There
  are few of them**, so split each file **by time** (e.g. first 60% for train, next 20% dev,
  last 20% test). Otherwise test backgrounds are the same audio as training backgrounds.
  Mind the arithmetic: a 15% slice of a 60 s file is 9 s, shorter than one 10 s clip. Even
  at 20%, dev and test have only 12–19 s per file (about 80 s per split), so build each
  10 s background by concatenating random sub-segments of the split's pieces (with a short
  crossfade) instead of cutting one contiguous 10 s segment.
- Format: RIFF/WAVE, PCM, 16-bit, 16 kHz, mono. **Validate this** rather than assume it.
  Some clips are shorter than one second, and chunks besides the format and `data` chunks
  may appear: most background files carry a `LIST` chunk and an ID3-tag chunk (id `id3`
  plus a space) *after* `data`.
- Positives: `marvin`. Negatives: clips of all other words (`sheila` is the other
  name-like word). Words that share sounds with "marvin" make harder negatives. Instead of
  guessing which ones they are, find them from your false alarms in Experiment 5.
- The synthesized clip *mixture* is what you train on. The background and word clips are
  just ingredients.

## Step-by-step

### Step 1: WAV reader and writer (`audio`)

Parse RIFF: check `RIFF`/`WAVE` magic, then walk chunks (4-byte id, 4-byte little-endian
size, payload, **pad byte if the size is odd**). Read the format chunk (id "fmt" plus a trailing space: audio format 1 = PCM,
channels, sample rate, bits per sample) and `data`, and skip unknown chunks. Convert
int16 → float as $s / 32768$, in $[-1, 1)$. The writer emits a minimal 44-byte header + data
and converts back with $s = \operatorname{round}(x \cdot 32768)$ (round half away from zero),
clamped to $[-32768, 32767]$, so read → write is bit-exact.

```cpp
struct Audio { int sample_rate = 16000; std::vector<float> samples; };  // mono
Audio read_wav(const std::filesystem::path& p);   // throws with a clear message
void write_wav(const std::filesystem::path& p, const Audio& a);
```

✅ **Checkpoint:** read → write → read is bit-exact on 20 random clips. Your reader rejects
a truncated file, a wrong magic, a stereo file and an 8-bit file with distinct error
messages (craft them by editing bytes in a test). Play a written clip with `aplay` and listen.
Compare with `checks/08-04_wav.txt` (including an odd-sized `LIST` chunk; format:
checks/README.md).

### Step 2: FFT, tested against a naive DFT

Implement an iterative in-place radix-2 FFT on `std::vector<std::complex<float>>` (or
`double` for tests): bit-reversal permutation, then butterflies with precomputed twiddles.
Also write a naive $O(N^2)$ DFT for testing only.

✅ **Checkpoint:** for random inputs of size 8, 64, 512 and 4096, the FFT matches the naive
DFT to about $10^{-4}$ relative error in float (about $10^{-12}$ in double). Parseval holds:
$\sum |x|^2 = \frac{1}{N}\sum |X|^2$. A pure sine at bin frequency $k$ produces peaks only at
bins $k$ and $N - k$. At $N = 4096$ the FFT is hundreds of times faster than the naive DFT
($N / \log_2 N \approx 340$ before constant factors; time both). Compare with
`checks/08-04_fft.txt`.

### Step 3: STFT and spectrograms

Write `stft(samples, win=400, hop=160, n_fft=512) -> [frames, 257]` with a Hann window and log
power, plus optional `mel_filterbank(40, 512, 16000)` → `[frames, 40]`. Use no signal
padding (as in the Background): a 10 s clip (160,000 samples) gives
$1 + \lfloor(160000 - 400)/160\rfloor = 998$ frames. If you choose another convention (e.g.
centred frames), keep it fixed and redo the $T_y$ arithmetic.
Render spectrograms as heatmaps (time on x, frequency on y with low frequencies at the
bottom).

✅ **Checkpoint:** a synthetic chirp (frequency rising linearly) shows a straight rising
line. A 1 kHz tone shows a horizontal line at bin $1000 \cdot 512 / 16000 = 32$. A spectrogram
grid of "marvin" vs "yes" vs "no" (3 speakers each) shows visible formant patterns, and the
same word looks similar across speakers. Save the grid to `out/`. Compare with
`checks/08-04_stft.txt` (2000 samples → 11 frames) and, for the filterbank,
`checks/08-04_mel.txt`.

### Step 4: Inventory and speaker-disjoint splits

Load the file lists, assign every `marvin` and negative clip to train/dev/test from
`validation_list.txt`/`testing_list.txt`, and split each background file by time. Preload
the clips you'll use into memory: about 2k positives and e.g. 10–20k negatives at 1 s × 16k
× 4 bytes is a few hundred MB at most.

✅ **Checkpoint:** a test asserts that no speaker id appears in two splits. Print counts per
split. Positives are roughly 80/10/10. Print the total background seconds per split
(about 240 / 80 / 80 s with a 60/20/20 split of the 399 s).

### Step 5: Clip synthesizer

Generate a 10 s example:

1. Build a 10 s background from the right split (a random segment of a train piece, or
   concatenated sub-segments for dev/test; see The data), and scale it by a random gain
   (e.g. −30 to −10 dB relative to the words).
2. Insert 0–4 positives and 0–4 negatives at random **non-overlapping** positions (rejection
   sampling on intervals). Trim leading/trailing silence from word clips using a simple
   energy threshold, so "where the word ends" is accurate. Apply a random gain to each word.
3. Mix by addition, and rescale if the peak exceeds 1.
4. Labels: $y_t = 1$ for 10 output steps starting at the output step that contains each
   positive's end time: frame $= \lfloor \text{end} / 160 \rfloor$, step
   $= \lfloor \text{frame} / 4 \rfloor = \lfloor \text{end} / 640 \rfloor$, cut at $T_y = 246$.
   (The course notebook maps proportionally, step $= \lfloor \text{end} \cdot T_y / N \rfloor$,
   and starts at step + 1; near the end of a clip the two differ by up to about 4 steps.)

✅ **Checkpoint:** write 5 synthesized clips to WAV and listen: words are audible over the
background, and none overlap. Plot each spectrogram with the label sequence drawn as a strip
underneath. The strips light up right after each "marvin". A unit test checks that the
label positions match the inserted end times within one output step. Compare frame counts,
$T_y$ and label vectors with `checks/08-04_labels.txt`.

### Step 6: Features: cache or generate on the fly

Synthesis + STFT for one clip is cheap. Measure it: it should take milliseconds. Two options:

- **Cache:** synthesize a fixed set (e.g. 4,000 train, 500 dev clips), compute features, and
  write one binary file. At 1000 × 40 floats per clip (log-mel), 4,000 clips is about 640 MB.
  With 257 bins it is about 4 GB, so prefer log-mel or fewer clips if you cache.
- **On the fly:** a background thread generates fresh clips while the model trains, which gives
  effectively unlimited data.

Do the cache first (reproducible), then try on-the-fly as an experiment. Compute per-feature
mean/std normalization on **train** features and apply it everywhere.

✅ **Checkpoint:** the cached file reloads and its features match recomputation exactly. Dev
clips are fixed (same seed, cached), so dev numbers are comparable across runs.

### Step 7: `Conv1d` (`conv`)

Add `Conv1d(in_ch, out_ch, kernel, stride)` on `[B, C, T]` tensors, either with a 1-D im2col
(column matrix `[C·K, T_out]`) + your `gemm`, or by viewing the input as `[B, C, 1, T]` and
calling your `Conv2d` with a $1 \times K$ kernel. Weights are `[C_out, C_in, K]`
(docs/CONVENTIONS.md). Use 04-03's `permute` (`[B, C, T] → [T, B, C]`) for the hand-off to
the GRU, which consumes time-major sequences (08-01). For BatchNorm on sequences, normalize each
channel over batch *and* time: 07-01's `BatchNorm2d` on the `[B, C, 1, T]` view does exactly
that, or use 05-03's `BatchNorm1d` on a `[T·B, C]` reshape.

✅ **Checkpoint:** `gradcheck` passes for `Conv1d` with stride 4 and an input length that is
not a multiple of the stride. Output length matches $\lfloor (T - K)/S \rfloor + 1$. A
`Conv1d` and the equivalent hand-written loop agree.

### Step 8: Assemble the model and overfit

Build the model from the Background section with 64–128 filters and 64–128 GRU units,
running your 08-01 GRU over the time-major `[Ty, B, C]` sequence. Add the per-timestep head:
04-03's `Linear` on `[..., in]` applied to the stacked `[Ty, B, H]` outputs gives logits
`[Ty, B, 1]`; reshape them to `[Ty, B]`, the layout your label tensor should use too.

**Positive-weighted BCE (`nn`).** Write it as a loss op next to your BCE-from-logits (06-03
already added a masked variant):
$\ell = w_+\, y\, \operatorname{softplus}(-z) + (1 - y)\, \operatorname{softplus}(z)$,
averaged over all $T_y \cdot B$ steps. Its gradient w.r.t. $z$ is
$\big(w_+ y (\sigma(z) - 1) + (1 - y)\sigma(z)\big)/(T_y B)$, which reduces to $(\sigma(z) - y)/(T_y B)$
at $w_+ = 1$. Gradcheck it with mixed labels and $w_+ \in \{1, 5\}$, and test large $|z|$
(±50) for overflow. Then use it for training.

✅ **Checkpoint:** the weighted-BCE gradcheck passes and $w_+ = 1$ matches plain BCE. The
parameter count is printed (on the order of $10^5$). Initial loss is consistent with
$\hat y \approx 0.5$: about $\ln 2 \cdot (w_+ \pi + 1 - \pi)$, with $\pi$ the fraction of
positive labels. The model overfits 8 clips: the predicted curves match
the label strips almost exactly within a few hundred steps.

### Step 9: Training

Train with Adam (lr ≈ $10^{-3}$), batch 16–32, dropout 0.2–0.5, and clip-by-norm. Log train
loss and dev loss each epoch, plus a dev **event-level** recall/false-alarm pair at threshold
0.5 (from Step 10). Checkpoint the model every epoch.

✅ **Checkpoint:** measure seconds per epoch, then estimate. With about 4,000 cached log-mel
clips, an epoch should take minutes. A useful model needs tens of minutes to a few hours of
training, so this is an overnight-friendly run. Dev loss decreases, and plots of
$\hat y_t$ over 6 dev clips show peaks right after most "marvin"s and low output elsewhere.

### Step 10: Event-level evaluation

Turn the output curve into **events**: threshold it, merge contiguous above-threshold steps
into one event located at its peak, and enforce a refractory period (e.g. 1 s) between
events. A true occurrence is **detected** if an event lies within a window from its start to
about 1 s after its end. Each occurrence can be matched once, and unmatched events are
**false alarms**. Over a dev/test set with known total duration, compute:

- **recall** = detected / total positives;
- **false alarms per hour** = FA count / hours of audio. Also report it on a set of clips
  with **no** positives (background + negatives only).

Sweep the threshold and plot recall vs FA/hour (a DET-style curve).

✅ **Checkpoint:** a unit test on hand-made output curves (one clean peak, two peaks inside
one window, a peak outside the window) gives the expected hits and FAs. On test, report the
recall at a fixed FA/hour budget you choose. Your model should find a clear majority of
"marvin"s from unseen speakers at a moderate FA rate; how good depends on training time and
data. Report honestly, including the per-frame accuracy, and explain why that number is
useless.

### Step 11: Chime finale (optional)

Synthesize a chime yourself (e.g. two sine tones of 880 Hz and 1320 Hz with exponential
decay, about 0.3 s) and mix it into the clip at each detected event. Write the WAVs for 5 test
clips and play them with `aplay`.

✅ **Checkpoint:** the chime sounds shortly after each "marvin" and rarely elsewhere. Save the
spectrogram + output curve + label strip figure for each of those clips.

### Step 12: Promote to `core/`

Promote to `core/`: `audio` (`read_wav`, `write_wav`, `fft`, `stft`, `mel_filterbank`,
`mix`/`apply_gain_db`, Hann window), `conv::Conv1d`, the positive-weighted BCE in `nn`, and
`GRUCell::step` usable for one frame at a time in `rnn`. The synthesizer and evaluation code stay in
the project.

✅ **Checkpoint:** core tests: WAV round-trip and malformed-file rejection, FFT vs naive DFT,
STFT tone-bin test, `Conv1d` gradcheck, weighted-BCE gradcheck.

## Experiments

1. **Features:** 257-bin log spectrogram vs 40 log-mel. Accuracy, training speed, cache size.
2. **Positive weight:** $w_+ \in \{1, 5, 20\}$. How do the threshold curves move?
3. **Label length:** 5, 10 and 25 positive steps after the word. Effect on recall, FA rate and
   detection latency.
4. **Data:** cached 4k clips vs on-the-fly generation for the same number of steps. Does
   fresh data reduce overfitting (gap between train and dev loss)?
5. **Hard negatives:** which negative words cause most false alarms? Tally the words nearest
   to each FA on clips where you know what was inserted. Then oversample those words in
   training and re-measure.
6. **Background mismatch:** evaluate on clips whose background is one file the model never
   saw in training (hold one out entirely). This is 06-02's data-mismatch idea, in audio.

## Common pitfalls

- **Ignoring chunk padding** in RIFF: works on most files, then breaks on one with an odd-sized
  `LIST` chunk.
- **Endianness and signedness:** WAV is little-endian signed 16-bit. Read via `std::memcpy`
  into `int16_t`, not via a cast of a `char*` with sign-extension surprises.
- **Bit-reversal bugs** that happen to pass for $N = 8$. Test several sizes.
- **Forgetting the window**, or using $L$ vs $L-1$ inconsistently. Smearing shows up in the
  tone test.
- **Labels misaligned with the Conv1d output:** check the $T_x \to T_y$ arithmetic and the
  sample → frame → step conversions with a unit test.
- **Speaker leakage:** splitting clips randomly instead of using the provided lists inflates
  test recall.
- **Reusing training background audio in test:** same leakage, for noise.
- **Per-frame accuracy as the headline metric:** see the Imbalance section.
- **BatchNorm in train mode during evaluation and streaming:** results then depend on the
  batch. Use running statistics.
- **Clipping when mixing:** if the sum exceeds 1, the int16 conversion wraps or clips.
  Rescale.

## Stretch goals

- **Live detection.** Pipe raw microphone PCM into your program:
  `arecord -f S16_LE -r 16000 -c 1 -t raw | ./trigger_live model.bin`. Read stdin in binary
  blocks into a ring buffer. Every 160 new samples, compute one STFT frame. Every 4 frames,
  advance the Conv1d by one output step (keep the last 15 frames). Step the GRUs once per
  output step, keeping their state. Print a timestamp, or ring the terminal bell, on
  detection. Measure the latency from the end of the word to the detection.
- **Bidirectional comparison:** train a bidirectional GRU version offline. It should score
  better on the event metric, and it can't stream. Quantify the cost of causality.
- **SpecAugment-style masking** (random time and frequency masks on the features) as
  augmentation.
- **Multiple wake words:** a 3-way per-timestep softmax for "marvin" / "sheila" / none.
- **Real recordings:** record your own voice saying "marvin" in your room (with `arecord`),
  and measure recall on your own speech, which is a new distribution.

## Done when

- [ ] The WAV reader validates its input and round-trips; malformed files are rejected cleanly.
- [ ] The FFT matches the naive DFT at several sizes; the STFT passes the tone and chirp tests.
- [ ] Splits are speaker-disjoint, and backgrounds are split by time.
- [ ] The synthesizer produces listenable clips with correctly aligned labels.
- [ ] `Conv1d` passes gradcheck; the model overfits 8 clips.
- [ ] The trained model is evaluated at event level: recall, FA/hour, threshold curve on test.
- [ ] (Optional) Chime WAVs are written for test clips.
- [ ] `audio`, `Conv1d` and `rnn` helpers are promoted to `core/` with tests; experiments are
      answered in `NOTES.md`.

## Self-check quiz

**Before you start**

1. A convolution with kernel $f$ and stride $s$ (no padding) runs over a length-$n$ input.
   How long is the output?
   <details><summary>Answer</summary>

   $\lfloor (n - f)/s \rfloor + 1$, the same formula as 07-01's `conv_out_size` with $p = 0$.
   </details>
2. What is $e^{i\theta}$ in terms of cosine and sine, and what is $e^{-i\pi}$?
   <details><summary>Answer</summary>

   $\cos\theta + i \sin\theta$, and $e^{-i\pi} = -1$. That sign is where the minus in the
   second half of the FFT butterfly comes from ($W_N^{N/2} = -1$).
   </details>
3. Why is accuracy a poor metric when 97% of the labels are 0 (06-01)?
   <details><summary>Answer</summary>

   A model that always predicts 0 scores 97% while detecting nothing. You need metrics
   that look at the rare class, such as recall and precision (here: recall and false alarms
   per hour).
   </details>

**After you finish**

1. With 400-sample frames, hop 160 and no padding, how many frames and how many output steps
   does a **1 s** clip give?
   <details><summary>Answer</summary>

   $1 + \lfloor (16000 - 400)/160 \rfloor = 98$ frames, and $\lfloor (98 - 15)/4 \rfloor + 1 = 21$
   output steps.
   </details>
2. Which FFT bin does a 3 kHz tone land in with $n_{\text{fft}} = 512$ at 16 kHz?
   <details><summary>Answer</summary>

   Bin spacing is $16000/512 = 31.25$ Hz, so $3000/31.25 = 96$.
   </details>
3. Your model raises 3 false alarms on 500 marvin-free dev clips of 10 s each. What is the
   false-alarm rate per hour?
   <details><summary>Answer</summary>

   $500 \cdot 10\,\text{s} = 5000\,\text{s} \approx 1.39$ h, so about 2.2 false alarms per hour.
   </details>
4. Predict what happens if you copy the course's "50 positive steps" literally at your 40 ms
   resolution.
   <details><summary>Answer</summary>

   Each "marvin" gets 2 s of positive labels. The model learns to keep firing long after the
   word, events stretch out and can swallow a following word, and the timing of detections
   drifts later. More of the labels are 1, so the frame-level imbalance looks better while
   the detector gets worse.
   </details>
5. Predict what the 1 kHz tone test shows if you forget the Hann window.
   <details><summary>Answer</summary>

   The implicit rectangular window (400 samples zero-padded to 512) leaks energy into many
   neighbouring bins through its high sidelobes (about −13 dB, against about −31 dB for Hann),
   so the horizontal line gets a wide smeared skirt instead of a compact peak.
   </details>
6. Why must the background files be split by time, when the word clips are already
   speaker-disjoint?
   <details><summary>Answer</summary>

   There are only six background files. Sampling dev/test backgrounds from the same audio
   used in training leaks that exact noise into the evaluation, so dev/test numbers overstate
   how well the model copes with new noise.
   </details>
7. Increasing $w_+$ from 1 to 20 moves the recall-vs-FA curve how, at a fixed threshold?
   <details><summary>Answer</summary>

   Outputs rise overall, so at the same threshold both recall and false alarms per hour go up.
   The whole curve may improve or not; compare curves, not single operating points.
   </details>

## Further reading

- Deep Learning Specialization, Course 5, Week 3: Speech recognition and Trigger word
  detection videos, and the "Trigger Word Detection" assignment.
- Cooley & Tukey (1965), *An Algorithm for the Machine Calculation of Complex Fourier Series*.
- Harris (1978), *On the Use of Windows for Harmonic Analysis with the Discrete Fourier
  Transform*.
- Davis & Mermelstein (1980), *Comparison of Parametric Representations for Monosyllabic Word
  Recognition in Continuously Spoken Sentences* (mel-frequency features).
- Graves, Fernández, Gomez & Schmidhuber (2006), *Connectionist Temporal Classification:
  Labelling Unsegmented Sequence Data with Recurrent Neural Networks* (the CTC idea mentioned
  in the course).
- Chen, Parada & Heigold (2014), *Small-Footprint Keyword Spotting Using Deep Neural Networks*.
- Sainath & Parada (2015), *Convolutional Neural Networks for Small-footprint Keyword
  Spotting*.
- Warden (2018), *Speech Commands: A Dataset for Limited-Vocabulary Speech Recognition*.
- Park et al. (2019), *SpecAugment: A Simple Data Augmentation Method for Automatic Speech
  Recognition*.
- Smith, *The Scientist and Engineer's Guide to Digital Signal Processing* (DFT, FFT and
  windowing chapters).
