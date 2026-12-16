# Conventions used across all guides

These conventions are what the guides assume, and what the answer keys in `checks/` are
generated with. You can deviate, but then adapt the answer keys (e.g. transpose a weight
matrix) before comparing.

## Code and build

| Topic | Convention |
| --- | --- |
| Language | C++20, standard library only |
| Namespace | `ml` for everything in `core/` |
| Headers | `core/include/ml/<module>.hpp`, included as `#include <ml/<module>.hpp>` |
| Build | one top-level CMake project; `core` is a static library; one `add_subdirectory` per project |
| Scalar (classical ML, 01–03, 09-01) | `double` |
| Scalar (DL engine, 04+) | `using real = float;` alias in one header; a second build with `real = double` is used for gradient checking (05-01 on) |
| Tests | home-made `CHECK` / `CHECK_NEAR` + CTest; tests live in `core/tests/` |
| Outputs | each project writes into its own `out/` folder; images are PPM (`P6`) / PGM (`P5`) |
| Randomness | explicit seeded RNG object passed around (`ml::Rng` from 01-01) |

## Data layout

| Topic | Convention |
| --- | --- |
| Matrices | dense, row-major |
| Examples | **rows** (batch-first): a batch of $m$ examples with $n$ features is $m \times n$. The course stacks examples as columns. 04-01 has a translation table |
| Dense layer weights | $W$ has shape $n_\text{out} \times n_\text{in}$, $b$ has $n_\text{out}$; forward $Z = A_\text{prev} W^\top + b$ (bias broadcast over rows) |
| Images | `NCHW` (batch, channels, height, width); CIFAR files are already planar CHW |
| Sequences (RNN) | time-major: per time step a batch $B \times n$, a full sequence `[T, B, n]`; padding masks `[T, B]`; token-id tensors may be stored `[B, T]` and transposed before embedding lookup |
| Sequences (attention) | batch-first `[B, T, d]` for both additive attention (08-03) and the Transformer (08-05); key padding masks `[B, T]` |
| Sequences (Transformer) | `[B, T, d_model]` (batch-first) |
| Conv weights | `[C_out, C_in, kH, kW]`; `Conv1d`: `[C_out, C_in, k]`; `ConvTranspose2d`: `[C_in, C_out, kH, kW]` |
| Labels | integer class indices `0..C-1` (convert one-based labels at load time). Exception: SVMs (09-01) use $y \in \{-1, +1\}$ |

## Math conventions

| Topic | Convention |
| --- | --- |
| Costs | averaged over the batch ($\frac1m\sum$); squared error has the extra $\frac12$ in 01–03. Exception: 03-02's collaborative-filtering cost is a **sum** over rated entries with $\frac\lambda2$ regularization (course form) |
| L2 regularization | $\frac{\lambda}{2m}\sum W^2$ (course form), where $m$ is the **training-set size** even with mini-batches; bias not regularized. `optim`'s `weight_decay` is L2 in the gradient, $g \leftarrow g + \lambda W$, set per parameter group (no decay on biases and norm parameters); AdamW is the separate decoupled variant $W \leftarrow W - \alpha\lambda W$ |
| Softmax + cross-entropy | always fused and computed from logits with log-sum-exp; gradient w.r.t. logits is $(p - y)/m$ |
| Weighted / masked losses | per-element loss times weight $w$ (0 for masked), summed, divided by $\sum w$ (all-zero mask → loss 0) |
| BCE | computed from logits: $\max(z,0) - zy + \log(1+e^{-\lvert z\rvert})$ |
| Momentum | $v \leftarrow \beta v + (1-\beta) g$, $W \leftarrow W - \alpha v$ (course form, **not** PyTorch's $v \leftarrow \beta v + g$) |
| Learning rates from papers | papers (and PyTorch) use $v \leftarrow \beta v + g$; with the course form, multiply their learning rate by $1/(1-\beta)$ (10× for $\beta = 0.9$). When copying a paper recipe, apply its weight decay as L2 in the gradient so $\lambda$ keeps its meaning |
| RMSprop | $s \leftarrow \beta_2 s + (1-\beta_2) g^2$, $W \leftarrow W - \alpha\, g / (\sqrt{s} + \varepsilon)$; $\beta_2 = 0.999$, no bias correction |
| Adam | bias-corrected $\hat v, \hat s$; $W \leftarrow W - \alpha\, \hat v / (\sqrt{\hat s} + \varepsilon)$; $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\varepsilon = 10^{-8}$; $t$ starts at 1 |
| Dropout | `Dropout(p)` with $p$ = **drop** probability (course's keep_prob $= 1-p$); inverted dropout (scale by $1/(1-p)$ at train time) |
| BatchNorm | batch statistics use the biased variance ($\frac1m$); $\varepsilon = 10^{-5}$; running stats: $r \leftarrow \beta r + (1-\beta)\,\text{batch\_stat}$ with $\beta = 0.9$ |
| Image resize | bilinear with half-pixel centres: source coordinate $(d + 0.5)\cdot\frac{\text{in}}{\text{out}} - 0.5$, clamped to $[0, \text{in}-1]$ |
| Init | He (variance $2/\text{fan\_in}$) for ReLU layers; the course's "Xavier" (variance $1/\text{fan\_in}$, named `lecun_normal_`) for tanh/sigmoid; `xavier_normal_` is Glorot, $2/(\text{fan\_in}+\text{fan\_out})$. Conv fans: $\text{fan\_in} = C_\text{in} k_H k_W$, $\text{fan\_out} = C_\text{out} k_H k_W$ |
| MSE (04 on) | `mse` = mean of $(\hat y - y)^2$, no $\frac12$ (the $\frac12$ lives only in the 01–03 cost $J$ and in `nn_basic`'s MSE in 02-02) |
| Gradient clipping | `clip_grad_norm` scales all gradients by $\min(1, c/\lVert g\rVert)$ with no $\varepsilon$ and returns the pre-clip norm |
| LR schedules | indexed by optimizer **step** (epochs count from 0); linear warm-up + cosine decay is a core schedule |
| GRU (full, course form) | $\Gamma_r = \sigma(W_r[c_{t-1}; x_t] + b_r)$, $\Gamma_u = \sigma(W_u[c_{t-1}; x_t] + b_u)$, $\tilde c_t = \tanh(W_c[\Gamma_r \odot c_{t-1}; x_t] + b_c)$, $c_t = \Gamma_u \odot \tilde c_t + (1-\Gamma_u)\odot c_{t-1}$ |
| LSTM (course form) | $\tilde c_t = \tanh(W_c[a_{t-1}; x_t] + b_c)$; $\Gamma_{u,f,o} = \sigma(W_{u,f,o}[a_{t-1}; x_t] + b_{u,f,o})$; $c_t = \Gamma_u \odot \tilde c_t + \Gamma_f \odot c_{t-1}$; $a_t = \Gamma_o \odot \tanh c_t$ |
| Concatenation order in RNN cells | $[\text{previous state}; \text{input}]$, state first; fused gate weights are stored `kH × (H + d_in)` with row blocks `[c̃; Γu; Γf; Γo]` (LSTM) or `[Γr; Γu]` + separate $W_c$ (GRU) |
| Attention | $\operatorname{softmax}(QK^\top/\sqrt{d_k} + M)V$, mask $M$ uses a large negative number (e.g. $-10^9$), never $-\infty$ in float arithmetic |
| LayerNorm | over the last axis, biased variance, $\varepsilon = 10^{-5}$ |
| Transformer block | pre-LN recommended (post-LN as in the paper is discussed) |
| Boxes | continuous normalized coordinates, corner form `(x1, y1, x2, y2)` or centre form `(x, y, w, h)`; area $(x_2-x_1)(y_2-y_1)$, no "+1"; inclusive pixel boxes from masks convert as $(x_0/W,\ y_0/H,\ (x_1+1)/W,\ (y_1+1)/H)$ |
| YOLO layout | head channel $a(5+C)+k$ = slot $k$ of anchor $a$; slot order (objectness, $t_x, t_y, t_w, t_h$, class scores); targets indexed `[row, col, anchor, slot]`; anchors in grid units |
| mAP | PASCAL VOC rule: best-IoU ground truth, TP if IoU ≥ 0.5 and not yet matched; all-point interpolation; mean over classes that have ground truth |
| Embeddings | `l2_normalize(x) = x / (‖x‖ + 1e-12)`; batch-all triplet loss averages over all valid triplets |
| Style transfer | Gram matrix unnormalized $G = AA^\top$; the $1/(2 n_H n_W n_C)^2$ factor lives in the style cost |
| STFT | 400-sample frames, hop 160, no padding of the signal (a 10 s clip gives 998 frames), **symmetric** Hann window $w_n = 0.5 - 0.5\cos(2\pi n/(L-1))$, each frame zero-padded at the end to $n_\text{fft} = 512$, 257 bins, natural-log power $\ln(\lvert X_k\rvert^2 + 10^{-10})$ |
| WAV | read 16-bit PCM as $s/32768$; write by rounding $x \cdot 32768$ half away from zero, clamped to the int16 range |
| Beam search | "shrink" variant: a finished hypothesis leaves the beam; $T_y$ counts `</s>`; pruning by raw log-prob sums, length normalization only for the final ranking |
| BLEU | BLEU-4, no smoothing; on a reference-length tie the brevity penalty uses the shorter reference |
| Char LM boundary token | `.` marks both start and end (`emma` → input `.emma`, target `emma.`) |

## Data paths and splits

| Dataset | Path | Split used by the guides |
| --- | --- | --- |
| California Housing | `data/housing/housing.csv` | 80/20 train/test, seeded (01-02 on) |
| MNIST | `data/mnist/` | official 60k/10k; 02-01 holds out part of train as validation; 07-01 uses the same seeded 50k/10k recipe as Fashion-MNIST; 06-02 uses 55k train / 5k train-dev |
| Fashion-MNIST | `data/fashion-mnist/` | one seeded 50k train / 10k dev split of the official 60k + official 10k test, reused from 04-03 through 06-01 |
| CIFAR-10 | `data/cifar-10-batches-bin/` | `data_batch_1..5` train, `test_batch` test |
| CIFAR-100 | `data/cifar-100-binary/` | `train.bin`, `test.bin`, `fine_label_names.txt` |
| IMDb | `data/aclImdb/` | official 25k/25k |
| Speech Commands | `data/speech_commands/` | `validation_list.txt` / `testing_list.txt` (speaker-disjoint); background-noise files split by time |
| Others | see [data/README.md](../data/README.md) | per guide |

## Guide structure

Every project guide has the same sections: pitch, header line (syllabus coverage,
prerequisites, dataset, new in `core/`, estimated time, core path), *What you will learn*,
*Background*, *The data*, *Step-by-step*, *Experiments*, *Common pitfalls*,
*Stretch goals*, *Done when*, *Self-check quiz*, *Further reading*.

- Steps marked **(optional)** are not needed for later projects. Skip them on the core path.
  Everything not marked optional is on the core path.
- ✅ **Checkpoint** lines are concrete, checkable outcomes. Numbers marked "roughly"
  are ranges from experience; numbers without that hedge were computed on the real data.
- `<details>` blocks hold the answer to a derivation or quiz question. Try first, then open.
