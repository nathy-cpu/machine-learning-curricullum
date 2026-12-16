# Answer keys

Small, exact test cases for the computations that are easiest to get subtly wrong: losses
with extreme logits, backward passes, convolution and pooling, BatchNorm, recurrent cells,
attention, optimizers, FFT, IoU/NMS/AP, BLEU, and more. Each file gives **inputs** and the
**expected outputs and gradients**. They are answer keys, not solutions: no code, only
numbers.

Use them the way you'd use the back of a textbook: implement the step from the guide first,
then compare. If your numbers disagree, the file's header comments state the exact
formula and conventions used, which usually points straight at the bug (a transpose, a
missing $\frac1m$, a different padding convention).

> Gradient checking (05-01) catches wrong backward passes. It can't catch a forward pass
> that is consistently wrong. These keys catch both.

## How to use them

1. Write a tiny parser in `core/` once (about 40 lines, see the format below), e.g.
   `ml::AnswerKey key("checks/07-01_conv2d_stride2_pad1.txt");` with
   `key.tensor("in.x")`, `key.param("stride")`, `key.text("candidate")`.
2. In a test, load the inputs, run your implementation, and compare every `out.*` and
   `grad.*` tensor with the tolerance stated in the file header.
3. Register these tests with CTest. They become regression tests: the next time you
   optimize `gemm` or refactor `tensor`, they tell you instantly if you broke something.

Each guide points to its relevant files next to the step they check.

## File format

Text, one item per line group:

```text
# Comment lines start with '#'. The first comments say what is checked, which guide step it
# belongs to, the exact conventions (shapes, layouts, averaging), and a suggested tolerance.
param <name> <number>
text <name> <rest of the line is a string>
tensor <name> <ndim> <d0> <d1> ...
<values in row-major order, whitespace-separated, at most 6 per line>
```

- Names: `in.*` are inputs, `out.*` expected outputs, `grad.*` expected gradients.
- Backward checks usually provide an upstream gradient `in.dout`. The expected gradients
  are then those of $L = \sum(\text{out} \odot \text{dout})$, which exercises every output element.
  When a gradient is of a scalar cost instead, the header says so.
- Integer data (labels, indices, masks) are written as numbers like `3`. Indices are 0-based.
- Complex numbers are split into `.re` and `.im` tensors.
- Values are printed with up to 17 significant digits. Many inputs are small dyadic
  fractions (multiples of 1/8 or 1/1024), so they are exact in both `float` and `double`.
- Scalars (including scalar outputs such as a loss) are written as `param` lines.

Parsing tip: read whitespace-separated tokens with `>>`; on `tensor`, read `ndim`, then the
dims, then exactly $\prod d_i$ numbers. Skip `#` lines with `std::getline`.

## Tolerances

The header of each file suggests one. As a rule of thumb:

| Build | Typical check |
| --- | --- |
| `double` (classical ML, the gradcheck build) | $\lvert x - x^\star\rvert \le 10^{-10} + 10^{-9}\lvert x^\star\rvert$ |
| `float` (DL engine) | $\lvert x - x^\star\rvert \le 10^{-5} + 10^{-4}\lvert x^\star\rvert$ |

If a `float` check fails narrowly but the `double` build passes, it's precision, not a bug.

## Regenerating

The keys were produced by Python/NumPy reference implementations in `gen/`. Each generator
**self-verifies** every value before writing it: analytic gradients against finite
differences in float64, and forward results against a second, independent implementation
(loops vs vectorized, closed form vs iterative, FFT vs naive DFT, beam search vs
brute-force enumeration, convolution vs its adjoint). You don't need Python to use the
keys. To regenerate (byte-identical output):

```sh
python3 -I checks/gen/gen_classical.py
python3 -I checks/gen/gen_dl.py
python3 -I checks/gen/gen_seq.py
```

Reading the generators is reading a solution, so don't open them for a project you
haven't finished.

## Index

<!-- INDEX:BEGIN -->
**01-01**

| File | What it checks |
| --- | --- |
| [`01-01_closed_form_hessian.txt`](01-01_closed_form_hessian.txt) | 01-01 Closed-form least squares (Exercise 2), the Hessian and the learning-rate limit (Exercise 3, Step 10). |
| [`01-01_linreg_cost_grad.txt`](01-01_linreg_cost_grad.txt) | Squared-error cost and its gradient at a given (w, b). |

**01-02**

| File | What it checks |
| --- | --- |
| [`01-02_linear_solvers.txt`](01-02_linear_solvers.txt) | Linear solvers. |
| [`01-02_normal_equation.txt`](01-02_normal_equation.txt) | Vectorized cost/gradient (Step 7) and the normal equation (Step 8, Exercise 2), solved with Cholesky (Step 3). |
| [`01-02_polynomial_features.txt`](01-02_polynomial_features.txt) | Polynomial_features(X, degree) = all monomials of degree 1..d (no constant column). |
| [`01-02_standard_scaler.txt`](01-02_standard_scaler.txt) | Mean_j and stddev_j are computed on in.X_train only (6 x 3). |

**01-03**

| File | What it checks |
| --- | --- |
| [`01-03_classification_metrics.txt`](01-03_classification_metrics.txt) | Accuracy, confusion matrix, precision, recall, F1, log-loss from probabilities. |
| [`01-03_logistic_cost_grad.txt`](01-03_logistic_cost_grad.txt) | Stable logistic loss from logits, regularized cost and gradient. |
| [`01-03_poly_map_deg6.txt`](01-03_poly_map_deg6.txt) | Degree-6 polynomial map of two features, course order, WITHOUT the constant column (27 columns; |
| [`01-03_ridge_normal_equation.txt`](01-03_ridge_normal_equation.txt) | Regularized linear regression. |

**02-01**

| File | What it checks |
| --- | --- |
| [`02-01_dense_relu_backward.txt`](02-01_dense_relu_backward.txt) | Dense layer + ReLU, forward and backward with a given upstream gradient. |
| [`02-01_mlp_softmax_grad.txt`](02-01_mlp_softmax_grad.txt) | Full backprop through a tiny 4-5-3 network (tanh hidden, softmax output), batch of 6. |
| [`02-01_softmax_ce.txt`](02-01_softmax_ce.txt) | Stable softmax and softmax cross-entropy from logits. |

**02-02**

| File | What it checks |
| --- | --- |
| [`02-02_l2_mlp_mse_grad.txt`](02-02_l2_mlp_mse_grad.txt) | L2 penalty in nn_basic, regression network 3-4-1 (ReLU hidden, linear output), m = 5. |
| [`02-02_pr_curve.txt`](02-02_pr_curve.txt) | Precision_recall_curve and average_precision. |

**02-03**

| File | What it checks |
| --- | --- |
| [`02-03_continuous_split.txt`](02-03_continuous_split.txt) | Best threshold for a continuous feature (with ties), classification and regression. |
| [`02-03_entropy_info_gain.txt`](02-03_entropy_info_gain.txt) | Entropy (base 2), information gain, best binary split. |
| [`02-03_xgb_leaf_gain.txt`](02-03_xgb_leaf_gain.txt) | XGBoost-style gradients, leaf weights and split gain (logistic loss). |

**03-01**

| File | What it checks |
| --- | --- |
| [`03-01_bilinear_resize.txt`](03-01_bilinear_resize.txt) | Bilinear resize with HALF-PIXEL CENTRES (align_corners = false), Image layout HWC. |
| [`03-01_gaussian_logpdf.txt`](03-01_gaussian_logpdf.txt) | Gaussian log-densities (natural log). |
| [`03-01_kmeans_step.txt`](03-01_kmeans_step.txt) | K-means steps from a given initialization (K = 3, 12 points in 2-D). |
| [`03-01_select_epsilon.txt`](03-01_select_epsilon.txt) | Choosing log(epsilon) on the CV set by maximal F1 (anomaly = positive class = 1). |

**03-02**

| File | What it checks |
| --- | --- |
| [`03-02_cf_cost_grad.txt`](03-02_cf_cost_grad.txt) | Collaborative-filtering cost and gradients (course form, NOT averaged). |
| [`03-02_mean_normalization.txt`](03-02_mean_normalization.txt) | Out.pred[i, j] = w^(j).x^(i) + b^(j) + mu[i]  (5 x 4, all pairs, rated or not). |
| [`03-02_two_tower_cosine.txt`](03-02_two_tower_cosine.txt) | Backward through row-normalization + row-wise dot product (cosine similarity). |

**03-03**

| File | What it checks |
| --- | --- |
| [`03-03_eig_sym.txt`](03-03_eig_sym.txt) | Symmetric eigendecomposition (cyclic Jacobi / power iteration). |
| [`03-03_jacobi_rotation.txt`](03-03_jacobi_rotation.txt) | ONE Jacobi rotation on the pair (p, q) = (0, 1) of the symmetric in.A (4 x 4). |
| [`03-03_pca_gram.txt`](03-03_pca_gram.txt) | PCA via the covariance matrix and via the Gram-matrix trick (m = 4 < n = 7). |

**03-04**

| File | What it checks |
| --- | --- |
| [`03-04_cartpole_step.txt`](03-04_cartpole_step.txt) | One CartPole step (Barto, Sutton & Anderson parameters, no friction). |
| [`03-04_dqn_td_target.txt`](03-04_dqn_td_target.txt) | DQN TD targets, loss and gradient w.r.t. |
| [`03-04_gridworld_4x3.txt`](03-04_gridworld_4x3.txt) | AIMA 4x3 gridworld, value iteration with gamma = 1, living reward -0.04, course convention V(s) = R(s) + max_a sum_s' P(s'\|s,a) V(s'), … |
| [`03-04_mars_rover_q.txt`](03-04_mars_rover_q.txt) | Mars rover Q-values (course convention: reward of the state you are IN). |

**04-01**

| File | What it checks |
| --- | --- |
| [`04-01_gemm.txt`](04-01_gemm.txt) | BLAS-like row-major gemm on odd sizes, all four transpose combinations, alpha/beta, lda/ldb/ldc. |

**04-02**

| File | What it checks |
| --- | --- |
| [`04-02_shallow_sigmoid.txt`](04-02_shallow_sigmoid.txt) | Forward and backward of the 2-layer network with a sigmoid hidden layer and sigmoid output, ROW layout (examples are rows): X is m x n_x … |
| [`04-02_shallow_tanh.txt`](04-02_shallow_tanh.txt) | Forward and backward of the 2-layer network with a tanh hidden layer and sigmoid output, ROW layout (examples are rows): X is m x n_x = … |

**04-03**

| File | What it checks |
| --- | --- |
| [`04-03_composite_graph_reuse.txt`](04-03_composite_graph_reuse.txt) | A small graph in which tensors are reused, so gradients must accumulate. |
| [`04-03_fused_losses_extreme_logits.txt`](04-03_fused_losses_extreme_logits.txt) | Fused, numerically stable losses (scalar mean over the batch), forward and gradient. |
| [`04-03_linear_broadcast_backward.txt`](04-03_linear_broadcast_backward.txt) | Matmul, trailing-axis broadcast add (bias) and [m,1] broadcast mul, forward + VJP. |
| [`04-03_reductions_backward.txt`](04-03_reductions_backward.txt) | Reductions with keepdim and their VJPs. |
| [`04-03_scalar_value_autograd.txt`](04-03_scalar_value_autograd.txt) | F = tanh(a*b + c) at in.a, in.b, in.c. |

**05-01**

| File | What it checks |
| --- | --- |
| [`05-01_dropout_given_mask.txt`](05-01_dropout_given_mask.txt) | Inverted dropout in training mode with a GIVEN mask (so no RNG is involved). |
| [`05-01_init_fan_std.txt`](05-01_init_fan_std.txt) | Fan computation and initialization scales (no randomness: check your formulas). |
| [`05-01_l2_regularized_net.txt`](05-01_l2_regularized_net.txt) | 05-01 Step 9 (L2 penalty, gradcheck of the regularized loss). |

**05-02**

| File | What it checks |
| --- | --- |
| [`05-02_clip_grad_norm.txt`](05-02_clip_grad_norm.txt) | Clip_grad_norm over three parameter gradients g1 [2,3], g2 [4], g3 [3,1]. |
| [`05-02_ewma_bias_correction.txt`](05-02_ewma_bias_correction.txt) | Exponentially weighted averages of a 12-value series in.theta (t = 1..12). |
| [`05-02_lr_schedules.txt`](05-02_lr_schedules.txt) | Learning-rate schedules, epoch e = 0..9 (epoch counter starts at 0). |
| [`05-02_optimizer_steps.txt`](05-02_optimizer_steps.txt) | SGD, Momentum, RMSprop, Adam, Adam + L2-in-gradient, AdamW (decoupled), course forms. |

**05-03**

| File | What it checks |
| --- | --- |
| [`05-03_batchnorm1d.txt`](05-03_batchnorm1d.txt) | BatchNorm1d (fused op) training-mode forward + backward, running-stat update, eval forward. |

**06-03**

| File | What it checks |
| --- | --- |
| [`06-03_masked_bce.txt`](06-03_masked_bce.txt) | Bce_with_logits_masked(logits, targets, mask). |

**07-01**

| File | What it checks |
| --- | --- |
| [`07-01_batchnorm2d.txt`](07-01_batchnorm2d.txt) | BatchNorm2d, training mode forward + backward, running stats, eval mode. |
| [`07-01_conv2d_stride1_valid.txt`](07-01_conv2d_stride1_valid.txt) | Conv2d forward/backward, stride 1, no padding (valid). |
| [`07-01_conv2d_stride2_pad1.txt`](07-01_conv2d_stride2_pad1.txt) | Conv2d forward/backward, stride 2, padding 1. |
| [`07-01_conv2d_stride2_valid_uncovered.txt`](07-01_conv2d_stride2_valid_uncovered.txt) | Conv2d forward/backward, stride 2, no padding, last input column uncovered. |
| [`07-01_im2col_col2im.txt`](07-01_im2col_col2im.txt) | Im2col / col2im for ONE image (no batch axis). |
| [`07-01_pooling.txt`](07-01_pooling.txt) | MaxPool2d and AvgPool2d forward/backward (no padding). |

**07-02**

| File | What it checks |
| --- | --- |
| [`07-02_basic_block_identity.txt`](07-02_basic_block_identity.txt) | BasicBlock forward + backward, BatchNorm in TRAINING mode (batch statistics, biased var, eps = 1e-5). |
| [`07-02_basic_block_projection.txt`](07-02_basic_block_projection.txt) | BasicBlock forward + backward, BatchNorm in TRAINING mode (batch statistics, biased var, eps = 1e-5). |
| [`07-02_gap_depthwise_conv.txt`](07-02_gap_depthwise_conv.txt) | GlobalAvgPool and depthwise convolution (groups = C), forward + backward. |
| [`07-02_param_flop_counts.txt`](07-02_param_flop_counts.txt) | Parameter and multiply-add (MAC) counts for model_summary. |

**07-03**

| File | What it checks |
| --- | --- |
| [`07-03_average_precision.txt`](07-03_average_precision.txt) | AP per class and mAP@0.5 over a 3-image "dev set". |
| [`07-03_concat_pixel_softmax_ce.txt`](07-03_concat_pixel_softmax_ce.txt) | Concat along channels and per-pixel softmax cross-entropy. |
| [`07-03_conv_transpose2d.txt`](07-03_conv_transpose2d.txt) | ConvTranspose2d forward/backward and its relation to Conv2d. |
| [`07-03_iou_box_formats.txt`](07-03_iou_box_formats.txt) | Box formats and IoU. |
| [`07-03_nms.txt`](07-03_nms.txt) | Greedy non-max suppression on one image. |
| [`07-03_yolo_target_encoding.txt`](07-03_yolo_target_encoding.txt) | YOLO target encoding for one scene. |

**07-04**

| File | What it checks |
| --- | --- |
| [`07-04_gram_style_content_tv.txt`](07-04_gram_style_content_tv.txt) | Gram matrix, style cost, content cost, TV loss. |
| [`07-04_triplet_loss.txt`](07-04_triplet_loss.txt) | L2_normalize, pairwise distances and the batch-all triplet loss, with gradients. |

**08-01**

| File | What it checks |
| --- | --- |
| [`08-01_bigram.txt`](08-01_bigram.txt) | '.' + 'a'..'z' sorted, so id('.') = 0, id('a') = 1, ..., id('z') = 26 (V = 27, the full names vocabulary, even though most letters never … |
| [`08-01_gru_step.txt`](08-01_gru_step.txt) | One forward step + backward for a given upstream gradient. |
| [`08-01_lstm_step.txt`](08-01_lstm_step.txt) | One forward step + backward for given upstream da and dc. |
| [`08-01_rnn_bptt.txt`](08-01_rnn_bptt.txt) | A_t, x_t are 1 x n rows. |
| [`08-01_sampling_clipping.txt`](08-01_sampling_clipping.txt) | P = softmax(z / tau), computed as exp((z - max z)/tau) / sum. |

**08-02**

| File | What it checks |
| --- | --- |
| [`08-02_cosine_analogy.txt`](08-02_cosine_analogy.txt) | Answer = argmax over w not in {a, b, c} of cos(e_w, e_b - e_a + e_c). |
| [`08-02_debias.txt`](08-02_debias.txt) | Word-embedding debiasing: bias direction, neutralize, equalize (guide and course versions). |
| [`08-02_sgns.txt`](08-02_sgns.txt) | Loss, gradients and one SGD update for one (context c, target t) pair with k = 5 negatives. |

**08-03**

| File | What it checks |
| --- | --- |
| [`08-03_additive_attention.txt`](08-03_additive_attention.txt) | Projected_keys[b,t'] = keys[b,t'] W_a^T                 (precompute_keys; |
| [`08-03_beam_search.txt`](08-03_beam_search.txt) | 0 = </s>, 1 = A, 2 = B, 3 = C. |
| [`08-03_bleu.txt`](08-03_bleu.txt) | Lowercase, then split on whitespace (word-level BLEU). |

**08-04**

| File | What it checks |
| --- | --- |
| [`08-04_fft.txt`](08-04_fft.txt) | X8 (N = 8 complex), x16 (N = 16 complex), r16 (N = 16 real input, imaginary part 0), tone16: x_n = cos(2 pi 3 n / 16) -> X_3 = X_13 = 8, … |
| [`08-04_labels.txt`](08-04_labels.txt) | N_frames(n) = 1 + floor((n - 400) / 160)  (out.num_frames for in.num_samples). |
| [`08-04_mel.txt`](08-04_mel.txt) | Out.edges_hz[0..41]. |
| [`08-04_stft.txt`](08-04_stft.txt) | 2000 int16 samples at 16 kHz (in.samples), x[n] = s[n] / 32768. |
| [`08-04_wav.txt`](08-04_wav.txt) | Int16 s -> float s / 32768 (range [-1, 1)). |

**08-05**

| File | What it checks |
| --- | --- |
| [`08-05_attention_causal.txt`](08-05_attention_causal.txt) | 0 = allowed, -1e9 = forbidden. |
| [`08-05_gpt_param_count.txt`](08-05_gpt_param_count.txt) | V = 65, d = 128, 4 pre-LN blocks, h = 4 (heads do not change the count), FFN 512, context 128, LEARNED positional embedding … |
| [`08-05_layernorm.txt`](08-05_layernorm.txt) | There eps dominates and xhat is far from unit variance; |
| [`08-05_mha.txt`](08-05_mha.txt) | Qkv = x W_qkv^T + b_qkv, W_qkv [3d, d]. |
| [`08-05_posenc.txt`](08-05_posenc.txt) | PE[pos][2i] = sin(pos / 10000^(2i/d)),  PE[pos][2i+1] = cos(pos / 10000^(2i/d)),  pos from 0. |
| [`08-05_preln_block.txt`](08-05_preln_block.txt) | Causal self-attention + FFN), one block, B = 1, T = 4, d = 4, h = 2, FFN width 16, ReLU, no dropout, eps = 1e-5. |

**09-01**

| File | What it checks |
| --- | --- |
| [`09-01_hinge_primal.txt`](09-01_hinge_primal.txt) | Hinge loss, C-form primal objective and its subgradient; |
| [`09-01_kernels.txt`](09-01_kernels.txt) | Kernel values. |
| [`09-01_smo_step.txt`](09-01_smo_step.txt) | One simplified-SMO pair update (CS229 notation, as in the guide's derivation). |

**09-02**

| File | What it checks |
| --- | --- |
| [`09-02_levenshtein.txt`](09-02_levenshtein.txt) | Levenshtein edit distance (case-sensitive, byte-wise). |
<!-- INDEX:END -->
