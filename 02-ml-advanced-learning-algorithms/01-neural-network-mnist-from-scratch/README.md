# 02-01: Neural Network for MNIST from Scratch

> The course does this with three lines of TensorFlow. You do it with your own `Matrix`, your own
> derivatives and your own data loader. First you run forward propagation through networks
> whose weights you set by hand, a "coffee roasting" classifier and XOR, to see what neurons
> and layers compute. Then you derive backpropagation for a dense layer, derive the
> softmax + cross-entropy gradient, check both numerically, and train a 784-128-64-10 ReLU
> network on MNIST to roughly 97–98% test accuracy. Finally you look inside it: first-layer
> weights as images and a gallery of the digits it gets wrong.

**Syllabus coverage:** ML2 module 1 (neurons and layers, $a^{[l]}$ / $W^{[l]}$ notation, forward propagation) and module 2 (training, loss functions, backprop, activation functions, softmax, multiclass and multi-label classification) · **Prerequisites:** 01-03 (`matrix`, `metrics`, `plot` incl. decision regions, stable sigmoid/log-loss), 01-01 (`rng`) · **Dataset:** MNIST (`data/mnist/`), plus small synthetic sets you generate · **New in core/:** `idx`, `nn_basic` · **Estimated time:** 6–8 evenings (18–25 h), including several hours of training runs · **Core path:** ~19 h (all steps except 5, 9); full: ~21 h

## What you will learn

- What a neuron, a layer and a network are; the notation $a^{[l]}_j = g\big(\mathbf w^{[l]}_j\cdot\mathbf a^{[l-1]} + b^{[l]}_j\big)$; forward propagation as a chain of matrix products.
- How hidden units compose simple decision boundaries into complex ones, shown with hand-chosen weights.
- Why non-linear activations are essential: a deep stack of linear layers is just one linear layer.
- Activation choice: sigmoid (binary output), linear (regression output), ReLU (hidden layers).
- Softmax regression, the cross-entropy loss, the combined gradient $\mathbf p - \mathbf y$, and why
  frameworks prefer computing the loss "from logits".
- Backpropagation for a dense layer, derived by you and verified by numerical gradient checking.
- Mini-batch stochastic gradient descent, epochs, shuffling, and the "overfit a tiny dataset first" habit.
- Multiclass (exactly one label) vs. multi-label (several independent yes/no labels) classification.

## Background

### Neurons, layers, notation

A **neuron** (unit) computes $a = g(\mathbf w\cdot\mathbf x + b)$, which is logistic regression when $g$ is the
sigmoid. A **layer** is several neurons reading the same input. A layer's output vector
$\mathbf a^{[l]}$ (its **activations**) is the next layer's input. Layer 0 is the input, $\mathbf a^{[0]} = \mathbf x$.
The last layer is the **output layer** and the layers in between are **hidden layers**. The network
learns its own intermediate features, which is the main difference from hand-engineered
polynomial features in 01-03.

This guide uses **row-major batches** (one example per row, like your design matrix $X$) and
stores weights as $n_\text{out}\times n_\text{in}$, the layout the whole curriculum uses
(`docs/CONVENTIONS.md`; it is also PyTorch's `nn.Linear` layout, which 04-03 copies):

$$Z^{[l]} = A^{[l-1]}W^{[l]\top} + \mathbf 1\,\mathbf b^{[l]}, \qquad A^{[l]} = g^{[l]}(Z^{[l]}),$$

with $A^{[l-1]} \in \mathbb R^{B\times n_{l-1}}$ ($B$ = batch size), $W^{[l]} \in \mathbb R^{n_l\times n_{l-1}}$
(row $j$ holds the weights $\mathbf w^{[l]}_j$ of unit $j$) and $\mathbf b^{[l]} \in \mathbb R^{1\times n_l}$.
TensorFlow's `Dense` stores the transpose ($n_{l-1}\times n_l$). Add a `matmul_Bt(A, B)` ($AB^\top$,
both operands walked row by row) next to 01-02's `At_times`, so you never materialize a transpose.

### Activation functions

- **Sigmoid** $g(z) = 1/(1+e^{-z})$: the output for binary classification.
- **Linear** $g(z) = z$: the output for regression with targets of either sign.
- **ReLU** $g(z) = \max(0, z)$: the default for hidden layers. It is cheap, and its gradient doesn't
  vanish for $z > 0$. Sigmoid hidden units saturate and train slowly.

**Exercise 1.** Show that a network whose activations are all linear computes
$\mathbf x \mapsto \mathbf x W'^\top + \mathbf b'$ for some $W', \mathbf b'$ (with $\mathbf x$ a row vector),
so depth adds nothing. Write $W'$ and $\mathbf b'$ for a 3-layer net.

<details><summary>Check your derivation</summary>

$W' = W^{[3]}W^{[2]}W^{[1]}$ and $\mathbf b' = \mathbf b^{[1]}W^{[2]\top}W^{[3]\top} + \mathbf b^{[2]}W^{[3]\top} + \mathbf b^{[3]}$.
With a sigmoid only at the output, the whole network is exactly logistic regression.

</details>

### Softmax and cross-entropy

For $K$ classes the output layer produces $K$ **logits** $z_1..z_K$, and

$$p_k = \operatorname{softmax}(\mathbf z)_k = \frac{e^{z_k}}{\sum_{c} e^{z_c}}, \qquad L = -\log p_{y} = -\sum_k y_k\log p_k$$

with $\mathbf y$ one-hot. With $K = 2$, softmax reduces to logistic regression (Exercise 2).

**Numerical stability.** $e^{z}$ overflows for $z \gtrsim 709$. Since softmax is invariant to adding a
constant to all logits, subtract $\max_k z_k$ first. For the loss, never compute $\log(p_y)$ from
a rounded $p$. Use the **log-sum-exp** form
$L = \log\sum_c e^{z_c - m} + m - z_y$ with $m = \max_c z_c$.
This is what the course means by `from_logits=True`: the loss takes raw logits and fuses softmax and log
internally, so no precision is lost.

**Exercise 2.** (a) Show softmax with $K = 2$ equals a sigmoid of $z_1 - z_2$. (b) Derive
$\partial L/\partial z_k$ for softmax + cross-entropy.

<details><summary>Check your derivation</summary>

(a) $p_1 = \frac{e^{z_1}}{e^{z_1} + e^{z_2}} = \frac{1}{1 + e^{-(z_1 - z_2)}}$.

(b) $\dfrac{\partial L}{\partial z_k} = p_k - y_k$, i.e. $\nabla_{\mathbf z}L = \mathbf p - \mathbf y$.
For a batch with the mean loss, $\partial J/\partial Z^{[L]} = (P - Y)/B$.
The Jacobian of softmax and the derivative of the log cancel, just as the sigmoid's derivative
cancelled in 01-03.

</details>

### Backpropagation for a dense layer

Let $J$ be the mean loss over the batch, and define $G^{[l]} = \partial J/\partial Z^{[l]}$ (same shape
as $Z^{[l]}$). Backprop is the chain rule applied layer by layer, from the output back.

**Exercise 3.** Given $G^{[l]}$, derive $\partial J/\partial W^{[l]}$, $\partial J/\partial\mathbf b^{[l]}$,
$\partial J/\partial A^{[l-1]}$, and then $G^{[l-1]}$. Check shapes at every step. Derive $g'$ for
sigmoid, ReLU (pick a value at 0) and linear.

<details><summary>Check your derivation</summary>

$$\frac{\partial J}{\partial W^{[l]}} = G^{[l]\top}A^{[l-1]} \;(n_l\times n_{l-1}), \qquad
\frac{\partial J}{\partial \mathbf b^{[l]}} = \mathbf 1^\top G^{[l]} \;(\text{column sums}), \qquad
\frac{\partial J}{\partial A^{[l-1]}} = G^{[l]}W^{[l]},$$

$$G^{[l-1]} = \frac{\partial J}{\partial A^{[l-1]}} \odot g'^{[l-1]}(Z^{[l-1]}).$$

$\sigma' = \sigma(1-\sigma)$, $\operatorname{ReLU}'(z) = [z > 0]$ (0 at $z = 0$ by convention), linear$' = 1$.
The $1/B$ is already in $G^{[L]}$, so don't divide again.

</details>

So the forward pass caches $A^{[l-1]}$ and $Z^{[l]}$ (or $A^{[l]}$) for each layer, and the backward pass
consumes them. That is the design of your `Dense` layer.

### Training: mini-batch SGD and initialization

Full-batch gradient descent over 60,000 images per step is slow. **Mini-batch SGD** shuffles the
training set each **epoch** and updates after every batch of $B$ examples (say 32–128). The gradient is a
noisy but unbiased estimate of the full gradient. The cost is no longer convex in the weights,
so different initializations can reach different solutions.

**Initialization** must break symmetry. If all weights start equal, all units in a layer compute the same
thing and receive the same gradient forever. Use small random values. For ReLU layers,
**He initialization** $W_{ij} \sim \mathcal N(0, 2/n_{l-1})$ keeps activations at a sane scale.
(05-01 studies this properly.) The course also mentions the **Adam** optimizer, which adapts
per-parameter step sizes. You'll implement it in 05-02. Plain SGD is enough here.

### Multiclass vs. multi-label

**Multiclass:** each example has exactly one of $K$ classes, so you use softmax + cross-entropy (digit 0–9).
**Multi-label:** each example has several independent binary labels (a photo containing a car *and* a
pedestrian), so you use $K$ sigmoid outputs, each with its own binary log-loss. These are different
output layers and different losses, and Step 12 has you build both.

## The data

`data/mnist/`: four uncompressed IDX files (see `data/README.md`), with 60,000 training and 10,000
test images of 28×28 grayscale handwritten digits and their labels 0–9.

The **IDX format**: a big-endian header, then raw bytes.

- Images: magic `0x00000803` (2051), then int32 count, rows, cols, then count·rows·cols `uint8`
  pixels, row-major, 0 = background.
- Labels: magic `0x00000801` (2049), then int32 count, then count `uint8` labels.

Your loader must check the magic numbers, that the image and label counts match, that the file
size equals header + payload, and that labels are ≤ 9. It must fail with a clear message
otherwise. Read the integers byte by byte to convert from big-endian. Don't rely on host endianness.

Scale pixels to $[0, 1]$ (divide by 255). Hold out the **last 10,000 training images as a
validation set** for choosing hyperparameters and evaluate on the test set only at the end
(02-02 formalizes why). Classes are roughly balanced: the smallest class (5) has about 5.4k
training images and the largest (1) about 6.7k.

## Step-by-step

Answer keys for this project: `checks/02-01_*.txt` (format in checks/README.md). They use
this guide's layout: $W$ is $n_\text{out}\times n_\text{in}$ and $Z = A_\text{prev}W^\top + b$.

### Step 1: `idx` loader

**Goal:** `load_idx_images(path) -> {count, rows, cols, std::vector<uint8_t>}` and
`load_idx_labels(path)`, with the validation above.

✅ **Checkpoint:** 60,000 train and 10,000 test items, 28×28. The first training label is **5** and the
first test label is **7**. Unit tests with hand-made byte buffers: a truncated file, a wrong magic and a
count mismatch each throw a descriptive error. Label histogram: every digit has between about
5.4k and 6.8k training examples.

### Step 2: Look at the data

**Goal:** a small project-local helper that writes a grid of grayscale tiles as PGM (`P5`) or as
PPM through your `plot` canvas, with optional text labels under each tile. (The general `image`
module arrives in 03-01. Keep this minimal.)

✅ **Checkpoint:** a 10×10 grid of the first 100 training digits with their labels, all correct by eye.
If digits look transposed or sheared, your row/col indexing is off.

### Step 3: Forward propagation by hand — coffee roasting

**Goal:** implement `Dense` *forward only* (`Z = A Wᵀ + b`, then activation) and a `Sequential`-like
vector of layers. Generate the synthetic coffee dataset: temperature $T \sim U(150, 285)$ °C,
duration $d \sim U(11.5, 15.5)$ min, labeled "good roast" iff $T > 175$, $d > 12$ and
$T + 20d < 530$ (undercooked below or left, burnt beyond the diagonal; vary the rule if you like).
Choose weights for a 2-3-1 sigmoid network **by hand**: each hidden unit detects one half-plane,
and the output unit computes their AND.

✅ **Checkpoint:** your hand-set network classifies at least 99% of 500 generated points correctly
(misses only right at the boundaries). Render it with 01-03's `decision_regions`, and render each
hidden unit's activation as its own region plot. Each is one half-plane.

### Step 4: XOR by hand

**Goal:** a 2-2-1 sigmoid network for XOR with hand-chosen weights (hint: OR, NAND, then AND).

✅ **Checkpoint:** outputs on $\{0,1\}^2$ are $< 0.01$ for 00 and 11 and $> 0.99$ for 01 and 10. The decision-region
plot shows the diagonal band. Note in `NOTES.md` why no single neuron can do this.

### Step 5: Linear layers collapse (optional)

**Goal:** Exercise 1 in code. Build a 2-8-8-1 network with **linear** hidden activations and random
weights. Compute $W'$, $\mathbf b'$ and compare outputs.

✅ **Checkpoint:** the 3-layer output equals $\mathbf x W'^\top + \mathbf b'$ to about $10^{-12}$ on random inputs. Its
decision regions are a half-plane, whatever the weights.

### Step 6: Stable softmax and cross-entropy from logits

**Goal:** `softmax_rows(Z)` and `softmax_cross_entropy(Z, labels)` (mean over rows), both stable.

✅ **Checkpoint:** tests: logits `[1000, 1001, 1002]` give finite probabilities $\approx (0.090, 0.245, 0.665)$,
summing to 1 within $10^{-15}$, and a finite loss. For small logits, the results match the naive formulas
to $10^{-12}$. Uniform logits give loss $\log K$. Compare probabilities, losses and $\partial J/\partial Z$
with `checks/02-01_softmax_ce.txt`.

### Step 7: Backward pass and gradient check

**Goal:** add `backward(G)` to `Dense` + activation, storing `dW` and `db` and returning
$\partial J/\partial A^{[l-1]}$. Implement a numerical gradient check over **every** parameter of a tiny
network (for example 4-5-3 with tanh or sigmoid hidden units and a softmax output, batch of 6, random
inputs, double precision), using central differences.

```cpp
struct Dense {
    Matrix W, b, dW, db;          // W is n_out x n_in, b is 1 x n_out
    Activation act;               // enum: Linear, Sigmoid, ReLU
    Matrix forward(const Matrix& A_prev);   // caches A_prev and Z
    Matrix backward(const Matrix& G_out);   // G_out = dJ/dA (this layer's output)
};
```

✅ **Checkpoint:** max relative error below about $10^{-7}$ for every weight and bias. For a ReLU network, the
check is also fine unless an input to a ReLU lands within $h$ of 0. Know why the rare outlier
happens, then use smooth activations for the strict test. Compare one Dense + ReLU backward pass
with `checks/02-01_dense_relu_backward.txt` and the full 4-5-3 tanh/softmax gradient with
`checks/02-01_mlp_softmax_grad.txt`.

### Step 8: Training loop and the tiny-overfit test

**Goal:** `train_sgd(net, X, Y, epochs, batch, lr, rng)`: shuffle indices each epoch, slice
batches, forward, loss, backward, update, and log the mean loss per epoch. Use He initialization.

✅ **Checkpoint:** on **100** MNIST training images, a 784-64-10 network reaches 100% training accuracy and
a loss near 0 within a few hundred steps. If it can't overfit 100 images, there's a bug. Then train XOR
from random initialization with 2 hidden units over 10 seeds. Some seeds may get stuck in a poor solution,
which is your first look at non-convexity. With 4 hidden units almost all succeed.

### Step 9: Learn the coffee boundary (optional)

**Goal:** train the 2-3-1 network from Step 3 from random init (standardize inputs first).

✅ **Checkpoint:** accuracy above about 97% on fresh points. Each learned hidden unit's region plot shows a
half-plane roughly matching one side of the good-roast region (often permuted or flipped compared with your
hand-set ones).

### Step 10: Train on MNIST

**Goal:** 784-128-64-10, ReLU hidden layers, softmax output, batch 64, learning rate around 0.05–0.1,
10–20 epochs. After each epoch, log train loss and validation accuracy and plot both curves. Time the
epochs.

✅ **Checkpoint:**

- Validation accuracy above about 95% after the first epoch and climbing to **roughly 97–98%**.
- Training accuracy approaches 99–100% while validation flattens. That gap is overfitting starting, which
  02-02 is about.
- Final **test accuracy roughly 97–98%**, measured once.
- Each epoch is about $3\times$ the forward work (forward, plus two matmuls per layer backward), i.e.
  on the order of $2\times10^{10}$ multiply-adds. With an i-k-j matmul on `double`, expect **tens of
  seconds to a few minutes per epoch**. Write your time down. 04-01's `gemm` makes this much faster.

### Step 11: Look inside — weights and mistakes

**Goal:** (a) render the 128 rows of $W^{[1]}$ as 28×28 tiles (16×8 grid), each normalized to its own
min/max (or symmetric around 0 with a two-color map); (b) a gallery of up to 100 misclassified test digits,
labeled "true → predicted" with the predicted probability; (c) a 10×10 confusion matrix printed as text
(generalize your 01-03 2×2 version to $K$ classes; rows = true class, columns = predicted class).

✅ **Checkpoint:** many weight tiles show localized stroke or blob detectors and some look like noise. That
is normal for a small MLP trained with SGD. The mistakes are mostly understandable (sloppy 4/9, 3/5, 7/2
and the like), and a few look like labeling errors. The largest off-diagonal confusion-matrix cells
are pairs like 4↔9, 3↔5 and 7↔2.

### Step 12: Multi-label vs. multiclass

**Goal:** a second output head type: $K$ independent sigmoids + mean binary cross-entropy from logits
(reuse 01-03's stable loss). Train a 784-64-3 network on three labels derived from the digit:
"is even", "is ≥ 5", "is prime (2, 3, 5, 7)".

✅ **Checkpoint:** each label reaches high accuracy (roughly 97%+ each). The gradient check from Step 7
passes for the sigmoid-BCE head. In `NOTES.md`, explain why softmax would be wrong here.

### Step 13: Promote to `core/`

Move into `core/` as `nn_basic`: `Dense` with forward/backward, activations, softmax-CE and
sigmoid-BCE from logits (02-02 adds MSE for linear outputs), He/uniform initialization
with your `Rng`, the SGD training loop, `predict`/`predict_proba`, and the gradient-check helper.
Move the `idx` loader as `idx`. Add tests: gradient checks per activation/loss, and the
IDX error cases.

✅ **Checkpoint:** a 30-line program trains MNIST to about 97–98% using only `core/`.

## Experiments

1. **Sigmoid vs. ReLU hidden layers.** Same architecture, same learning rate. Compare validation
   curves for the first 5 epochs. Which learns faster, and why (look at $g'$)?
2. **Width and depth.** 784-32-10, 784-128-10, 784-128-64-10, 784-256-128-10. Accuracy and
   seconds per epoch for each. Where do the returns diminish?
3. **Learning rate and batch size.** $\eta \in \{0.01, 0.1, 0.5\}$ × batch $\in \{16, 64, 256\}$
   (fewer epochs is fine). What diverges? How does the loss curve's noise change with batch size?
4. **Zero initialization.** Initialize all weights to 0. Record what happens and explain it using symmetry.
5. **No hidden layer.** 784-10 softmax regression is a linear model. Expect roughly 92% test
   accuracy. How much does the hidden layer buy?
6. **Precision trap.** Compute softmax-CE naively (`log(softmax(z))`) and train with a large learning
   rate. Do you ever see `inf` or `nan`? With the log-sum-exp version?

## Common pitfalls

- **Double-dividing by the batch size**, once in $G^{[L]}$ and again in `dW`. The gradient check catches it.
- **Bias gradient shape:** `db` must be the column sums of $G$ (1×n), not the row sums.
- **Caching the wrong thing:** the backward pass needs the *input* of each layer. If you reuse a buffer
  that later layers overwrite, gradients are silently wrong.
- **Forgetting to shuffle between epochs**, or shuffling X and Y independently.
- **Big-endian headers read as little-endian:** counts like 1,625,948,160 instead of 60,000.
- **Pixels left in 0–255:** the network trains badly or diverges.
- **Evaluating on the test set during tuning.** Use the validation split.
- **Slow epochs from a cache-hostile matmul** (i-j-k order, or `At_times` implemented as an explicit
  transpose each step). Profile once before blaming the math.

## Stretch goals

- **Momentum** SGD ($\beta = 0.9$) and a step learning-rate decay. Compare epochs-to-97%. (Full
  optimizer zoo in 05-02.)
- **Fashion-MNIST** (`data/fashion-mnist/`) with the same network: expect a noticeably lower accuracy than MNIST.
- Multithread the batch forward/backward with `std::thread` by splitting the batch rows and summing the
  gradients. Measure the speed-up on 4 cores.
- Draw your own digit (any paint program → PGM, 28×28, white on black, centered) and classify it. Note how
  much centering and thickness matter.

## Done when

- [ ] The `idx` loader validates headers and sizes. Its error-case tests pass.
- [ ] Hand-set coffee and XOR networks with decision-region plots are in `out/`.
- [ ] The linear-collapse demonstration matches to $10^{-12}$ (optional Step 5).
- [ ] Gradient checks pass for Dense + {sigmoid, ReLU, linear} and both output losses.
- [ ] The tiny-overfit test reaches 100% on 100 images.
- [ ] MNIST test accuracy in the roughly 97–98% range, with loss/accuracy curves and time per epoch in `NOTES.md`.
- [ ] Weight tiles, the misclassification gallery and the 10×10 confusion matrix are in `out/`.
- [ ] `idx` and `nn_basic` are promoted to `core/` with tests.

## Self-check quiz

**Before you start**

1. $A$ is $B\times n_\text{in}$ and $W$ is $n_\text{out}\times n_\text{in}$. What are the shapes of $AW^\top$
   and of $G^\top A$ for $G$ of shape $B\times n_\text{out}$?

   <details><summary>Answer</summary>

   $AW^\top$ is $B\times n_\text{out}$ (one row of outputs per example). $G^\top A$ is
   $n_\text{out}\times n_\text{in}$, the same shape as $W$, which is why it can be a weight gradient.

   </details>

2. In 01-03, why did the gradient of the logistic loss with respect to the logit come out as simply
   $f - y$?

   <details><summary>Answer</summary>

   The loss's derivative with respect to $f$ is $\frac{f-y}{f(1-f)}$, and the sigmoid's derivative
   $f(1-f)$ cancels the denominator. You will see the same cancellation for softmax.

   </details>

3. How much memory do the 60,000 MNIST training images take as `uint8`, and as `double`?

   <details><summary>Answer</summary>

   $60{,}000 \times 784 \approx 47$ MB as bytes, and 8 times that, about 376 MB, as `double`. Both fit
   in RAM, but the factor 8 is one reason course 04 switches to `float`.

   </details>

**After you finish**

1. How many trainable parameters does the 784-128-64-10 network have? Compare with the 50,000
   training images.

   <details><summary>Answer</summary>

   $784\cdot128 + 128 + 128\cdot64 + 64 + 64\cdot10 + 10 = 109{,}386$, about twice the number of training
   images. Yet it generalizes to about 97–98%, so "more parameters than examples" does not by
   itself mean hopeless overfitting.

   </details>

2. Predict what happens if every weight starts at the same nonzero constant (biases 0).

   <details><summary>Answer</summary>

   All units in a hidden layer compute the same value and receive the same gradient, so they stay
   identical forever. The network behaves as if each hidden layer had a single unit, and accuracy
   stalls far below 97%.

   </details>

3. Predict what happens if you forget the $1/B$ in $G^{[L]}$ but keep a learning rate of 0.1 with
   batch size 64.

   <details><summary>Answer</summary>

   The gradient is 64 times too large, so the effective learning rate is 6.4. Training most likely
   diverges to `nan` within a few steps. The gradient check would also fail by exactly a factor of $B$.

   </details>

4. Why is the occasional gradient-check failure in a ReLU network not a bug?

   <details><summary>Answer</summary>

   ReLU has a kink at 0. If a pre-activation lies within $h$ of 0, the central difference straddles the
   kink and averages two different slopes, while the analytic gradient uses one of them. Smooth
   activations avoid this.

   </details>

5. Estimate the time of one MNIST epoch with your `double` matmul running at about one billion
   multiply-adds per second.

   <details><summary>Answer</summary>

   About $3 \times 109{,}000 \times 50{,}000 \approx 1.6\times10^{10}$ multiply-adds, so roughly 15–20
   seconds. If yours takes minutes, look at loop order and at hidden transposes first.

   </details>

6. Why would softmax be wrong for the labels "is even", "is ≥ 5" and "is prime"?

   <details><summary>Answer</summary>

   The labels are not mutually exclusive (7 is odd, ≥ 5 and prime). Softmax forces the three
   probabilities to sum to 1, so it cannot say "yes" to two of them at once. Independent sigmoids can.

   </details>

7. Validation accuracy is 97.8% while training accuracy is 99.9%. What does the gap mean, and what
   would you try first?

   <details><summary>Answer</summary>

   The model fits the training set better than it generalizes: a variance problem, still modest here.
   L2 regularization, early stopping or more (augmented) data are the usual fixes, and 02-02 shows how
   to choose among them.

   </details>

## Further reading

- Andrew Ng, *Machine Learning Specialization*, Course 2, Week 1 ("Neural network layer", "Forward
  propagation", "Inference in code", "Forward prop in a single layer", "How neural networks are
  implemented efficiently") and Week 2
  ("Training details", "Alternatives to the sigmoid activation", "Why do we need activation functions?",
  "Multiclass", "Softmax", "Improved implementation of softmax", "Classification with multiple outputs",
  "Advanced optimization", "Computation graph", "Larger neural network example").
- D. E. Rumelhart, G. E. Hinton, R. J. Williams, "Learning representations by back-propagating errors",
  *Nature* 323, 1986.
- Y. LeCun, L. Bottou, Y. Bengio, P. Haffner, "Gradient-Based Learning Applied to Document Recognition",
  *Proceedings of the IEEE* 86(11), 1998 (MNIST).
- K. He, X. Zhang, S. Ren, J. Sun, "Delving Deep into Rectifiers", ICCV 2015 (He initialization).
- I. Goodfellow, Y. Bengio, A. Courville, *Deep Learning* (2016), Chapter 6 (deep feedforward networks,
  back-propagation).
- M. Nielsen, *Neural Networks and Deep Learning* (online book, 2015), Chapters 1–2.
