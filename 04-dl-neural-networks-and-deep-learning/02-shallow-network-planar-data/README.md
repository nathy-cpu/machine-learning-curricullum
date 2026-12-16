# 04-02: Shallow Network on Planar Data

> A two-petal "flower" in the plane that no straight line can separate. Logistic regression
> scores about a coin flip on it. A network with one hidden layer of four tanh units gets 90% or
> a bit more. You derive every gradient of that network on paper using the computation graph, implement
> it in `float` on top of your 04-01 `gemm`, verify it numerically, and then use it as a lab.
> You will see why zero initialization fails, how hidden-layer size changes the decision
> boundary, and how tanh, sigmoid and ReLU compare as hidden activations.

**Syllabus coverage:** DL1 module 3 (shallow networks, activation functions,
backpropagation, random initialization) · **Prerequisites:** 04-01 (`gemm`, layout
convention), 01-03 (decision-boundary plots), 02-01 (you have done MLP backprop once) ·
**Dataset:** synthetic 2-D datasets you generate (flower, noisy circles, moons, blobs, Gaussian
quantiles) · **New in core/:** nothing mandatory (a small float matrix wrapper stays
project-local; dataset generators may be promoted) · **Estimated time:** 10–15 h · **Core
path:** ~7–10 h (all steps except 9, 11, 12); full: ~10–15 h

## What you will learn

- Network representation and notation: layers $[l]$, units, $a^{[l]}$, $W^{[l]}$, $b^{[l]}$,
  "a 2-layer network" (input layer not counted).
- The vectorized forward pass for a whole batch, with dimension checks at every line.
- Backpropagation for a shallow net derived on a computation graph, in the curriculum's row
  layout.
- Activation functions and their derivatives, why tanh usually beats sigmoid in hidden
  layers, and why ReLU took over in deep nets.
- Why weights must be randomly initialized (symmetry breaking), and why *small* random values
  matter for saturating activations.
- How model capacity (hidden units) shows up in decision boundaries.

## Background

### Notation and the forward pass

A 2-layer network (one hidden layer with $n_h$ units, one output unit) on input
$x\in\mathbb{R}^{n_x}$ ($n_x = 2$ here). In the course's column layout for one example:
$$z^{[1]} = W^{[1]}x + b^{[1]},\quad a^{[1]} = g^{[1]}(z^{[1]}),\quad z^{[2]} = W^{[2]}a^{[1]} + b^{[2]},\quad \hat y = a^{[2]} = \sigma(z^{[2]}).$$
Shapes: $W^{[1]}: n_h \times n_x$, $b^{[1]}: n_h \times 1$, $W^{[2]}: 1 \times n_h$,
$b^{[2]}: 1\times 1$.

In **your** row layout (04-01), with a batch $X \in \mathbb{R}^{m \times n_x}$:
$$Z_1 = XW_1^\top + b_1^\top \;(m\times n_h),\quad A_1 = \tanh(Z_1),\quad Z_2 = A_1W_2^\top + b_2\;(m\times1),\quad A_2 = \sigma(Z_2).$$
The bias is added to every row (broadcast). Cost: binary cross-entropy averaged over $m$, as in
04-01.

Why do you need the nonlinearity at all? Without $g^{[1]}$, the composition
$W_2(W_1x+b_1)+b_2$ is still linear in $x$. Any number of linear layers collapses to one, and
you are back to logistic regression. (A linear activation is only sensible in the output layer
of a regression model.)

### Activation functions and their derivatives

| $g(z)$ | Formula | $g'(z)$ in terms of $a = g(z)$ | Range | Notes |
| --- | --- | --- | --- | --- |
| sigmoid | $1/(1+e^{-z})$ | $a(1-a)$ | $(0,1)$ | output layer for binary classification; max slope 0.25 |
| tanh | $(e^z - e^{-z})/(e^z+e^{-z})$ | $1 - a^2$ | $(-1,1)$ | zero-centred; $\tanh(z) = 2\sigma(2z)-1$ |
| ReLU | $\max(0,z)$ | $1$ if $z>0$ else $0$ | $[0,\infty)$ | no saturation for $z>0$; "dead" units if always $z<0$ |
| leaky ReLU | $\max(0.01z, z)$ | $1$ or $0.01$ | $\mathbb{R}$ | avoids dead units |

*Exercise:* derive the sigmoid and tanh derivatives yourself and express them via $a$. Storing
$a$ instead of $z$ during forward is enough for backward with both.

**Why tanh in hidden layers?** Its outputs are centred around 0, so the next layer sees inputs
with mean roughly zero. With sigmoid, every hidden output is positive. The gradients of all
of a downstream unit's weights $dW_{2,j} \propto \sum_i dz_i\,a_{ij}$ then share the sign of
$dz$ for each example, which makes the optimization zig-zag. tanh also has a max slope of 1
vs. 0.25. Both saturate for $|z|\gg1$, where $g'\approx0$ and learning stalls, so initialization
scale matters.

### Backpropagation for the shallow network

*Exercise (on paper, before any code):* draw the computation graph
$X \to Z_1 \to A_1 \to Z_2 \to A_2 \to J$ with $W_1, b_1, W_2, b_2$ as leaves. Derive
$dZ_2, dW_2, db_2, dA_1, dZ_1, dW_1, db_1$ in the course's column layout, then translate to
the row layout with 04-01's table. Write the shape next to every quantity. If two shapes
don't match, the formula is wrong.

<details><summary>Check your derivation</summary>

Column layout (course), $X: n_x\times m$:
$$dZ^{[2]} = A^{[2]} - Y,\quad dW^{[2]} = \tfrac1m dZ^{[2]}A^{[1]\top},\quad db^{[2]} = \tfrac1m\textstyle\sum_{\text{cols}} dZ^{[2]},$$
$$dZ^{[1]} = W^{[2]\top}dZ^{[2]} \odot (1 - A^{[1]2}),\quad dW^{[1]} = \tfrac1m dZ^{[1]}X^\top,\quad db^{[1]} = \tfrac1m\textstyle\sum_{\text{cols}} dZ^{[1]}.$$

Row layout (yours), $X: m\times n_x$:
$$dZ_2 = A_2 - Y\;(m\times1),\quad dW_2 = \tfrac1m dZ_2^\top A_1\;(1\times n_h),\quad db_2 = \tfrac1m\textstyle\sum_{\text{rows}} dZ_2,$$
$$dZ_1 = (dZ_2W_2)\odot(1 - A_1\odot A_1)\;(m\times n_h),\quad dW_1 = \tfrac1m dZ_1^\top X\;(n_h\times n_x),\quad db_1 = \tfrac1m\textstyle\sum_{\text{rows}} dZ_1.$$

Here the $\frac1m$ lives in $dW, db$, with $dZ$ meaning the per-example derivative. An
equivalent convention puts the $\frac1m$ into $dZ_2$ directly. Pick one and stick to it.
For a sigmoid hidden layer replace $(1-A_1^2)$ by $A_1\odot(1-A_1)$; for ReLU use
$\mathbb{1}[Z_1>0]$.
</details>

### Random initialization and symmetry

If $W_1 = 0$ (or every row of $W_1$ is equal), every hidden unit computes the same function, so
they all receive the same gradient and stay identical forever. The network behaves like one
with a single hidden unit, no matter how large $n_h$ is. *Exercise:* prove this by
induction over gradient steps. (Zero biases are fine: the asymmetry in $W$ is enough.)
Initialize $W$ with small random values such as $\mathcal{N}(0, 0.01^2)$, the course's
`* 0.01`. Large values push tanh/sigmoid into saturation, where gradients vanish. 05-01
replaces the magic 0.01 with Xavier/He scaling.

## The data

You generate everything with your seeded `rng`. Each generator returns $X$ ($m\times 2$ float)
and $Y$ ($m\times 1$, values 0/1).

- **Flower (the course's planar dataset):** $m = 400$, 200 per class, "max ray" $a = 4$. For
  class $j\in\{0,1\}$, draw $N=200$ angles $t$ evenly spaced over
  $[\,3.12j,\ 3.12(j+1)\,]$, add $\mathcal{N}(0, 0.2^2)$ noise to each $t$, set
  $r = a\sin(4t) + \mathcal{N}(0,0.2^2)$, and emit the point $(r\sin t,\ r\cos t)$. Because
  $\sin(4t)$ changes sign, negative radii throw points to the opposite side, so each class
  ends up as alternating petals. Plot it and check you get a symmetric multi-petal flower in
  two colours.
- **Noisy circles:** outer circle radius 1, inner radius 0.5 (one class each), Gaussian noise
  $\sigma\approx0.05$–$0.1$.
- **Moons:** two interleaving half circles: $(\cos t, \sin t)$ and $(1-\cos t,\ 0.5-\sin t)$ for
  $t\in[0,\pi]$, plus noise $\sigma\approx0.1$–$0.2$.
- **Blobs:** two (or more, merged into two labels) isotropic Gaussian clusters.
- **Gaussian quantiles:** sample 2-D standard normals and label by whether
  $\|x\|^2 < 2\ln 2$ (the median of a $\chi^2_2$), which gives concentric classes of equal size.

These are tiny, so train on the whole set and report *training* accuracy, as the course does.
The point here is capacity and optimization, not generalization. (For one experiment, generate
a second, independent sample from the same generator as a test set and see what changes.)

## Step-by-step

### Step 1: A minimal float matrix wrapper

**Goal:** just enough linear algebra to write the network readably. The real `Tensor` arrives in
04-03, so don't over-build this.

A `struct Mat { int rows, cols; std::vector<float> v; }` with `operator()(r,c)`, and free
functions that call your `gemm`: `matmul(A, B, trans_a, trans_b)`, `add_row_broadcast(Z, b)`,
`sum_rows(M)`, elementwise apply/multiply, and a `check_shape(M, r, c, "name")` that throws with
both shapes in the message.

✅ **Checkpoint:** unit tests for each function against hand-computed $2\times3$ examples.
`matmul(A, B, false, true)` equals `matmul(A, transpose(B))`.

### Step 2: Dataset generators and scatter plots

Implement the five generators and plot each with your `plot` scatter (two colours, fixed axes).

✅ **Checkpoint:** `out/datasets.ppm` (or five images) shows the flower petals, two rings,
two moons, two blobs and a disc-inside-a-ring. Same seed → identical image.

### Step 3: Logistic-regression baseline

Reuse your 04-01 code (it's a 1-unit net with no hidden layer) or 01-03's. Train on the flower
and draw the decision boundary with your 01-03 decision-region plot: evaluate the model on a
grid, colour regions, then overlay the points.

✅ **Checkpoint:** accuracy is roughly **45–55%**, depending on the sample (on the course's
exact sample it is 47%; over 40 seeds of this generator, 44–56% with a median of 48%). The boundary is a
straight line through the flower. Write one sentence on why no setting of $(w,b)$ can do better
than roughly chance here.

### Step 4: Parameters and initialization

`struct Params { Mat W1, b1, W2, b2; }` with `init_params(n_x, n_h, n_y, rng, scale)`.
Draw $W$ from $\mathcal{N}(0,\text{scale}^2)$ (default 0.01) and set $b = 0$.

✅ **Checkpoint:** shapes print as `W1 4x2, b1 4x1 (or 1x4), W2 1x4, b2 1x1` for $n_h = 4$. Two
calls with the same seed give identical parameters.

### Step 5: Forward pass and cost

`forward(X, params) → cache {Z1, A1, Z2, A2}` and `cost(A2, Y)`. Assert shapes on every line.
Compute the cost stably. You can either clamp $A_2$ or compute BCE from $Z_2$ as in 04-01.

✅ **Checkpoint:** with tiny random weights, $A_2 \approx 0.5$ everywhere and the cost is
$\approx \ln 2 = 0.693$. Hand-compute the forward pass for one example with a $n_h=2$ net and
fixed weights, and match it to 1e-6.

### Step 6: Backward pass and a finite-difference check

Implement `backward(X, Y, cache, params) → grads` from your derivation. Then write a simple
numerical check: for each parameter entry $\theta_i$, compute
$(J(\theta_i+\varepsilon) - J(\theta_i-\varepsilon))/(2\varepsilon)$ and compare with your analytic
gradient using the relative error $\|g - g_{\text{num}}\| / (\|g\| + \|g_{\text{num}}\|)$.

Hints: in `float`, use $\varepsilon \approx 10^{-3}$ and accumulate the cost in `double`. Expect
relative errors around $10^{-4}$–$10^{-3}$ even when the code is right, because float rounding
limits precision. A real bug usually shows up as $10^{-1}$ or worse. (05-01 builds a proper
`gradcheck` in `double` with much tighter thresholds.) Use a small $m$ (e.g. 10) and $n_h = 3$.

✅ **Checkpoint:** relative error ≲ $10^{-3}$ for each of $W_1, b_1, W_2, b_2$ separately.
Introduce a deliberate bug (drop the $(1-A_1^2)$ factor) and watch the error jump. Then compare
your forward and backward with the answer keys `checks/04-02_shallow_tanh.txt` and
`checks/04-02_shallow_sigmoid.txt` (format: `checks/README.md`).

### Step 7: Training loop on the flower

Batch gradient descent: forward, cost, backward, update, logging the cost every 1,000
iterations. The course uses learning rate ≈ 1.2 for 10,000 iterations with $n_h = 4$. Start
there and adjust if your cost diverges.

✅ **Checkpoint:** cost drops from ~0.69 to roughly 0.15–0.25. Training accuracy is **roughly
90–95%** (on the course's exact sample: 90.75%, cost 0.218; most seeds of this generator land at
91–96%). Now and then a seed gets stuck in a poor local minimum near 70%: rerun with another
initialization seed before you debug. The decision boundary plot shows curved regions that
follow the petals. 10,000
iterations on 400 points should take about a second or less.

### Step 8: Zero initialization fails

Train with `scale = 0` (all weights zero). After training, print $W_1$.

✅ **Checkpoint:** all rows of $W_1$ are identical (in fact $W_1$ and $W_2$ stay exactly
zero: work out why from $A_1 = \tanh(0) = 0$ and $dZ_1 = (dZ_2W_2)\odot\dots$ with $W_2=0$).
Only $b_2$ learns, so every prediction is the same and accuracy is about 50%. Then initialize $W_1$ randomly but set all rows equal. The rows stay equal.
Your symmetry proof, confirmed.

### Step 9: Initialization scale (optional)

Train with scales $0.01, 0.1, 1, 10$.

✅ **Checkpoint:** at scale 10 the hidden tanh units start saturated. Plot a histogram of
$Z_1$ at iteration 0 for each scale, and you should see the problem. Training is slower or
gets stuck. Record final cost/accuracy for each. 05-01 revisits this with deep nets.

### Step 10: Hidden-layer size sweep

Train with $n_h \in \{1, 2, 3, 4, 5, 20, 50\}$ (same seed, same iterations) and compose the
seven decision-boundary plots (plus the logistic-regression one) into one grid image with your
`image` grid function from 03-01, titled with $n_h$ and accuracy.

✅ **Checkpoint:** $n_h = 1, 2$ give poor boundaries (roughly 67–71% accuracy). From
$n_h\approx 3$ on, accuracy is around 90–95%. Large $n_h$ doesn't help much on this
data, and boundaries may become more wiggly around noisy points (an early look at
overfitting). Your exact numbers will differ by seed. Describe the trend, not a single number.

### Step 11: Activation comparison (optional)

Make the hidden activation a parameter (`enum class Act { Tanh, Sigmoid, ReLU, LeakyReLU }`)
and update the backward factor accordingly. For each, train $n_h = 4$ on the flower with a
learning rate tuned roughly (try 3–4 values, keep the best) and plot cost curves together.

✅ **Checkpoint:** tanh and ReLU both reach good accuracy. Sigmoid usually trains slower at the
same learning rate (smaller max slope, non-centred outputs). ReLU boundaries look piecewise
linear (polygonal). With only 4 ReLU units some may die (always $z\le0$); count the dead
units after training.

### Step 12: The other datasets (optional)

Run the best configuration on circles, moons, blobs and Gaussian quantiles, then logistic
regression on the same data. Put all boundaries in one grid.

✅ **Checkpoint:** logistic regression does fine on blobs (linearly separable) and fails on
circles and quantiles. The shallow net handles all of them. Moons is in between for logistic
regression, mostly right with a slanted line.

## Experiments

Answer in `NOTES.md`, with plots:

1. **Learning rate:** for $n_h=4$, try learning rates 0.01, 0.1, 0.5, 1.2, 3, 10. What diverges, what
   crawls? Is the best learning rate the same for tanh and ReLU?
2. **Hidden size vs. noise:** regenerate the flower with radial noise 0.4 instead of 0.2. Does the
   best $n_h$ change? Evaluate on an independent second sample. Does $n_h=50$ now do worse than
   $n_h=4$ on the fresh sample?
3. **What do hidden units compute?** For $n_h = 4$ (tanh), plot each hidden unit's activation
   $a^{[1]}_j(x)$ over the plane as a heatmap or contour. Each is a soft linear split (a tanh
   ramp along one direction). Explain how the output unit combines four ramps into the petal
   shape.
4. **Loop count:** how many iterations until accuracy stops improving? Plot accuracy vs.
   iterations next to cost vs. iterations. Do they plateau at the same point?
5. **Deeper vs. wider (preview):** add a second hidden layer by hand (just extend your derivation)
   and compare a 4-4 net with a single 8-unit layer. Notice how tedious and error-prone manual
   backprop becomes. That is the motivation for 04-03.

## Common pitfalls

- Mixing up the column and row layouts halfway through. Assert shapes on *every* matrix,
  every time, until you trust the code.
- Bias broadcast along the wrong axis. $b_1$ has one entry per *hidden unit*, added to every
  *row* (example).
- Forgetting $\frac1m$ in one gradient but not the others. The gradient check catches this.
- Using $Z_1$ where the derivative needs $A_1$ (or vice versa) in $1-A_1^2$.
- Plotting the decision boundary in a different coordinate range than the data. Compute the grid
  from the data's bounding box plus a margin.
- Drawing the boundary with the training loop's parameters from before the last update.
- Reporting a single lucky seed. Run 3–5 seeds for any claim you write down.

## Stretch goals

- Multi-class planar data (e.g. a 3-class spiral) with a softmax output layer. You derived
  softmax-CE in 02-01, so reuse that derivation.
- Animate training: save the decision boundary every 500 iterations and view the frame
  sequence.
- Mini-batch gradient descent on the flower (preview of 05-02). How noisy is the cost curve?
- Visualize the cost landscape along two random directions in parameter space around the
  trained solution.

## Done when

- [ ] Five dataset generators, plotted, reproducible by seed.
- [ ] Paper derivation of the shallow-net backward pass written in `NOTES.md` (photo or
      transcription) in both layouts.
- [ ] Finite-difference check passes for all four parameter groups, and catches a planted bug.
- [ ] Flower: logistic regression ~chance, $n_h=4$ tanh net roughly 90%, both boundaries
      plotted.
- [ ] Zero-init failure demonstrated, with the identical-rows evidence.
- [ ] Hidden-size grid in `out/` (plus the activation comparison if you did optional Step 11).
- [ ] **Promote to `core/`** (optional): the 2-D dataset generators (e.g. `core/datasets2d`)
      are reused in 05-01 and 05-02. The `Mat` wrapper stays project-local and is superseded by
      `Tensor` in 04-03.

## Self-check quiz

**Before you start**

1. What is the derivative of $\tanh$ expressed through its output $a = \tanh(z)$?

   <details><summary>Answer</summary>

   $1 - a^2$. That's why caching $A_1$ in the forward pass is enough for the backward pass.

   </details>

2. Why can't logistic regression do much better than chance on the flower dataset?

   <details><summary>Answer</summary>

   Its decision boundary is a single straight line, and each class consists of petals on opposite sides of the origin. Any line cuts through petals of both colours, so roughly half the points end up on the wrong side.

   </details>

3. In the row layout, $W_1$ is $n_h \times n_x$ and $X$ is $m \times n_x$. What shape is $dW_1$, and which product gives it?

   <details><summary>Answer</summary>

   $n_h \times n_x$, the same shape as $W_1$: $dW_1 = \frac1m dZ_1^\top X$, an $(n_h\times m)(m\times n_x)$ product.

   </details>

**After you finish**

1. Quick estimate: how many parameters does the 2-4-1 network have?

   <details><summary>Answer</summary>

   $W_1$: 8, $b_1$: 4, $W_2$: 4, $b_2$: 1, so 17 in total. Fitting 400 points with 17 parameters leaves little room to overfit, which is why train accuracy is a fair measure here.

   </details>

2. With $n_h = 1$ the network gets about 70%, while logistic regression gets about 48%. Yet both draw a straight-line decision boundary. Why the difference?

   <details><summary>Answer</summary>

   The output $\sigma(w_2\tanh(w_1^\top x + b_1) + b_2)$ is a monotone function of $w_1^\top x$, so the boundary is still a line. The difference is the loss: tanh saturates, so each badly misclassified point contributes a bounded loss, and the optimizer can place the line to separate one pair of petals well. Logistic regression's loss grows linearly with how far a point is on the wrong side, so far-away points dominate its fit.

   </details>

3. Predict the gradient-check result if you forget the $\frac1m$ in $dW_1$ only (with $m = 10$).

   <details><summary>Answer</summary>

   $dW_1$ is 10× too large. The relative error $\|g - g_\text{num}\| / (\|g\| + \|g_\text{num}\|)$ becomes $9/11 \approx 0.8$ for $W_1$, while the other groups still pass. That is why you check per parameter group.

   </details>

4. Why does initialization scale 10 make training slow or stuck with tanh hidden units?

   <details><summary>Answer</summary>

   With $|x|$ of a few units, $z_1 = W_1 x$ has magnitudes in the tens, where $\tanh' = 1 - a^2 \approx 0$. The gradient through $(1 - A_1^2)$ is nearly zero, so $W_1$ barely moves.

   </details>

5. Why are ReLU decision boundaries polygonal while tanh boundaries are smooth?

   <details><summary>Answer</summary>

   A ReLU network computes a piecewise-linear function of $x$, so its zero level set is made of straight segments. tanh is smooth, so the level set is a smooth curve.

   </details>

6. Why must you use $\varepsilon \approx 10^{-3}$, not $10^{-7}$, for a finite-difference check in `float`?

   <details><summary>Answer</summary>

   `float` carries about 7 significant digits. With $\varepsilon = 10^{-7}$, $J(\theta+\varepsilon) - J(\theta-\varepsilon)$ is below the cost's rounding error, so the difference is mostly noise. The roundoff term grows like $\epsilon_\text{mach}/\varepsilon$ while the truncation term shrinks like $\varepsilon^2$, and in float the balance point is around $10^{-3}$.

   </details>

7. Why does tanh usually train faster than sigmoid as the hidden activation at the same learning rate?

   <details><summary>Answer</summary>

   tanh's outputs are zero-centred, so the next layer's weight gradients don't all share one sign per example, which avoids zig-zagging. Its maximum slope is also 1 instead of 0.25, so gradients flowing back are up to 4× larger.

   </details>

## Further reading

- Deep Learning Specialization, Course 1, Week 3: "Neural Network Representation", "Computing a
  Neural Network's Output", "Vectorizing Across Multiple Examples", "Activation Functions",
  "Why do you need Non-Linear Activation Functions?", "Derivatives of Activation Functions",
  "Backpropagation Intuition", "Random Initialization".
- I. Goodfellow, Y. Bengio, A. Courville, *Deep Learning*, MIT Press, 2016. Ch. 6 (Deep
  Feedforward Networks), especially 6.3 (hidden units) and 6.5 (back-propagation).
- Y. LeCun, L. Bottou, G. Orr, K.-R. Müller, "Efficient BackProp", in *Neural Networks: Tricks
  of the Trade*, 1998. Why zero-centred activations and inputs help.
- G. Cybenko, "Approximation by Superpositions of a Sigmoidal Function", *Mathematics of
  Control, Signals and Systems*, 1989 (universal approximation).
