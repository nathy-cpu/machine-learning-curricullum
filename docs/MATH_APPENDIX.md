# Math appendix

A reference for the math the guides use, beyond standard calculus and linear algebra:
matrix calculus in the form backprop needs, the probability behind the loss functions, a
few optimization facts, and floating-point numerics. Each section lists where it's used.

Notation follows [CONVENTIONS.md](CONVENTIONS.md): examples are **rows**, a batch is an
$m \times n$ matrix $X$, a dense layer computes $Z = XW^\top + b$ with $W \in \mathbb{R}^{n_\text{out} \times n_\text{in}}$.

---

## 1. Matrix calculus for backprop

*Used in: 01-02, 02-01, 04-02, 04-03 and every DL project after it.*

### Gradients have the shape of the thing they're a gradient of

For a scalar loss $L$ and a tensor $T$, $\bar T := \partial L/\partial T$ has the same shape as
$T$. Backprop never needs full Jacobians: each op receives $\bar Y$ (the gradient w.r.t. its
output) and returns $\bar X$ for each input. This is the **vector-Jacobian product** (VJP):
$\bar X = J^\top \bar Y$, computed without forming $J$.

A practical way to derive any VJP: write $dL = \langle \bar Y, dY \rangle$ (sum of elementwise
products), expand $dY$ in terms of $dX$, and rearrange into $\langle \text{something}, dX\rangle$.
The "something" is $\bar X$. This avoids index soup and gets the transposes right.

### The VJPs you'll derive most often

| Forward | Backward |
| --- | --- |
| $Y = X + B$ (same shape) | $\bar X = \bar Y$, $\bar B = \bar Y$ |
| $Y = X + b$ ($b$ broadcast over rows) | $\bar X = \bar Y$, $\bar b = \sum_\text{rows} \bar Y$ |
| $Y = X \odot B$ | $\bar X = \bar Y \odot B$, $\bar B = \bar Y \odot X$ |
| $Y = XW^\top$ | $\bar X = \bar Y W$, $\bar W = \bar Y^\top X$ |
| $C = AB$ | $\bar A = \bar C B^\top$, $\bar B = A^\top \bar C$ |
| $y = \sum_{ij} X_{ij}$ | $\bar X = \bar y \cdot \mathbf{1}$ |
| $y = \frac1N\sum X$ | $\bar X = \frac{\bar y}{N}\mathbf{1}$ |
| $Y = f(X)$ elementwise | $\bar X = \bar Y \odot f'(X)$ |
| $Y = X^\top$, reshape, permute | apply the inverse transpose/reshape to $\bar Y$ |
| $Y = [X_1; X_2]$ (concat) | split $\bar Y$ into the matching pieces |
| $T$ used in two places | **sum** the gradients from both uses |

**Broadcasting rule:** if an operand was broadcast along some axes in the forward pass, its
gradient is the sum of the upstream gradient over those axes. Bias gradients, BatchNorm's
$\bar\gamma$ and $\bar\beta$, and LayerNorm's parameters are all instances of this.

### Elementwise derivatives

| $f(z)$ | $f'(z)$ | Note |
| --- | --- | --- |
| $\sigma(z) = 1/(1+e^{-z})$ | $\sigma(z)(1-\sigma(z))$ | expressed through the output |
| $\tanh z$ | $1 - \tanh^2 z$ | expressed through the output |
| $\operatorname{ReLU}(z) = \max(0,z)$ | $1$ if $z>0$ else $0$ | undefined at 0; pick 0 |
| leaky ReLU, slope $a$ | $1$ or $a$ | |
| $\operatorname{softplus}(z) = \log(1+e^z)$ | $\sigma(z)$ | |
| $\log z$ | $1/z$ | |
| $\sqrt{z}$ | $1/(2\sqrt z)$ | |

### Softmax and cross-entropy

For one row, $p_i = e^{z_i}/\sum_j e^{z_j}$. The Jacobian is
$\partial p_i/\partial z_j = p_i(\delta_{ij} - p_j)$, i.e. $J = \operatorname{diag}(p) - pp^\top$.
With cross-entropy $L = -\sum_i y_i \log p_i$ and a one-hot (or any probability vector) $y$:

$$\frac{\partial L}{\partial z} = p - y.$$

Averaged over a batch of $m$ rows the gradient is $(P - Y)/m$. Always compute the fused
version from logits: $\log p_i = z_i - \operatorname{LSE}(z)$ with
$\operatorname{LSE}(z) = \max_j z_j + \log\sum_j e^{z_j - \max_k z_k}$.

Binary case: $L = -[y\log\sigma(z) + (1-y)\log(1-\sigma(z))]$ gives
$\partial L/\partial z = \sigma(z) - y$. Stable form: $L = \max(z,0) - zy + \log(1+e^{-|z|})$.

### Normalization layers

For BatchNorm over a batch (per feature) or LayerNorm over features (per row), with
$\hat x = (x-\mu)/\sqrt{\sigma^2+\varepsilon}$ and $N$ elements in the normalized group:

$$\bar x = \frac{1}{N\sqrt{\sigma^2+\varepsilon}}\left(N\,\bar{\hat x} - \sum \bar{\hat x} - \hat x \sum \bar{\hat x}\odot\hat x\right),$$

where $\bar{\hat x} = \bar y \odot \gamma$ and the sums run over the normalized group.
Derive it once with the $dL = \langle\cdot,\cdot\rangle$ trick. It's a good exercise.

### Reverse vs forward mode

For $f: \mathbb{R}^n \to \mathbb{R}$ (a loss of $n$ parameters), reverse mode (backprop) gets
the whole gradient for about the cost of 2–3 forward passes. Forward mode would need $n$
passes. That's the entire reason deep learning uses backprop. The price is memory: reverse
mode must keep the forward intermediates until the backward pass uses them.

---

## 2. Probability behind the losses

*Used in: 01-01 to 01-03 (losses), 02-03 (entropy), 03-01 (Gaussians), 07-03 (objectness),
08-xx (language models, perplexity).*

### Maximum likelihood

Pick parameters $\theta$ that make the observed data most probable:
$\hat\theta = \arg\max_\theta \prod_i p(y^{(i)} \mid x^{(i)};\theta)$, equivalently
$\arg\min_\theta -\sum_i \log p(y^{(i)}\mid x^{(i)};\theta)$ (the **negative log-likelihood**, NLL).
Most losses are NLLs in disguise:

| Assumed noise model | NLL becomes | Used in |
| --- | --- | --- |
| $y \sim \mathcal N(f(x), \sigma^2)$ | squared error (up to constants) | linear regression, 01-01 |
| $y \sim \operatorname{Bernoulli}(\sigma(z))$ | binary cross-entropy | logistic regression, 01-03 |
| $y \sim \operatorname{Categorical}(\operatorname{softmax}(z))$ | cross-entropy | 02-01 onward |
| $y \sim \operatorname{Laplace}(f(x), b)$ | absolute error | 01-01 stretch |

**L2 regularization is a Gaussian prior.** Maximizing $p(\theta\mid\text{data}) \propto
p(\text{data}\mid\theta)\,p(\theta)$ with $p(\theta) = \mathcal N(0, \tau^2 I)$ adds
$\frac{1}{2\tau^2}\lVert\theta\rVert^2$ to the NLL. That's MAP estimation, and $\lambda$ plays the role of $1/\tau^2$.

### Gaussians

Univariate: $p(x) = \frac{1}{\sqrt{2\pi\sigma^2}}\exp\!\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)$.
Multivariate ($d$ dimensions, covariance $\Sigma$):

$$\log p(x) = -\tfrac12 (x-\mu)^\top \Sigma^{-1}(x-\mu) - \tfrac12\log\det\Sigma - \tfrac d2\log 2\pi .$$

Compute it with a Cholesky factor $\Sigma = LL^\top$: solve $Lv = x-\mu$, then the quadratic
form is $\lVert v\rVert^2$ and $\log\det\Sigma = 2\sum_i \log L_{ii}$. Never invert $\Sigma$ explicitly,
and work in log space. Densities of 20-dimensional data underflow easily. (03-01)

### Information theory

| Quantity | Definition | Meaning |
| --- | --- | --- |
| Entropy | $H(p) = -\sum_x p(x)\log p(x)$ | average surprise; uncertainty of $p$ |
| Cross-entropy | $H(p, q) = -\sum_x p(x)\log q(x)$ | average surprise when you predict $q$ but data follows $p$ |
| KL divergence | $D_\text{KL}(p\Vert q) = \sum_x p(x)\log\frac{p(x)}{q(x)} = H(p,q) - H(p)$ | extra cost of using $q$; $\ge 0$, not symmetric |
| Information gain | $H(Y) - \sum_v \frac{\lvert S_v\rvert}{\lvert S\rvert} H(Y\mid S_v)$ | entropy reduction from a split (02-03) |
| Perplexity | $e^{\text{average NLL per token}}$ (with natural logs) | "effective number of choices" per token (08-xx) |

Minimizing cross-entropy over $q$ is the same as minimizing KL to the data distribution,
because $H(p)$ doesn't depend on the model. Units: natural log gives **nats**, $\log_2$ gives
**bits**. The guides use nats for losses and bits for decision-tree entropy (the course's choice).

### Bayes' rule

$p(a\mid b) = p(b\mid a)\,p(a)/p(b)$. You need it whenever you reason about base rates with
skewed classes: a 99%-accurate detector for a 1% condition is wrong about half the time it
fires (02-02, 03-01).

---

## 3. Optimization facts

*Used in: 01-01 (learning-rate limit), 02-03 (boosting), 03-03 (PCA), 05-02 (optimizers), 09-01 (SVM).*

- **Quadratic model.** Near a minimum, $J(\theta) \approx J(\theta^\star) + \frac12(\theta-\theta^\star)^\top H(\theta-\theta^\star)$.
  Gradient descent converges iff $\alpha < 2/\lambda_{\max}(H)$, and its speed is governed by
  the condition number $\kappa = \lambda_{\max}/\lambda_{\min}$. Feature scaling, momentum, Adam and
  BatchNorm are all, in part, ways to deal with bad conditioning.
- **Convexity.** Linear regression, logistic regression and SVMs have convex costs (one
  minimum). Neural networks don't, but in high dimensions most critical points are saddle
  points rather than bad local minima (05-02).
- **Second-order Taylor expansion.** $\ell(y, \hat y + f) \approx \ell(y,\hat y) + g f + \frac12 h f^2$
  with $g, h$ the first and second derivatives of the loss. XGBoost's leaf weight
  $-G/(H+\lambda)$ is the minimizer of the summed expansion plus an L2 penalty (02-03).
- **Lagrange multipliers and KKT.** Minimizing $f(x)$ subject to $g_i(x) \le 0$: at the optimum,
  $\nabla f + \sum_i \alpha_i \nabla g_i = 0$, $\alpha_i \ge 0$, $\alpha_i g_i(x) = 0$ (complementary
  slackness). In the SVM dual, the examples with $\alpha_i > 0$ are exactly the support vectors (09-01).
- **PCA as an optimization.** The unit vector $u$ maximizing the projected variance $u^\top \Sigma u$
  is the top eigenvector of $\Sigma$ (Lagrangian of the constraint $\lVert u\rVert = 1$). The next
  components are the next eigenvectors, orthogonal to the previous ones. The variance captured
  by component $k$ is $\lambda_k$ (03-03).

---

## 4. Linear algebra you'll lean on

*Used in: 01-02, 03-01, 03-03, 07-04, 08-02.*

- **Symmetric positive definite (SPD)** matrices ($x^\top A x > 0$ for $x\ne0$): covariance
  matrices (when no feature is constant or redundant), $X^\top X$ with full column rank, Gram
  matrices of independent vectors. SPD matrices have a Cholesky factorization $A = LL^\top$,
  the fastest and most stable way to solve $Ax=b$ with them.
- **Eigendecomposition of a symmetric matrix:** $A = Q\Lambda Q^\top$ with orthonormal $Q$
  and real eigenvalues. Jacobi's method rotates pairs of coordinates until off-diagonal
  entries vanish (03-03).
- **The Gram trick.** For $X \in \mathbb{R}^{m\times n}$ with $m \ll n$, the nonzero eigenvalues of
  $X^\top X$ ($n\times n$) equal those of $XX^\top$ ($m\times m$), and if $XX^\top v = \lambda v$ then
  $X^\top v$ is an eigenvector of $X^\top X$ (normalize it). Eigenfaces rely on this (03-03).
- **SVD.** $X = U\Sigma V^\top$; the columns of $V$ are the eigenvectors of $X^\top X$, and the
  singular values are the square roots of its eigenvalues.
- **Gram matrix of features** (style transfer, 07-04): $G = FF^\top$ where each row of $F$ is one
  channel's flattened activations. $G_{kk'}$ measures how often channels $k$ and $k'$ fire together.
- **Cosine similarity:** $\cos(u,v) = u^\top v/(\lVert u\rVert\lVert v\rVert)$. For L2-normalized
  vectors it's the dot product, and $\lVert u-v\rVert^2 = 2 - 2\cos(u,v)$ (07-04, 08-02).
- **Projection onto a direction** $g$ (unit vector): $(u^\top g)g$; removing it,
  $u - (u^\top g)g$ (word-embedding debiasing, 08-02).

---

## 5. Floating-point numerics

*Used everywhere; especially gradient checking (05-01) and losses.*

- **Machine epsilon:** `float` $\approx 1.19\times10^{-7}$, `double` $\approx 2.22\times10^{-16}$.
  Relative rounding error per operation is at most half of that.
- **Catastrophic cancellation:** subtracting nearly equal numbers loses relative precision.
  Examples: $E[x^2]-E[x]^2$ for variance (use two passes or Welford), $\sum xy - m\bar x\bar y$
  for covariance (center first), $1-\cos\theta$ for small angles.
- **Overflow/underflow:** $e^{89}$ overflows `float`, $e^{710}$ overflows `double`. Products of
  many probabilities underflow; work with sums of logs.
- **Log-sum-exp** and **stable sigmoid** ($\sigma(z) = 1/(1+e^{-z})$ for $z\ge0$ and
  $e^z/(1+e^z)$ for $z<0$) prevent both.
- **Finite differences.** Central difference error is $O(h^2)$ truncation plus $O(\varepsilon/h)$
  rounding, minimized near $h \approx \varepsilon^{1/3}$: about $6\times10^{-6}$ in `double`
  (the guides use $10^{-5}$ to $10^{-6}$), about $5\times10^{-3}$ in `float`. That's why
  gradient checks in `float` can't get below roughly $10^{-3}$ relative error.
- **Relative error for gradient checks:** $\lVert g - g'\rVert / (\lVert g\rVert + \lVert g'\rVert)$
  (with a tiny floor in the denominator). Absolute error is meaningless without a scale.
- **Summation order matters.** Floating-point addition isn't associative. Parallel reductions
  give slightly different results depending on partitioning; that's expected. Accumulate
  long sums in `double`.
