# 03-03: PCA & Eigenfaces

> You write a symmetric eigensolver from scratch and use it to find the directions along
> which data varies most. You draw principal axes through a 2-D cloud, squeeze MNIST into
> two dimensions to see the digits separate, rebuild digits from 10, 50 and 100 numbers,
> and then hit a wall: face images have 10,304 pixels, and the covariance matrix is too big.
> The trick that gets around it (Turk & Pentland's eigenfaces, 1991) is the heart of this
> project. You finish with a face recognizer that runs on nothing but projections and
> nearest neighbours.

**Syllabus coverage:** ML 3, module 2 (principal component analysis) · **Prerequisites:**
01-01 (`plot`), 01-02 (`matrix`), 02-01 (`idx`), 03-01 (`image`, `stats`) · **Dataset:**
synthetic 2-D Gaussians, MNIST (`data/mnist/`), AT&T faces (`data/att_faces/`) · **New in
core/:** `eig` (cyclic Jacobi, power iteration with deflation), PCA in `stats`, `matrix`
helpers (Gram matrix, `XᵀX` without explicit transpose, orthonormality check) ·
**Estimated time:** 1–1.5 weeks of evenings (~15–20 h) · **Core path:** ~16 h (all steps
except 3); full: ~18 h

## What you will learn

- What PCA computes: the orthogonal directions of maximum variance, i.e. the eigenvectors of
  the covariance matrix, and why that also minimizes reconstruction error.
- How to compute eigenpairs of a symmetric matrix with the cyclic Jacobi method and with
  power iteration, and how to test an eigensolver.
- Projection, reconstruction, explained variance and how to choose the number of components.
- The Gram-matrix trick for data with more dimensions than examples (eigenfaces).
- PCA for visualization, compression and speeding up learning, and the course's warning not
  to use it to fight overfitting.

## Background

### PCA as variance maximization

Let $X \in \mathbb{R}^{m\times n}$ hold $m$ examples as rows, **mean-centred** (subtract the
column means $\mu$). The sample covariance is $C = \frac1m X^\top X$, symmetric positive
semidefinite. The variance of the data projected onto a unit vector $v$ is
$\frac1m\lVert Xv\rVert^2 = v^\top C v$.

**Exercise (derive):** (a) Maximize $v^\top C v$ subject to $\lVert v\rVert = 1$ with a
Lagrange multiplier and show that $v$ must be an eigenvector of $C$ and the attained
variance is its eigenvalue. (b) Show that the best $k$-dimensional orthonormal basis (by
total projected variance) is spanned by the top-$k$ eigenvectors. (c) Show that maximizing
projected variance is the same as minimizing the mean squared distance between each point
and its projection.

<details><summary>Check your derivation</summary>

(a) $\nabla_v\left[v^\top Cv - \lambda(v^\top v - 1)\right] = 2Cv - 2\lambda v = 0$, so
$Cv = \lambda v$ and $v^\top Cv = \lambda$. Choose the largest $\lambda$.

(b) With $V_k = [v_1 \dots v_k]$, the projected variance is $\operatorname{tr}(V_k^\top C V_k)$,
maximized (Ky Fan) by the top-$k$ eigenvectors, giving $\lambda_1 + \dots + \lambda_k$.

(c) By Pythagoras, $\lVert x\rVert^2 = \lVert V_kV_k^\top x\rVert^2 + \lVert x - V_kV_k^\top x\rVert^2$.
The left side is fixed, so maximizing the first term on the right minimizes the second.
The mean squared reconstruction error equals $\sum_{j>k}\lambda_j$.
</details>

**Projection and reconstruction:** $z = V_k^\top (x - \mu) \in \mathbb{R}^k$ and
$\hat x = \mu + V_k z$. **Explained variance ratio** of $k$ components:
$\sum_{j\le k}\lambda_j / \sum_j \lambda_j$. The original course chooses the smallest $k$
that retains, say, 99% of variance; the newer course uses PCA mainly to reduce to 2–3
dimensions for visualization.

**Feature scaling matters.** PCA is not scale-invariant. Standardize features with very
different units first (pixels share a unit, so for images centring is enough).

### The cyclic Jacobi eigenvalue method

For a symmetric $A$, a Jacobi rotation $J(p,q,\theta)$ (identity except in rows/columns
$p, q$) chosen so that $A' = J^\top A J$ has $a'_{pq} = 0$. Sweeping over all pairs
$(p,q)$, $p<q$, repeatedly drives the off-diagonal norm to zero; the diagonal converges to
the eigenvalues and the accumulated product of rotations to the eigenvectors. Convergence is
quadratic once off-diagonal entries are small; a typical matrix needs somewhere around
6–10 sweeps.

**Exercise (derive):** find $\theta$ such that $a'_{pq} = 0$. Then derive a numerically
stable way to compute $c = \cos\theta$ and $s = \sin\theta$ without calling `atan`.

<details><summary>Check your derivation</summary>

$a'_{pq} = (c^2 - s^2)a_{pq} + cs(a_{pp} - a_{qq}) = 0$ gives
$\cot 2\theta = \tau = \dfrac{a_{qq} - a_{pp}}{2a_{pq}}$. With $t = \tan\theta$,
$t^2 + 2\tau t - 1 = 0$. Take the smaller root (rotation angle $\le \pi/4$, which is what
makes the method converge):

$$t = \frac{\operatorname{sgn}(\tau)}{|\tau| + \sqrt{1+\tau^2}},\qquad c = \frac{1}{\sqrt{1+t^2}},\qquad s = tc.$$

(Use $\operatorname{sgn}(0) = 1$; for huge $|\tau|$, $t \approx 1/(2\tau)$ avoids overflow.)
Then $a'_{pp} = a_{pp} - t\,a_{pq}$, $a'_{qq} = a_{qq} + t\,a_{pq}$, and only rows/columns
$p, q$ change. See *Numerical Recipes*, Section 11.1, for the full update formulas.
</details>

Cost: one sweep is $n(n-1)/2$ rotations at $O(n)$ each, so $O(n^3)$ per sweep including
eigenvector accumulation. For $n = 784$ that is a few times $10^9$ flops per sweep: seconds
per sweep in a Release build, so seconds to a couple of minutes in total. For $n = 10304$ it
would be about $(10304/784)^3 \approx 2{,}300$ times more work per sweep, plus a 10304 × 10304 matrix of doubles
(~850 MB) to store. That is the wall you hit with faces.

### Power iteration with deflation

Repeat $v \leftarrow Av/\lVert Av\rVert$; $v$ converges to the dominant eigenvector at rate
$|\lambda_2/\lambda_1|$ per step, and $\lambda_1 = v^\top Av$. **Deflation:** replace $A$
with $A - \lambda_1 v_1 v_1^\top$ and repeat to find the next one. Cheap when you need only a
few components; slow when eigenvalues are close; errors accumulate with each deflation.

### The Gram-matrix trick (eigenfaces)

When $m \ll n$ (400 faces, 10,304 pixels), $C = \frac1m X^\top X$ is $n\times n$ but has rank
at most $m-1$. Look at the small $m\times m$ **Gram matrix** $G = XX^\top$ instead.

**Exercise (derive):** if $Gu = \lambda u$ with $\lambda > 0$ and $\lVert u\rVert = 1$, show
that $v = X^\top u$ is an eigenvector of $X^\top X$ with the same eigenvalue, and find the
factor that makes $\lVert v\rVert = 1$.

<details><summary>Check your derivation</summary>

$X^\top X (X^\top u) = X^\top (XX^\top u) = X^\top(\lambda u) = \lambda (X^\top u)$.
$\lVert X^\top u\rVert^2 = u^\top XX^\top u = \lambda$, so $v = X^\top u/\sqrt{\lambda}$.
The eigenvalue of $C = \frac1m X^\top X$ is $\lambda/m$. Eigenvectors of $G$ with
$\lambda \approx 0$ (there is at least one: after centring the rows of $X$ sum to the zero
vector, so $G\mathbf 1 = X(X^\top\mathbf 1) = 0$) do not map to useful directions; drop them.
</details>

### What PCA is (and isn't) for

- **Visualization:** reduce to 2–3 dimensions and plot.
- **Compression:** store $k$ numbers instead of $n$.
- **Speeding up learning:** train a classifier on $z$ instead of $x$. Fit the PCA mapping on
  the training set only, then apply it to dev/test.
- **Not to prevent overfitting.** The course is explicit: PCA throws away information without
  looking at the labels. Use regularization instead. Also don't add PCA to a pipeline by
  default; try without it first.

## The data

**Synthetic:** draw 500 points from a 2-D Gaussian with a chosen covariance, e.g.
$\Sigma = \begin{pmatrix}3 & 1.5\\ 1.5 & 1\end{pmatrix}$, using your `rng` normals and a
Cholesky factor of $\Sigma$. You know the true principal axes.

**MNIST:** `data/mnist/` via `idx`, pixels scaled to [0, 1]. Use the training set to fit,
the test set for held-out reconstruction error.

**AT&T faces:** `data/att_faces/` holds directories `s1` … `s40`, each with `1.pgm` …
`10.pgm` (check the layout after unzipping; some copies have an extra top-level folder).
Each image is a 92 × 112 (width × height) binary PGM (`P5`), 8-bit grayscale; read it with
your `image` module from 03-01. 10304 dimensions, 400 examples.

**Face split:** for each subject, use images 1–7 for training (280) and 8–10 for testing
(120). Optionally also try a random 7/3 split per subject with a fixed seed.

## Step-by-step

### Step 1: Test matrices with known eigenpairs

**Goal:** a test suite before the solver.

Write generators for: diagonal matrices; a 2×2 symmetric matrix (closed-form eigenpairs);
$A = QDQ^\top$ with a random orthogonal $Q$ (Gram–Schmidt on a random matrix, or a product of
random Givens rotations) and chosen $D$, including repeated and negative eigenvalues. Write
checks: $\lVert Av_i - \lambda_i v_i\rVert$ small, $V^\top V \approx I$,
$\sum_i\lambda_i = \operatorname{tr}(A)$.

✅ **Checkpoint:** your checks pass for a hand-built correct answer (e.g. $Q$ and $D$ that you
generated) and fail for a deliberately wrong one. `checks/03-03_eig_sym.txt` gives a 5×5
matrix with its eigenpairs (and a repeated-eigenvalue case) to add to the suite; the file
format is described in `checks/README.md`.

### Step 2: Cyclic Jacobi

**Goal:** `core/eig`, the main solver.

```cpp
struct EigResult { std::vector<double> values; Matrix<double> vectors; }; // columns
EigResult eig_sym_jacobi(Matrix<double> A, double tol = 1e-12, int max_sweeps = 50);
```

Sweep over all $(p, q)$ pairs, skip rotations when $|a_{pq}|$ is negligible, stop when the
off-diagonal Frobenius norm is below `tol` times the matrix norm. Sort eigenpairs by
descending eigenvalue. Only update the rows/columns that change; don't form $J$ explicitly.

✅ **Checkpoint:** a single rotation matches `checks/03-03_jacobi_rotation.txt`, and all
Step 1 tests pass with residuals around $10^{-10}$ or smaller for $n \le 100$. Print the off-diagonal norm after each sweep: it should drop slowly at first,
then very fast (quadratic convergence). Most random matrices converge in under 10 sweeps.

### Step 3: Power iteration with deflation (optional)

**Goal:** a second, independent method to cross-check the first.

Implement `top_k_power(A, k, iters, tol, rng)` (with `rng` your `ml::Rng`). Test it against
Jacobi on the Step 1 matrices. Nothing later depends on it, but it is the method behind the
randomized-PCA and power-SVD stretch goals.

✅ **Checkpoint:** the top 3 eigenvalues agree with Jacobi to many digits when they are well
separated. Make two eigenvalues close (e.g. 1.0 and 0.99) and measure how many iterations
convergence takes: it should grow sharply, matching $\log(\text{tol})/\log|\lambda_2/\lambda_1|$
in order of magnitude. Eigenvectors are equal up to sign; compare $|v_a\cdot v_b|$.

### Step 4: PCA on 2-D synthetic data

**Goal:** see principal components.

Add `struct PCA { std::vector<double> mean; Matrix<double> components; std::vector<double> variances; }`
with `fit`, `transform`, `inverse_transform` to `stats`. Fit on the synthetic data. Plot the
points and draw each principal axis from the mean with length $2\sqrt{\lambda}$. Make a
second plot of the 1-D projections mapped back to 2-D (they lie on a line).

✅ **Checkpoint:** the axes match the eigenvectors of the true $\Sigma$ to within sampling
error, and the eigenvalues are close to those of $\Sigma$. The projected points form a line
along the first axis.

### Step 5: MNIST covariance and eigendecomposition

**Goal:** PCA at a real size and its cost.

Centre the 60,000 × 784 training matrix and compute $C = \frac1m X^\top X$. Exploit symmetry
(compute only $j \le k$). Time the covariance computation and the Jacobi solve separately.

✅ **Checkpoint:** the covariance takes seconds to tens of seconds depending on loop order;
Jacobi on 784 × 784 takes from tens of seconds to a few minutes depending on your
implementation (print per-sweep time). About 70 eigenvalues are (numerically) zero: 67
pixels, mostly at the border, are constant across the whole training set. Sum of eigenvalues equals
the trace of $C$ (total pixel variance).

### Step 6: Explained variance

**Goal:** choose $k$.

Plot the cumulative explained-variance ratio against $k$ (1…784, log x-axis optional).

✅ **Checkpoint:** with pixels scaled to [0, 1] and the 60,000 training images, the first
two components explain 16.8% of the variance, 10 components 48.8%, 50 components 82.5% and
100 components 91.5%. You need 87 components for 90%, 154 for 95% and 331 for 99%. Small
differences in the last digit are fine; large ones mean a centring or scaling bug.

### Step 7: 2-D visualization

**Goal:** the course's main PCA use case.

Project 5,000 training digits onto the first two components and draw a scatter plot coloured
by digit label, with a legend. Also render the first 16 principal components as 28×28
images in a grid (map negative to dark, positive to bright, zero to grey).

✅ **Checkpoint:** 0s and 1s form clearly separated regions; 4/7/9 and 3/5/8 overlap heavily.
The first components look like blurry stroke patterns (a "0 versus 1" contrast is common).

### Step 8: Reconstructions

**Goal:** PCA as compression.

Reconstruct 10 test digits with $k = 10, 50, 100$ (and the original) and show them as an
image grid: one row per $k$. Compute mean squared reconstruction error on the test set for
each $k$, and compare the training-set value with $\frac{1}{n}\sum_{j>k}\lambda_j$ per pixel.

✅ **Checkpoint:** $k = 10$ gives recognizable but blobby digits, $k = 50$ looks close to the
original, $k = 100$ is hard to tell apart. Mean squared error per pixel on the training set
is 0.0344, 0.0118 and 0.0057 for $k = 10, 50, 100$, equal to
$\frac{1}{784}\sum_{j>k}\lambda_j$; the test-set values are almost the same (0.0341, 0.0115,
0.0056). `checks/03-03_pca_gram.txt` checks projection, reconstruction and this identity on a
tiny example.

### Step 9: The eigenfaces wall

**Goal:** understand why the direct approach fails before fixing it.

Load the 280 training faces into a 280 × 10304 matrix. Compute (don't allocate!) the memory
for the 10304 × 10304 covariance in doubles, and estimate the Jacobi time from your Step 5
per-sweep timing scaled by $(10304/784)^3$. Write both numbers in NOTES.md.

✅ **Checkpoint:** roughly 850 MB for the matrix and an estimate measured in hours or more
for Jacobi. Clearly the wrong approach for 280 examples.

### Step 10: The Gram-matrix trick

**Goal:** eigenfaces in seconds.

Centre the faces, form $G = XX^\top$ (280 × 280), eigendecompose with Jacobi, map
eigenvectors back with $v = X^\top u/\sqrt{\lambda}$, and drop near-zero eigenvalues. Add this
path to `PCA::fit` automatically when $m < n$.

✅ **Checkpoint:** test on random small data with $m < n$ that the Gram path and the direct
covariance path give the same eigenvalues (scaled by $1/m$) and the same eigenvectors up to
sign (`checks/03-03_pca_gram.txt` is such a case). Resulting eigenfaces are orthonormal
($V^\top V \approx I$). Exactly one eigenvalue of $G$ is (numerically) zero, leaving 279
eigenfaces. The whole fit takes seconds.

### Step 11: Mean face, eigenfaces, reconstructions

**Goal:** the classic pictures.

Render the mean face, the top 16 eigenfaces (rescaled to [0, 1] each), and reconstructions of
a few test faces with $k = 5, 20, 50, 150$. Plot the explained-variance curve: about 48% at
$k = 5$, 71% at $k = 20$, 83% at $k = 50$ and 95% at $k = 150$.

✅ **Checkpoint:** the mean face is a smooth, ghostly face. Early eigenfaces capture
lighting and overall shape; later ones capture finer details like eyes and glasses.
Reconstructions sharpen as $k$ grows; a test face with 150 components is clearly
recognizable as its subject.

### Step 12: Face recognition by nearest neighbour

**Goal:** a recognizer with no training beyond PCA.

Project training and test faces to $k$ dimensions and classify each test face by the label of
its nearest training face (Euclidean distance in PCA space). Report accuracy for
$k = 5, 10, 20, 50, 100$, and for nearest neighbour in raw pixel space.

✅ **Checkpoint:** with the images 1–7 / 8–10 split and pixels in [0, 1], accuracy is 80.8%
(97/120) at $k = 5$, 94.2% at $k = 10$ and 95.8% (115/120) for $k = 20$ to 100. Raw-pixel
nearest neighbour gets 95.0% (114/120), so PCA matches it while computing distances in
far fewer dimensions. Make an image grid of misclassified test faces next to the matched
training face.

### Step 13: Promote and clean up

Move `eig_sym_jacobi`, `top_k_power` (if you wrote it) and their tests into `core/eig`, `PCA` into `core/stats`,
and the Gram-matrix helper (`X Xᵀ` exploiting symmetry) into `core/matrix`. In 08-02 you will
reuse `eig` to plot word embeddings in 2-D.

## Experiments

Answer in NOTES.md.

1. **Jacobi variants.** Compare the number of sweeps and runtime with and without the
   "skip tiny $a_{pq}$" threshold, and against classical Jacobi (largest off-diagonal first)
   on a 100 × 100 matrix. Why is cyclic preferred in practice?
2. **PCA for speed.** Train your 01-03 logistic regression (one-vs-rest) or your 02-01
   network on MNIST in raw pixels and on PCA-50 features. Compare training time and test
   accuracy.
3. **PCA versus overfitting.** Train your 02-01 network on only 1,000 MNIST examples:
   (a) raw pixels with no regularization, (b) PCA-$k$ input, (c) raw pixels with L2
   regularization. Which closes the dev-train gap best? Relate to the course's advice.
4. **Fit on train only.** Fit PCA on all 400 faces (including test) and redo Step 12. Does
   accuracy change? Why is this still a form of leakage?
5. **Distance choice.** Repeat face recognition with cosine distance and with "whitened"
   projections ($z_j/\sqrt{\lambda_j}$). Which works best and why might whitening hurt with
   many components?
6. **Lighting.** Turk & Pentland noted that top components often encode lighting. Drop the
   first 1–3 components and redo recognition. Does accuracy go up or down?

## Common pitfalls

- **Forgetting to centre.** Without centring, the first "component" points at the mean.
- **Eigenvalue order.** Jacobi leaves eigenvalues in arbitrary order. Sort pairs together.
- **Rows versus columns.** Decide once whether eigenvectors are columns of `vectors`;
  test it.
- **Sign ambiguity.** $v$ and $-v$ are both eigenvectors. Compare with $|v_a\cdot v_b|$ in tests.
- **Dividing by tiny $\sqrt\lambda$** in the Gram trick, producing noise eigenfaces. Drop
  eigenvalues below a relative threshold (e.g. $10^{-10}\lambda_1$).
- **Image dimensions.** AT&T images are 92 wide and 112 tall. Swap them and your eigenfaces
  are scrambled stripes.
- **Fitting PCA on the test set**, then reporting test accuracy.
- **Slow covariance.** Loop order matters even for a one-off $X^\top X$: accumulate row by
  row (outer products of each example) so you stream through memory.

## Stretch goals

- **Power-iteration SVD:** compute the top singular vectors of $X$ directly (power iteration
  on $X^\top X$ applied as $X^\top(Xv)$ without forming it). Compare with the covariance
  route on MNIST.
- **Randomized PCA** (Halko, Martinsson & Tropp): random projection to ~$k+10$ dimensions,
  orthonormalize, then a small eigenproblem.
- **Fisherfaces (LDA)** for the face task, and compare with eigenfaces.
- **Anomaly detection with PCA:** reconstruction error as an anomaly score on MNIST (e.g.
  fit on digits 0–8, score digit 9). Compare with the Gaussian models from 03-01.
- **Your own face:** convert a few photos of yourself to 92 × 112 PGM, add yourself as
  subject 41, and test recognition. Note how sensitive it is to alignment.

## Done when

- [ ] `core/eig` (Jacobi, plus power iteration if you did Step 3) passes known-eigenpair
      tests.
- [ ] Principal-axes plot on synthetic 2-D data.
- [ ] MNIST: explained-variance curve, 2-D scatter by digit, component grid, reconstruction
      grid for $k = 10/50/100$, timing notes.
- [ ] Memory/time estimate for direct face covariance written down.
- [ ] Gram-matrix path implemented and tested against the direct path.
- [ ] Mean face, eigenface grid, face reconstructions, explained-variance curve.
- [ ] Nearest-neighbour face recognition accuracy table for several $k$.
- [ ] NOTES.md answers all experiment questions.

**Promote to `core/`:** `eig` (whole module), `PCA` in `stats` (with automatic Gram-matrix
path), a symmetric `gram`/`xtx` helper in `matrix`, and an image helper that rescales a
vector to [0, 1] for display.

## Self-check quiz

**Before you start**

1. Why does a real symmetric matrix have an orthonormal basis of eigenvectors, and what does that give you for $A$?
   <details><summary>Answer</summary>

   By the spectral theorem, $A = Q\Lambda Q^\top$ with $Q$ orthogonal and real eigenvalues on the diagonal of $\Lambda$. Eigenvectors for distinct eigenvalues are automatically orthogonal; within a repeated eigenvalue you can choose an orthonormal basis.
   </details>

2. For centred data $X$ ($m \times n$, rows are examples), what are the shapes of $X^\top X$ and $XX^\top$, and which is cheaper to eigendecompose for 280 faces of 10,304 pixels?
   <details><summary>Answer</summary>

   $X^\top X$ is $n \times n$ (10304²), $XX^\top$ is $m \times m$ (280²). The second is about $(10304/280)^3 \approx 50{,}000$ times cheaper for an $O(n^3)$ solver.
   </details>

3. What is the variance of the data projected onto a unit vector $v$, in terms of the covariance $C$?
   <details><summary>Answer</summary>

   $v^\top C v$, because $\frac1m\sum_i (v\cdot x_i)^2 = v^\top\left(\frac1m\sum_i x_ix_i^\top\right)v$ for centred $x_i$.
   </details>

**After you finish**

1. Predict what the first principal component looks like if you forget to centre MNIST.
   <details><summary>Answer</summary>

   It points (almost) along the mean digit, a blurry average "digit" image, because the direction of largest second moment $\frac1m\sum x x^\top$ is dominated by the mean. The explained-variance numbers are then wrong as well.
   </details>

2. Estimate the memory and the relative Jacobi cost for the direct face covariance compared with MNIST's 784 × 784.
   <details><summary>Answer</summary>

   $10304^2 \times 8$ bytes ≈ 850 MB, and $(10304/784)^3 \approx 2{,}300$ times the work per sweep. If a 784 sweep takes 3 s, one 10304 sweep takes about 2 hours, and you need several.
   </details>

3. Why does reconstruction error on the training set equal the sum of the discarded eigenvalues?
   <details><summary>Answer</summary>

   Writing each centred $x$ in the eigenbasis, the reconstruction keeps the first $k$ coordinates and zeros the rest. The mean squared error is the mean of the squared discarded coordinates, and the variance along eigenvector $j$ is $\lambda_j$.
   </details>

4. Two eigenvalues are 1.0 and 0.99. Roughly how many power iterations reach a tolerance of $10^{-8}$?
   <details><summary>Answer</summary>

   The error shrinks by $0.99$ per step, so about $\ln(10^{-8})/\ln(0.99) \approx 1{,}800$ iterations. With eigenvalues 1.0 and 0.5 it would take about 27.
   </details>

5. Why does the Gram matrix of 280 centred faces always have at least one zero eigenvalue?
   <details><summary>Answer</summary>

   Centring makes the 280 rows sum to the zero vector, so they are linearly dependent and $G\mathbf 1 = 0$. The rank is at most 279, so at most 279 eigenfaces are meaningful.
   </details>

6. You fit PCA on all 400 faces and then measure test accuracy. Why is that leakage even though no labels were used?
   <details><summary>Answer</summary>

   The test images shaped the basis, so they are represented better than truly new faces would be. Any information flowing from test data into the model makes the estimate optimistic.
   </details>

7. Predict what happens to nearest-neighbour accuracy with whitened projections ($z_j/\sqrt{\lambda_j}$) as $k$ grows to 50 or more.
   <details><summary>Answer</summary>

   It tends to drop. Whitening scales the many low-variance components, which carry mostly noise, up to the same weight as the informative top ones, so noise dominates the distance.
   </details>

## Further reading

- Machine Learning Specialization, Course 3, Week 2: *Principal Component Analysis*
  (optional lectures and lab).
- Original Stanford/Coursera Machine Learning course (2011), Week 8: *Dimensionality
  Reduction*.
- M. Turk and A. Pentland, "Eigenfaces for Recognition", *Journal of Cognitive
  Neuroscience*, 1991.
- L. Sirovich and M. Kirby, "Low-dimensional procedure for the characterization of human
  faces", *Journal of the Optical Society of America A*, 1987.
- G. Golub and C. Van Loan, *Matrix Computations*, Chapter 8 (symmetric eigenproblem,
  Jacobi methods).
- W. Press et al., *Numerical Recipes*, 3rd ed., Section 11.1 (Jacobi transformations).
- N. Halko, P.-G. Martinsson and J. Tropp, "Finding Structure with Randomness", *SIAM
  Review*, 2011.
- F. Samaria and A. Harter, "Parameterisation of a stochastic model for human face
  identification", 1994 (the ORL/AT&T database).
