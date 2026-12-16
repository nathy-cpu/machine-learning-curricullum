# 03-01: K-means Clustering & Anomaly Detection

> Your first unsupervised algorithms. You write k-means and watch it carve 2-D blobs into
> clusters frame by frame, compress a photo to 16 colours, and discover digit prototypes in
> MNIST without ever looking at a label. Then you switch from "which group?" to "how
> unusual?": you fit Gaussian densities to healthy thyroid patients and flag the sick ones
> as anomalies, and you compare that with the supervised logistic regression you wrote in
> 01-03 to learn when each approach is the right tool.

**Syllabus coverage:** ML 3, module 1 (k-means clustering, anomaly detection) · **Prerequisites:** 01-01 (`rng`, `csv`, `plot`), 01-02 (`matrix` with Cholesky, `preprocess`, `metrics`), 01-03 (logistic regression, precision/recall/F1), 02-01 (`idx` loader) · **Dataset:** synthetic blobs, one photo of yours (or a CIFAR-10 image), MNIST (`data/mnist/`), Thyroid (`data/thyroid/`) · **New in core/:** `image`, `cluster`, `stats`; `plot` gains image grids and histograms · **Estimated time:** ~2 weeks of evenings (25–30 h) · **Core path:** ~24 h (all steps except 12); full: ~28 h

## What you will learn

- What unsupervised learning is, and how "clustering" and "density estimation" differ.
- The k-means algorithm as alternating minimization of the *distortion* cost, and why
  that guarantees the cost never goes up.
- Random initialization, local optima, multiple restarts, k-means++, and how to choose K
  (elbow method versus "what is the cluster for?").
- K-means as vector quantization: colour compression and prototype discovery.
- Anomaly detection by density estimation: univariate Gaussians, their product, and the
  full multivariate Gaussian; why you work in log-space.
- How to evaluate an anomaly detector on skewed data (precision, recall, F1), choosing ε
  on a cross-validation set, and making features "more Gaussian".
- When to use anomaly detection and when supervised learning is the better choice.

## Background

### Unsupervised learning

In supervised learning every training example is a pair $(x^{(i)}, y^{(i)})$. In
unsupervised learning you only get $x^{(1)}, \dots, x^{(m)}$ and ask the algorithm to find
something interesting: groups (clustering), a model of what "normal" looks like (density
estimation / anomaly detection), or a lower-dimensional description (PCA, 03-03).

### K-means

You choose $K$ cluster centroids $\mu_1, \dots, \mu_K \in \mathbb{R}^n$. Let
$c^{(i)} \in \{1,\dots,K\}$ be the index of the cluster example $i$ is assigned to. The
**distortion** (the course's cost function) is

$$J(c^{(1..m)}, \mu_{1..K}) = \frac{1}{m}\sum_{i=1}^{m} \left\lVert x^{(i)} - \mu_{c^{(i)}} \right\rVert^2 .$$

K-means repeats two steps until nothing changes:

1. **Assign:** for each $i$, set $c^{(i)} = \arg\min_k \lVert x^{(i)} - \mu_k \rVert^2$.
2. **Move:** for each $k$, set $\mu_k$ to the mean of the examples assigned to cluster $k$.

**Exercise (derive):** Show that step 1 minimizes $J$ over $c$ with $\mu$ fixed, and that
step 2 minimizes $J$ over $\mu$ with $c$ fixed. Conclude that $J$ is non-increasing after
*each* step and that k-means terminates in finitely many iterations.

<details><summary>Check your derivation</summary>

With $\mu$ fixed, $J$ is a sum of independent terms, one per example, and each term is
minimized by picking the nearest centroid. With $c$ fixed, $J$ splits into one term per
cluster, $\sum_{i: c^{(i)}=k} \lVert x^{(i)} - \mu_k\rVert^2$, a convex quadratic in
$\mu_k$; setting its gradient $-2\sum_{i:c^{(i)}=k}(x^{(i)}-\mu_k)$ to zero gives the mean.
Each step can only lower (or keep) $J$. There are finitely many assignments, and $J$
strictly decreases whenever an assignment changes (with a deterministic tie-break), so the
algorithm cannot cycle and must stop. It stops at a *local* minimum, not necessarily the
global one.
</details>

**Initialization.** The course initializes by picking $K$ distinct training examples at
random as the initial centroids, then runs k-means many times (50–1000 restarts) and keeps
the run with the lowest $J$. **k-means++** (Arthur & Vassilvitskii, 2007) is a smarter
seeding: pick the first centroid uniformly, then pick each next centroid from the examples
with probability proportional to $D(x)^2$, the squared distance to the nearest centroid
chosen so far. It spreads centroids out and usually needs far fewer restarts.

**Empty clusters.** If a centroid ends up with no examples, its mean is undefined. Either
drop it (K decreases) or re-seed it at the example farthest from its centroid. Pick one
and document it.

**Choosing K.** The *elbow method* plots final $J$ against $K$ and looks for a kink. On
real data the curve is often smooth with no clear elbow. The course's advice: choose K by
how well it serves the **downstream purpose** (T-shirt sizes S/M/L versus XS–XL; image
quality versus compressed size).

### Anomaly detection with Gaussian densities

You are given $m$ examples, (almost) all normal. You fit a density $p(x)$ and flag a new
example as anomalous if $p(x) < \varepsilon$.

**Univariate Gaussian:**
$p(x;\mu,\sigma^2) = \frac{1}{\sqrt{2\pi}\sigma}\exp\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)$.

**Product model (the course's main algorithm):** assume features are independent and fit
one Gaussian per feature, $p(x) = \prod_{j=1}^{n} p(x_j;\mu_j,\sigma_j^2)$.

**Exercise (derive):** Show that the maximum-likelihood estimates of $\mu_j$ and
$\sigma_j^2$ from $m$ samples are the sample mean and the $\frac{1}{m}$ (not
$\frac{1}{m-1}$) variance.

**Multivariate Gaussian:** with mean $\mu\in\mathbb{R}^n$ and covariance
$\Sigma\in\mathbb{R}^{n\times n}$,

$$p(x) = \frac{1}{(2\pi)^{n/2}|\Sigma|^{1/2}} \exp\left(-\tfrac12 (x-\mu)^\top\Sigma^{-1}(x-\mu)\right).$$

It captures correlations between features (for example, "high CPU load with *low* network
traffic is unusual") that the product model misses. The product model is the special case
of a diagonal $\Sigma$. The full model needs $m > n$ (the course suggests $m \geq 10n$) and
no redundant (linearly dependent) features, otherwise $\Sigma$ is singular.

**Work in log-space.** A product of 20 small densities underflows quickly. Compare
$\log p(x)$ with $\log\varepsilon$ instead.

**Exercise (derive):** Given the Cholesky factorization $\Sigma = LL^\top$ (you wrote it in
01-02), express $\log p(x)$ using only a triangular solve and the diagonal of $L$. No
explicit inverse, no determinant of the full matrix.

<details><summary>Check your derivation</summary>

Let $d = x - \mu$ and solve $Lz = d$ by forward substitution. Then
$d^\top\Sigma^{-1}d = d^\top L^{-\top}L^{-1}d = \lVert z\rVert^2$, and
$\log|\Sigma| = \log|L|^2 = 2\sum_j \log L_{jj}$. So

$$\log p(x) = -\tfrac12\lVert z\rVert^2 - \sum_j \log L_{jj} - \tfrac{n}{2}\log(2\pi).$$

Factor once at fit time; each evaluation costs $O(n^2)$.
</details>

### Evaluating an anomaly detector

Anomalies are rare, so accuracy is useless (predicting "normal" always gets ~93% on the
thyroid data). The course's recipe:

- Fit $p(x)$ on a training set of normal examples.
- Keep a **cross-validation set** and a **test set** that each contain some known
  anomalies.
- Use the CV set to choose $\varepsilon$ (and features) by maximizing **F1**; report
  precision, recall and F1 on the test set once at the end.

This is the one place anomaly detection uses labels. The labels only tune $\varepsilon$
and features; they never shape $p(x)$ itself.

### Anomaly detection versus supervised learning

| Prefer anomaly detection when… | Prefer supervised learning when… |
| --- | --- |
| Very few positive examples (0–20 is common) and many negatives | Enough positives *and* negatives to learn what positives look like |
| Many different "types" of anomaly; future anomalies may look like none seen so far (fraud, new failure modes) | Future positives will resemble those in the training set (spam, known diseases) |

You will test both directions of this table on real data.

## The data

**Synthetic blobs.** Generate them yourself with `rng`: K Gaussian blobs in 2-D with
chosen centres and spreads. You know the true clusters, so you can check results by eye
and by purity.

**A photo.** Convert one of your own photos to a small PPM, e.g.
`magick photo.jpg -resize 128x128! data/photos/me.ppm` (ImageMagick is allowed for this).
If you prefer not to, export one CIFAR-10 image as PPM later or use any binary PPM. 128×128
matches the course's colour-compression exercise.

**MNIST** (`data/mnist/train-images-idx3-ubyte` etc.) through your `idx` loader from 02-01.
Scale pixels to [0, 1].

**Thyroid** (`data/thyroid/ann-train.data`, `data/thyroid/ann-test.data`):
whitespace-separated, trailing spaces, 21 features + class. Class 3 = normal,
1 = hyperthyroid, 2 = hypothyroid. Anomalies (classes 1 and 2) make up 7.5% of
`ann-train.data` (284 of 3772: 93 of class 1, 191 of class 2) and 7.3% of `ann-test.data`
(250 of 3428). Gotchas:

- 15 of the features are binary flags; a Gaussian is a poor model for them. The continuous
  ones are age (first column) and five hormone measurements (TSH, T3, TT4, T4U, FTI; the
  last five feature columns). **Verify this** by counting distinct values per column before
  trusting it. Start with the 6 continuous features only.
- Values are already scaled to roughly [0, 1]. Several continuous features are heavily
  skewed (TSH especially): look at histograms before modelling.

**Split strategy** (keep the test file untouched until the end):

- *Fit set:* a random 80% of the class-3 rows of `ann-train.data`.
- *CV set:* the remaining 20% of class-3 rows **plus** all class-1/2 rows of
  `ann-train.data`.
- *Test set:* all of `ann-test.data`.

## Step-by-step

### Step 1: The `image` module

**Goal:** an image type you will use for the rest of the curriculum.

Build `Image` with height, width, channels and a contiguous `std::vector<float>` in
row-major HWC order, values nominally in [0, 1]. Add: read/write binary PGM (`P5`) and PPM
(`P6`), handling comments and `maxval` in headers; bilinear `resize`; `crop`;
horizontal `flip`; and `make_grid(images, cols, padding)` that tiles equally sized images
into one canvas.

```cpp
struct Image {
    int h = 0, w = 0, c = 0;
    std::vector<float> data;                 // size h*w*c, HWC
    float& at(int y, int x, int ch);
};
Image read_pnm(const std::filesystem::path&);   // P5 or P6
void  write_pnm(const std::filesystem::path&, const Image&);
Image make_grid(std::span<const Image>, int cols, int pad, float pad_value);
```

Hints: PNM headers allow `#` comments anywhere between tokens; exactly one whitespace byte
separates the header from binary data. Clamp before converting floats back to bytes.

**Resize convention.** Use half-pixel centres (`align_corners = false`, as in most image
libraries): for output index $d$ along an axis with input size `in` and output size `out`,
the source coordinate is $(d + 0.5)\cdot\text{in}/\text{out} - 0.5$, clamped to
$[0, \text{in} - 1]$; interpolate linearly between the two neighbouring source pixels. The
alternative, `align_corners = true` (source $= d\cdot(\text{in}-1)/(\text{out}-1)$), maps the
corner pixels onto each other exactly; pick one, document it, and test it.

✅ **Checkpoint:** write an image, read it back and write it again: the two files are
byte-identical. Reading any `maxval` 255 PPM (with or without header comments) and writing
it reproduces the pixel bytes exactly.
Resizing a 2×2 image to 4×4 gives the values you compute by hand (compare with
`checks/03-01_bilinear_resize.txt`; the file format is described in `checks/README.md`). A
grid of 16 MNIST digits (4×4) displays correctly. Write these as `core/` tests.

### Step 2: Synthetic blobs and a single k-means run

**Goal:** a correct, instrumented k-means on 2-D data.

Generate 3–5 blobs (a few hundred points each). Implement `kmeans(X, K, init, max_iters,
rng)` returning centroids, assignments, the cost history and the number of iterations.
Initialize by picking K distinct examples at random.

Inside the loop, compute $J$ after the assignment step and after the move step and
**assert that it never increases** (allow a tolerance like `1e-12 * J` for floating-point
noise). This one assertion catches most k-means bugs: wrong mean, stale assignments,
off-by-one cluster indices.

✅ **Checkpoint:** on well-separated blobs, k-means converges in a handful of iterations
(often under 10) and the found centroids are close to the true centres. The cost history is
monotone. Run it with a deliberately broken move step (e.g. not dividing by the count) and
confirm the assertion fires. Compare single assign/move steps and the cost history from a
fixed initialization with `checks/03-01_kmeans_step.txt`.

### Step 3: Render the iterations

**Goal:** see the algorithm work.

After every step, render a scatter plot with points coloured by assignment, centroids drawn
as large crosses, and the path each centroid has travelled so far. Write one PPM per frame
(`out/kmeans_000.ppm`, ...). Optionally tile them into one image with `make_grid`.

✅ **Checkpoint:** a frame sequence in which centroids start at random data points and slide
to the blob centres. With a bad initialization (two initial centroids inside one blob) you
can watch it get stuck in a local optimum.

### Step 4: Restarts and k-means++

**Goal:** fight local optima.

Add `restarts` (run N times, keep the lowest final $J$) and `kmeans_pp` seeding. Use
overlapping blobs and a K where local optima are common (e.g. 8 blobs, K = 8).

✅ **Checkpoint:** over 100 single runs with random init, plot a histogram of final costs
(you build histograms in Step 9; a sorted list is fine for now). You see several distinct
cost levels, i.e. different local optima. With k-means++ the distribution shifts towards the
lowest level. With 20+ restarts the best-of-N cost is the same across seeds.

### Step 5: Choosing K

**Goal:** the elbow plot and its limitations.

For K = 1..10 (best of several restarts), plot final $J$ against K using your `plot` lines.

✅ **Checkpoint:** on clean synthetic blobs you get a clear elbow at the true K. Repeat on
heavily overlapping blobs (or uniform noise) and note that the elbow disappears. Write
down in NOTES.md how you would pick K in each case by downstream purpose.

### Step 6: Colour quantization

**Goal:** k-means as compression.

Treat each pixel of your photo as a 3-D point (R, G, B). Cluster with K = 16, replace each
pixel with its centroid colour, and write the result. Render the original and the
quantized images side by side, and the 16-colour palette as swatches. Repeat for K = 2,
4, 8, 32, 64.

Compute the compression ratio: the original uses 24 bits per pixel. The compressed version
stores a palette of K colours at 24 bits each, plus $\lceil\log_2 K\rceil$ bits per pixel.

✅ **Checkpoint:** for a 128×128 image and K = 16 the ratio is about 6× (work out the exact
number). K = 16 is usually recognizable; K = 2–4 is a poster-like abstraction. 16k pixels
× 16 centroids is tiny: each run should take well under a second.

### Step 7: Clustering MNIST

**Goal:** prototypes without labels.

Run k-means with K = 10 on the 60,000 MNIST training images (784-D). Render the centroids
as a 2×5 grid of 28×28 images with `make_grid`. Then use the labels, *only for evaluation*:
for each cluster take the majority label, and compute **purity** = fraction of examples
whose label equals their cluster's majority label.

Each iteration is about $60000 \times 10 \times 784 \approx 5\times 10^8$ multiply-adds:
roughly a second in a Release build. Use k-means++ and a few restarts.

✅ **Checkpoint:** centroids look like blurry digits; some digits get two clusters while
others share one (4/9 and 3/5/8 often merge). Purity with K = 10 is roughly 58–63%
depending on the seed; it rises to roughly 75% at K = 30 and 80% at K = 50. Full
convergence can take 50–100 iterations, but the cost barely moves after the first 20 or
so. Show the grid for K = 30.

### Step 8: Promote k-means to `core/`

Move `kmeans`, `kmeans_pp_init`, restarts and a `purity` helper into `core/cluster`. Add
tests: monotone cost on random data, exact recovery of two far-apart points with K = 2,
deterministic results for a fixed seed. You will reuse this for anchor boxes in 07-03.

### Step 9: Histograms and the thyroid data

**Goal:** look before you model.

Add `histogram(values, bins, range)` rendering to `plot`. Load the thyroid files with your
`csv` module (whitespace separator). Build the fit/CV/test split described in *The data*.
Plot a histogram of each continuous feature on the fit set, and overlay (or plot
separately) the same feature for the anomalies.

✅ **Checkpoint:** you can state which features look roughly Gaussian and which are heavily
skewed. TSH should look extremely skewed, and the anomalies should differ visibly from
normals on at least one or two features.

### Step 10: The `stats` module and the product model

**Goal:** the course's anomaly detection algorithm.

Write `core/stats`: column mean, variance (MLE, $\frac1m$), covariance matrix, univariate
Gaussian log-density, product-of-Gaussians log-density.

```cpp
struct DiagGaussian { std::vector<double> mu, var; };
DiagGaussian fit_diag_gaussian(const Matrix<double>& X);
double log_pdf(const DiagGaussian&, std::span<const double> x);
```

Fit on the fit set (6 continuous features). Compute $\log p(x)$ for the CV set. The rule is
strict: flag $x$ as an anomaly **iff** $\log p(x) < \log\varepsilon$. Choose
$\log\varepsilon$ by scanning candidates, one per distinct CV log-density value (in
ascending order), and keeping the one with the best F1 where "anomaly" is the positive
class. With the strict rule the smallest candidate flags nothing (define precision and F1
as 0 there); if you prefer $\le$, say so, because it shifts the chosen threshold by one
value.

✅ **Checkpoint:** a unit test where the log-density of a standard normal at 0 equals
$-\tfrac12\log 2\pi \approx -0.919$; compare your densities with
`checks/03-01_gaussian_logpdf.txt` and your threshold scan with
`checks/03-01_select_epsilon.txt`. On thyroid you get a CV F1 that is clearly better than
flagging at random (a reference run of the product model on the 6 continuous features,
untransformed, reached a CV F1 of roughly 0.7). Plot precision, recall and F1 against the threshold (a multi-series plot
from 02-02).

### Step 11: Make features more Gaussian

**Goal:** the course's feature-engineering advice.

Try transforms like $\log(x + c)$, $\sqrt{x}$ and $x^{1/3}$ on skewed features. Re-plot the
histograms and re-tune $\varepsilon$ on the CV set. Also try the course's error-analysis
loop: look at CV anomalies the model misses, ask which feature (or combination, such as a
ratio of two hormone levels) would make them stand out, add it, and repeat.

✅ **Checkpoint:** at least one transform makes a skewed feature visibly more bell-shaped,
and you have a table in NOTES.md of CV F1 for each feature set. The improvement may be
large or modest; record what you see.

### Step 12: The multivariate Gaussian (optional)

**Goal:** capture correlations, safely.

Add a full-covariance model to `stats`: fit $\mu$ and $\Sigma$, factor $\Sigma = LL^\top$
with your Cholesky, and evaluate $\log p(x)$ as derived above. If the factorization fails
(non-positive pivot), report it clearly. Adding $\lambda I$ with a tiny $\lambda$ is an
acceptable fallback; say so in your notes.

✅ **Checkpoint:** with a diagonal $\Sigma$ the full model gives exactly the same
log-densities as the product model (test this), and the full-covariance part of
`checks/03-01_gaussian_logpdf.txt` matches. On a 2-D synthetic correlated Gaussian, plot
contours of both models over a scatter plot (marching squares from 01-01): the product
model's contours are axis-aligned ellipses, the full model's are tilted. On thyroid, compare
CV F1 for the two models with the same features.

### Step 13: Final evaluation and supervised comparison

**Goal:** honest numbers and the "which tool?" lesson.

Pick your best model and $\varepsilon$ by CV F1, then evaluate **once** on the test set:
precision, recall, F1, confusion matrix.

Then train your logistic regression from 01-03 (with feature scaling and regularization,
binary target "anomaly or not") on all of `ann-train.data` and evaluate on `ann-test.data`.

✅ **Checkpoint:** a table with test precision/recall/F1 for: product model, multivariate
model (if you did Step 12), logistic regression. With a few hundred labelled anomalies, expect logistic
regression to be competitive with or better than the density models. That is the course's
guidance at work, not a failure of your anomaly detector. The experiments below probe the
opposite regime.

## Experiments

Answer in NOTES.md, with plots.

1. **Restart economics.** For the 8-blob problem, plot best-of-N cost against N for random
   init and for k-means++. How many restarts does each need to reach the best cost
   reliably?
2. **K and image quality.** For colour quantization, plot mean squared reconstruction error
   and compression ratio against K. Where would you stop, and why?
3. **MNIST purity vs K.** Purity for K = 10, 20, 50, 100. Why does purity always go up with
   K, and why does that make it a misleading way to choose K?
4. **Few anomalies.** Retrain logistic regression using only 10 randomly chosen anomalies
   (plus all normals). Compare test F1 with the density model, which never needed anomaly
   labels to fit $p(x)$. Repeat with several random choices of the 10.
5. **New kinds of anomaly.** Train logistic regression with class 1 as the only positive
   class, then measure how many class-2 test cases it flags. Do the same with the density
   model (fit on normals as before). Which handles the unseen anomaly type better, and why?
6. **Contaminated training set.** Put 1%, 5%, 10% anomalies into the fit set. How fast does
   the density model degrade?
7. **Binary features.** Add the 15 binary flags to the product model as if they were
   Gaussian. Does CV F1 go up or down? What would break for the multivariate model?

## Common pitfalls

- **Cost goes up.** Usually a mean computed with the wrong count, assignments updated in
  place while still computing means, or an empty cluster producing NaN.
- **Comparing distances with `sqrt`.** You only need squared distances for the argmin.
- **Underflow.** Multiplying 6+ densities is fine; multiplying 20 small ones in `double`
  quietly becomes 0. Work in log-space from the start.
- **Choosing ε on the test set.** Tune on CV only. Touch test once.
- **Using accuracy.** On 93/7 data, always-normal scores 93%. Use F1.
- **Variance of zero.** A constant feature (or a binary feature that is always 0 in the fit
  set) gives $\sigma^2 = 0$ and infinite log-densities. Detect and drop or floor it.
- **PNM headers.** Comments, `maxval` ≠ 255, and the single whitespace byte before the
  binary data trip up most first readers.
- **Thyroid parsing.** Trailing spaces create an empty extra column if you split naively on
  single spaces.

## Stretch goals

- **Mini-batch k-means** (Sculley, 2010) on MNIST: compare time and final cost with full
  k-means.
- **Elkan's triangle-inequality acceleration**: skip distance computations you can prove
  are unnecessary; count how many you save.
- **Cluster colour in Lab space** instead of RGB and compare the quantized images.
- **Gaussian mixture model** fitted with EM; compare log-likelihoods with k-means and use it
  as a richer anomaly detector.
- **Silhouette score** as an alternative way to compare K.

## Done when

- [ ] `core/image` reads/writes PGM/PPM, resizes, crops, flips and builds grids, with tests.
- [ ] `core/cluster` k-means asserts a non-increasing cost and supports k-means++ and
      restarts, with tests.
- [ ] Frame sequence of k-means on 2-D blobs and an elbow plot exist in `out/`.
- [ ] Colour-quantized photos for several K and a compression-ratio table.
- [ ] MNIST centroid grids for K = 10 and K = 30, with purity values.
- [ ] `core/stats` with mean/variance/covariance and univariate and diagonal Gaussian
      log-densities (plus the Cholesky-based full one if you did Step 12), with tests.
- [ ] `plot` draws histograms.
- [ ] Thyroid: ε chosen by CV F1; test-set table comparing the product model, logistic
      regression and (optional) the multivariate model.
- [ ] NOTES.md answers all experiment questions.

**Promote to `core/`:** `image` (whole module), `cluster` (k-means, k-means++, restarts,
purity), `stats` (moments, covariance, Gaussian log-densities), `plot::histogram` and image
grid helpers. The threshold-scan-by-F1 helper fits well in `metrics`.

## Self-check quiz

**Before you start**

1. What are precision, recall and F1, and why is accuracy a poor metric when 7% of examples are positive?
   <details><summary>Answer</summary>

   Precision = TP/(TP+FP), recall = TP/(TP+FN), F1 = their harmonic mean. With 7% positives, "always negative" scores 93% accuracy while finding nothing; precision/recall/F1 for the rare class expose that.
   </details>

2. Given $\Sigma = LL^\top$ with $L$ lower triangular, how do you solve $\Sigma z = d$ without forming $\Sigma^{-1}$?
   <details><summary>Answer</summary>

   Forward-substitute $Ly = d$, then back-substitute $L^\top z = y$. Each solve is $O(n^2)$. For the Gaussian log-density you only need the first half, because $d^\top\Sigma^{-1}d = \lVert L^{-1}d\rVert^2$.
   </details>

3. Why is $\arg\min_k \lVert x - \mu_k\rVert$ the same as $\arg\min_k \lVert x - \mu_k\rVert^2$, and why does that matter for speed?
   <details><summary>Answer</summary>

   The square root is monotone, so it does not change the order. Skipping it saves a `sqrt` per distance, and expanding $\lVert x\rVert^2 - 2x\cdot\mu_k + \lVert\mu_k\rVert^2$ turns the assignment step into a matrix product.
   </details>

**After you finish**

1. Why can the k-means cost never go up after a move step, even when the assignments are bad?
   <details><summary>Answer</summary>

   With assignments fixed, each cluster's term $\sum_i\lVert x^{(i)} - \mu_k\rVert^2$ is a convex quadratic in $\mu_k$ minimized by the mean. Replacing the old centroid by the mean can only lower (or keep) each term.
   </details>

2. Predict what happens on 8 well-separated blobs if two of the 8 initial centroids land in the same blob and you do one run with no restarts.
   <details><summary>Answer</summary>

   Usually it gets stuck in a local optimum: that blob stays split between two centroids while two other blobs share one centroid. The cost is clearly higher than the best solution. Restarts or k-means++ fix it.
   </details>

3. Estimate the compression ratio for a 128×128 RGB image quantized to K = 16 colours.
   <details><summary>Answer</summary>

   Original: $16384 \times 24 = 393{,}216$ bits. Compressed: $16 \times 24 + 16384 \times 4 = 65{,}920$ bits. Ratio ≈ 5.97, i.e. about 6×.
   </details>

4. Why is MNIST purity a misleading way to choose K? What is the purity at K = 60,000?
   <details><summary>Answer</summary>

   More clusters can only make each cluster more homogeneous, so purity rises with K whatever the data. At K = 60,000 every image is its own cluster and purity is 100%, which says nothing useful.
   </details>

5. Twenty independent features each have density around $10^{-20}$ at some test point. What does the product become in `double`, and what is $\log p$?
   <details><summary>Answer</summary>

   The product is $10^{-400}$. That is below the smallest `double` (about $5\times10^{-324}$), so it underflows to 0 and every such point gets the same score. In log-space it is simply $20 \times (-46.05) \approx -921$, with no problem.
   </details>

6. Predict what happens to the product model if a binary feature is 0 for every row of the fit set but 1 for some CV rows.
   <details><summary>Answer</summary>

   Its fitted variance is 0, so the log-density is $+\infty$ or NaN at 0 and $-\infty$ at 1. Every CV row with a 1 is flagged, and NaNs can break comparisons. Drop the feature or floor the variance.
   </details>

7. In Experiment 5, why can the density model catch a new anomaly type that a supervised model trained only on class 1 misses?
   <details><summary>Answer</summary>

   The density model only learns what *normal* looks like, so anything far from normal gets a low $p(x)$, whatever its type. The classifier learns a boundary between normal and class 1, and class 2 can fall on the "normal" side of that boundary.
   </details>

## Further reading

- Machine Learning Specialization, Course 3, Week 1: *Clustering* and *Anomaly detection*.
- Original Stanford/Coursera Machine Learning course (2011), Week 8 (*Clustering*) and
  Week 9 (*Anomaly Detection*).
- S. Lloyd, "Least squares quantization in PCM", *IEEE Trans. Information Theory*, 1982
  (the k-means iteration).
- D. Arthur and S. Vassilvitskii, "k-means++: The Advantages of Careful Seeding", SODA 2007.
- C. Bishop, *Pattern Recognition and Machine Learning*, 2006, Sections 2.3 (Gaussian) and
  9.1 (k-means).
- V. Chandola, A. Banerjee and V. Kumar, "Anomaly Detection: A Survey", *ACM Computing
  Surveys*, 2009.
