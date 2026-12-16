# 03-02: Recommender Systems

> You build two movie recommenders on MovieLens 100K and use them on yourself. The first,
> collaborative filtering, learns a feature vector for every movie and a parameter vector
> for every user from nothing but a sparse table of ratings. The second, content-based
> filtering, uses what you know about users and movies (age, occupation, genres, year) and
> pushes both through small neural "towers" whose outputs meet in a dot product. Along the
> way you learn to beat simple baselines honestly, handle brand-new users, find similar
> movies, and think about what recommender systems do to the people who use them.

**Syllabus coverage:** ML 3, module 2 (collaborative filtering, content-based
recommendations, recommending from a large catalogue, ethics) · **Prerequisites:** 01-02
(`matrix`, `preprocess`, `metrics`), 02-01 (`nn_basic`), 02-02 (multi-series plots,
train/dev discipline) · **Dataset:** MovieLens 100K (`data/ml-100k/`) · **New in core/:**
`nn_basic` extended (linear output, arbitrary upstream gradient, Adam step) · **Estimated
time:** 1.5–2 weeks of evenings (~20–25 h) · **Core path:** ~20 h (all steps except 13);
full: ~23 h

## What you will learn

- The recommender-system notation used in the course and the collaborative-filtering cost
  function with regularization.
- How to derive and implement gradients when only a sparse subset of entries is observed.
- Why baselines (global mean, user and item biases) matter and how much latent factors add
  on top of them.
- Mean normalization and what it does for users with no ratings (cold start).
- Using learned item features to find related items, and the limits of collaborative
  filtering.
- Content-based filtering with a two-tower neural network, including backprop through a dot
  product and L2 normalization.
- Retrieval and ranking for large catalogues, and the ethical questions recommender systems
  raise.

## Background

### Notation (as in the course)

- $n_u$ users, $n_m$ movies. MovieLens 100K: $n_u = 943$, $n_m = 1682$.
- $r(i,j) = 1$ if user $j$ has rated movie $i$; $y^{(i,j)}$ is that rating (1–5).
- $m^{(j)}$ = number of movies rated by user $j$.
- Movie $i$ has a feature vector $x^{(i)} \in \mathbb{R}^n$; user $j$ has parameters
  $w^{(j)} \in \mathbb{R}^n$ and $b^{(j)}$.
- Predicted rating: $\hat y^{(i,j)} = w^{(j)}\cdot x^{(i)} + b^{(j)}$.

Only about 6% of the $943 \times 1682$ table is filled. The whole problem is predicting the
other 94%.

### From per-user regression to collaborative filtering

If someone gave you movie features $x^{(i)}$ (say "romance" and "action" scores), learning
each user's $w^{(j)}, b^{(j)}$ would be $n_u$ separate regularized linear regressions. If
someone gave you all $w^{(j)}, b^{(j)}$, you could learn each $x^{(i)}$ the same way.
Collaborative filtering learns **both at once**, because many users rating the same movie
collectively pin down that movie's features. The cost is

$$J = \frac12 \sum_{(i,j):\,r(i,j)=1} \left(w^{(j)}\cdot x^{(i)} + b^{(j)} - y^{(i,j)}\right)^2 + \frac{\lambda}{2}\sum_{j=1}^{n_u}\lVert w^{(j)}\rVert^2 + \frac{\lambda}{2}\sum_{i=1}^{n_m}\lVert x^{(i)}\rVert^2 .$$

$J$ is not convex in $(w, b, x)$ jointly (it is convex in each block with the other fixed).
Initialize randomly with small values, otherwise the symmetric starting point
$x = w = 0$ is a saddle where every gradient vanishes.

**Exercise (derive):** with $e_{ij} = w^{(j)}\cdot x^{(i)} + b^{(j)} - y^{(i,j)}$, derive
$\partial J/\partial w^{(j)}$, $\partial J/\partial b^{(j)}$ and $\partial J/\partial x^{(i)}$.
Write them as sums over observed ratings only.

<details><summary>Check your derivation</summary>

$$\frac{\partial J}{\partial w^{(j)}} = \sum_{i:\,r(i,j)=1} e_{ij}\,x^{(i)} + \lambda w^{(j)}, \qquad \frac{\partial J}{\partial b^{(j)}} = \sum_{i:\,r(i,j)=1} e_{ij}, \qquad \frac{\partial J}{\partial x^{(i)}} = \sum_{j:\,r(i,j)=1} e_{ij}\,w^{(j)} + \lambda x^{(i)}.$$

Implementation: loop once over the list of observed `(i, j, y)` triplets, compute
$e_{ij}$, and accumulate into the three gradient buffers. Then add the regularization
terms. One pass costs $O(\#\text{ratings}\cdot n)$, never $O(n_u n_m n)$.
</details>

### Baselines

Before latent factors, fit these (on the training ratings only):

- **Global mean:** $\hat y = \mu$.
- **Bias model:** $\hat y^{(i,j)} = \mu + b_j^{\text{user}} + b_i^{\text{item}}$ with L2
  regularization on the biases. It captures "this user rates harshly" and "this movie is
  loved", and it is surprisingly strong.

Collaborative filtering only earns its keep if it beats the bias model.

### Mean normalization

Compute each movie's mean rating $\mu_i$ over its training ratings, train on
$y^{(i,j)} - \mu_i$, and predict $w^{(j)}\cdot x^{(i)} + b^{(j)} + \mu_i$. For a new user with
no ratings, regularization drives $w^{(j)}$ to 0 and $b^{(j)}$ never moves from its initial
0 (it receives no gradient), so the prediction falls back to the movie's average instead of
0 stars. The course model has a user bias $b^{(j)}$; mean
normalization plays the role of an item bias. You may add an explicit item bias as well.

### Finding related items

The learned $x^{(i)}$ are not interpretable one by one, but movies with similar feature
vectors tend to be liked by the same users. "Similar to movie $i$" =
$\arg\min_k \lVert x^{(k)} - x^{(i)}\rVert^2$.

**Limitations of collaborative filtering** (course): poor at cold start (new items with few
ratings, new users), and it cannot naturally use side information such as genre, user
age or location. Content-based filtering addresses this.

### Content-based filtering: the two-tower model

Each user $j$ has a feature vector $x_u^{(j)}$ (age, gender, occupation, per-genre average
ratings...) and each movie $i$ has $x_m^{(i)}$ (genres, year, average rating...). Two
neural networks map them to vectors of the **same** size $d$:

$$v_u^{(j)} = \text{NN}_u(x_u^{(j)}),\quad v_m^{(i)} = \text{NN}_m(x_m^{(i)}),\quad \hat y^{(i,j)} = \frac{v_u^{(j)}}{\lVert v_u^{(j)}\rVert}\cdot\frac{v_m^{(i)}}{\lVert v_m^{(i)}\rVert}.$$

The course normalizes both vectors to unit length, so the prediction lies in $[-1, 1]$.
Scale the targets to match, e.g. $(y-3)/2$, or add a learned scale and offset after the
dot product. Train both towers jointly with squared error over observed ratings.

**Exercise (derive):** let $u$ be the raw tower output and $\hat u = u/\lVert u\rVert$.
(a) Given the upstream gradient $g = \partial L/\partial \hat y$, find
$\partial L/\partial \hat u$ and $\partial L/\partial \hat m$. (b) Show that the Jacobian of
normalization is $(I - \hat u\hat u^\top)/\lVert u\rVert$ and hence find
$\partial L/\partial u$. (c) Why is the result orthogonal to $\hat u$, and what does that
say about the effect of the gradient on $\lVert u\rVert$?

<details><summary>Check your derivation</summary>

(a) $\partial L/\partial \hat u = g\,\hat m$ and $\partial L/\partial \hat m = g\,\hat u$.

(b) $\dfrac{\partial \hat u}{\partial u} = \dfrac{1}{\lVert u\rVert}\left(I - \hat u\hat u^\top\right)$,
so with $a = \partial L/\partial \hat u$:

$$\frac{\partial L}{\partial u} = \frac{a - (a\cdot\hat u)\,\hat u}{\lVert u\rVert}.$$

(c) The component along $\hat u$ is projected out: scaling $u$ does not change $\hat u$, so
the loss cannot depend on the length. Gradient steps change the direction only (to first
order), which is why a small $\varepsilon$ in $\lVert u\rVert + \varepsilon$ is enough to
avoid trouble.
</details>

### Large catalogues: retrieval and ranking

Scoring every movie for every user is fine for 1682 movies, not for millions. The course's
two-stage approach:

1. **Retrieval:** cheaply generate a few hundred plausible candidates: nearest neighbours
   of recently watched items (precomputed $v_m$ similarities), top movies in the user's
   favourite genres, popular items in their region. Remove already-watched items.
2. **Ranking:** score the candidates with the full model and show the top ones.

Because the movie tower does not depend on the user, all $v_m$ can be precomputed. At
request time you run the user tower once and take dot products. Retrieving more candidates
improves quality but costs latency. You tune this trade-off offline.

### Ethics

The course closes the topic with the harms recommenders can cause: optimizing engagement
can amplify outrage or conspiracy content; recommending what is most profitable for the
platform (e.g. the highest bidder for ad placement, payday-loan offers) rather than what is
best for the user; filter bubbles. Suggested mitigations include filtering out
exploitative businesses, being transparent with users about what is optimized, and
measuring more than click-through.

## The data

`data/ml-100k/` after unzipping:

- `u.data`: `user_id<TAB>item_id<TAB>rating<TAB>timestamp`, 100,000 rows. IDs are 1-based.
- `u1.base` / `u1.test`: the provided 80k/20k split of `u.data`, same format. Use these for
  every reported number so your results are comparable across runs. (Alternatively make
  your own seeded 80/20 split, but then stick with it.)
- `u.item`: pipe-separated; id, title (with year), release date (`01-Jan-1995`),
  video release date (empty), IMDb URL, then 19 genre flags (the first is "unknown"). The
  file is **Latin-1** encoded: read bytes, don't assume UTF-8. At least one movie has
  missing title/date fields.
- `u.user`: `id|age|gender|occupation|zip`. `u.occupation` lists the 21 occupations.

Gotchas:

- Hold out a **dev split** from `u1.base` (e.g. 10%) for choosing $\lambda$, $n$, learning
  rate and epochs. Report `u1.test` RMSE only for final configurations.
- Every statistic used as an input (movie means, per-genre user averages, item average
  rating, rating counts) must be computed from training ratings only. Otherwise you leak
  test labels into features.
- Check whether `u1.test` contains movies or users with no ratings in `u1.base`, and decide
  what each model predicts for them.
- Clip predictions to [1, 5] before computing RMSE (and report whether it helped).

## Step-by-step

### Step 1: Load the ratings

**Goal:** an efficient sparse representation.

Load ratings as a `std::vector<Rating{int user, item; double y;}>` with 0-based ids. Build
per-user and per-item index lists if you find them handy. Load movie titles and genres from
`u.item` and user info from `u.user`.

✅ **Checkpoint:** 100,000 ratings, 943 users, 1682 movies (6.3% of the table filled);
`u1.base` has 80,000 and `u1.test` 20,000. The mean rating is 3.530 over `u.data` and 3.528
over `u1.base`. Print a histogram of ratings (your `plot::histogram` from 03-01): 4 is the
most common value (34,174 of 100,000). Every `u1.test` user appears in `u1.base`, but 32
`u1.test` ratings are for movies that never appear in `u1.base`.

### Step 2: Baselines

**Goal:** numbers to beat.

Compute dev and test RMSE for the global mean. Then fit the bias model by gradient descent
(or by alternating closed-form updates: each bias given the others is a 1-D ridge
regression). Tune its $\lambda$ on dev.

✅ **Checkpoint:** global mean RMSE on `u1.test` is 1.154. The bias model lands roughly in
the 0.95–0.97 range (about 0.953 with a well-tuned $\lambda$). If your bias model is not clearly better than the global
mean, look for a bug before going further.

### Step 3: The collaborative-filtering cost and gradient check

**Goal:** a verified gradient before any training.

Store $X$ ($n_m \times n$), $W$ ($n_u \times n$) and $b$ ($n_u$) as `Matrix<double>`.
Implement `cost_and_grad(ratings, X, W, b, lambda)` with one pass over the triplets.

Build a tiny random problem (5 movies, 4 users, 3 features, ~12 observed ratings) and
compare every gradient entry with central differences.

✅ **Checkpoint:** relative error below about $10^{-7}$ for every parameter. Also check that
with $\lambda = 0$ and the true generating parameters of a synthetic noise-free problem,
the cost is exactly 0. Compare cost and gradients with `checks/03-02_cf_cost_grad.txt`
(the file format is described in `checks/README.md`).

### Step 4: Train with gradient descent

**Goal:** first working recommender.

Initialize $X, W$ with small random normals (e.g. std 0.1), $b = 0$. Use mean normalization
(check your movie means and de-normalized predictions against
`checks/03-02_mean_normalization.txt`).
Run full-batch gradient descent with $n = 10$. Plot training and dev RMSE against iteration
(multi-series plot from 02-02).

✅ **Checkpoint:** training RMSE goes down monotonically for a small enough learning rate.
Dev RMSE goes down, then flattens or rises if $\lambda$ is too small: that is overfitting,
and you should recognize it from 02-02. Plain GD is slow on this problem; you will likely
need thousands of iterations. Each iteration takes a few milliseconds.

### Step 5: A small Adam step

**Goal:** faster, less finicky optimization.

The course trains this model with Adam. A full optimizer library arrives in 05-02; for now
write a tiny inline Adam: per parameter array keep first and second moment buffers $m, v$,
update with bias correction, $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$.

```cpp
struct AdamState { std::vector<double> m, v; int t = 0; };
void adam_step(std::span<double> theta, std::span<const double> grad,
               AdamState& s, double lr, double b1 = 0.9, double b2 = 0.999,
               double eps = 1e-8);
```

✅ **Checkpoint:** Adam (lr around 0.01–0.1, tune it) reaches the GD dev RMSE in a small
fraction of the iterations. Plot both curves on one chart.

### Step 6: Tune and evaluate matrix factorization

**Goal:** an honest final RMSE.

Grid over $n \in \{5, 10, 20, 50\}$ and $\lambda$ on a log scale. Choose by dev RMSE, then
retrain on all of `u1.base` with the chosen setting and evaluate on `u1.test`.

✅ **Checkpoint:** a table of dev RMSE vs $(n, \lambda)$. Final test RMSE roughly
0.92–0.95 for the course model (a reference run with $n = 10$, $\lambda = 10$ and Adam reached
about 0.93): better than the bias model, but not by an enormous margin. Large $n$ with small
$\lambda$ overfits badly: with $n = 50$, $\lambda = 1$ training RMSE drops below 0.2 while
test RMSE rises above 1.1, worse than the bias model.

### Step 7: Add yourself

**Goal:** a recommender you can judge personally.

Write a small text file with ~20 movies you know and your ratings (`item_id rating`; grep
`u.item` for titles). Append them as user 944, retrain, and print your top 15 predicted
movies among those you haven't rated, with predicted rating and number of training
ratings. Filter out movies with very few ratings (e.g. fewer than 20) or show the count
next to each.

✅ **Checkpoint:** the list makes some sense for your taste (genres you rated highly show
up). Without the count filter, obscure movies with one 5-star rating may dominate: note
why. Remove all your ratings, retrain, and confirm your predictions equal the movie means up to optimizer noise
(cold start with mean normalization).

### Step 8: Similar movies

**Goal:** use the learned item features.

For a few well-known movies (*Star Wars (1977)*, *Toy Story (1995)*, *Fargo (1996)*,
*Scream (1996)*), list the 10 nearest movies by $\lVert x^{(k)} - x^{(i)}\rVert^2$, restricted
to movies with at least ~50 ratings. Also try cosine similarity.

✅ **Checkpoint:** neighbours of *Star Wars* include other popular 70s/80s adventure and sci-fi
films (e.g. its sequels). The lists are noisier for movies with few ratings. Compare
Euclidean and cosine in NOTES.md.

### Step 9: Extend `nn_basic` for regression towers

**Goal:** prepare your 02-01 network code for the two-tower model.

In 02-01 the output layer was probably fused with softmax-cross-entropy. You now need:
(a) a linear output (no activation), (b) `backward(upstream_grad)` that accepts an
arbitrary gradient with respect to the network output for a mini-batch, (c) the Adam step
from Step 5 applied to every layer's weights and biases.

```cpp
Matrix<double> forward(const Matrix<double>& X);             // caches activations
void backward(const Matrix<double>& dL_dOut);                 // fills layer grads
void adam_update(double lr);                                  // per-layer AdamState
```

✅ **Checkpoint:** gradient-check a 3→4→2 network with a loss $L = \sum_k c_k\,\text{out}_k$
for random fixed $c$ (that gives an arbitrary upstream gradient). Relative error below
$10^{-6}$.

### Step 10: Feature engineering for content-based filtering

**Goal:** user and movie feature vectors, built without leakage.

- *User:* age (standardized), gender (0/1), occupation one-hot (21), the user's average
  rating per genre over training ratings (19, use the user's overall mean or the global mean
  where they rated nothing in a genre), optionally log of rating count.
- *Movie:* 19 genre flags, release year (standardized; impute missing), average training
  rating, log of training rating count.

Standardize continuous columns with your `preprocess` scaler fitted on training rows.

✅ **Checkpoint:** user matrix 943 × ~42–43, movie matrix 1682 × ~22. No NaN anywhere (assert
it). Recompute the per-genre averages from `u.data` instead of `u1.base` once, and see the
dev RMSE in Step 12 become suspiciously good: that is leakage.

### Step 11: The two-tower model and its gradient

**Goal:** forward and backward through dot product and normalization.

Build two towers with `nn_basic`, e.g. user: in → 64 → 32, movie: in → 64 → 32, ReLU hidden
layers, linear outputs. For a mini-batch of `(user, movie, y)` triplets: gather features,
run both towers, normalize rows, take row-wise dot products, compute MSE against scaled
targets, then backprop using your derivation into both towers.

The reference answer key uses no ε in $u/\lVert u\rVert$. A ReLU tower can output an
all-zero vector, so guarding with $\lVert u\rVert + \varepsilon$ (e.g. $\varepsilon = 10^{-12}$) is
reasonable; it changes results only at that level.

✅ **Checkpoint:** compare the normalization + dot-product backward pass with
`checks/03-02_two_tower_cosine.txt`, then gradient-check the whole pipeline (towers +
normalization + dot product + MSE) on 5 triplets with tiny towers. Then overfit 200 training ratings: training loss
should go close to 0.

### Step 12: Train and compare

**Goal:** a content-based recommender with honest numbers.

Train with mini-batches (e.g. 256), Adam, and a few to a few dozen epochs, watching dev
RMSE (convert predictions back to the 1–5 scale). An epoch over 80k ratings with these
tower sizes should take seconds.

✅ **Checkpoint:** a table with test RMSE for global mean, bias model, matrix factorization
and two-tower. Expect the two-tower model to beat the global mean clearly. Whether it beats
the bias model or matrix factorization depends on your features; it is often in the same
ballpark or somewhat worse on this dataset, because coarse demographic features say less
than a user's actual ratings. Record what you observe without forcing a narrative.

### Step 13: Recommend, retrieve, rank (optional)

**Goal:** the large-catalogue workflow at small scale.

1. Precompute all movie vectors $\hat v_m$. Build a user vector for yourself from features
   (enter your age, occupation, and genre averages from your Step 7 ratings).
2. *Retrieval:* gather candidates from (a) 20 nearest neighbours (by $\hat v_m$ dot product)
   of each movie you rated 5, (b) the top movies by average rating in your two favourite
   genres. Remove already rated.
3. *Ranking:* score candidates with the full model; print the top 10.

Also show the movies most similar to *Star Wars* by $\hat v_m$ and compare with Step 8.

✅ **Checkpoint:** retrieval returns a few dozen to a few hundred candidates; ranking orders
them. Compare the overlap of these top 10 with "score every movie" top 10. Compare with your
collaborative-filtering list in NOTES.md.

## Experiments

Answer in NOTES.md.

1. **Number of features.** Plot train and dev RMSE against $n$ for fixed $\lambda$, then
   against $\lambda$ for fixed $n$. Identify high-bias and high-variance regions.
2. **Mean normalization.** Train with and without it. Compare test RMSE and the
   predictions for a user with zero or one rating.
3. **Data per user.** Bucket test users by their number of training ratings. Plot RMSE per
   bucket for the bias model, MF and two-tower. Which model handles sparse users best?
4. **Item cold start.** Pick 20 movies, delete all their training ratings, retrain both
   models. Which model can still make meaningful predictions for them, and why?
5. **Normalize or not.** Train the two-tower model without L2 normalization (raw dot
   product, unscaled targets). Compare stability and dev RMSE.
6. **Ethics.** Your MF model ranks by predicted rating. Look at how often each movie
   appears in all users' top 10. Is the recommendation distribution more concentrated than
   the rating distribution (a popularity feedback loop)? Write down one change that would
   make recommendations more diverse and one metric you would monitor.

## Common pitfalls

- **Dense loops.** Iterating over all 1.6M (user, movie) pairs instead of 80k ratings.
- **Zero initialization.** All-zero $X$ and $W$ get stuck; initialize randomly.
- **Forgetting to add back the mean** at prediction time after mean normalization.
- **Leakage** through features computed on the full dataset (Step 10).
- **Off-by-one IDs.** The files are 1-based.
- **Latin-1 in `u.item`.** Titles with accented characters print as garbage if you treat
  them as UTF-8; convert bytes ≥ 0x80 explicitly if you care.
- **Dividing by $\lVert u\rVert$ when it is 0.** Add a small epsilon.
- **Comparing on different splits.** All models must report on the same `u1.test`.

## Stretch goals

- **Alternating least squares:** with $X$ fixed, each $w^{(j)}$ is a small ridge regression
  you can solve exactly with your Cholesky. Compare convergence speed with Adam.
- **Implicit feedback:** treat "rated or not" as the signal and train with sampled negatives
  for top-N recommendation; evaluate precision@10.
- **Run on `u1`–`u5`** (the five provided folds) and report mean ± std of RMSE.
- **Learned scale/offset** after the two-tower dot product instead of fixed target scaling.
- **Hybrid model:** concatenate a learned per-user/per-item embedding to the two towers'
  inputs and compare with pure CF and pure content-based models.

## Done when

- [ ] Gradient-checked collaborative-filtering cost over sparse triplets.
- [ ] Test RMSE table: global mean, bias model, MF (GD and Adam), two-tower.
- [ ] Train/dev curves and a $(n, \lambda)$ tuning table.
- [ ] Personal top-15 recommendations from MF with the cold-start check (and from the
      two-tower model if you did Step 13).
- [ ] Similar-movie lists from MF (and from the two-tower model, Step 13).
- [ ] `nn_basic` supports linear outputs, arbitrary upstream gradients and Adam, with a
      gradient-check test.
- [ ] Retrieval + ranking demo (optional Step 13).
- [ ] NOTES.md answers all experiment questions, including the ethics one.

**Promote to `core/`:** the `nn_basic` extensions (linear output, `backward(upstream)`, Adam
state per layer), a generic `adam_step` helper (you reuse it in 03-04 until `optim` arrives
in 05-02), and a sparse-triplet `Rating` loader if you want it later. The collaborative
filtering model itself can stay in the project.

## Self-check quiz

**Before you start**

1. For ridge regression with cost $\frac12\sum_i(w\cdot x_i - y_i)^2 + \frac\lambda2\lVert w\rVert^2$, what is the gradient with respect to $w$?
   <details><summary>Answer</summary>

   $\sum_i (w\cdot x_i - y_i)\,x_i + \lambda w$. Collaborative filtering uses exactly this form twice, once per user and once per movie, restricted to observed ratings.
   </details>

2. What does RMSE measure, and why might clipping predictions to [1, 5] lower it?
   <details><summary>Answer</summary>

   The root of the mean squared prediction error, in rating units. A prediction of 5.4 for a true 5 has error 0.4; clipped to 5 it has error 0. Clipping never increases any individual error when the truth is inside [1, 5].
   </details>

3. In your 02-01 network, what does `backward` need from the layer above, and why does a two-tower model need an "arbitrary upstream gradient" version?
   <details><summary>Answer</summary>

   It needs $\partial L/\partial(\text{output})$ for the batch. In 02-01 that came fused from softmax-cross-entropy; here the loss sits after a normalization and a dot product that combine two networks, so each tower must accept whatever gradient that combination produces.
   </details>

**After you finish**

1. Why must $X$ and $W$ be initialized randomly rather than to zero?
   <details><summary>Answer</summary>

   At $X = W = 0$ every gradient term $e_{ij}x^{(i)}$ and $e_{ij}w^{(j)}$ is zero, so they never move: it is a saddle point. Random small values break the symmetry.
   </details>

2. Estimate the cost of one full-batch gradient pass for $n = 10$ on `u1.base`, versus a dense loop over the whole table.
   <details><summary>Answer</summary>

   About $80{,}000 \times 10 \times$ a few flops ≈ a few million operations, i.e. milliseconds. A dense loop would touch $943 \times 1682 \approx 1.6$ million pairs × 10, about 20 times more work, almost all of it wasted on unobserved entries.
   </details>

3. Predict what happens to dev RMSE if you train $n = 50$ with $\lambda$ close to 0 for many epochs.
   <details><summary>Answer</summary>

   Training RMSE falls far below 0.5 while dev RMSE climbs, ending worse than the bias model and possibly worse than the global mean. With 80k ratings and ~130k parameters the model memorizes the training ratings.
   </details>

4. A brand-new movie has no ratings. What does matrix factorization with mean normalization predict for it, and what can the two-tower model do instead?
   <details><summary>Answer</summary>

   It has no movie mean, so you need a fallback (e.g. the global mean), and its $x^{(i)}$ stays near 0, so every user gets roughly the same prediction. The two-tower model computes $v_m$ from genres and year, so it can still rank the movie differently for different users.
   </details>

5. Why is the gradient with respect to the raw tower output $u$ orthogonal to $\hat u$?
   <details><summary>Answer</summary>

   The loss depends on $u$ only through $u/\lVert u\rVert$, which does not change when $u$ is scaled. So the directional derivative along $u$ is zero, and the Jacobian $(I - \hat u\hat u^\top)/\lVert u\rVert$ removes that component.
   </details>

6. You compute the per-genre user averages from `u.data` instead of `u1.base`. Predict what happens to dev and test RMSE, and why it is wrong.
   <details><summary>Answer</summary>

   Both look better than they should, because the features now contain the held-out ratings themselves (leakage). The improvement would vanish on genuinely new ratings.
   </details>

7. Why does the two-stage retrieval/ranking design work for a catalogue of millions of items?
   <details><summary>Answer</summary>

   The movie tower does not depend on the user, so all $v_m$ are computed offline. At request time you run the user tower once, retrieve a few hundred candidates cheaply, and spend the expensive full model only on those.
   </details>

## Further reading

- Machine Learning Specialization, Course 3, Week 2: *Collaborative filtering*,
  *Recommender systems implementation detail*, *Content-based filtering*.
- Original Stanford/Coursera Machine Learning course (2011), Week 9: *Recommender Systems*.
- Y. Koren, R. Bell and C. Volinsky, "Matrix Factorization Techniques for Recommender
  Systems", *IEEE Computer*, 2009.
- F. M. Harper and J. A. Konstan, "The MovieLens Datasets: History and Context", *ACM
  Transactions on Interactive Intelligent Systems*, 2015.
- P. Covington, J. Adams and E. Sargin, "Deep Neural Networks for YouTube Recommendations",
  RecSys 2016 (the retrieval/ranking split at scale).
- D. Kingma and J. Ba, "Adam: A Method for Stochastic Optimization", ICLR 2015.
