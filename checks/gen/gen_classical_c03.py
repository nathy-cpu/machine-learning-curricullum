"""Answer keys for course 03 (03-01, 03-02, 03-03, 03-04)."""

import math

import numpy as np
from scipy import stats as sstats
from scipy import linalg as slinalg

from gen_classical_common import (CheckFile, require, close, fd_grad, check_grads, rng,
                                  sign_normalize_columns)


# ==============================================================================================
# 03-01
# ==============================================================================================

def kmeans_assign(X, C):
    d = ((X[:, None, :] - C[None, :, :]) ** 2).sum(-1)
    srt = np.sort(d, axis=1)
    require(np.min(srt[:, 1] - srt[:, 0]) > 1e-6, "k-means assignment tie")
    return np.argmin(d, axis=1)


def distortion(X, C, a):
    return float(np.mean(((X - C[a]) ** 2).sum(-1)))


def resize_matrix(n_in, n_out):
    """1-D half-pixel-centre linear interpolation as an n_out x n_in matrix."""
    R = np.zeros((n_out, n_in))
    for d in range(n_out):
        src = (d + 0.5) * n_in / n_out - 0.5
        src = min(max(src, 0.0), n_in - 1.0)
        x0 = int(math.floor(src))
        x1 = min(x0 + 1, n_in - 1)
        t = src - x0
        R[d, x0] += 1 - t
        R[d, x1] += t
    return R


def resize_loop(img, H2, W2):
    """Per-pixel bilinear (4 neighbours), HWC; independent of resize_matrix."""
    H, W, C = img.shape
    out = np.zeros((H2, W2, C))
    for y in range(H2):
        sy = min(max((y + 0.5) * H / H2 - 0.5, 0.0), H - 1.0)
        y0 = int(sy)
        y1 = min(y0 + 1, H - 1)
        ty = sy - y0
        for x in range(W2):
            sx = min(max((x + 0.5) * W / W2 - 0.5, 0.0), W - 1.0)
            x0 = int(sx)
            x1 = min(x0 + 1, W - 1)
            tx = sx - x0
            top = (1 - tx) * img[y0, x0] + tx * img[y0, x1]
            bot = (1 - tx) * img[y1, x0] + tx * img[y1, x1]
            out[y, x] = (1 - ty) * top + ty * bot
    return out


def gen_03_01_resize():
    a = np.array([[0.0, 0.5], [0.75, 0.25]])[:, :, None]
    o1 = resize_loop(a, 4, 4)
    close(o1[..., 0], resize_matrix(2, 4) @ a[..., 0] @ resize_matrix(2, 4).T, rtol=1e-15, atol=1e-16,
          what="resize 2x2 separable")
    close(o1[0, :, 0], [0.0, 0.125, 0.375, 0.5], rtol=0, atol=0, what="resize hand row")
    r = rng(3011)
    b = np.round(r.uniform(0, 1, (3, 5, 3)), 3)
    o2 = resize_loop(b, 7, 4)
    Rh, Rw = resize_matrix(3, 7), resize_matrix(5, 4)
    for c in range(3):
        close(o2[..., c], Rh @ b[..., c] @ Rw.T, rtol=1e-14, atol=1e-15, what="resize 3x5 separable")
    require(np.all(o2 >= b.min() - 1e-15) and np.all(o2 <= b.max() + 1e-15), "resize out of range")
    f = CheckFile("03-01_bilinear_resize.txt", """
03-01 Step 1: bilinear resize with HALF-PIXEL CENTRES (align_corners = false), Image layout HWC.
For each output row y (and likewise each output column x, independently):
  src = (y + 0.5) * H_in / H_out - 0.5, then clamp src to [0, H_in - 1];
  y0 = floor(src), y1 = min(y0 + 1, H_in - 1), t = src - y0;
value = (1-ty)[(1-tx) I(y0,x0) + tx I(y0,x1)] + ty[(1-tx) I(y1,x0) + tx I(y1,x1)], per channel.
(Clamping the coordinate is equivalent to clamping the neighbour indices at the edges.)
Case 1: in.img_2x2 (H=2, W=2, C=1) [[0, 0.5], [0.75, 0.25]] -> out.img_4x4 (4 x 4 x 1).
  Output coordinates map to source 0 (clamped from -0.25), 0.25, 0.75, 1 (clamped from 1.25), so the first row is
  (0, 0.125, 0.375, 0.5). All values are exact.
Case 2 (non-integer ratios, upscale in H, downscale in W): in.img_3x5 (H=3, W=5, C=3) -> out.img_7x4 (7 x 4 x 3).
  Row source coordinates: (y + 0.5) * 3/7 - 0.5; column source coordinates: (x + 0.5) * 5/4 - 0.5.
Checked against a separable (interpolation-matrix) implementation.
Suggested tolerance: absolute 1e-6 (float images), 1e-12 in double.
""")
    f.tensor("in.img_2x2", a)
    f.tensor("out.img_4x4", o1)
    f.tensor("in.img_3x5", b)
    f.tensor("out.img_7x4", o2)
    f.write()


def gen_03_01():
    gen_03_01_resize()
    # ---------------- k-means --------------------------------------------------------------------
    def attempt(seed):
        r = rng(seed)
        centres = np.array([[0.0, 0.0], [4.0, 1.0], [1.5, 4.0]])
        X = np.round(np.concatenate([c + r.normal(0, 0.9, (4, 2)) for c in centres]), 3)
        X = X[r.permutation(12)]
        C0 = X[[0, 1, 2]].copy()
        a1 = kmeans_assign(X, C0)
        require(all(np.sum(a1 == k) > 0 for k in range(3)), "empty cluster")
        J_assign = distortion(X, C0, a1)
        C1 = np.array([X[a1 == k].mean(0) for k in range(3)])
        J_move = distortion(X, C1, a1)
        require(J_move <= J_assign, "move increased J")
        # loop-based cross-check of the first assignment
        for i in range(12):
            best = min(range(3), key=lambda k: sum((X[i, d] - C0[k, d]) ** 2 for d in range(2)))
            require(best == a1[i], "assign loop")
        C, a = C1.copy(), a1.copy()
        hist = [J_move]
        for it in range(100):
            a_new = kmeans_assign(X, C)
            require(distortion(X, C, a_new) <= hist[-1] + 1e-12, "J increased")
            if np.array_equal(a_new, a):
                break
            a = a_new
            require(all(np.sum(a == k) > 0 for k in range(3)), "empty cluster")
            C = np.array([X[a == k].mean(0) for k in range(3)])
            hist.append(distortion(X, C, a))
        require(len(hist) >= 3, "want at least 3 move steps")
        return X, C0, a1, J_assign, C1, J_move, hist, a, C

    res = None
    for seed in range(301, 2000):
        try:
            res = attempt(seed)
            break
        except AssertionError:
            continue
    require(res is not None, "no suitable k-means instance")
    X, C0, a1, J_assign, C1, J_move, hist, a, C = res
    f = CheckFile("03-01_kmeans_step.txt", """
03-01 Step 2: k-means steps from a given initialization (K = 3, 12 points in 2-D).
Initial centroids = rows 0, 1, 2 of in.X (in.init_centroids). Cluster ids are 0-based.
Distortion J = 1/m sum_i ||x_i - mu_{c_i}||^2 (squared Euclidean, averaged over m = 12).
Iteration 1: assignment step -> out.assign_1; J with the OLD (initial) centroids -> out.J_after_assign_1;
move step -> out.centroids_1 (cluster means); J after the move -> out.J_after_move_1.
Then repeat (assign, move) until no assignment changes: out.J_history[t] = J after the t-th move step
(out.J_history[0] = out.J_after_move_1); out.final_assign, out.final_centroids. No ties, no empty clusters.
Suggested tolerance: exact for assignments, relative 1e-12 otherwise.
""")
    f.tensor("in.X", X)
    f.tensor("in.init_centroids", C0)
    f.tensor("out.assign_1", a1)
    f.param("out.J_after_assign_1", J_assign)
    f.tensor("out.centroids_1", C1)
    f.param("out.J_after_move_1", J_move)
    f.tensor("out.J_history", np.array(hist))
    f.tensor("out.final_assign", a)
    f.tensor("out.final_centroids", C)
    f.write()

    # ---------------- Gaussian log-densities ---------------------------------------------------
    r = rng(302)
    xu = np.array([-1.0, 0.0, 1.5, 2.3, 40.0])
    mu_u, var_u = 1.5, 0.64
    lp_u = -0.5 * np.log(2 * np.pi * var_u) - (xu - mu_u) ** 2 / (2 * var_u)
    close(lp_u, sstats.norm.logpdf(xu, mu_u, math.sqrt(var_u)), rtol=1e-13, what="univariate")
    close(-0.5 * math.log(2 * math.pi), sstats.norm.logpdf(0.0), rtol=1e-15, what="std normal at 0")

    L0 = np.array([[1.0, 0, 0], [0.6, 0.8, 0], [-0.3, 0.4, 0.5]])
    Xf = np.round(r.normal(0, 1, (8, 3)) @ L0.T + np.array([2.0, -1.0, 0.5]), 3)
    Xt = np.round(r.normal(0, 1.3, (4, 3)) @ L0.T + np.array([2.0, -1.0, 0.5]), 3)
    mu = Xf.mean(0)
    var = Xf.var(0)  # MLE 1/m
    lp_diag = np.sum(-0.5 * np.log(2 * np.pi * var) - (Xt - mu) ** 2 / (2 * var), axis=1)
    close(lp_diag, sstats.multivariate_normal(mu, np.diag(var)).logpdf(Xt), rtol=1e-12, what="diag model")
    Xc = Xf - mu
    S = Xc.T @ Xc / 8
    Lc = np.linalg.cholesky(S)
    lp_full = []
    for x in Xt:
        z = slinalg.solve_triangular(Lc, x - mu, lower=True)
        lp_full.append(-0.5 * z @ z - np.sum(np.log(np.diag(Lc))) - 1.5 * math.log(2 * math.pi))
    lp_full = np.array(lp_full)
    close(lp_full, sstats.multivariate_normal(mu, S).logpdf(Xt), rtol=1e-12, what="full model")
    f = CheckFile("03-01_gaussian_logpdf.txt", """
03-01 Steps 10 and 12: Gaussian log-densities (natural log).
(1) Univariate: log p(x; mu, var) = -1/2 log(2 pi var) - (x - mu)^2 / (2 var), with in.mu_u = 1.5, in.var_u = 0.64
    (var is the VARIANCE, not sigma) -> out.logp_u. Standard normal at 0: out.logp_std0 = -1/2 log(2 pi).
(2) Fit on in.X_fit (8 x 3): out.mu = column means, out.var = MLE variances (divide by m = 8, not m-1).
    Product (diagonal) model: out.logp_diag[i] = sum_j log p(X_test[i,j]; mu_j, var_j)  for in.X_test (4 x 3).
(3) Multivariate model: out.Sigma = 1/m Xc^T Xc (Xc = X_fit - mu), out.L = lower Cholesky factor of Sigma,
    out.logp_full[i] = -1/2 ||z||^2 - sum_j log L_jj - (n/2) log(2 pi) with L z = x - mu (n = 3).
Cross-checked against scipy.stats. Suggested tolerance: relative 1e-11.
""")
    f.tensor("in.x_u", xu)
    f.param("in.mu_u", mu_u)
    f.param("in.var_u", var_u)
    f.tensor("out.logp_u", lp_u)
    f.param("out.logp_std0", -0.5 * math.log(2 * math.pi))
    f.tensor("in.X_fit", Xf)
    f.tensor("in.X_test", Xt)
    f.tensor("out.mu", mu)
    f.tensor("out.var", var)
    f.tensor("out.logp_diag", lp_diag)
    f.tensor("out.Sigma", S)
    f.tensor("out.L", Lc)
    f.tensor("out.logp_full", lp_full)
    f.write()

    # ---------------- epsilon selection by F1 --------------------------------------------------
    lp = np.array([-3.2, -1.1, -9.7, -2.5, -0.8, -6.4, -1.9, -4.4, -12.3, -2.5, -1.4, -5.1, -0.6, -7.8, -3.9])
    yl = np.array([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1])
    cands = np.unique(lp)

    def table(rule):
        rows = []
        for t in cands:
            flag = lp < t if rule == "lt" else lp <= t
            TP = int(np.sum(flag & (yl == 1)))
            FP = int(np.sum(flag & (yl == 0)))
            FN = int(np.sum(~flag & (yl == 1)))
            P = TP / (TP + FP) if TP + FP > 0 else 0.0
            R = TP / (TP + FN)
            F = 2 * P * R / (P + R) if P + R > 0 else 0.0
            rows.append((t, TP, FP, FN, P, R, F))
        return np.array(rows)
    T_lt = table("lt")
    T_le = table("le")
    for T in (T_lt, T_le):
        k = int(np.argmax(T[:, 6]))
        require(np.sum(T[:, 6] == T[k, 6]) == 1, "eps F1 tie")
    k_lt = int(np.argmax(T_lt[:, 6]))
    k_le = int(np.argmax(T_le[:, 6]))
    f = CheckFile("03-01_select_epsilon.txt", """
03-01 Step 10: choosing log(epsilon) on the CV set by maximal F1 (anomaly = positive class = 1).
in.logp = CV log-densities (15 values, -2.5 appears twice), in.label (1 = anomaly).
Candidates = every DISTINCT value of in.logp, ascending -> out.candidates (14).
Main rule (guide: flag if p(x) < epsilon): anomaly iff logp < t (STRICT).
out.table_lt has one row per candidate: [t, TP, FP, FN, precision, recall, F1]
(precision := 0 and F1 := 0 when nothing is flagged, e.g. at the smallest candidate).
out.best_logeps_lt / out.best_f1_lt = argmax / max F1 (unique).
If you flag with logp <= t instead, compare with out.table_le / out.best_logeps_le / out.best_f1_le.
Suggested tolerance: exact for counts, relative 1e-12 otherwise.
""")
    f.tensor("in.logp", lp)
    f.tensor("in.label", yl)
    f.tensor("out.candidates", cands)
    f.tensor("out.table_lt", T_lt)
    f.param("out.best_logeps_lt", T_lt[k_lt, 0])
    f.param("out.best_f1_lt", T_lt[k_lt, 6])
    f.tensor("out.table_le", T_le)
    f.param("out.best_logeps_le", T_le[k_le, 0])
    f.param("out.best_f1_le", T_le[k_le, 6])
    f.write()


# ==============================================================================================
# 03-02
# ==============================================================================================

def gen_03_02():
    # ---------------- collaborative filtering cost and gradient --------------------------------
    r = rng(3021)
    nm, nu, n = 5, 4, 3
    X = np.round(r.normal(0, 0.5, (nm, n)), 3)
    W = np.round(r.normal(0, 0.5, (nu, n)), 3)
    b = np.round(r.normal(0, 0.3, nu), 3)
    trip = [(0, 0, 5), (0, 1, 4), (0, 3, 1), (1, 0, 3), (1, 2, 2), (2, 1, 5), (2, 2, 4), (2, 3, 3),
            (3, 0, 1), (3, 1, 2), (3, 2, 5), (3, 3, 4)]  # movie 4 has no ratings
    R = np.array(trip, dtype=float)
    lam = 1.5

    def cost(X, W, b):
        J = 0.0
        for i, j, y in trip:
            e = W[j] @ X[i] + b[j] - y
            J += 0.5 * e * e
        return J + lam / 2 * (np.sum(W ** 2) + np.sum(X ** 2))
    gX = lam * X.copy()
    gW = lam * W.copy()
    gb = np.zeros(nu)
    for i, j, y in trip:
        e = W[j] @ X[i] + b[j] - y
        gX[i] += e * W[j]
        gW[j] += e * X[i]
        gb[j] += e
    # vectorized independent cost
    Rm = np.zeros((nm, nu))
    Ym = np.zeros((nm, nu))
    for i, j, y in trip:
        Rm[i, j] = 1
        Ym[i, j] = y
    Jv = 0.5 * np.sum(Rm * (X @ W.T + b[None, :] - Ym) ** 2) + lam / 2 * (np.sum(W ** 2) + np.sum(X ** 2))
    close(cost(X, W, b), Jv, rtol=1e-13, what="CF cost")
    P = {"X": X.copy(), "W": W.copy(), "b": b.copy()}
    num = fd_grad(lambda: cost(P["X"], P["W"], P["b"]), P)
    check_grads({"X": gX, "W": gW, "b": gb}, num, "CF grad")
    f = CheckFile("03-02_cf_cost_grad.txt", """
03-02 Step 3: collaborative-filtering cost and gradients (course form, NOT averaged).
in.X is n_m x n = 5 x 3 (movie features, row i = x^(i)), in.W is n_u x n = 4 x 3 (row j = w^(j)), in.b has n_u = 4.
in.ratings: one row per observed rating [movie i, user j, y] (0-based ids), 12 ratings. Movie 4 has NO ratings
(its gradient is only lambda x^(4)).
J = 1/2 sum_{(i,j) rated} (w^(j).x^(i) + b^(j) - y^(i,j))^2 + lambda/2 sum_j ||w^(j)||^2 + lambda/2 sum_i ||x^(i)||^2,
lambda = 1.5 (b is not regularized). grad.X, grad.W, grad.b = gradient of the scalar J.
Suggested tolerance: relative 1e-12.
""")
    f.tensor("in.X", X)
    f.tensor("in.W", W)
    f.tensor("in.b", b)
    f.tensor("in.ratings", R)
    f.param("in.lambda", lam)
    f.param("out.J", cost(X, W, b))
    f.tensor("grad.X", gX)
    f.tensor("grad.W", gW)
    f.tensor("grad.b", gb)
    f.write()

    # ---------------- mean normalization -------------------------------------------------------
    trip2 = [(0, 0, 5), (0, 1, 4), (1, 0, 3), (1, 2, 2), (1, 3, 4), (2, 1, 5), (2, 3, 3), (3, 2, 1), (4, 0, 2), (4, 3, 5)]
    R2 = np.array(trip2, dtype=float)
    mu = np.array([np.mean([y for i, j, y in trip2 if i == k]) for k in range(5)])
    ynorm = np.array([y - mu[i] for i, j, y in trip2])
    pred = X @ W.T + b[None, :] + mu[:, None]
    f = CheckFile("03-02_mean_normalization.txt", """
03-02 Mean normalization (Background, Step 4). in.ratings rows are [movie i, user j, y], 0-based; every movie
has at least one rating. out.mu[i] = mean of movie i's ratings; out.y_normalized[k] = y_k - mu[i_k] (same order
as in.ratings). Prediction with parameters in.X (5x3), in.W (4x3), in.b (4):
out.pred[i, j] = w^(j).x^(i) + b^(j) + mu[i]  (5 x 4, all pairs, rated or not).
A new user with w = 0, b = 0 is predicted mu[i] for every movie (cold start).
Suggested tolerance: relative 1e-13.
""")
    f.tensor("in.ratings", R2)
    f.tensor("in.X", X)
    f.tensor("in.W", W)
    f.tensor("in.b", b)
    f.tensor("out.mu", mu)
    f.tensor("out.y_normalized", ynorm)
    f.tensor("out.pred", pred)
    f.write()

    # ---------------- two-tower normalize + dot backward --------------------------------------
    r = rng(3022)
    U = np.round(r.normal(0, 1, (4, 3)), 3)
    M = np.round(r.normal(0, 1, (4, 3)), 3)
    dout = np.round(r.normal(0, 1, 4), 3)

    def fwd(U, M):
        uh = U / np.linalg.norm(U, axis=1, keepdims=True)
        mh = M / np.linalg.norm(M, axis=1, keepdims=True)
        return np.sum(uh * mh, axis=1)
    yh = fwd(U, M)
    nu_ = np.linalg.norm(U, axis=1, keepdims=True)
    nm_ = np.linalg.norm(M, axis=1, keepdims=True)
    uh, mh = U / nu_, M / nm_
    a = dout[:, None] * mh
    gU = (a - np.sum(a * uh, 1, keepdims=True) * uh) / nu_
    c = dout[:, None] * uh
    gM = (c - np.sum(c * mh, 1, keepdims=True) * mh) / nm_
    close(np.sum(gU * U, 1), np.zeros(4), atol=1e-14, what="gU orthogonal to u")
    P = {"U": U.copy(), "M": M.copy()}
    num = fd_grad(lambda: float(dout @ fwd(P["U"], P["M"])), P)
    check_grads({"U": gU, "M": gM}, num, "two tower")
    f = CheckFile("03-02_two_tower_cosine.txt", """
03-02 Step 11 (Exercise): backward through row-normalization + row-wise dot product (cosine similarity).
in.U (B x d = 4 x 3) raw user-tower outputs, in.M (4 x 3) raw movie-tower outputs (one triplet per row).
uhat = u/||u||, mhat = m/||m|| (no epsilon), out.yhat[b] = uhat_b . mhat_b.
in.dout = dL/dyhat (4, arbitrary). With a = dout_b * mhat_b:  grad.U[b] = (a - (a.uhat_b) uhat_b)/||u_b||,
and symmetrically grad.M[b] with c = dout_b * uhat_b. Each grad.U row is orthogonal to its u row.
Suggested tolerance: relative 1e-12 (absolute 1e-14).
""")
    f.tensor("in.U", U)
    f.tensor("in.M", M)
    f.tensor("out.yhat", yh)
    f.tensor("in.dout", dout)
    f.tensor("grad.U", gU)
    f.tensor("grad.M", gM)
    f.write()


# ==============================================================================================
# 03-03
# ==============================================================================================

def jacobi_eig(A, tol=1e-15, max_sweeps=100):
    A = A.copy()
    n = A.shape[0]
    V = np.eye(n)
    for _ in range(max_sweeps):
        off = math.sqrt(np.sum((A - np.diag(np.diag(A))) ** 2))
        if off < tol * np.linalg.norm(A):
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                if abs(A[p, q]) < 1e-300:
                    continue
                c, s, _, _ = jacobi_cs(A, p, q)
                J = np.eye(n)
                J[p, p] = c
                J[q, q] = c
                J[p, q] = s
                J[q, p] = -s
                A = J.T @ A @ J
                V = V @ J
    vals = np.diag(A).copy()
    order = np.argsort(-vals)
    return vals[order], V[:, order]


def jacobi_cs(A, p, q):
    tau = (A[q, q] - A[p, p]) / (2 * A[p, q])
    sg = 1.0 if tau >= 0 else -1.0
    t = sg / (abs(tau) + math.sqrt(1 + tau * tau))
    c = 1 / math.sqrt(1 + t * t)
    return c, t * c, t, tau


def gen_03_03():
    # ---------------- symmetric eigendecomposition --------------------------------------------
    r = rng(303)
    B = np.round(r.normal(0, 1, (5, 5)), 3)
    A = np.round((B + B.T) / 2, 3)
    vals, vecs = jacobi_eig(A)
    vecs = sign_normalize_columns(vecs)
    nv, nV = np.linalg.eigh(A)
    nv, nV = nv[::-1], sign_normalize_columns(nV[:, ::-1])
    close(vals, nv, rtol=1e-12, atol=1e-13, what="jacobi vs eigh values")
    close(vecs, nV, rtol=1e-10, atol=1e-11, what="jacobi vs eigh vectors")
    require(np.min(np.abs(np.diff(vals))) > 0.1 and np.min(vals) < 0, "want separated eigenvalues incl. a negative one")
    close(A @ vecs, vecs * vals, atol=1e-12, what="A v = lambda v")
    Arep = np.array([[2.0, 1, 1], [1, 2, 1], [1, 1, 2]])
    close(jacobi_eig(Arep)[0], [4, 1, 1], atol=1e-14, what="repeated")
    f = CheckFile("03-03_eig_sym.txt", """
03-03 Steps 1-3: symmetric eigendecomposition (cyclic Jacobi / power iteration).
in.A is 5 x 5 symmetric. out.values = eigenvalues sorted DESCENDING (signed, one is negative).
out.vectors = 5 x 5, COLUMN k is the unit eigenvector of out.values[k].
SIGN CONVENTION: each column is flipped so that its largest-magnitude component is positive.
(Eigenvectors are only defined up to sign: normalize yours the same way, or compare |v_a . v_b| = 1.)
Note power iteration finds the eigenvalue of largest MAGNITUDE, which need not be out.values[0] if a negative
eigenvalue dominates (not the case here).
Repeated eigenvalues: in.A_rep = [[2,1,1],[1,2,1],[1,1,2]] has out.values_rep = (4, 1, 1); the eigenvectors of
the double eigenvalue 1 are not unique (any orthonormal basis of the plane orthogonal to (1,1,1)), so only
the values are given.
Own Jacobi implementation cross-checked against LAPACK. Suggested tolerance: absolute 1e-10.
""")
    f.tensor("in.A", A)
    f.tensor("out.values", vals)
    f.tensor("out.vectors", vecs)
    f.param("out.trace", np.trace(A))
    f.tensor("in.A_rep", Arep)
    f.tensor("out.values_rep", np.array([4.0, 1.0, 1.0]))
    f.write()

    # ---------------- one Jacobi rotation ----------------------------------------------------
    r = rng(3031)
    B = np.round(r.normal(0, 1, (4, 4)), 3)
    A4 = np.round((B + B.T) / 2, 3)
    p, q = 0, 1
    c, s, t, tau = jacobi_cs(A4, p, q)
    J = np.eye(4)
    J[p, p] = c
    J[q, q] = c
    J[p, q] = s
    J[q, p] = -s
    A1 = J.T @ A4 @ J
    require(abs(A1[p, q]) < 1e-14 and abs(A1[q, p]) < 1e-14, "rotation did not zero a_pq")
    close(A1[p, p], A4[p, p] - t * A4[p, q], rtol=1e-13, what="a'_pp")
    close(A1[q, q], A4[q, q] + t * A4[p, q], rtol=1e-13, what="a'_qq")
    require(abs(t) <= 1, "smaller root")
    A1[p, q] = A1[q, p] = 0.0
    f = CheckFile("03-03_jacobi_rotation.txt", """
03-03 Step 2 (Exercise): ONE Jacobi rotation on the pair (p, q) = (0, 1) of the symmetric in.A (4 x 4).
tau = (a_qq - a_pp) / (2 a_pq), t = sgn(tau) / (|tau| + sqrt(1 + tau^2)) (sgn(0) = +1), c = 1/sqrt(1+t^2), s = t c.
Rotation matrix J = identity except J[p][p] = c, J[q][q] = c, J[p][q] = s, J[q][p] = -s
(Numerical Recipes 11.1 convention). out.A_rot = J^T A J (a_pq set exactly to 0; it is ~1e-17 otherwise).
Check: a'_pp = a_pp - t a_pq, a'_qq = a_qq + t a_pq; only rows/columns p and q change.
out.V_rot = J (the eigenvector accumulator after this first rotation, starting from V = I; V <- V J).
Suggested tolerance: relative 1e-12 (absolute 1e-14).
""")
    f.tensor("in.A", A4)
    f.param("in.p", p)
    f.param("in.q", q)
    f.param("out.tau", tau)
    f.param("out.t", t)
    f.param("out.c", c)
    f.param("out.s", s)
    f.tensor("out.A_rot", A1)
    f.tensor("out.V_rot", J)
    f.write()

    # ---------------- PCA via covariance and via the Gram trick --------------------------------
    r = rng(3032)
    m, n = 4, 7
    X = np.round(r.normal(0, 1, (m, n)) * np.linspace(2, 0.5, n) + np.linspace(-1, 1, n), 3)
    mu = X.mean(0)
    Xc = X - mu
    C = Xc.T @ Xc / m
    cv, cV = jacobi_eig(C)
    k = m - 1
    lam = cv[:k]
    Vc = sign_normalize_columns(cV[:, :k])
    nv, nV = np.linalg.eigh(C)
    close(lam, nv[::-1][:k], rtol=1e-11, what="PCA eigenvalues")
    close(Vc, sign_normalize_columns(nV[:, ::-1][:, :k]), atol=1e-9, what="PCA vectors")
    G = Xc @ Xc.T
    gv, gU = jacobi_eig(G)
    close(gv[:k] / m, lam, rtol=1e-11, what="Gram eigenvalues / m")
    require(abs(gv[k]) < 1e-10, "Gram null eigenvalue")
    Vg = Xc.T @ gU[:, :k] / np.sqrt(gv[:k])
    Vg_s = sign_normalize_columns(Vg)
    close(Vg_s, Vc, atol=1e-9, what="Gram-mapped vectors")
    close(Vg.T @ Vg, np.eye(k), atol=1e-12, what="orthonormal")
    evr = lam / np.trace(C)
    x_new = np.round(r.normal(0, 1, n), 3)
    z = Vc[:, :2].T @ (x_new - mu)
    xh = mu + Vc[:, :2] @ z
    Z_tr = Xc @ Vc[:, :2]
    rec_err = float(np.mean(np.sum((Xc - Z_tr @ Vc[:, :2].T) ** 2, axis=1)))
    close(rec_err, lam[2], rtol=1e-10, what="reconstruction error = discarded eigenvalue sum")
    f = CheckFile("03-03_pca_gram.txt", """
03-03 Steps 4, 6, 8, 10: PCA via the covariance matrix and via the Gram-matrix trick (m = 4 < n = 7).
in.X is m x n (rows = examples). out.mean = column means; Xc = X - mean.
C = 1/m Xc^T Xc (n x n). Its nonzero eigenvalues (rank m-1 = 3), descending: out.eigenvalues (the other 4 are 0).
out.components: n x 3, COLUMN k = unit eigenvector of C for eigenvalue k, sign-normalized
(largest-magnitude component positive).
out.explained_variance_ratio[k] = lambda_k / trace(C) (sums to 1 over the 3).
Gram trick: G = Xc Xc^T (m x m). out.gram_eigenvalues = its 4 eigenvalues descending (the last is 0 in exact
arithmetic and written as 0; yours will be ~1e-15); gram_eigenvalue_k / m = eigenvalue_k of C. For each nonzero one with unit eigenvector u_k:
v_k = Xc^T u_k / sqrt(gram_eigenvalue_k) is a unit eigenvector of C; after sign normalization it equals
out.components column k.
Projection with k = 2: out.z_new = V2^T (in.x_new - mean), out.xhat_new = mean + V2 z_new (V2 = first 2 columns).
out.train_recon_mse = 1/m sum_i ||xc_i - V2 V2^T xc_i||^2 = eigenvalue_3 (the discarded variance).
Suggested tolerance: absolute 1e-9 (vectors), relative 1e-10 (values).
""")
    f.tensor("in.X", X)
    f.tensor("out.mean", mu)
    f.tensor("out.eigenvalues", lam)
    f.tensor("out.components", Vc)
    f.tensor("out.explained_variance_ratio", evr)
    gv_out = gv.copy()
    gv_out[k:] = 0.0
    f.tensor("out.gram_eigenvalues", gv_out)
    f.tensor("in.x_new", x_new)
    f.tensor("out.z_new", z)
    f.tensor("out.xhat_new", xh)
    f.param("out.train_recon_mse", rec_err)
    f.write()


# ==============================================================================================
# 03-04
# ==============================================================================================

def rover_q(gamma, p, R=(100.0, 0, 0, 0, 0, 40.0), iters=2000):
    R = np.array(R)
    term = np.array([True, False, False, False, False, True])
    Q = np.zeros((6, 2))
    for _ in range(iters):
        V = Q.max(1)
        Qn = np.zeros_like(Q)
        for s in range(6):
            if term[s]:
                Qn[s] = R[s]
                continue
            for a in (0, 1):
                s_int = s - 1 if a == 0 else s + 1
                s_opp = s + 1 if a == 0 else s - 1
                Qn[s, a] = R[s] + gamma * ((1 - p) * V[s_int] + p * V[s_opp])
        if np.max(np.abs(Qn - Q)) == 0:
            Q = Qn
            break
        Q = Qn
    return Q


def rover_q_linear(gamma, p, Q):
    """Policy evaluation (exact linear solve) for the greedy policy of Q, then one Bellman backup."""
    R = np.array([100.0, 0, 0, 0, 0, 40.0])
    pol = Q.argmax(1)
    A = np.eye(6)
    for s in range(1, 5):
        a = pol[s]
        s_int = s - 1 if a == 0 else s + 1
        s_opp = s + 1 if a == 0 else s - 1
        A[s, s_int] -= gamma * (1 - p)
        A[s, s_opp] -= gamma * p
    V = np.linalg.solve(A, R)
    Qn = np.zeros((6, 2))
    for s in range(6):
        if s in (0, 5):
            Qn[s] = R[s]
            continue
        for a in (0, 1):
            s_int = s - 1 if a == 0 else s + 1
            s_opp = s + 1 if a == 0 else s - 1
            Qn[s, a] = R[s] + gamma * ((1 - p) * V[s_int] + p * V[s_opp])
    return Qn


def cartpole_step(state, F):
    g, mc, mp, l, tau = 9.8, 1.0, 0.1, 0.5, 0.02
    M = mc + mp
    x, xd, th, thd = state
    temp = (F + mp * l * thd ** 2 * math.sin(th)) / M
    thacc = (g * math.sin(th) - math.cos(th) * temp) / (l * (4.0 / 3.0 - mp * math.cos(th) ** 2 / M))
    xacc = temp - mp * l * thacc * math.cos(th) / M
    nxt = np.array([x + tau * xd, xd + tau * xacc, th + tau * thd, thd + tau * thacc])
    return xacc, thacc, nxt


def cartpole_acc_lagrange(state, F):
    """Independent: solve the 2x2 linear system of the Lagrangian equations of motion."""
    g, mc, mp, l = 9.8, 1.0, 0.1, 0.5
    M = mc + mp
    _, _, th, thd = state
    A = np.array([[M, mp * l * math.cos(th)], [math.cos(th), 4.0 / 3.0 * l]])
    rhs = np.array([F + mp * l * thd ** 2 * math.sin(th), g * math.sin(th)])
    return np.linalg.solve(A, rhs)


def gen_03_04():
    # ---------------- Mars rover ---------------------------------------------------------------
    Q05 = rover_q(0.5, 0.0)
    close(Q05[1:5, 0], [50, 25, 12.5, 6.25], rtol=1e-15, what="rover left")
    close(Q05[1:5, 1], [12.5, 6.25, 10, 20], rtol=1e-15, what="rover right")
    Q09 = rover_q(0.9, 0.0)
    close(Q09[4], [65.61, 36], rtol=1e-13, what="rover gamma 0.9")
    Q05p = rover_q(0.5, 0.1)
    Q09p = rover_q(0.9, 0.1)
    for g_, p_, Q_ in ((0.5, 0.0, Q05), (0.9, 0.0, Q09), (0.5, 0.1, Q05p), (0.9, 0.1, Q09p)):
        close(rover_q_linear(g_, p_, Q_), Q_, rtol=1e-12, what="rover VI vs linear solve")
    require(np.all(Q05p[1:5].max(1) < Q05[1:5].max(1)), "misstep lowers the state values")
    # returns of fixed policies (Step 2), gamma = 0.5
    R = [100.0, 0, 0, 0, 0, 40.0]
    retL, retR = [], []
    for s in range(6):
        for direction, out in ((-1, retL), (1, retR)):
            G, k, cur = 0.0, 0, s
            while True:
                G += 0.5 ** k * R[cur]
                if cur in (0, 5):
                    break
                cur += direction
                k += 1
            out.append(G)
    require(retL[3] == 12.5 and retR[3] == 10, "guide return example")
    f = CheckFile("03-04_mars_rover_q.txt", """
03-04 Steps 2, 3, 5: Mars rover Q-values (course convention: reward of the state you are IN).
States are 0-based here: index 0..5 = course states 1..6. R = (100, 0, 0, 0, 0, 40); states 0 and 5 are terminal.
Actions: 0 = left (s -> s-1), 1 = right (s -> s+1). Q tables are 6 x 2 (row = state, column = action).
Terminal rows: Q(s, a) = R(s) for both actions.
Deterministic: Q(s,a) = R(s) + gamma max_a' Q(s', a').
Misstep p: with probability p the rover moves the OPPOSITE way:
Q(s,a) = R(s) + gamma [(1-p) max_a' Q(s_intended, a') + p max_a' Q(s_opposite, a')].
out.Q_g05_p0 (gamma 0.5), out.Q_g09_p0 (gamma 0.9), out.Q_g05_p01 (gamma 0.5, p 0.1), out.Q_g09_p01.
Note: with a misstep the optimal values max_a Q(s,a) all drop, but Q of the NON-greedy action can rise
(e.g. Q(state 1, right) goes from 12.5 to 14.56 at gamma 0.5, because slipping left now reaches the 100).
Greedy policies (argmax over actions, rows 1..4): out.policy_* (0 = left, 1 = right; terminal rows -1).
Returns of fixed policies with gamma = 0.5 (Step 2): out.return_always_left[s], out.return_always_right[s]
(start in s, collect R(s), keep moving until a terminal is reached, its reward included).
Value iteration cross-checked with exact policy evaluation (linear solve). Suggested tolerance: relative 1e-12.
""")
    for name, Q_ in (("g05_p0", Q05), ("g09_p0", Q09), ("g05_p01", Q05p), ("g09_p01", Q09p)):
        f.tensor("out.Q_" + name, Q_)
        pol = Q_.argmax(1).astype(float)
        pol[0] = pol[5] = -1
        for s in range(1, 5):
            require(abs(Q_[s, 0] - Q_[s, 1]) > 1e-9, "policy tie")
        f.tensor("out.policy_" + name, pol)
    f.tensor("out.return_always_left", np.array(retL))
    f.tensor("out.return_always_right", np.array(retR))
    f.write()

    # ---------------- 4x3 gridworld ------------------------------------------------------------
    cells = [(x, y) for y in range(1, 4) for x in range(1, 5) if (x, y) != (2, 2)]
    idx = {c: k for k, c in enumerate(cells)}
    term = {(4, 3): 1.0, (4, 2): -1.0}
    moves = {0: (0, 1), 1: (1, 0), 2: (0, -1), 3: (-1, 0)}  # up, right, down, left
    perp = {0: (3, 1), 1: (0, 2), 2: (1, 3), 3: (2, 0)}

    def go(c, a):
        n_ = (c[0] + moves[a][0], c[1] + moves[a][1])
        return n_ if n_ in idx else c

    def trans(c, a):
        out = [(0.8, go(c, a))]
        for b_ in perp[a]:
            out.append((0.1, go(c, b_)))
        return out
    Rg = {c: term.get(c, -0.04) for c in cells}
    V = {c: 0.0 for c in cells}
    for sweep in range(10000):
        Vn = {}
        for c in cells:
            if c in term:
                Vn[c] = Rg[c]
            else:
                Vn[c] = Rg[c] + max(sum(p * V[s2] for p, s2 in trans(c, a)) for a in range(4))
        delta = max(abs(Vn[c] - V[c]) for c in cells)
        V = Vn
        if delta < 1e-15:
            break
    require(delta < 1e-15, "gridworld VI not converged")
    pol = {c: max(range(4), key=lambda a: sum(p * V[s2] for p, s2 in trans(c, a))) for c in cells if c not in term}
    for c in pol:
        qs = sorted(sum(p * V[s2] for p, s2 in trans(c, a)) for a in range(4))
        require(qs[-1] - qs[-2] > 1e-6, "gridworld policy tie at %s" % (c,))
    # exact policy evaluation
    nS = len(cells)
    A = np.eye(nS)
    bvec = np.array([Rg[c] for c in cells])
    for c in cells:
        if c in term:
            continue
        for p, s2 in trans(c, pol[c]):
            A[idx[c], idx[s2]] -= p
    Vlin = np.linalg.solve(A, bvec)
    close([V[c] for c in cells], Vlin, atol=1e-12, what="gridworld VI vs solve")
    aima = {(1, 3): 0.812, (2, 3): 0.868, (3, 3): 0.918, (1, 2): 0.762, (3, 2): 0.660,
            (1, 1): 0.705, (2, 1): 0.655, (3, 1): 0.611, (4, 1): 0.388}
    for c, v in aima.items():
        require(abs(V[c] - v) < 1.5e-3, "AIMA value mismatch at %s: %g" % (c, V[c]))
    Vgrid = np.zeros((3, 4))
    Pgrid = -np.ones((3, 4))
    for c in cells:
        Vgrid[3 - c[1], c[0] - 1] = V[c]
        if c in pol:
            Pgrid[3 - c[1], c[0] - 1] = pol[c]
    f = CheckFile("03-04_gridworld_4x3.txt", """
03-04 Steps 6-7: AIMA 4x3 gridworld, value iteration with gamma = 1, living reward -0.04, course convention
V(s) = R(s) + max_a sum_s' P(s'|s,a) V(s'), terminal V = R (+1 at (4,3), -1 at (4,2)), wall at (2,2).
Moves: intended direction with prob 0.8, each perpendicular direction 0.1; bumping a wall/edge stays put.
out.V is 3 x 4 laid out like the picture: row 0 = top row y=3, row 2 = bottom row y=1; column c = x-1.
The wall cell (row 1, col 1) is written as 0 (it is not a state).
out.policy (same layout): 0 = up, 1 = right, 2 = down, 3 = left; -1 for terminals and the wall.
Converged to 1e-15 and checked against exact policy evaluation and AIMA's published utilities (0.705 at (1,1)).
Suggested tolerance: absolute 1e-9.
""")
    f.tensor("out.V", Vgrid)
    f.tensor("out.policy", Pgrid)
    f.write()

    # ---------------- CartPole Euler step -----------------------------------------------------
    thr = 12 * 2 * math.pi / 360
    states = np.array([
        [0.0, 0.0, 0.0, 0.0],
        [0.01, -0.02, 0.03, 0.04],
        [-0.5, 0.8, -0.15, -0.6],
        [1.2, -1.1, 0.2, 1.5],
        [2.39, 1.0, 0.05, 0.1],
        [-0.3, 0.2, 0.208, 0.3],
    ])
    forces = np.array([10.0, -10.0])
    acc = np.zeros((len(states), 2, 2))
    nxt = np.zeros((len(states), 2, 4))
    termf = np.zeros((len(states), 2))
    for i, s in enumerate(states):
        for k, F in enumerate(forces):
            xa, ta, ns = cartpole_step(s, F)
            close([xa, ta], cartpole_acc_lagrange(s, F), rtol=1e-13, atol=1e-14, what="cartpole accel")
            acc[i, k] = [xa, ta]
            nxt[i, k] = ns
            termf[i, k] = float(abs(ns[0]) > 2.4 or abs(ns[2]) > thr)
    require(termf.sum() >= 2 and termf.sum() < termf.size, "want some terminations")
    f = CheckFile("03-04_cartpole_step.txt", """
03-04 Step 10: one CartPole step (Barto, Sutton & Anderson parameters, no friction).
g = 9.8, m_cart = 1.0, m_pole = 0.1, l = 0.5 (HALF length), M = 1.1, tau = 0.02, force F = +10 (action right)
or -10 (action left). State = (x, x_dot, theta, theta_dot).
temp = (F + m_pole l theta_dot^2 sin theta) / M
theta_acc = (g sin theta - cos theta * temp) / (l (4/3 - m_pole cos^2 theta / M))
x_acc = temp - m_pole l theta_acc cos theta / M
Explicit Euler with the OLD velocities for positions: x += tau x_dot; x_dot += tau x_acc;
theta += tau theta_dot; theta_dot += tau theta_acc.
in.states: 6 x 4. in.forces = (10, -10).
out.acc[i][k] = (x_acc, theta_acc) for state i and force k (6 x 2 x 2);
out.next_state[i][k] = state after one step (6 x 2 x 4);
out.terminated[i][k] = 1 if |x'| > 2.4 or |theta'| > 12 degrees (= 12*2*pi/360 rad) for the NEW state.
Accelerations cross-checked by solving the Lagrangian 2x2 system. Suggested tolerance: relative 1e-12.
""")
    f.tensor("in.states", states)
    f.tensor("in.forces", forces)
    f.tensor("out.acc", acc)
    f.tensor("out.next_state", nxt)
    f.tensor("out.terminated", termf)
    f.write()

    # ---------------- DQN targets, losses and output gradients --------------------------------
    r = rng(304)
    B = 5
    gamma = 0.99
    Qs = np.round(r.normal(1.0, 0.8, (B, 2)), 3)
    Qn = np.round(r.normal(1.0, 0.8, (B, 2)), 3)
    act = np.array([0, 1, 1, 0, 1])
    rew = np.array([1.0, 1.0, 1.0, 1.0, -3.0])
    termd = np.array([0, 1, 0, 0, 0], dtype=float)
    trunc = np.array([0, 0, 1, 0, 0], dtype=float)
    y = rew + gamma * (1 - termd) * Qn.max(1)
    # engineer TD errors in both Huber regimes (taken-action entries only)
    Qs[np.arange(B), act] = np.round(y + np.array([0.37, 1.85, -0.62, 3.4, -2.25]), 3)
    e = Qs[np.arange(B), act] - y
    require(np.sum(np.abs(e) > 1) >= 2 and np.sum(np.abs(e) < 1) >= 2, "want both Huber regimes")
    require(np.min(np.abs(np.abs(e) - 1)) > 1e-3, "Huber kink")

    def mse(Q):
        ee = Q[np.arange(B), act] - y
        return float(np.mean(ee ** 2))

    def huber(Q):
        ee = Q[np.arange(B), act] - y
        a = np.abs(ee)
        return float(np.mean(np.where(a <= 1, 0.5 * ee ** 2, a - 0.5)))
    gm = np.zeros((B, 2))
    gm[np.arange(B), act] = 2 * e / B
    gh = np.zeros((B, 2))
    gh[np.arange(B), act] = np.clip(e, -1, 1) / B
    P = {"Q": Qs.copy()}
    check_grads({"Q": gm}, fd_grad(lambda: mse(P["Q"]), P), "dqn mse")
    check_grads({"Q": gh}, fd_grad(lambda: huber(P["Q"]), P), "dqn huber")
    w_on = np.round(r.normal(0, 1, 6), 3)
    w_tg = np.round(r.normal(0, 1, 6), 3)
    tau = 0.005
    f = CheckFile("03-04_dqn_td_target.txt", """
03-04 Steps 12-13: DQN TD targets, loss and gradient w.r.t. the online network's outputs.
Batch B = 5, gamma = 0.99, 2 actions. in.q_online = Q(s_b, .; w) (B x 2), in.q_target_next = Qhat(s'_b, .; w-)
(B x 2), in.actions, in.rewards, in.terminated, in.truncated.
out.y[b] = r_b + gamma (1 - terminated_b) max_a' Qhat(s'_b, a'). Truncated (time-limit) transitions STILL
bootstrap (example 2: truncated = 1, terminated = 0); example 1 is terminated -> y = r.
e_b = Q(s_b, a_b) - y_b -> out.td_error.
MSE: out.loss_mse = 1/B sum_b e_b^2 (no 1/2); grad.q_online_mse = (2/B) e_b at (b, a_b), 0 elsewhere.
Huber (delta = 1): h(e) = e^2/2 if |e| <= 1 else |e| - 1/2; out.loss_huber = 1/B sum h(e_b);
grad.q_online_huber = clip(e_b, -1, 1)/B at (b, a_b), 0 elsewhere.  (Gradients of the scalar losses;
y is a constant.)
Soft update: out.w_target_new = tau w_online + (1 - tau) w_target with tau = 0.005 (in.w_online, in.w_target).
Suggested tolerance: relative 1e-12.
""")
    f.tensor("in.q_online", Qs)
    f.tensor("in.q_target_next", Qn)
    f.tensor("in.actions", act)
    f.tensor("in.rewards", rew)
    f.tensor("in.terminated", termd)
    f.tensor("in.truncated", trunc)
    f.param("in.gamma", gamma)
    f.tensor("out.y", y)
    f.tensor("out.td_error", e)
    f.param("out.loss_mse", mse(Qs))
    f.tensor("grad.q_online_mse", gm)
    f.param("out.loss_huber", huber(Qs))
    f.tensor("grad.q_online_huber", gh)
    f.tensor("in.w_online", w_on)
    f.tensor("in.w_target", w_tg)
    f.param("in.tau", tau)
    f.tensor("out.w_target_new", tau * w_on + (1 - tau) * w_tg)
    f.write()


def generate():
    gen_03_01()
    gen_03_02()
    gen_03_03()
    gen_03_04()
