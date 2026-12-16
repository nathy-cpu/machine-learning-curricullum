"""Answer keys for course 01 (01-01, 01-02, 01-03)."""

import itertools
import math
from fractions import Fraction

import numpy as np
import mpmath

from gen_classical_common import (CheckFile, require, close, fd_grad, check_grads, rng,
                                  stable_log1pexp, stable_sigmoid)


# ==============================================================================================
# 01-01
# ==============================================================================================

def linreg1_cost(w, b, x, y):
    r = w * x + b - y
    return float(np.sum(r * r) / (2 * len(x)))


def linreg1_grad(w, b, x, y):
    r = w * x + b - y
    return float(np.sum(r * x) / len(x)), float(np.sum(r) / len(x))


def closed_form_exact(x, y):
    """Exact rational closed form from the (float) data, correctly rounded at the end."""
    X = [Fraction(float(v)) for v in x]
    Y = [Fraction(float(v)) for v in y]
    m = len(X)
    xb = sum(X) / m
    yb = sum(Y) / m
    sxy = sum((a - xb) * (c - yb) for a, c in zip(X, Y))
    sxx = sum((a - xb) ** 2 for a in X)
    w = sxy / sxx
    b = yb - w * xb
    return float(w), float(b)


def gen_01_01():
    r = rng(101)
    m = 7
    x = np.round(r.uniform(0, 10, m), 3)
    y = np.round(3 * x + 4 + r.normal(0, 1, m), 3)
    w0, b0 = 1.3, -0.7

    J = linreg1_cost(w0, b0, x, y)
    gw, gb = linreg1_grad(w0, b0, x, y)
    # independent: loop-based + finite differences
    Jl = sum((w0 * xi + b0 - yi) ** 2 for xi, yi in zip(x, y)) / (2 * m)
    close(J, Jl, what="01-01 cost loop vs vectorized")
    P = {"w": np.array([w0]), "b": np.array([b0])}
    num = fd_grad(lambda: linreg1_cost(P["w"][0], P["b"][0], x, y), P)
    check_grads({"w": np.array([gw]), "b": np.array([gb])}, num, "01-01 grad")

    f = CheckFile("01-01_linreg_cost_grad.txt", """
01-01 Linear regression with one variable: squared-error cost and its gradient at a given (w, b).
Guide: 01-ml-supervised-regression-classification/01-linear-regression-one-variable, Step 6 (cost)
and Step 8 (gradient, Exercise 1).
Model f(x) = w*x + b.  J(w,b) = 1/(2m) * sum_i (f(x_i) - y_i)^2   (m = 7 examples)
grad.w = dJ/dw = 1/m sum_i (f(x_i)-y_i) x_i ,  grad.b = dJ/db = 1/m sum_i (f(x_i)-y_i)
(gradient of the scalar cost J; there is no upstream gradient here).
Suggested tolerance: relative 1e-12 (double).
""")
    f.tensor("in.x", x)
    f.tensor("in.y", y)
    f.param("in.w", w0)
    f.param("in.b", b0)
    f.param("out.J", J)
    f.param("grad.w", gw)
    f.param("grad.b", gb)
    f.param("out.J_at_0_0", linreg1_cost(0.0, 0.0, x, y))
    f.write()

    # ---- closed form, Hessian, alpha_max ------------------------------------------------------
    ws, bs = closed_form_exact(x, y)
    xb = x.mean()
    ws_np = np.sum((x - xb) * (y - y.mean())) / np.sum((x - xb) ** 2)
    close(ws, ws_np, rtol=1e-13, what="closed form w")
    close(bs, y.mean() - ws_np * xb, rtol=1e-13, what="closed form b")
    # also equals least squares
    A = np.column_stack([x, np.ones(m)])
    sol = np.linalg.lstsq(A, y, rcond=None)[0]
    close([ws, bs], sol, rtol=1e-12, what="closed form vs lstsq")
    gw_s, gb_s = linreg1_grad(ws, bs, x, y)
    require(abs(gw_s) < 1e-12 and abs(gb_s) < 1e-12, "gradient at optimum not zero")
    Jmin = linreg1_cost(ws, bs, x, y)

    x2m = float(np.mean(x * x))
    H = np.array([[x2m, xb], [xb, 1.0]])
    tr = H[0, 0] + H[1, 1]
    det = H[0, 0] * H[1, 1] - H[0, 1] ** 2
    disc = math.sqrt(tr * tr / 4 - det)
    lmax = tr / 2 + disc
    lmin = det / lmax  # stable form of tr/2 - disc
    close([lmin, lmax], np.linalg.eigvalsh(H), rtol=1e-12, what="Hessian eigenvalues")
    amax = 2 / lmax

    # iterative cross-check: GD at 0.5*amax converges to the closed form, 1.02*amax diverges
    def run_gd(alpha, iters):
        w, b = 0.0, 0.0
        for _ in range(iters):
            gw_, gb_ = linreg1_grad(w, b, x, y)
            w, b = w - alpha * gw_, b - alpha * gb_
            if not np.isfinite(w) or abs(w) > 1e12:
                return w, b
        return w, b
    wg, bg = run_gd(0.5 * amax, 200000)
    close([wg, bg], [ws, bs], rtol=1e-9, atol=1e-9, what="GD vs closed form")
    wd, _ = run_gd(1.02 * amax, 20000)
    require(not np.isfinite(wd) or abs(wd) > 1e6, "GD at 1.02*alpha_max did not diverge")
    wo, bo = run_gd(0.98 * amax, 200000)
    close([wo, bo], [ws, bs], rtol=1e-6, atol=1e-6, what="GD at 0.98*alpha_max")

    # catastrophic-cancellation case: same x shifted by 1e6
    xs = x + 1.0e6
    ws2, bs2 = closed_form_exact(xs, y)
    close(ws2, ws, rtol=1e-6, what="shifted slope")  # equal up to the rounding of x+1e6
    # the naive formula is visibly worse (documented only)
    naive = (np.sum(xs * y) - m * xs.mean() * y.mean()) / (np.sum(xs * xs) - m * xs.mean() ** 2)

    f = CheckFile("01-01_closed_form_hessian.txt", """
01-01 Closed-form least squares (Exercise 2), the Hessian and the learning-rate limit (Exercise 3,
Step 10). Same data as 01-01_linreg_cost_grad.txt.
w* = sum (x-xbar)(y-ybar) / sum (x-xbar)^2 ,  b* = ybar - w* xbar   (centered sums!)
out.w_star/out.b_star were computed in exact rational arithmetic from the double inputs and rounded once.
out.J_min = J(w*, b*) with J = 1/(2m) sum (w x + b - y)^2.
Hessian of J in parameter order (w, b):  H = [[mean(x^2), mean(x)], [mean(x), 1]]  (2x2, row-major)
out.lambda_max >= out.lambda_min are its eigenvalues; out.alpha_max = 2 / lambda_max; out.kappa = lambda_max/lambda_min.
(Generator verified: GD from (0,0) at 0.5*alpha_max reaches (w*,b*) to 1e-9, at 0.98*alpha_max still
converges, at 1.02*alpha_max diverges.)
Edge case: in.x_shift = x + 1e6 (each value rounded to double). out.w_star_shift/out.b_star_shift are the
exact closed form for (x_shift, y). The textbook formula (sum xy - m xbar ybar)/(sum x^2 - m xbar^2)
gives %s here instead of %s: catastrophic cancellation.
Suggested tolerance: relative 1e-10 for w*, b*, J_min, eigenvalues; for the shifted case relative 1e-6
on w_star_shift (b_star_shift ~ -w*1e6 is sensitive: relative 1e-6 as well).
""" % ("%.6g" % naive, "%.6g" % ws2))
    f.tensor("in.x", x)
    f.tensor("in.y", y)
    f.param("out.w_star", ws)
    f.param("out.b_star", bs)
    f.param("out.J_min", Jmin)
    f.tensor("out.H", H)
    f.param("out.lambda_max", lmax)
    f.param("out.lambda_min", lmin)
    f.param("out.alpha_max", amax)
    f.param("out.kappa", lmax / lmin)
    f.tensor("in.x_shift", xs)
    f.param("out.w_star_shift", ws2)
    f.param("out.b_star_shift", bs2)
    f.write()


# ==============================================================================================
# 01-02
# ==============================================================================================

def chol_lower(A):
    n = A.shape[0]
    L = np.zeros_like(A)
    for j in range(n):
        s = A[j, j] - np.dot(L[j, :j], L[j, :j])
        require(s > 0, "not SPD")
        L[j, j] = math.sqrt(s)
        for i in range(j + 1, n):
            L[i, j] = (A[i, j] - np.dot(L[i, :j], L[j, :j])) / L[j, j]
    return L


def solve_lower(L, b):
    n = len(b)
    z = np.zeros(n)
    for i in range(n):
        z[i] = (b[i] - np.dot(L[i, :i], z[:i])) / L[i, i]
    return z


def solve_upper(U, b):
    n = len(b)
    x = np.zeros(n)
    for i in reversed(range(n)):
        x[i] = (b[i] - np.dot(U[i, i + 1:], x[i + 1:])) / U[i, i]
    return x


def gauss_pp(A, b):
    A = A.astype(np.float64).copy()
    b = b.astype(np.float64).copy()
    n = len(b)
    for k in range(n):
        p = k + int(np.argmax(np.abs(A[k:, k])))
        require(abs(A[p, k]) > 1e-300, "singular")
        if p != k:
            A[[k, p]] = A[[p, k]]
            b[[k, p]] = b[[p, k]]
        for i in range(k + 1, n):
            fct = A[i, k] / A[k, k]
            A[i, k:] -= fct * A[k, k:]
            b[i] -= fct * b[k]
    return solve_upper(A, b)


def poly_powers(n, d):
    """Exponent rows in the documented order: degree 1..d, within a degree the index tuples of
    itertools.combinations_with_replacement(range(n), deg) (lexicographic)."""
    rows = []
    for deg in range(1, d + 1):
        for comb in itertools.combinations_with_replacement(range(n), deg):
            e = [0] * n
            for c in comb:
                e[c] += 1
            rows.append(e)
    return np.array(rows, dtype=np.int64)


def poly_features(X, d):
    out = []
    for deg in range(1, d + 1):
        for comb in itertools.combinations_with_replacement(range(X.shape[1]), deg):
            col = np.ones(X.shape[0])
            for c in comb:
                col = col * X[:, c]
            out.append(col)
    return np.column_stack(out)


def gen_01_02():
    # ---------------- normal equation + vectorized cost/gradient --------------------------------
    r = rng(102)
    m, n = 9, 3
    X = np.round(r.normal(0, 1, (m, n)) * np.array([1.0, 3.0, 0.5]) + np.array([0.0, 2.0, -1.0]), 4)
    wt = np.array([1.5, -0.4, 2.0])
    y = np.round(X @ wt + 0.7 + r.normal(0, 0.3, m), 4)
    Xt = np.column_stack([np.ones(m), X])
    XtX = Xt.T @ Xt
    Xty = Xt.T @ y
    L = chol_lower(XtX)
    close(L, np.linalg.cholesky(XtX), rtol=1e-12, atol=1e-12, what="cholesky")
    theta = solve_upper(L.T, solve_lower(L, Xty))
    close(theta, np.linalg.lstsq(Xt, y, rcond=None)[0], rtol=1e-10, what="normal eq vs lstsq")
    close(theta, gauss_pp(XtX, Xty), rtol=1e-10, what="normal eq chol vs gauss")

    w0 = np.array([0.3, -0.2, 0.5])
    b0 = 0.1

    def cost(w, b):
        res = X @ w + b - y
        return float(res @ res / (2 * m))
    res = X @ w0 + b0 - y
    gw = X.T @ res / m
    gb = float(np.sum(res) / m)
    P = {"w": w0.copy(), "b": np.array([b0])}
    num = fd_grad(lambda: cost(P["w"], P["b"][0]), P)
    check_grads({"w": gw, "b": np.array([gb])}, num, "01-02 grad")
    Jopt = cost(theta[1:], theta[0])
    res_opt = X @ theta[1:] + theta[0] - y

    f = CheckFile("01-02_normal_equation.txt", """
01-02 Multiple linear regression: vectorized cost/gradient (Step 7) and the normal equation (Step 8,
Exercise 2), solved with Cholesky (Step 3).
X is m x n = 9 x 3 (examples are rows), y has 9 entries. Xtilde = [1 X] (column of ones FIRST),
theta = (b, w1, w2, w3).
out.XtX = Xtilde^T Xtilde (4x4), out.Xty = Xtilde^T y, out.L = lower Cholesky factor of XtX
(XtX = L L^T, positive diagonal), out.theta solves XtX theta = Xty.
Cost at a given point: J(w,b) = 1/(2m) ||X w + b 1 - y||^2 ; grad.w = 1/m X^T r, grad.b = 1/m 1^T r
with r = X w + b 1 - y (gradient of the scalar cost J). out.J_opt = J at theta, out.rmse_opt = sqrt(mean r^2) at theta.
No feature scaling is applied in this check (raw X).
Suggested tolerance: relative 1e-10 (theta), 1e-12 (cost/gradient).
""")
    f.tensor("in.X", X)
    f.tensor("in.y", y)
    f.tensor("in.w", w0)
    f.param("in.b", b0)
    f.param("out.J", cost(w0, b0))
    f.tensor("grad.w", gw)
    f.param("grad.b", gb)
    f.tensor("out.XtX", XtX)
    f.tensor("out.Xty", Xty)
    f.tensor("out.L", L)
    f.tensor("out.theta", theta)
    f.param("out.J_opt", Jopt)
    f.param("out.rmse_opt", math.sqrt(float(np.mean(res_opt ** 2))))
    f.write()

    # ---------------- linear solvers --------------------------------------------------------------
    r = rng(1021)
    B = np.round(r.normal(0, 1, (5, 5)), 3)
    A = B.T @ B + np.eye(5)
    bvec = np.round(r.normal(0, 1, 5), 3)
    Lc = chol_lower(A)
    xc = solve_upper(Lc.T, solve_lower(Lc, bvec))
    close(xc, np.linalg.solve(A, bvec), rtol=1e-11, what="chol solve")
    G = np.round(r.normal(0, 1, (5, 5)), 3)
    gb_ = np.round(r.normal(0, 1, 5), 3)
    xg = gauss_pp(G, gb_)
    close(xg, np.linalg.solve(G, gb_), rtol=1e-11, what="gauss solve")
    Ap = np.array([[1e-20, 1.0], [1.0, 1.0]])
    bp = np.array([1.0, 2.0])
    xp = gauss_pp(Ap, bp)
    exact = [Fraction(1) / (1 - Fraction(1e-20)), (1 - 2 * Fraction(1e-20)) / (1 - Fraction(1e-20))]
    close(xp, [float(e) for e in exact], rtol=1e-15, what="pivot case")

    f = CheckFile("01-02_linear_solvers.txt", """
01-02 Step 3: linear solvers.
(1) Cholesky: in.A_spd (5x5, = B^T B + I, symmetric positive definite) = L L^T with L lower triangular
    and positive diagonal -> out.L_spd. out.x_spd solves A_spd x = in.b_spd (forward + back substitution).
(2) Gaussian elimination with partial pivoting on a general (non-symmetric) matrix:
    out.x_gauss solves in.A_gauss x = in.b_gauss.
(3) Pivoting edge case from the guide: A = [[1e-20, 1], [1, 1]], b = (1, 2); the exact solution rounds to
    out.x_pivot = (1, 1). Without pivoting you typically get x0 = 0 (wrong).
Suggested tolerance: relative 1e-10.
""")
    f.tensor("in.A_spd", A)
    f.tensor("in.b_spd", bvec)
    f.tensor("out.L_spd", Lc)
    f.tensor("out.x_spd", xc)
    f.tensor("in.A_gauss", G)
    f.tensor("in.b_gauss", gb_)
    f.tensor("out.x_gauss", xg)
    f.tensor("in.A_pivot", Ap)
    f.tensor("in.b_pivot", bp)
    f.tensor("out.x_pivot", xp)
    f.write()

    # ---------------- standard scaler + unscaling ----------------------------------------------
    r = rng(1022)
    Xtr = np.column_stack([np.round(r.normal(10, 3, 6), 3), np.round(r.normal(-2, 0.5, 6), 3), np.full(6, 2.5)])
    Xte = np.column_stack([np.round(r.normal(10, 3, 4), 3), np.round(r.normal(-2, 0.5, 4), 3),
                           np.array([2.5, 3.0, 2.0, 2.5])])
    mu = Xtr.mean(axis=0)
    sd = Xtr.std(axis=0, ddof=0)
    sd[2] = 0.0  # exactly constant column (avoid 1e-16 noise)
    sd_g = np.where(sd > 0, sd, 1.0)
    sd1 = Xtr.std(axis=0, ddof=1)
    sd1[2] = 0.0
    sd1_g = np.where(sd1 > 0, sd1, 1.0)
    Ztr = (Xtr - mu) / sd_g
    Zte = (Xte - mu) / sd_g
    # loop-based cross-check
    for j in range(3):
        mj = sum(Xtr[:, j]) / 6
        vj = sum((v - mj) ** 2 for v in Xtr[:, j]) / 6
        close(mj, mu[j], what="scaler mean")
        close(math.sqrt(vj), sd[j], atol=1e-12, what="scaler sd")
    close(Ztr[:, :2].mean(axis=0), [0, 0], atol=1e-12, what="scaled mean")
    close(Ztr[:, :2].std(axis=0), [1, 1], rtol=1e-12, what="scaled sd")

    mu_u = np.array([3.9, 28.6, 2600.0])
    sg_u = np.array([1.9, 12.6, 2180.0])
    wz = np.array([0.8, 0.15, -0.05])
    bz = 2.07
    w_raw = wz / sg_u
    b_raw = bz - float(np.sum(wz * mu_u / sg_u))
    pts = rng(5).normal(0, 1, (5, 3)) * sg_u + mu_u
    close(((pts - mu_u) / sg_u) @ wz + bz, pts @ w_raw + b_raw, rtol=1e-12, what="unscale")

    f = CheckFile("01-02_standard_scaler.txt", """
01-02 Step 5 (StandardScaler fit on train only, applied unchanged to test) and Exercise 3 (unscaling).
Scaler: mean_j and stddev_j are computed on in.X_train only (6 x 3). Population stddev (divide by m, ddof=0)
-> out.mean, out.stddev, out.X_train_scaled, out.X_test_scaled.
Column 2 of X_train is constant (2.5): stddev = 0. Guard used here: a zero stddev is replaced by 1 when
transforming (so that column becomes x - mean: 0 on train, non-zero on test). out.stddev reports the raw 0.
If you divide by m-1 instead: out.stddev_ddof1 and out.X_test_scaled_ddof1 (same guard).
Unscaling (Exercise 3): given in.mu_u, in.sigma_u (per feature) and a model trained on standardized
features (in.w_z, in.b_z): out.w_raw_j = w_z_j / sigma_j, out.b_raw = b_z - sum_j w_z_j mu_j / sigma_j.
Suggested tolerance: relative 1e-12 (absolute 1e-12 near zero).
""")
    f.tensor("in.X_train", Xtr)
    f.tensor("in.X_test", Xte)
    f.tensor("out.mean", mu)
    f.tensor("out.stddev", sd)
    f.tensor("out.X_train_scaled", Ztr)
    f.tensor("out.X_test_scaled", Zte)
    f.tensor("out.stddev_ddof1", sd1)
    f.tensor("out.X_test_scaled_ddof1", (Xte - mu) / sd1_g)
    f.tensor("in.mu_u", mu_u)
    f.tensor("in.sigma_u", sg_u)
    f.tensor("in.w_z", wz)
    f.param("in.b_z", bz)
    f.tensor("out.w_raw", w_raw)
    f.param("out.b_raw", b_raw)
    f.write()

    # ---------------- polynomial features ------------------------------------------------------
    r = rng(1023)
    Xp = np.round(r.uniform(-2, 2, (4, 3)), 2)
    Xp[0] = [2.0, 3.0, -1.0]
    P2 = poly_features(Xp, 2)
    P3 = poly_features(Xp, 3)
    E2 = poly_powers(3, 2)
    E3 = poly_powers(3, 3)
    require(P2.shape[1] == math.comb(5, 2) - 1 == 9, "deg2 count")
    require(P3.shape[1] == math.comb(6, 3) - 1 == 19, "deg3 count")
    # independent: from exponent table
    close(P3, np.column_stack([np.prod(Xp ** e, axis=1) for e in E3]), rtol=1e-14, what="poly via powers")
    close(P2, P3[:, :9], what="deg2 prefix of deg3")
    f = CheckFile("01-02_polynomial_features.txt", """
01-02 Step 13: polynomial_features(X, degree) = all monomials of degree 1..d (no constant column).
The guide does not fix the column ORDER; this key uses: degree 1 first, then degree 2, then degree 3;
within one degree, the multisets of column indices in lexicographic order, i.e. exactly
itertools.combinations_with_replacement(range(n), deg):
  degree 1: x0, x1, x2
  degree 2: x0^2, x0x1, x0x2, x1^2, x1x2, x2^2
  degree 3: x0^3, x0^2x1, x0^2x2, x0x1^2, x0x1x2, x0x2^2, x1^3, x1^2x2, x1x2^2, x2^3
out.powers_d3 lists the exponent of (x0, x1, x2) for each of the 19 columns (so you can permute your
columns to this order if yours differ). For n = 2 this order coincides with the course's map used in
01-03 (x1, x2, x1^2, x1x2, x2^2, ...). Column counts: C(n+d, d) - 1 = 9 (d=2), 19 (d=3).
Row 0 of in.X is (2, 3, -1). Unscaled values (no standardization applied).
Suggested tolerance: relative 1e-14.
""")
    f.tensor("in.X", Xp)
    f.tensor("out.poly_d2", P2)
    f.tensor("out.poly_d3", P3)
    f.tensor("out.powers_d2", E2)
    f.tensor("out.powers_d3", E3)
    f.write()


# ==============================================================================================
# 01-03
# ==============================================================================================

def gen_01_03():
    # ---------------- logistic cost/grad with regularization and extreme logits ----------------
    r = rng(103)
    m, n = 8, 4
    w = np.round(r.normal(0, 1, n), 3)
    b = -0.25
    X = np.round(r.normal(0, 1, (m, n)), 3)
    y = np.array([0, 1, 1, 0, 1, 0, 0, 1], dtype=np.float64)
    targets = {0: 800.0, 1: -40.0, 2: 37.0, 3: -700.0}
    for i, zt in targets.items():
        # row with logit ~ zt: projection onto w plus an orthogonal component
        orth = r.normal(0, 1, n)
        orth -= (orth @ w) / (w @ w) * w
        X[i] = np.round((zt - b) * w / (w @ w) + orth, 6)
    lam = 0.7
    z = X @ w + b
    require(z[0] > 790 and z[3] < -690 and z[1] < -35 and z[2] > 30, "extreme logits not hit")

    def cost(wv, bv, lam_):
        zz = X @ wv + bv
        return float(np.mean(stable_log1pexp(zz) - y * zz) + lam_ / (2 * m) * np.sum(wv * wv))
    # independent high-precision reference for the data term
    mpmath.mp.dps = 50
    ref = sum(mpmath.log(1 + mpmath.exp(mpmath.mpf(float(zi)))) - mpmath.mpf(float(yi)) * mpmath.mpf(float(zi))
              for zi, yi in zip(z, y)) / m
    Jd = cost(w, b, 0.0)
    close(Jd, float(ref), rtol=1e-14, what="logistic loss vs mpmath")
    J = cost(w, b, lam)
    pz = stable_sigmoid(z)
    for zi, pi in zip(z, pz):
        close(pi, float(1 / (1 + mpmath.exp(-mpmath.mpf(float(zi))))), rtol=1e-14, atol=0, what="sigmoid")
    gw = X.T @ (pz - y) / m + lam / m * w
    gb = float(np.mean(pz - y))
    P = {"w": w.copy(), "b": np.array([b])}
    num = fd_grad(lambda: cost(P["w"], P["b"][0], lam), P)
    check_grads({"w": gw, "b": np.array([gb])}, num, "01-03 logistic grad")
    per = (np.maximum(z, 0) - y * z) + np.log1p(np.exp(-np.abs(z)))  # guide's formula, this order

    f = CheckFile("01-03_logistic_cost_grad.txt", """
01-03 Steps 2, 4 and 11: stable logistic loss from logits, regularized cost and gradient.
X is m x n = 8 x 4 (rows = examples), y in {0,1}, z = X w + b (out.z).
Per-example loss L(z,y) = max(z,0) - y z + log(1 + exp(-|z|))  (= log(1+e^z) - y z)  -> out.loss_per_example
J = 1/m sum_i L(z_i, y_i) + lambda/(2m) sum_j w_j^2   (bias b NOT regularized), lambda = in.lambda = 0.7
grad.w = 1/m X^T (sigmoid(z) - y) + (lambda/m) w ,  grad.b = 1/m sum_i (sigmoid(z_i) - y_i)  (no lambda term)
(gradient of the scalar cost J). out.J_lambda0 = J with lambda = 0 (same w, b).
Edge cases: rows 0..3 have extreme logits (~ +800 with y=0 -> loss ~800, ~ -40 with y=1 -> loss ~40,
~ +37 with y=1, ~ -700 with y=0 -> loss ~0). Naive log(sigmoid) gives inf/NaN for rows 0 and 3.
out.sigmoid = sigmoid(z) (row 0 is exactly 1 in double, row 3 ~ 1e-304).
Data term verified against 50-digit arithmetic. Suggested tolerance: relative 1e-12 (absolute 1e-15 for
the ~0 losses).
""")
    f.tensor("in.X", X)
    f.tensor("in.y", y)
    f.tensor("in.w", w)
    f.param("in.b", b)
    f.param("in.lambda", lam)
    f.tensor("out.z", z)
    f.tensor("out.sigmoid", pz)
    f.tensor("out.loss_per_example", per)
    f.param("out.J", J)
    f.param("out.J_lambda0", Jd)
    f.tensor("grad.w", gw)
    f.param("grad.b", gb)
    f.write()

    # ---------------- degree-6 feature map -----------------------------------------------------
    pts = np.array([[2.0, 3.0], [-0.5, 0.75], [0.3, -1.2], [0.051267, 0.69956]])
    cols = []
    names = []
    for i in range(1, 7):
        for j in range(i + 1):
            cols.append(pts[:, 0] ** (i - j) * pts[:, 1] ** j)
            names.append((i - j, j))
    F = np.column_stack(cols)
    require(F.shape[1] == 27, "27 cols")
    close(F, poly_features(pts, 6), rtol=1e-14, what="course order == combinations_with_replacement order")
    k = names.index((2, 4))
    require(F[0, k] == 324.0, "x1^2 x2^4 at (2,3)")
    f = CheckFile("01-03_poly_map_deg6.txt", """
01-03 Step 10: degree-6 polynomial map of two features, course order, WITHOUT the constant column
(27 columns; the course's 28-column version prepends a column of ones).
Order: for i = 1..6, for j = 0..i: x1^(i-j) * x2^j, i.e.
  x1, x2, x1^2, x1 x2, x2^2, x1^3, x1^2 x2, x1 x2^2, x2^3, ..., x1^6, ..., x2^6.
This is the same order as itertools.combinations_with_replacement (01-02's polynomial_features key).
out.powers lists (exponent of x1, exponent of x2) per column. Values are before standardization.
Row 0 is (2, 3): the x1^2 x2^4 column (index %d) is 324.
Suggested tolerance: relative 1e-14.
""" % k)
    f.tensor("in.X", pts)
    f.tensor("out.features", F)
    f.tensor("out.powers", np.array(names))
    f.write()

    # ---------------- classification metrics ---------------------------------------------------
    yt = np.array([1, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0, 0], dtype=np.float64)
    pr = np.array([0.91, 0.12, 0.5, 0.35, 0.3, 0.62, 0.08, 0.45, 0.05, 0.77, 0.29, 0.51])
    f = CheckFile("01-03_classification_metrics.txt", """
01-03 Step 7: accuracy, confusion matrix, precision, recall, F1, log-loss from probabilities.
Positive class = 1. Prediction rule: yhat = 1 iff prob >= threshold (note the >=: in.prob contains 0.5
and 0.3 exactly, which are predicted positive at thresholds 0.5 and 0.3 respectively).
For each threshold T in {0.5, 0.3} (suffix _t50 / _t30):
  out.yhat, out.TP, out.FP, out.FN, out.TN, out.accuracy, out.precision = TP/(TP+FP),
  out.recall = TP/(TP+FN), out.f1 = 2PR/(P+R),
  out.confusion = 2x2 matrix, rows = TRUE class (0, 1), columns = PREDICTED class (0, 1):
      [[TN, FP], [FN, TP]]
out.log_loss = -1/m sum [y log p + (1-y) log(1-p)] (no clamping needed: all p in [0.05, 0.91]).
Suggested tolerance: exact for counts, relative 1e-12 otherwise.
""")
    f.tensor("in.y", yt)
    f.tensor("in.prob", pr)
    for T, suf in ((0.5, "_t50"), (0.3, "_t30")):
        yh = (pr >= T).astype(np.float64)
        TP = int(np.sum((yh == 1) & (yt == 1)))
        FP = int(np.sum((yh == 1) & (yt == 0)))
        FN = int(np.sum((yh == 0) & (yt == 1)))
        TN = int(np.sum((yh == 0) & (yt == 0)))
        # loop cross-check
        c = np.zeros((2, 2))
        for a, p_ in zip(yt, yh):
            c[int(a), int(p_)] += 1
        close(c, [[TN, FP], [FN, TP]], what="confusion")
        P_ = TP / (TP + FP)
        R_ = TP / (TP + FN)
        f.param("in.threshold" + suf, T)
        f.tensor("out.yhat" + suf, yh)
        f.param("out.TP" + suf, TP)
        f.param("out.FP" + suf, FP)
        f.param("out.FN" + suf, FN)
        f.param("out.TN" + suf, TN)
        f.tensor("out.confusion" + suf, c)
        f.param("out.accuracy" + suf, (TP + TN) / len(yt))
        f.param("out.precision" + suf, P_)
        f.param("out.recall" + suf, R_)
        f.param("out.f1" + suf, 2 * P_ * R_ / (P_ + R_))
    ll = -np.mean(yt * np.log(pr) + (1 - yt) * np.log(1 - pr))
    f.param("out.log_loss", ll)
    f.write()

    # ---------------- regularized normal equation on collinear features ------------------------
    r = rng(1031)
    m = 10
    a = np.round(r.normal(0, 1, m), 3)
    c2 = np.round(r.normal(0, 1, m), 3)
    X = np.column_stack([a, c2, a])  # column 2 duplicates column 0 -> singular without lambda
    y = np.round(1.0 + 2.0 * a - 1.0 * c2 + r.normal(0, 0.2, m), 3)
    lam = 2.0
    Xt = np.column_stack([np.ones(m), X])
    D = np.diag([0.0, 1, 1, 1])
    M = Xt.T @ Xt + lam * D
    th = gauss_pp(M, Xt.T @ y)
    close(th, np.linalg.solve(M, Xt.T @ y), rtol=1e-12, what="ridge")
    require(np.linalg.matrix_rank(Xt.T @ Xt) == 3, "XtX should be singular")

    def rcost(wv, bv):
        res = X @ wv + bv - y
        return float(res @ res / (2 * m) + lam / (2 * m) * wv @ wv)
    res = X @ th[1:] + th[0] - y
    g_opt = np.concatenate([[np.sum(res) / m], X.T @ res / m + lam / m * th[1:]])
    require(np.max(np.abs(g_opt)) < 1e-12, "ridge optimum gradient not zero")
    require(abs(th[1] - th[3]) < 1e-12, "duplicate columns should get equal weights")
    w0 = np.array([0.5, -0.5, 0.25])
    b0 = 0.3
    res0 = X @ w0 + b0 - y
    gw = X.T @ res0 / m + lam / m * w0
    gb = float(np.sum(res0) / m)
    P = {"w": w0.copy(), "b": np.array([b0])}
    num = fd_grad(lambda: rcost(P["w"], P["b"][0]), P)
    check_grads({"w": gw, "b": np.array([gb])}, num, "ridge grad")
    f = CheckFile("01-03_ridge_normal_equation.txt", """
01-03 Exercise 4 / Step 13: regularized linear regression.
J(w,b) = 1/(2m) ||X w + b - y||^2 + lambda/(2m) ||w||^2   (b not regularized), lambda = 2, m = 10.
Regularized normal equation: (Xtilde^T Xtilde + lambda D) theta = Xtilde^T y, Xtilde = [1 X],
theta = (b, w1, w2, w3), D = diag(0, 1, 1, 1).
Edge case: column 2 of X is an exact copy of column 0, so Xtilde^T Xtilde is singular (Cholesky must fail
for lambda = 0) but the regularized system is positive definite; the two duplicate weights come out equal.
Also: cost and gradient at a given (w, b): out.J, grad.w = 1/m X^T r + lambda/m w, grad.b = 1/m sum r
(gradient of the scalar cost J).
Suggested tolerance: relative 1e-10 (theta), 1e-12 (cost/gradient).
""")
    f.tensor("in.X", X)
    f.tensor("in.y", y)
    f.param("in.lambda", lam)
    f.tensor("out.theta", th)
    f.tensor("in.w", w0)
    f.param("in.b", b0)
    f.param("out.J", rcost(w0, b0))
    f.tensor("grad.w", gw)
    f.param("grad.b", gb)
    f.write()


def generate():
    gen_01_01()
    gen_01_02()
    gen_01_03()
