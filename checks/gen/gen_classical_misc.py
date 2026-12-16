"""Answer keys for 04-01 (gemm), 04-02 (shallow network), 09-01 (SVM) and 09-02 (edit distance)."""

import math
from functools import lru_cache

import numpy as np
from scipy.optimize import minimize_scalar

from gen_classical_common import (CheckFile, require, close, fd_grad, check_grads, rng,
                                  stable_sigmoid)


# ==============================================================================================
# 04-01 gemm
# ==============================================================================================

def gemm_ref(ta, tb, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc):
    """Loop reference reading strided row-major storage (independent of numpy matmul)."""
    C = C.copy()
    for i in range(M):
        for j in range(N):
            acc = 0.0
            for k in range(K):
                a = A[k * lda + i] if ta else A[i * lda + k]
                b = B[j * ldb + k] if tb else B[k * ldb + j]
                acc += a * b
            C[i * ldc + j] = alpha * acc + (beta * C[i * ldc + j] if beta != 0 else 0.0)
    return C


def gen_04_01():
    r = rng(401)
    M, N, K = 5, 3, 7
    eighths = lambda shape: r.integers(-16, 17, shape) / 8.0
    opA = eighths((M, K))
    opB = eighths((K, N))
    C0 = eighths((M, N))
    alpha, beta = 0.75, -0.5
    PAD_A, PAD_C = 99.0, 77.0
    lda_n, lda_t, ldb_n, ldb_t, ldc = 9, 6, 4, 8, 5
    A_n = np.full((M, lda_n), PAD_A)
    A_n[:, :K] = opA
    A_t = np.full((K, lda_t), PAD_A)
    A_t[:, :M] = opA.T
    B_n = np.full((K, ldb_n), PAD_A)
    B_n[:, :N] = opB
    B_t = np.full((N, ldb_t), PAD_A)
    B_t[:, :K] = opB.T
    C_st = np.full((M, ldc), PAD_C)
    C_st[:, :N] = C0
    Cexp = alpha * opA @ opB + beta * C0
    C_out = C_st.copy()
    C_out[:, :N] = Cexp
    C_b0 = C_st.copy()
    C_b0[:, :N] = alpha * opA @ opB
    C_b1 = C_st.copy()
    C_b1[:, :N] = opA @ opB + C0
    for ta in (False, True):
        for tb in (False, True):
            A_ = (A_t if ta else A_n).reshape(-1)
            B_ = (B_t if tb else B_n).reshape(-1)
            la = lda_t if ta else lda_n
            lb = ldb_t if tb else ldb_n
            for al, be, exp in ((alpha, beta, C_out), (alpha, 0.0, C_b0), (1.0, 1.0, C_b1)):
                Cin = C_st.reshape(-1).copy()
                if be == 0.0:
                    Cin = np.where(np.arange(Cin.size) % ldc < N, np.nan, Cin)  # beta = 0 must ignore NaN
                got = gemm_ref(ta, tb, M, N, K, al, A_, la, B_, lb, be, Cin, ldc)
                close(got.reshape(M, ldc), exp, rtol=0, atol=0, what="gemm %s %s" % (ta, tb))
    # exactness in float32
    require(np.array_equal(Cexp.astype(np.float32).astype(np.float64), Cexp), "not exact in float")
    require(np.array_equal((opA.astype(np.float32) @ opB.astype(np.float32)).astype(np.float64), opA @ opB),
            "float32 product not exact")
    f = CheckFile("04-01_gemm.txt", """
04-01 Step 7: BLAS-like row-major gemm on odd sizes, all four transpose combinations, alpha/beta, lda/ldb/ldc.
gemm(trans_a, trans_b, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc):  C = alpha op(A) op(B) + beta C,
op(A) is M x K, op(B) is K x N, C is M x N, ld* = ROW STRIDE (elements) of the stored matrix.
M = 5, N = 3, K = 7, alpha = 0.75, beta = -0.5.
in.opA (5 x 7) and in.opB (7 x 3) are the LOGICAL operands. Stored (padded) versions, padding = 99:
  trans_a = false: in.A_n is M x lda = 5 x 9  (A_n[i][k] = opA[i][k])
  trans_a = true : in.A_t is K x lda = 7 x 6  (A_t[k][i] = opA[i][k])
  trans_b = false: in.B_n is K x ldb = 7 x 4
  trans_b = true : in.B_t is N x ldb = 3 x 8  (B_t[j][k] = opB[k][j])
C is stored as in.C_store, M x ldc = 5 x 5: columns 0..2 = initial C, columns 3..4 = padding 77 that must
stay untouched. Pass the flat buffers (e.g. in.A_t data, lda = 6).
out.C = alpha opA opB + beta C (5 x 3, logical); out.C_store = full 5 x 5 storage after the call (same for all
four transpose combinations).
out.C_store_beta0 = result with alpha = 0.75, beta = 0 (C's old contents must be IGNORED: test with NaN there).
out.C_store_a1b1 = result with alpha = 1, beta = 1 (accumulate).
All inputs are multiples of 1/8, so every result is EXACT in float32: tolerance 0 is achievable (use 1e-6
relative if your summation order differs, it should not matter here).
""")
    f.param("in.M", M)
    f.param("in.N", N)
    f.param("in.K", K)
    f.param("in.alpha", alpha)
    f.param("in.beta", beta)
    f.tensor("in.opA", opA)
    f.tensor("in.opB", opB)
    f.tensor("in.A_n", A_n)
    f.param("in.lda_n", lda_n)
    f.tensor("in.A_t", A_t)
    f.param("in.lda_t", lda_t)
    f.tensor("in.B_n", B_n)
    f.param("in.ldb_n", ldb_n)
    f.tensor("in.B_t", B_t)
    f.param("in.ldb_t", ldb_t)
    f.tensor("in.C_store", C_st)
    f.param("in.ldc", ldc)
    f.tensor("out.C", Cexp)
    f.tensor("out.C_store", C_out)
    f.tensor("out.C_store_beta0", C_b0)
    f.tensor("out.C_store_a1b1", C_b1)
    f.write()


# ==============================================================================================
# 04-02 shallow network
# ==============================================================================================

def gen_04_02():
    for act in ("tanh", "sigmoid"):
        r = rng(402 if act == "tanh" else 4021)
        m, nx, nh = 6, 2, 3
        X = np.round(r.normal(0, 1.5, (m, nx)), 3)
        Y = np.array([[1], [0], [0], [1], [1], [0]], dtype=float)
        W1 = np.round(r.normal(0, 1, (nh, nx)), 3)
        b1 = np.round(r.normal(0, 0.5, nh), 3)
        W2 = np.round(r.normal(0, 1, (1, nh)), 3)
        b2 = np.round(r.normal(0, 0.5, 1), 3)
        g = np.tanh if act == "tanh" else stable_sigmoid

        def fwd(W1, b1, W2, b2):
            Z1 = X @ W1.T + b1
            A1 = g(Z1)
            Z2 = A1 @ W2.T + b2
            return Z1, A1, Z2, stable_sigmoid(Z2)

        def cost(W1, b1, W2, b2):
            Z2 = fwd(W1, b1, W2, b2)[2]
            return float(np.mean(np.maximum(Z2, 0) - Z2 * Y + np.log1p(np.exp(-np.abs(Z2)))))
        Z1, A1, Z2, A2 = fwd(W1, b1, W2, b2)
        # column-layout (course) independent forward
        Z1c = W1 @ X.T + b1[:, None]
        close(Z1c.T, Z1, rtol=1e-14, atol=1e-15, what="row vs column layout")
        J = cost(W1, b1, W2, b2)
        close(J, float(np.mean(-(Y * np.log(A2) + (1 - Y) * np.log(1 - A2)))), rtol=1e-12, what="BCE naive")
        dZ2 = A2 - Y
        dW2 = dZ2.T @ A1 / m
        db2 = dZ2.sum(0) / m
        dprime = (1 - A1 ** 2) if act == "tanh" else A1 * (1 - A1)
        dZ1 = (dZ2 @ W2) * dprime
        dW1 = dZ1.T @ X / m
        db1 = dZ1.sum(0) / m
        P = {"W1": W1.copy(), "b1": b1.copy(), "W2": W2.copy(), "b2": b2.copy()}
        num = fd_grad(lambda: cost(P["W1"], P["b1"], P["W2"], P["b2"]), P)
        check_grads({"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}, num, "04-02 " + act)
        deriv = "1 - A1*A1" if act == "tanh" else "A1*(1 - A1)"
        f = CheckFile("04-02_shallow_%s.txt" % act, """
04-02 Steps 5-6: forward and backward of the 2-layer network with a %s hidden layer and sigmoid output,
ROW layout (examples are rows): X is m x n_x = 6 x 2, Y is 6 x 1 (0/1).
W1 is n_h x n_x = 3 x 2, b1 has n_h = 3 entries (store it as 3x1 or 1x3, values are the same),
W2 is 1 x n_h = 1 x 3, b2 is a single value.
Z1 = X W1^T + b1 (bias broadcast over rows), A1 = %s(Z1), Z2 = A1 W2^T + b2 (6 x 1), A2 = sigmoid(Z2).
J = 1/m sum_i BCE = mean of max(z,0) - z y + log(1 + exp(-|z|)) over Z2 (= naive BCE on A2 here).
Backward (1/m inside dW, db; dZ is per-example):
dZ2 = A2 - Y, dW2 = 1/m dZ2^T A1, db2 = 1/m sum_rows dZ2,
dZ1 = (dZ2 W2) .* (%s), dW1 = 1/m dZ1^T X, db1 = 1/m sum_rows dZ1.
grad.* are the gradients of the scalar cost J (dJ/dW1 etc.).
Computed in double. Your engine runs in float: suggested tolerance relative 1e-5 (absolute 1e-6);
with real = double use 1e-12.
""" % (act, act, deriv))
        f.tensor("in.X", X)
        f.tensor("in.Y", Y)
        f.tensor("in.W1", W1)
        f.tensor("in.b1", b1)
        f.tensor("in.W2", W2)
        f.tensor("in.b2", b2)
        f.tensor("out.Z1", Z1)
        f.tensor("out.A1", A1)
        f.tensor("out.Z2", Z2)
        f.tensor("out.A2", A2)
        f.param("out.J", J)
        f.tensor("grad.W1", dW1)
        f.tensor("grad.b1", db1)
        f.tensor("grad.W2", dW2)
        f.tensor("grad.b2", db2)
        f.write()


# ==============================================================================================
# 09-01 SVM
# ==============================================================================================

def gauss_k(a, b, sigma):
    d = a - b
    return math.exp(-float(d @ d) / (2 * sigma * sigma))


def gen_09_01():
    # ---------------- kernels ----------------------------------------------------------------
    r = rng(901)
    X = np.round(r.normal(0, 1, (5, 3)), 3)
    Z = np.round(r.normal(0, 1, (4, 3)), 3)
    X[1] = [0.0, 1.0, 0.0]  # binary-ish rows for the norm trick
    Z[2] = [1.0, 1.0, 0.0]
    sigma, coef0, degree = 0.8, 1.0, 2
    Kg = np.array([[gauss_k(x, z, sigma) for z in Z] for x in X])
    sq = (X ** 2).sum(1)[:, None] + (Z ** 2).sum(1)[None, :] - 2 * X @ Z.T
    close(np.exp(-sq / (2 * sigma ** 2)), Kg, rtol=1e-12, what="norm trick")
    Kl = X @ Z.T
    Kp = (X @ Z.T + coef0) ** degree
    Gram = np.array([[gauss_k(a, b, sigma) for b in X] for a in X])
    require(np.min(np.linalg.eigvalsh(Gram)) > -1e-12 and np.allclose(np.diag(Gram), 1), "Gram PSD")
    f = CheckFile("09-01_kernels.txt", """
09-01 Step 5: kernel values. in.X (5 x 3), in.Z (4 x 3); out.K_*[i][j] = K(X[i], Z[j]).
Gaussian: K(x,z) = exp(-||x - z||^2 / (2 sigma^2)), sigma = 0.8 (sigma, NOT gamma = 1/(2 sigma^2)).
Linear: K = x.z.  Polynomial: K = (x.z + coef0)^degree with coef0 = 1, degree = 2 (ASSUMPTION: the guide's
Kernel struct has degree and coef0 but no formula; no extra gamma/scale factor).
out.gram_gauss = Gaussian Gram matrix of X with itself (5 x 5): symmetric, unit diagonal, PSD.
The ||x||^2 + ||z||^2 - 2 x.z trick gives the same values (checked).
Suggested tolerance: relative 1e-12.
""")
    f.tensor("in.X", X)
    f.tensor("in.Z", Z)
    f.param("in.sigma", sigma)
    f.param("in.coef0", coef0)
    f.param("in.degree", degree)
    f.tensor("out.K_gauss", Kg)
    f.tensor("out.K_linear", Kl)
    f.tensor("out.K_poly", Kp)
    f.tensor("out.gram_gauss", Gram)
    f.write()

    # ---------------- hinge loss / primal objective and subgradient --------------------------
    r = rng(902)
    for _ in range(10000):
        Xh = np.round(r.normal(0, 1.2, (8, 2)), 3)
        yh = np.array([1, 1, 1, 1, -1, -1, -1, -1], dtype=float)
        Xh[yh > 0] += 0.8
        w = np.round(r.normal(0, 1, 2), 3)
        b = 0.15
        marg = yh * (Xh @ w + b)
        if np.min(np.abs(marg - 1)) > 1e-2 and 2 <= np.sum(marg < 1) <= 6:
            break
    C = 2.5
    m = 8

    def primal(w, b):
        return float(C * np.sum(np.maximum(0, 1 - yh * (Xh @ w + b))) + 0.5 * w @ w)
    act = marg < 1
    gw = w - C * (yh[act, None] * Xh[act]).sum(0)
    gb = -C * yh[act].sum()
    P = {"w": w.copy(), "b": np.array([b])}
    check_grads({"w": gw, "b": np.array([gb])}, fd_grad(lambda: primal(P["w"], P["b"][0]), P), "hinge")
    lam = 1 / (C * m)

    def peg(w):
        return float(lam / 2 * w @ w + np.mean(np.maximum(0, 1 - yh * (Xh @ w))))
    mp = yh * (Xh @ w)
    require(np.min(np.abs(mp - 1)) > 1e-2, "pegasos kink")
    gpeg = lam * w - (yh[mp < 1, None] * Xh[mp < 1]).sum(0) / m
    Pp = {"w": w.copy()}
    check_grads({"w": gpeg}, fd_grad(lambda: peg(Pp["w"]), Pp), "pegasos")
    f = CheckFile("09-01_hinge_primal.txt", """
09-01 Step 2 (and Step 3): hinge loss, C-form primal objective and its subgradient; Pegasos objective.
Labels y in {-1, +1}. in.X 8 x 2, in.w, in.b, C = 2.5.
out.margins[i] = y_i (w.x_i + b). Hinge_i = max(0, 1 - margin_i) -> out.hinge.
out.objective = C sum_i hinge_i + 1/2 ||w||^2   (b not regularized).
Subgradient (no margin is within 0.01 of the kink at 1): grad.w = w - C sum_{margin_i < 1} y_i x_i,
grad.b = -C sum_{margin_i < 1} y_i.
Pegasos form (no bias, lambda = 1/(C m) = 0.05): out.pegasos_objective = lambda/2 ||w||^2 + 1/m sum_i
max(0, 1 - y_i w.x_i); grad.w_pegasos = lambda w - 1/m sum_{y_i w.x_i < 1} y_i x_i.
(Gradients of the scalar objectives.) Suggested tolerance: relative 1e-12.
""")
    f.tensor("in.X", Xh)
    f.tensor("in.y", yh)
    f.tensor("in.w", w)
    f.param("in.b", b)
    f.param("in.C", C)
    f.tensor("out.margins", marg)
    f.tensor("out.hinge", np.maximum(0, 1 - marg))
    f.param("out.objective", primal(w, b))
    f.tensor("grad.w", gw)
    f.param("grad.b", gb)
    f.param("in.lambda_pegasos", lam)
    f.param("out.pegasos_objective", peg(w))
    f.tensor("grad.w_pegasos", gpeg)
    f.write()

    # ---------------- one simplified-SMO pair update -----------------------------------------
    r = rng(903)
    Xs = np.round(r.normal(0, 1, (6, 2)), 3)
    ys = np.array([1, 1, -1, -1, 1, -1], dtype=float)
    Xs[ys > 0] += 0.6
    alpha = np.array([0.3, 0.0, 0.5, 0.2, 1.0, 0.6])
    require(abs(alpha @ ys) < 1e-15, "sum alpha y")
    b = -0.15
    C = 1.0
    sig = 1.0
    Km = np.array([[gauss_k(a, c, sig) for c in Xs] for a in Xs])
    fvals = (alpha * ys) @ Km + b
    E = fvals - ys

    def W(al):
        return float(al.sum() - 0.5 * (al * ys) @ Km @ (al * ys))

    def smo_pair(i, j):
        ai, aj = alpha[i], alpha[j]
        if ys[i] != ys[j]:
            L, H = max(0.0, aj - ai), min(C, C + aj - ai)
        else:
            L, H = max(0.0, ai + aj - C), min(C, ai + aj)
        eta = 2 * Km[i, j] - Km[i, i] - Km[j, j]
        if L >= H or eta >= 0:
            return None
        aj_unc = aj - ys[j] * (E[i] - E[j]) / eta
        aj_new = min(H, max(L, aj_unc))
        if abs(aj_new - aj) < 1e-5:
            return None
        ai_new = ai + ys[i] * ys[j] * (aj - aj_new)
        dai, daj = ai_new - ai, aj_new - aj
        b1 = b - E[i] - ys[i] * dai * Km[i, i] - ys[j] * daj * Km[i, j]
        b2 = b - E[j] - ys[i] * dai * Km[i, j] - ys[j] * daj * Km[j, j]
        if 0 < ai_new < C:
            bn, case = b1, 1
        elif 0 < aj_new < C:
            bn, case = b2, 2
        else:
            bn, case = (b1 + b2) / 2, 3
        return dict(i=i, j=j, L=L, H=H, eta=eta, aj_unc=aj_unc, aj_new=aj_new, ai_new=ai_new,
                    b1=b1, b2=b2, b_new=bn, case=case, clipped=float(aj_new != aj_unc))

    def verify(res):
        i, j = res["i"], res["j"]
        an = alpha.copy()
        an[i], an[j] = res["ai_new"], res["aj_new"]
        require(abs(an @ ys) < 1e-14 and np.all(an >= -1e-15) and np.all(an <= C + 1e-15), "constraints")
        # alpha_j maximizes W along the constraint line inside [L, H] (independent 1-D optimizer)
        def negW(aj):
            a2 = alpha.copy()
            a2[j] = aj
            a2[i] = alpha[i] + ys[i] * ys[j] * (alpha[j] - aj)
            return -W(a2)
        opt = minimize_scalar(negW, bounds=(res["L"], res["H"]), method="bounded",
                              options={"xatol": 1e-12})
        close(opt.x, res["aj_new"], atol=1e-7, what="SMO alpha_j optimal on segment")
        require(W(an) >= W(alpha) - 1e-14, "dual objective decreased")
        fn = (an * ys) @ Km + res["b_new"]
        if res["case"] == 1:
            close(fn[i], ys[i], atol=1e-13, what="KKT i")
        if 0 < res["aj_new"] < C:
            close(((an * ys) @ Km + res["b2"])[j], ys[j], atol=1e-13, what="KKT j via b2")
        if res["case"] == 2:
            close(fn[j], ys[j], atol=1e-13, what="KKT j")

    picks = {}
    for i in range(6):
        for j in range(6):
            if i == j:
                continue
            res = smo_pair(i, j)
            if res is None:
                continue
            key = "A" if (res["clipped"] == 0 and res["case"] == 1) else ("B" if res["clipped"] == 1 else None)
            if key and key not in picks:
                verify(res)
                picks[key] = res
    require("A" in picks and "B" in picks, "SMO cases not found: %s" % list(picks))
    f = CheckFile("09-01_smo_step.txt", """
09-01 Step 6: one simplified-SMO pair update (CS229 notation, as in the guide's derivation).
in.X (6 x 2), in.y in {-1,+1}, Gaussian kernel with sigma = 1 (K = exp(-||x-z||^2/(2 sigma^2))), C = 1.
Current state: in.alpha (sum_i alpha_i y_i = 0), in.b. out.K = kernel matrix (6 x 6).
f(x_k) = sum_i alpha_i y_i K_ik + b -> out.f; E_k = f(x_k) - y_k -> out.E (computed with the CURRENT alpha, b).
For a pair (i, j) (both pairs start from the SAME in.alpha / in.b):
  L, H: if y_i != y_j: L = max(0, a_j - a_i), H = min(C, C + a_j - a_i); else L = max(0, a_i + a_j - C), H = min(C, a_i + a_j)
  eta = 2 K_ij - K_ii - K_jj (< 0)
  alpha_j_unclipped = a_j - y_j (E_i - E_j)/eta, alpha_j_new = clip to [L, H]
  alpha_i_new = a_i + y_i y_j (a_j - alpha_j_new)
  b1 = b - E_i - y_i (alpha_i_new - a_i) K_ii - y_j (alpha_j_new - a_j) K_ij
  b2 = b - E_j - y_i (alpha_i_new - a_i) K_ij - y_j (alpha_j_new - a_j) K_jj
  b_new = b1 if 0 < alpha_i_new < C, else b2 if 0 < alpha_j_new < C, else (b1 + b2)/2; out.*_b_case = 1/2/3.
Pair A (out.A_*): no clipping, b1 case. Pair B (out.B_*): alpha_j is clipped to L or H.
in.A_i, in.A_j, in.B_i, in.B_j are 0-based indices. Generator verified: alpha_j_new maximizes the dual W along
the constraint segment, sum alpha y stays 0, and the KKT equality y f(x) = 1 holds for the interior multiplier.
Suggested tolerance: relative 1e-12.
""")
    f.tensor("in.X", Xs)
    f.tensor("in.y", ys)
    f.tensor("in.alpha", alpha)
    f.param("in.b", b)
    f.param("in.C", C)
    f.param("in.sigma", sig)
    f.tensor("out.K", Km)
    f.tensor("out.f", fvals)
    f.tensor("out.E", E)
    for key in ("A", "B"):
        res = picks[key]
        f.param("in.%s_i" % key, res["i"])
        f.param("in.%s_j" % key, res["j"])
        for name in ("L", "H", "eta"):
            f.param("out.%s_%s" % (key, name), res[name])
        f.param("out.%s_alpha_j_unclipped" % key, res["aj_unc"])
        f.param("out.%s_alpha_j_new" % key, res["aj_new"])
        f.param("out.%s_alpha_i_new" % key, res["ai_new"])
        f.param("out.%s_b1" % key, res["b1"])
        f.param("out.%s_b2" % key, res["b2"])
        f.param("out.%s_b_new" % key, res["b_new"])
        f.param("out.%s_b_case" % key, res["case"])
    f.write()


# ==============================================================================================
# 09-02 Levenshtein
# ==============================================================================================

CONFUSABLE = {frozenset("O0"), frozenset("I1")}


def sub_cost(a, b, weighted):
    if a == b:
        return 0.0
    if weighted and frozenset((a, b)) in CONFUSABLE:
        return 0.5
    return 1.0


def lev_dp(a, b, weighted=False):
    D = np.zeros((len(a) + 1, len(b) + 1))
    D[:, 0] = np.arange(len(a) + 1)
    D[0, :] = np.arange(len(b) + 1)
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + sub_cost(a[i - 1], b[j - 1], weighted))
    return float(D[-1, -1])


def lev_rec(a, b, weighted=False):
    @lru_cache(maxsize=None)
    def d(i, j):  # distance between suffixes a[i:], b[j:]
        if i == len(a):
            return float(len(b) - j)
        if j == len(b):
            return float(len(a) - i)
        return min(d(i + 1, j) + 1, d(i, j + 1) + 1, d(i + 1, j + 1) + sub_cost(a[i], b[j], weighted))
    return d(0, 0)


def gen_09_02():
    pairs = [("kitten", "sitting"), ("flaw", "lawn"), ("intention", "execution"), ("sunday", "saturday"),
             ("abc", "abc"), ("ab", "ba"), ("a", "abc"), ("HOUSE", "H0USE"), ("CITY", "C1TY"),
             ("B00K", "BOOK"), ("HOUSE", "MOUSE"), ("L1GHT", "LIGHT"), ("OIL", "0IL1"), ("STREET", "STRE3T")]
    d1, dw = [], []
    for a, b in pairs:
        u = lev_dp(a, b)
        w = lev_dp(a, b, True)
        require(u == lev_rec(a, b) and w == lev_rec(a, b, True), "lev implementations disagree")
        require(u == lev_dp(b, a) and w == lev_dp(b, a, True), "lev not symmetric")
        d1.append(u)
        dw.append(w)
    require(d1[0] == 3 and d1[1] == 2 and d1[2] == 5 and d1[3] == 3, "textbook distances")
    f = CheckFile("09-02_levenshtein.txt", """
09-02 Step 12: Levenshtein edit distance (case-sensitive, byte-wise).
For k = 0..13: text in.a_k and in.b_k are the two words; out.dist[k] = unit-cost distance (insert = delete =
substitute = 1; no transpositions, so "ab" vs "ba" is 2).
out.dist_weighted[k]: same, but substituting a confusable pair costs 0.5. ASSUMPTION (the guide leaves the
set and cost open): confusable pairs are {O, 0} (letter O / digit zero) and {I, 1} (capital i / digit one),
uppercase only, both directions; insert/delete still cost 1.
Extra cases (not in the list because text values cannot be empty): d("", "abc") = 3, d("", "") = 0.
Checked with two independent implementations (DP table and memoized recursion) and symmetry.
Suggested tolerance: exact.
""")
    for k, (a, b) in enumerate(pairs):
        f.text("in.a_%d" % k, a)
        f.text("in.b_%d" % k, b)
    f.tensor("out.dist", np.array(d1))
    f.tensor("out.dist_weighted", np.array(dw))
    f.write()


def generate():
    gen_04_01()
    gen_04_02()
    gen_09_01()
    gen_09_02()
