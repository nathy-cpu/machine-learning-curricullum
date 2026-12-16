"""Answer keys for course 02 (02-01, 02-02, 02-03)."""

import math

import numpy as np
import mpmath

from gen_classical_common import (CheckFile, require, close, fd_grad, check_grads, rng,
                                  stable_sigmoid)


# ==============================================================================================
# helpers
# ==============================================================================================

def softmax_rows(Z):
    M = Z.max(axis=1, keepdims=True)
    E = np.exp(Z - M)
    return E / E.sum(axis=1, keepdims=True)


def softmax_ce(Z, labels):
    M = Z.max(axis=1)
    lse = np.log(np.sum(np.exp(Z - M[:, None]), axis=1)) + M
    per = lse - Z[np.arange(len(labels)), labels]
    return per


def relu_safe_random(r, shape_A, shape_W, margin=0.05, scaleA=1.0, scaleW=0.7, tries=10000):
    for _ in range(tries):
        A = np.round(r.normal(0, scaleA, shape_A), 3)
        W = np.round(r.normal(0, scaleW, shape_W), 3)
        b = np.round(r.normal(0, 0.3, shape_W[1]), 3)
        Z = A @ W + b
        if np.min(np.abs(Z)) > margin and 0.25 < np.mean(Z > 0) < 0.75:
            return A, W, b
    raise AssertionError("could not find kink-free ReLU inputs")


# ==============================================================================================
# 02-01
# ==============================================================================================

def gen_02_01():
    # ---------------- dense + ReLU backward ---------------------------------------------------
    r = rng(201)
    A, Wt, b = relu_safe_random(r, (4, 5), (5, 3))
    W = np.ascontiguousarray(Wt.T)  # n_out x n_in (CONVENTIONS layout)
    Z = A @ W.T + b
    Aout = np.maximum(Z, 0)
    dout = np.round(r.normal(0, 1, Aout.shape), 3)
    G = dout * (Z > 0)
    dW = G.T @ A
    db = G.sum(axis=0)
    dA = G @ W
    # loop-based forward cross-check
    Zl = np.zeros_like(Z)
    for i in range(4):
        for j in range(3):
            Zl[i, j] = b[j] + sum(A[i, k] * W[j, k] for k in range(5))
    close(Z, Zl, rtol=1e-13, atol=1e-14, what="dense forward loop")
    P = {"A": A.copy(), "W": W.copy(), "b": b.copy()}
    num = fd_grad(lambda: float(np.sum(dout * np.maximum(P["A"] @ P["W"].T + P["b"], 0))), P)
    check_grads({"A": dA, "W": dW, "b": db}, num, "02-01 dense relu")
    f = CheckFile("02-01_dense_relu_backward.txt", """
02-01 Steps 3 and 7: Dense layer + ReLU, forward and backward with a given upstream gradient.
LAYOUT (02-01 guide = docs/CONVENTIONS.md = PyTorch nn.Linear): W is n_out x n_in (= 3 x 5), row j = weights
of unit j; b has n_out entries; Z = A_prev W^T + 1 b  (A_prev is batch x n_in = 4 x 5),  A = ReLU(Z) = max(Z, 0).
(TensorFlow's Dense stores the transpose, n_in x n_out: transpose in.W / grad.W if you store it that way.)
in.dout = dJ/dA (4 x 3, arbitrary). Backward: G = dout * [Z > 0];
grad.W = G^T A_prev (3 x 5), grad.b = column sums of G (3), grad.A_prev = G W (4 x 5).
No 1/B factor here (it is already inside dout). All |Z| > 0.05 (no ReLU kinks).
Suggested tolerance: relative 1e-12 (absolute 1e-12 near zero).
""")
    f.tensor("in.A_prev", A)
    f.tensor("in.W", W)
    f.tensor("in.b", b)
    f.tensor("out.Z", Z)
    f.tensor("out.A", Aout)
    f.tensor("in.dout", dout)
    f.tensor("grad.W", dW)
    f.tensor("grad.b", db)
    f.tensor("grad.A_prev", dA)
    f.write()

    # ---------------- softmax + cross-entropy from logits --------------------------------------
    r = rng(202)
    Zs = np.round(r.normal(0, 2, (6, 3)), 3)
    Zs[0] = [1000, 1001, 1002]
    Zs[1] = [0.2, 0.2, 0.2]
    Zs[2] = [-1000, 0, 3]
    Zs[3] = [-800, 750, 760]
    labels = np.array([0, 1, 0, 1, 2, 2])
    B = 6
    Pm = softmax_rows(Zs)
    per = softmax_ce(Zs, labels)
    mpmath.mp.dps = 60
    per_float = per.copy()
    for i in range(B):
        zs = [mpmath.mpf(float(v)) for v in Zs[i]]
        den = sum(mpmath.exp(v) for v in zs)
        for k in range(3):
            close(Pm[i, k], float(mpmath.exp(zs[k]) / den), rtol=1e-14, atol=1e-300, what="softmax vs mpmath")
            Pm[i, k] = float(mpmath.exp(zs[k]) / den)
        exact = float(mpmath.log(den) - zs[labels[i]])
        close(per_float[i], exact, rtol=1e-14, atol=1e-12, what="CE vs mpmath")
        per[i] = exact  # write the correctly rounded value
    J = float(sum(mpmath.mpf(float(v)) for v in per) / B)
    close(per[1], math.log(3), rtol=1e-15, what="uniform logits")
    close(Pm[0], [0.090030573170380462, 0.24472847105479764, 0.66524095577481771], rtol=1e-14, what="guide example")
    Y = np.zeros_like(Pm)
    Y[np.arange(B), labels] = 1
    dZ = (Pm - Y) / B
    Pp = {"Z": Zs.copy()}
    num = fd_grad(lambda: float(softmax_ce(Pp["Z"], labels).mean()), Pp)
    check_grads({"Z": dZ}, num, "softmax CE grad", floor=1e-9)
    f = CheckFile("02-01_softmax_ce.txt", """
02-01 Step 6 (and Exercise 2b): stable softmax and softmax cross-entropy from logits.
in.logits is B x K = 6 x 3 (one example per row), in.labels are class indices 0..K-1.
P = softmax over each row (subtract the row max first); per-example loss
L_i = log sum_c exp(z_ic - m_i) + m_i - z_i,y_i  with m_i = max_c z_ic;  J = mean_i L_i.
grad.logits = dJ/dZ = (P - Y)/B with Y one-hot (gradient of the scalar mean loss J).
Edge cases: row 0 = (1000, 1001, 1002) (guide: P ~ (0.090, 0.245, 0.665)); row 1 uniform -> loss log 3;
row 2 contains -1000; row 3 = (-800, 750, 760) (naive exp overflows; P[3,0] underflows to 0).
Expected values are the correctly rounded results of 60-digit arithmetic. A correct double implementation\nloses a few digits on row 0 (log-sum-exp ~ 1002.4 minus 1000): suggested tolerance absolute 1e-12 for the\nlosses, relative 1e-12 / absolute 1e-15 for probabilities and gradients.
""")
    f.tensor("in.logits", Zs)
    f.tensor("in.labels", labels)
    f.tensor("out.probs", Pm)
    f.tensor("out.loss_per_example", per)
    f.param("out.loss", J)
    f.tensor("grad.logits", dZ)
    f.write()

    # ---------------- 4-5-3 tanh + softmax network, full gradient -----------------------------
    r = rng(203)
    X = np.round(r.normal(0, 1, (6, 4)), 3)
    lab = np.array([2, 0, 1, 1, 0, 2])
    W1 = np.round(r.normal(0, 0.6, (4, 5)), 3)
    b1 = np.round(r.normal(0, 0.2, 5), 3)
    W2 = np.round(r.normal(0, 0.6, (5, 3)), 3)
    b2 = np.round(r.normal(0, 0.2, 3), 3)

    W1 = np.ascontiguousarray(W1.T)  # n_out x n_in: 5 x 4
    W2 = np.ascontiguousarray(W2.T)  # 3 x 5

    def fwd(W1, b1, W2, b2):
        Z1 = X @ W1.T + b1
        A1 = np.tanh(Z1)
        Z2 = A1 @ W2.T + b2
        return Z1, A1, Z2

    Z1, A1, Z2 = fwd(W1, b1, W2, b2)
    J = float(softmax_ce(Z2, lab).mean())
    Y = np.zeros((6, 3))
    Y[np.arange(6), lab] = 1
    G2 = (softmax_rows(Z2) - Y) / 6
    dW2 = G2.T @ A1
    db2 = G2.sum(0)
    G1 = (G2 @ W2) * (1 - A1 ** 2)
    dW1 = G1.T @ X
    db1 = G1.sum(0)
    P = {"W1": W1.copy(), "b1": b1.copy(), "W2": W2.copy(), "b2": b2.copy()}
    num = fd_grad(lambda: float(softmax_ce(fwd(P["W1"], P["b1"], P["W2"], P["b2"])[2], lab).mean()), P)
    check_grads({"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}, num, "02-01 mlp")
    f = CheckFile("02-01_mlp_softmax_grad.txt", """
02-01 Step 7: full backprop through a tiny 4-5-3 network (tanh hidden, softmax output), batch of 6.
Layout as in the 02-01 guide / docs/CONVENTIONS.md: W is n_out x n_in, so W1 is 5 x 4 and W2 is 3 x 5;
Z = A_prev W^T + b. Z1 = X W1^T + b1, A1 = tanh(Z1), Z2 = A1 W2^T + b2 (logits), J = mean softmax CE.
Backward: G2 = (P - Y)/B, dW2 = G2^T A1, db2 = column sums of G2, G1 = (G2 W2) * (1 - A1^2), dW1 = G1^T X.
grad.* = dJ/d(parameter) of the scalar mean loss J (the 1/B is inside dJ/dZ2 = (P - Y)/B).
Suggested tolerance: relative 1e-10 in double.
""")
    f.tensor("in.X", X)
    f.tensor("in.labels", lab)
    f.tensor("in.W1", W1)
    f.tensor("in.b1", b1)
    f.tensor("in.W2", W2)
    f.tensor("in.b2", b2)
    f.tensor("out.Z1", Z1)
    f.tensor("out.A1", A1)
    f.tensor("out.Z2", Z2)
    f.param("out.loss", J)
    f.tensor("grad.W1", dW1)
    f.tensor("grad.b1", db1)
    f.tensor("grad.W2", dW2)
    f.tensor("grad.b2", db2)
    f.write()


# ==============================================================================================
# 02-02
# ==============================================================================================

def gen_02_02():
    # ---------------- PR curve + AP -----------------------------------------------------------
    scores = np.array([0.91, 0.40, 0.75, 0.40, 0.12, 0.66, 0.40, 0.05, 0.83, 0.27, 0.66, 0.33, 0.58, 0.18])
    labels = np.array([1, 0, 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 0, 1])
    npos = int(labels.sum())
    # sweep implementation
    order = np.argsort(-scores, kind="stable")
    s_sorted = scores[order]
    l_sorted = labels[order]
    th, TPs, FPs = [], [], []
    tp = fp = 0
    i = 0
    while i < len(s_sorted):
        j = i
        while j < len(s_sorted) and s_sorted[j] == s_sorted[i]:
            tp += l_sorted[j]
            fp += 1 - l_sorted[j]
            j += 1
        th.append(s_sorted[i])
        TPs.append(tp)
        FPs.append(fp)
        i = j
    th = np.array(th)
    TPs = np.array(TPs, dtype=float)
    FPs = np.array(FPs, dtype=float)
    prec = TPs / (TPs + FPs)
    rec = TPs / npos
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-300), 0.0)
    # brute force per threshold
    for t, a, b_, p in zip(th, TPs, FPs, prec):
        yh = scores >= t
        require(np.sum(yh & (labels == 1)) == a and np.sum(yh & (labels == 0)) == b_, "PR brute force")
    rprev = np.concatenate([[0.0], rec[:-1]])
    ap = float(np.sum((rec - rprev) * prec))
    ap2 = float(np.mean([prec[np.where(th == s)[0][0]] for s, l in zip(scores, labels) if l == 1]))
    close(ap, ap2, rtol=1e-14, what="AP two ways")
    best = int(np.argmax(f1))
    require(np.sum(f1 == f1[best]) == 1, "unique best F1")
    f = CheckFile("02-02_pr_curve.txt", """
02-02 Step 12: precision_recall_curve and average_precision.
in.scores / in.labels (1 = positive), 14 examples, with TIES (0.40 appears three times with mixed labels,
0.66 twice). One curve point per DISTINCT score, thresholds in DESCENDING order; at threshold t an
example is flagged positive iff score >= t (all tied examples enter together).
out.threshold, out.TP, out.FP, out.precision = TP/(TP+FP), out.recall = TP/(#positives), out.f1
(all length 11). Precision is always defined here (every threshold flags >= 1 example).
out.ap = sum_k (R_k - R_{k-1}) P_k with R_0 = 0 (step-sum, no interpolation) -- equivalently the mean,
over positives, of the precision at that positive's score.
out.best_threshold / out.best_f1 = the threshold with the maximal F1 (unique here). out.positive_rate = 6/14.
Suggested tolerance: exact for counts, relative 1e-12 otherwise.
""")
    f.tensor("in.scores", scores)
    f.tensor("in.labels", labels)
    f.tensor("out.threshold", th)
    f.tensor("out.TP", TPs)
    f.tensor("out.FP", FPs)
    f.tensor("out.precision", prec)
    f.tensor("out.recall", rec)
    f.tensor("out.f1", f1)
    f.param("out.ap", ap)
    f.param("out.best_threshold", th[best])
    f.param("out.best_f1", f1[best])
    f.param("out.positive_rate", npos / len(labels))
    f.write()

    # ---------------- L2-regularized regression network ---------------------------------------
    r = rng(2021)
    for _ in range(10000):
        X = np.round(r.normal(0, 1, (5, 3)), 3)
        W1 = np.round(r.normal(0, 0.8, (3, 4)), 3).T.copy()  # n_out x n_in = 4 x 3
        b1 = np.round(r.normal(0, 0.3, 4), 3)
        Z1 = X @ W1.T + b1
        if np.min(np.abs(Z1)) > 0.05 and 0.3 < np.mean(Z1 > 0) < 0.8:
            break
    W2 = np.round(r.normal(0, 0.8, (4, 1)), 3).T.copy()  # 1 x 4
    b2 = np.round(r.normal(0, 0.3, 1), 3)
    y = np.round(r.normal(6, 1, 5), 0)
    lam = 0.3
    m = 5

    def cost(W1, b1, W2, b2, lam_):
        A1 = np.maximum(X @ W1.T + b1, 0)
        yh = (A1 @ W2.T + b2)[:, 0]
        return float(np.sum((yh - y) ** 2) / (2 * m) + lam_ / (2 * m) * (np.sum(W1 ** 2) + np.sum(W2 ** 2)))
    A1 = np.maximum(Z1, 0)
    yh = (A1 @ W2.T + b2)[:, 0]
    G2 = ((yh - y) / m)[:, None]
    dW2 = G2.T @ A1 + lam / m * W2
    db2 = G2.sum(0)
    G1 = (G2 @ W2) * (Z1 > 0)
    dW1 = G1.T @ X + lam / m * W1
    db1 = G1.sum(0)
    P = {"W1": W1.copy(), "b1": b1.copy(), "W2": W2.copy(), "b2": b2.copy()}
    num = fd_grad(lambda: cost(P["W1"], P["b1"], P["W2"], P["b2"], lam), P)
    check_grads({"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}, num, "02-02 L2 mlp")
    f = CheckFile("02-02_l2_mlp_mse_grad.txt", """
02-02 Step 7: L2 penalty in nn_basic, regression network 3-4-1 (ReLU hidden, linear output), m = 5.
Layout as in 02-01 / docs/CONVENTIONS.md: W is n_out x n_in, so W1 is 4 x 3 and W2 is 1 x 4; Z = A_prev W^T + b.
J = 1/(2m) sum_i (yhat_i - y_i)^2 + lambda/(2m) (||W1||_F^2 + ||W2||_F^2), lambda = 0.3, biases not penalized
(the guide's MSE loss 1/(2B) sum (yhat - y)^2 with the whole set as one batch, B = m = 5; G2 = (yhat - y)/m).
Backward: dW2 = G2^T A1 + (lambda/m) W2, G1 = (G2 W2) * [Z1 > 0], dW1 = G1^T X + (lambda/m) W1, db = column sums.
out.J_unreg = the data term alone (what 02-02 says to REPORT). grad.* = dJ/d(param) of the full J,
with the penalty gradient (lambda/m) W added to dW only.
All |Z1| > 0.05 (no ReLU kinks). Suggested tolerance: relative 1e-10.
""")
    f.tensor("in.X", X)
    f.tensor("in.y", y)
    f.tensor("in.W1", W1)
    f.tensor("in.b1", b1)
    f.tensor("in.W2", W2)
    f.tensor("in.b2", b2)
    f.param("in.lambda", lam)
    f.tensor("out.yhat", yh)
    f.param("out.J", cost(W1, b1, W2, b2, lam))
    f.param("out.J_unreg", cost(W1, b1, W2, b2, 0.0))
    f.tensor("grad.W1", dW1)
    f.tensor("grad.b1", db1)
    f.tensor("grad.W2", dW2)
    f.tensor("grad.b2", db2)
    f.write()


# ==============================================================================================
# 02-03
# ==============================================================================================

def H2(p):
    if p <= 0 or p >= 1:
        return 0.0
    return -p * math.log2(p) - (1 - p) * math.log2(1 - p)


def info_gain(y, left_mask):
    n = len(y)
    nl = int(left_mask.sum())
    nr = n - nl
    hl = H2(y[left_mask].mean()) if nl else 0.0
    hr = H2(y[~left_mask].mean()) if nr else 0.0
    return H2(y.mean()) - (nl / n * hl + nr / n * hr)


def gen_02_03():
    # ---------------- entropy & information gain on a categorical table ------------------------
    # 10 examples, binary features (already one-hot) + one 3-valued categorical
    Xb = np.array([[1, 1, 1], [0, 0, 1], [0, 1, 0], [1, 0, 1], [1, 1, 1],
                   [1, 1, 0], [0, 0, 0], [1, 1, 0], [0, 1, 0], [0, 1, 0]], dtype=float)
    cat = np.array([0, 1, 2, 0, 0, 1, 2, 0, 1, 2])
    y = np.array([1, 1, 0, 0, 1, 1, 0, 1, 0, 0], dtype=float)
    Hroot = H2(y.mean())
    ig_b = np.array([info_gain(y, Xb[:, j] == 1) for j in range(3)])
    ig_oh = np.array([info_gain(y, cat == k) for k in range(3)])
    # multiway IG
    hw = sum((cat == k).mean() * H2(y[cat == k].mean()) for k in range(3))
    ig_multi = Hroot - hw
    # cross-check with counts-based formula via natural logs
    def ent_counts(c):
        c = np.asarray(c, float)
        p = c[c > 0] / c.sum()
        return float(-(p * np.log(p)).sum() / math.log(2))
    for j in range(3):
        l = Xb[:, j] == 1
        e = ent_counts([y.sum(), (1 - y).sum()]) - (l.mean() * ent_counts([y[l].sum(), (1 - y[l]).sum()])
                                                     + (~l).mean() * ent_counts([y[~l].sum(), (1 - y[~l]).sum()]))
        close(e, ig_b[j], rtol=1e-13, atol=1e-15, what="IG counts")
    all_ig = np.concatenate([ig_b, ig_oh])
    best = int(np.argmax(all_ig))
    require(np.sum(np.abs(all_ig - all_ig[best]) < 1e-12) == 1, "unique best split")
    igA = 1 - H2(0.75)
    igB = 1 - 0.75 * H2(1 / 3)
    f = CheckFile("02-03_entropy_info_gain.txt", """
02-03 Step 2: entropy (base 2), information gain, best binary split.
H(p) = -p log2 p - (1-p) log2(1-p), H(0) = H(1) = 0. IG = H(root) - (w_left H(left) + w_right H(right)),
w = fraction of the node's examples. Labels y in {0,1}; 10 examples.
in.X_binary: three binary features; split "left" = feature == 1 (IG is symmetric anyway).
out.ig_binary[j] = IG of splitting on binary feature j.
in.cat: one categorical feature with values 0,1,2. out.ig_onehot[k] = IG of the binary split cat == k
(one-hot column k); out.ig_multiway = IG of the 3-way split (H(root) - sum_k w_k H(child_k)).
out.best_split_index: argmax over the 6 binary candidates [binary0, binary1, binary2, cat==0, cat==1, cat==2].
Also the guide's Exercise 1: out.ex1_ig_A = 1 - H(0.75), out.ex1_ig_B = 1 - 0.75 H(1/3).
Suggested tolerance: relative 1e-12.
""")
    f.tensor("in.X_binary", Xb)
    f.tensor("in.cat", cat)
    f.tensor("in.y", y)
    f.param("out.H_root", Hroot)
    f.tensor("out.ig_binary", ig_b)
    f.tensor("out.ig_onehot", ig_oh)
    f.param("out.ig_multiway", ig_multi)
    f.param("out.best_split_index", best)
    f.param("out.ex1_ig_A", igA)
    f.param("out.ex1_ig_B", igB)
    f.write()

    # ---------------- continuous thresholds: IG and variance reduction ------------------------
    x = np.array([3.1, 0.4, 2.2, 3.1, 5.0, 1.7, 2.2, 4.4, 0.9, 3.1, 1.7, 4.0])
    yc = np.array([1, 0, 0, 1, 1, 0, 1, 1, 0, 0, 0, 1], dtype=float)
    yr = np.array([7.5, 1.2, 3.3, 6.1, 9.4, 2.0, 4.1, 8.8, 1.9, 5.5, 2.6, 8.1])
    ux = np.unique(x)
    thr = (ux[:-1] + ux[1:]) / 2

    def var_red(yv, mask):
        n = len(yv)
        v = yv.var()
        vl = yv[mask].var()
        vr = yv[~mask].var()
        return v - (mask.sum() / n * vl + (~mask).sum() / n * vr)
    ig_t = np.array([info_gain(yc, x < t) for t in thr])
    vr_t = np.array([var_red(yr, x < t) for t in thr])
    # sweep implementation with running sums (independent of the brute force above)
    order = np.argsort(x, kind="stable")
    xs, ycs, yrs = x[order], yc[order], yr[order]
    n = len(x)
    s1 = s2 = 0.0
    cpos = 0.0
    tot1, tot2, totpos = yrs.sum(), (yrs ** 2).sum(), ycs.sum()
    vr_sweep, ig_sweep = [], []
    for i in range(n - 1):
        s1 += yrs[i]
        s2 += yrs[i] ** 2
        cpos += ycs[i]
        if xs[i] == xs[i + 1]:
            continue
        nl, nr = i + 1, n - i - 1
        varl = s2 / nl - (s1 / nl) ** 2
        varr = (tot2 - s2) / nr - ((tot1 - s1) / nr) ** 2
        vr_sweep.append((tot2 / n - (tot1 / n) ** 2) - (nl / n * varl + nr / n * varr))
        ig_sweep.append(H2(totpos / n) - (nl / n * H2(cpos / nl) + nr / n * H2((totpos - cpos) / nr)))
    close(vr_sweep, vr_t, rtol=1e-10, atol=1e-12, what="VR sweep vs brute")
    close(ig_sweep, ig_t, rtol=1e-12, atol=1e-14, what="IG sweep vs brute")
    bi = int(np.argmax(ig_t))
    bv = int(np.argmax(vr_t))
    require(np.sum(np.abs(ig_t - ig_t[bi]) < 1e-12) == 1 and np.sum(np.abs(vr_t - vr_t[bv]) < 1e-12) == 1,
            "unique best thresholds")
    tv = thr[bv]
    f = CheckFile("02-03_continuous_split.txt", """
02-03 Steps 4 and 5: best threshold for a continuous feature (with ties), classification and regression.
in.x has 12 values with ties (3.1 three times, 2.2 and 1.7 twice). Candidate thresholds = midpoints between
consecutive DISTINCT sorted values -> out.thresholds (9 candidates, ascending). Split: left = x < t,
right = x >= t (same as x <= t for midpoints). min_samples_leaf = 1.
Classification (in.y_class in {0,1}): out.ig[k] = information gain (entropy, base 2) at thresholds[k].
Regression (in.y_reg): out.var_reduction[k] = Var(node) - (w_l Var(left) + w_r Var(right)) with POPULATION
variances (divide by count) and w = fraction of examples.
out.best_threshold_class / out.best_threshold_reg = argmax (both unique);
out.leaf_mean_left / out.leaf_mean_right = mean of y_reg on each side of the best regression split.
Generator checked a running-sum sweep against brute force. Suggested tolerance: relative 1e-10.
""")
    f.tensor("in.x", x)
    f.tensor("in.y_class", yc)
    f.tensor("in.y_reg", yr)
    f.tensor("out.thresholds", thr)
    f.tensor("out.ig", ig_t)
    f.tensor("out.var_reduction", vr_t)
    f.param("out.best_threshold_class", thr[bi])
    f.param("out.best_threshold_reg", tv)
    f.param("out.leaf_mean_left", yr[x < tv].mean())
    f.param("out.leaf_mean_right", yr[x >= tv].mean())
    f.write()

    # ---------------- XGBoost leaf weight and split gain --------------------------------------
    r = rng(2031)
    yb = np.array([1, 0, 0, 1, 0, 0, 1, 0], dtype=float)
    xf = np.array([0.7, 2.9, 1.4, 0.2, 3.8, 2.1, 1.1, 4.5])
    base = math.log(yb.mean() / (1 - yb.mean()))
    yhat = np.round(base + r.normal(0, 0.8, 8), 3)
    p = stable_sigmoid(yhat)
    g = p - yb
    h = p * (1 - p)
    lam, gamma = 1.0, 0.1
    order = np.argsort(xf)
    xs = xf[order]
    thr = (xs[:-1] + xs[1:]) / 2

    def leaf_obj(G, H):
        return -0.5 * G * G / (H + lam)

    gains = []
    for t in thr:
        L = xf < t
        GL, HL, GR, HR = g[L].sum(), h[L].sum(), g[~L].sum(), h[~L].sum()
        gain = 0.5 * (GL ** 2 / (HL + lam) + GR ** 2 / (HR + lam) - (GL + GR) ** 2 / (HL + HR + lam)) - gamma
        # independent: optimal objective of parent minus children (with gamma*T)
        alt = (leaf_obj(GL + GR, HL + HR) + gamma * 1) - (leaf_obj(GL, HL) + leaf_obj(GR, HR) + gamma * 2)
        close(gain, alt, rtol=1e-12, atol=1e-14, what="gain two ways")
        gains.append(gain)
    gains = np.array(gains)
    bk = int(np.argmax(gains))
    require(np.sum(np.abs(gains - gains[bk]) < 1e-12) == 1 and gains[bk] > 0, "unique positive best gain")
    tb = thr[bk]
    L = xf < tb
    GL, HL, GR, HR = g[L].sum(), h[L].sum(), g[~L].sum(), h[~L].sum()
    wL, wR = -GL / (HL + lam), -GR / (HR + lam)
    # w* minimizes G w + 1/2 (H + lambda) w^2: check numerically
    for G_, H_, w_ in ((GL, HL, wL), (GR, HR, wR)):
        q = lambda w: G_ * w + 0.5 * (H_ + lam) * w * w
        require(q(w_) <= q(w_ + 1e-4) and q(w_) <= q(w_ - 1e-4), "leaf weight not a minimizer")
    # g, h from the logistic loss by finite differences
    def ll(yh_):
        return float(np.sum(np.maximum(yh_, 0) - yb * yh_ + np.log1p(np.exp(-np.abs(yh_)))))
    Pp = {"yhat": yhat.copy()}
    num = fd_grad(lambda: ll(Pp["yhat"]), Pp)
    check_grads({"yhat": g}, num, "xgb g")
    eps = 1e-4
    hnum = np.array([(np.maximum(yhat[i] + eps, 0) - yb[i] * (yhat[i] + eps) + np.log1p(np.exp(-abs(yhat[i] + eps)))
                      - 2 * (np.maximum(yhat[i], 0) - yb[i] * yhat[i] + np.log1p(np.exp(-abs(yhat[i]))))
                      + np.maximum(yhat[i] - eps, 0) - yb[i] * (yhat[i] - eps) + np.log1p(np.exp(-abs(yhat[i] - eps))))
                     / eps ** 2 for i in range(8)])
    close(h, hnum, rtol=1e-5, what="xgb h")
    # squared error, lambda = 0: leaf weight = mean residual
    yreg = np.round(r.normal(2, 1, 8), 3)
    pred = np.round(r.normal(2, 0.5, 8), 3)
    gs = pred - yreg
    w_sq = -gs[L].sum() / (len(gs[L]) + 0.0)
    close(w_sq, np.mean(yreg[L] - pred[L]), rtol=1e-13, what="sq leaf = mean residual")
    f = CheckFile("02-03_xgb_leaf_gain.txt", """
02-03 Exercise 2 / Steps 10-11: XGBoost-style gradients, leaf weights and split gain (logistic loss).
in.y (0/1), in.yhat = current raw scores (log-odds), in.x one continuous feature. 8 examples.
out.base_score = log(ybar/(1-ybar)) (prior log-odds; shown for reference, in.yhat is NOT equal to it).
p = sigmoid(yhat), out.g = p - y, out.h = p (1 - p).
lambda = 1, gamma = 0.1, min_child_weight = 0 (no constraint).
Candidate thresholds = midpoints of consecutive sorted x (out.thresholds, 7), left = x < t.
Gain(t) = 1/2 [G_L^2/(H_L+lambda) + G_R^2/(H_R+lambda) - (G_L+G_R)^2/(H_L+H_R+lambda)] - gamma -> out.gain
Best split (unique, positive gain): out.best_threshold, out.G_L, out.H_L, out.G_R, out.H_R,
leaf weights out.w_L = -G_L/(H_L+lambda), out.w_R = -G_R/(H_R+lambda),
and out.w_parent = -(G_L+G_R)/(H_L+H_R+lambda) (the weight if the node stayed a leaf).
Squared-error check (lambda = 0): in.y_reg, in.pred_reg, g = pred - y, h = 1; for the LEFT child of the best
split above, out.w_sq_left = -G/H = mean residual (y - pred) of the left examples.
Suggested tolerance: relative 1e-12.
""")
    f.tensor("in.y", yb)
    f.tensor("in.yhat", yhat)
    f.tensor("in.x", xf)
    f.param("in.lambda", lam)
    f.param("in.gamma", gamma)
    f.param("out.base_score", base)
    f.tensor("out.g", g)
    f.tensor("out.h", h)
    f.tensor("out.thresholds", thr)
    f.tensor("out.gain", gains)
    f.param("out.best_threshold", tb)
    f.param("out.G_L", GL)
    f.param("out.H_L", HL)
    f.param("out.G_R", GR)
    f.param("out.H_R", HR)
    f.param("out.w_L", wL)
    f.param("out.w_R", wR)
    f.param("out.w_parent", -(GL + GR) / (HL + HR + lam))
    f.tensor("in.y_reg", yreg)
    f.tensor("in.pred_reg", pred)
    f.param("out.w_sq_left", w_sq)
    f.write()


def generate():
    gen_02_01()
    gen_02_02()
    gen_02_03()
