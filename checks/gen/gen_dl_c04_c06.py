"""Answer keys for 04-03, 05-01, 05-02, 05-03 and 06-03 (masked BCE)."""
import math
import numpy as np

from gen_dl_common import (Writer, q, rng, distinct_values, check_grads, assert_close, fail,
                           sigmoid, bce_logits_elem, bn_forward, bn_backward, rel_err)

TOL_F32 = "float32: |got - expected| <= 1e-5 + 1e-4*|expected|; double build: <= 1e-10 + 1e-9*|expected|"


# =========================================================================== 04-03

def gen_04_03_scalar_value():
    a, b, c = 0.5, -1.25, 0.75
    f1 = math.tanh(a * b + c)
    d = 1 - f1 * f1
    g1 = {"a": d * b, "b": d * a, "c": d}
    # FD self-check
    v = {"a": np.array([a]), "b": np.array([b]), "c": np.array([c])}
    check_grads("04-03 tanh(ab+c)", lambda: math.tanh(v["a"][0] * v["b"][0] + v["c"][0]), v,
                {k: np.array([g1[k]]) for k in g1})

    a2, b2 = 1.5, -0.75
    f2 = (a2 + b2) * (a2 - b2) + a2 * a2
    g2 = {"a": 4 * a2, "b": -2 * b2}
    v2 = {"a": np.array([a2]), "b": np.array([b2])}
    check_grads("04-03 (a+b)(a-b)+a^2",
                lambda: (v2["a"][0] + v2["b"][0]) * (v2["a"][0] - v2["b"][0]) + v2["a"][0] ** 2, v2,
                {k: np.array([g2[k]]) for k in g2})
    assert_close(f2, 2 * a2 * a2 - b2 * b2, "f2 closed form")

    w = Writer("04-03_scalar_value_autograd.txt", f"""
04-03 Step 1 (scalar Value autograd) checkpoint expressions, in double.
Expression 1: f = tanh(a*b + c) at in.a, in.b, in.c.
  out.f1 = f, grad.f1.a = df/da, grad.f1.b = df/db, grad.f1.c = df/dc (seed df = 1).
Expression 2: f = (a + b)*(a - b) + a^2 at in.a2, in.b2 (a is used three times: gradients accumulate).
  out.f2, grad.f2.a = 4a, grad.f2.b = -2b.
  grad.f2.a_after_two_backwards: build the expression twice and call backward twice without zeroing
  the leaf gradient -> the gradient doubles.
Tolerance: double, 1e-12.
""")
    w.param("in.a", a)
    w.param("in.b", b)
    w.param("in.c", c)
    w.param("out.f1", f1)
    w.param("grad.f1.a", g1["a"])
    w.param("grad.f1.b", g1["b"])
    w.param("grad.f1.c", g1["c"])
    w.param("in.a2", a2)
    w.param("in.b2", b2)
    w.param("out.f2", f2)
    w.param("grad.f2.a", g2["a"])
    w.param("grad.f2.b", g2["b"])
    w.param("grad.f2.a_after_two_backwards", 2 * g2["a"])
    w.save()


def gen_04_03_linear_broadcast():
    r = rng(4031)
    X = q(r.normal(size=(4, 3)))
    W = q(r.normal(size=(2, 3)) * 0.5)
    b = q(r.normal(size=(2,)))
    dZ = q(r.normal(size=(4, 2)))
    Z = X @ W.T + b
    dX = dZ @ W
    dW = dZ.T @ X
    db = dZ.sum(axis=0)
    # independent forward with loops
    Zl = np.array([[sum(X[i, k] * W[o, k] for k in range(3)) + b[o] for o in range(2)] for i in range(4)])
    assert_close(Z, Zl, "linear loops")
    inp = {"X": X.copy(), "W": W.copy(), "b": b.copy()}
    check_grads("04-03 linear", lambda: np.sum((inp["X"] @ inp["W"].T + inp["b"]) * dZ), inp,
                {"X": dX, "W": dW, "b": db})

    P = q(r.normal(size=(3, 4)))
    Qv = q(r.normal(size=(3, 1)))
    dM = q(r.normal(size=(3, 4)))
    M = P * Qv
    dP = dM * Qv
    dQ = (dM * P).sum(axis=1, keepdims=True)
    inp2 = {"P": P.copy(), "Q": Qv.copy()}
    check_grads("04-03 bcast mul", lambda: np.sum(inp2["P"] * inp2["Q"] * dM), inp2, {"P": dP, "Q": dQ})

    w = Writer("04-03_linear_broadcast_backward.txt", f"""
04-03 Steps 3-5 and 8: matmul, trailing-axis broadcast add (bias) and [m,1] broadcast mul, forward + VJP.
Part 1 (Linear): Z = X W^T + b, X [4,3], W [2,3] (= [n_out, n_in]), b [2] broadcast over rows.
  Upstream gradient in.dZ [4,2]. Expected: out.Z, grad.X = dZ W, grad.W = dZ^T X, grad.b = sum of dZ over rows
  (broadcast in forward = sum in backward; grad.b must have shape [2], not [4,2]).
Part 2 (per-row broadcast): M = P * Q with P [3,4], Q [3,1]. Upstream in.dM [3,4].
  Expected: out.M, grad.P = dM * Q, grad.Q = row sums of (dM * P), shape [3,1].
Gradients are for the scalar L = sum(Z * dZ) (resp. sum(M * dM)), i.e. VJPs with the given upstream gradient.
Inputs are multiples of 1/1024 (exact in float32). Tolerance: {TOL_F32}.
""")
    w.tensor("in.X", X)
    w.tensor("in.W", W)
    w.tensor("in.b", b)
    w.tensor("in.dZ", dZ)
    w.tensor("out.Z", Z)
    w.tensor("grad.X", dX)
    w.tensor("grad.W", dW)
    w.tensor("grad.b", db)
    w.tensor("in.P", P)
    w.tensor("in.Q", Qv)
    w.tensor("in.dM", dM)
    w.tensor("out.M", M)
    w.tensor("grad.P", dP)
    w.tensor("grad.Q", dQ)
    w.save()


def gen_04_03_reductions():
    r = rng(4032)
    X = distinct_values(r, (3, 4), step=0.25, offset=0.125)
    douts = {
        "sum0": q(r.normal(size=(1, 4))), "sum1": q(r.normal(size=(3, 1))),
        "mean0": q(r.normal(size=(1, 4))), "mean1": q(r.normal(size=(3, 1))),
        "max1": q(r.normal(size=(3, 1))),
    }
    dsumall, dmeanall = 0.75, -1.5
    outs = {
        "sum0": X.sum(axis=0, keepdims=True), "sum1": X.sum(axis=1, keepdims=True),
        "mean0": X.mean(axis=0, keepdims=True), "mean1": X.mean(axis=1, keepdims=True),
        "max1": X.max(axis=1, keepdims=True),
    }
    arg = X.argmax(axis=1)
    grads = {
        "sum0": np.broadcast_to(douts["sum0"], X.shape).copy(),
        "sum1": np.broadcast_to(douts["sum1"], X.shape).copy(),
        "mean0": np.broadcast_to(douts["mean0"], X.shape) / 3.0,
        "mean1": np.broadcast_to(douts["mean1"], X.shape) / 4.0,
    }
    gm = np.zeros_like(X)
    gm[np.arange(3), arg] = douts["max1"][:, 0]
    grads["max1"] = gm
    fns = {
        "sum0": lambda x: x.sum(axis=0, keepdims=True), "sum1": lambda x: x.sum(axis=1, keepdims=True),
        "mean0": lambda x: x.mean(axis=0, keepdims=True), "mean1": lambda x: x.mean(axis=1, keepdims=True),
        "max1": lambda x: x.max(axis=1, keepdims=True),
    }
    for k in fns:
        inp = {"X": X.copy()}
        check_grads("04-03 red " + k, lambda k=k, inp=inp: np.sum(fns[k](inp["X"]) * douts[k]), inp,
                    {"X": grads[k]})
    # gaps between row max and second max are >= 0.25, so FD is safe.
    w = Writer("04-03_reductions_backward.txt", f"""
04-03 Steps 3-5: reductions with keepdim and their VJPs. X is [3,4] with distinct values (no max ties).
For each op OP in {{sum0, sum1, mean0, mean1, max1}} (sum0 = sum over axis 0 with keepdim -> [1,4];
sum1 = sum over axis 1 with keepdim -> [3,1]; mean* likewise; max1 = max over axis 1 with keepdim -> [3,1]):
  out.OP = OP(X), in.dout_OP = upstream gradient (same shape as out.OP), grad.X_OP = VJP (shape [3,4]).
  max backward routes the upstream value to the argmax position (out.argmax1, 0-based column index).
Whole-tensor reductions (scalar outputs): out.sum_all, out.mean_all with scalar upstream in.dout_sum_all,
in.dout_mean_all; grad.X_sum_all = dout * 1, grad.X_mean_all = dout / 12 (every element).
Tolerance: {TOL_F32}.
""")
    w.tensor("in.X", X)
    for k in ["sum0", "sum1", "mean0", "mean1", "max1"]:
        w.tensor("out." + k, outs[k])
        if k == "max1":
            w.tensor("out.argmax1", arg)
        w.tensor("in.dout_" + k, douts[k])
        w.tensor("grad.X_" + k, grads[k])
    w.param("out.sum_all", X.sum())
    w.param("out.mean_all", X.mean())
    w.param("in.dout_sum_all", dsumall)
    w.param("in.dout_mean_all", dmeanall)
    w.tensor("grad.X_sum_all", np.full(X.shape, dsumall))
    w.tensor("grad.X_mean_all", np.full(X.shape, dmeanall / 12.0))
    w.save()


def softmax_rows(Z):
    e = np.exp(Z - Z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def softmax_ce(Z, y):
    m = Z.shape[0]
    mx = Z.max(axis=1, keepdims=True)
    lse = (mx + np.log(np.exp(Z - mx).sum(axis=1, keepdims=True)))[:, 0]
    rows = lse - Z[np.arange(m), y]
    return rows.mean(), rows


def gen_04_03_fused_losses():
    r = rng(4033)
    Z = np.zeros((6, 3))
    Z[0] = [1000, 0, -1000]
    Z[1] = [1000, 0, -1000]
    Z[2] = [0, 0, 0]
    Z[3:] = q(r.normal(size=(3, 3)) * 2)
    y = np.array([0, 1, 2, 1, 0, 2])
    loss, rows = softmax_ce(Z, y)
    P = softmax_rows(Z)
    Y = np.zeros_like(Z)
    Y[np.arange(6), y] = 1
    dZ = (P - Y) / 6
    # checks
    assert_close(rows[2], math.log(3), "CE zero logits = ln C")
    assert_close(rows[1], 1000.0, "CE 1000", tol=1e-12)
    # independent: naive formula on the non-extreme rows
    for i in range(2, 6):
        naive = -math.log(math.exp(Z[i, y[i]]) / sum(math.exp(t) for t in Z[i]))
        assert_close(rows[i], naive, "CE naive")
    inp = {"Z": Z.copy()}
    check_grads("04-03 softmax-CE", lambda: softmax_ce(inp["Z"], y)[0], inp, {"Z": dZ}, eps=1e-5)

    z = np.array([[1000.0], [-1000.0], [30.0], [-30.0], [0.0], [0.0], [0.0], [0.0]])
    z[6:, 0] = q(r.normal(size=2) * 2)
    yb = np.array([[0.0], [0.0], [1.0], [1.0], [1.0], [0.0], [1.0], [0.0]])
    lb_rows = bce_logits_elem(z, yb)
    lb = lb_rows.mean()
    dzb = (sigmoid(z) - yb) / z.shape[0]
    assert_close(lb_rows[0, 0], 1000.0, "BCE 1000")
    assert_close(lb_rows[4, 0], math.log(2), "BCE 0")
    for i in [2, 3, 4, 5, 6, 7]:
        p = 1 / (1 + math.exp(-z[i, 0]))
        naive = -(yb[i, 0] * math.log(p) + (1 - yb[i, 0]) * math.log(1 - p))
        assert_close(lb_rows[i, 0], naive, "BCE naive", tol=1e-9)
    inpb = {"z": z.copy()}
    check_grads("04-03 BCE", lambda: bce_logits_elem(inpb["z"], yb).mean(), inpb, {"z": dzb}, eps=1e-5)

    w = Writer("04-03_fused_losses_extreme_logits.txt", f"""
04-03 Step 7: fused, numerically stable losses (scalar mean over the batch), forward and gradient.
Part 1: softmax cross-entropy, logits in.Z [6,3] (rows 0,1 are {{1000, 0, -1000}}, row 2 is all zeros),
  integer labels in.y [6] (0-based). Per-row loss = logsumexp(Z_i) - Z_{{i,y_i}} (max-subtracted);
  out.ce_rows [6], out.ce_loss = mean over the 6 rows, out.softmax = row-wise softmax (forward-only op),
  grad.Z = (softmax(Z) - onehot(y)) / 6 = gradient of the scalar loss (seed 1).
  Expected: row 0 loss ~ 0 (label 0), row 1 loss = 1000 (label 1), row 2 loss = ln 3.
Part 2: BCE with logits, in.z [8,1], targets in.yb [8,1]. Per-element loss
  max(z,0) - z*y + log(1 + exp(-|z|)); out.bce_rows [8,1], out.bce_loss = mean,
  grad.z = (sigmoid(z) - y) / 8 (gradient of the scalar mean loss). Includes z = +-1000, +-30, 0.
Tolerance: {TOL_F32}. (Losses of size 1000 in float32 carry ~1e-4 absolute error; compare relatively.)
""")
    w.tensor("in.Z", Z)
    w.tensor("in.y", y)
    w.tensor("out.ce_rows", rows)
    w.param("out.ce_loss", loss)
    w.tensor("out.softmax", P)
    w.tensor("grad.Z", dZ)
    w.tensor("in.z", z)
    w.tensor("in.yb", yb)
    w.tensor("out.bce_rows", lb_rows)
    w.param("out.bce_loss", lb)
    w.tensor("grad.z", dzb)
    w.save()


def gen_04_03_composite():
    r = rng(4034)
    a = q(r.normal(size=(3, 4)))
    b = q(r.normal(size=(4,)))
    W = q(r.normal(size=(2, 4)) * 0.5)
    R = q(r.normal(size=(3, 2)))

    def forward(a, b, W):
        c = a * b + a
        d = c @ W.T
        J = np.sum(np.tanh(d) * R) + np.mean(a * c)
        return c, d, J

    c, d, J = forward(a, b, W)
    # manual reverse mode
    dd = (1 - np.tanh(d) ** 2) * R
    dc = dd @ W + a / a.size          # from tanh branch and from mean(a*c)
    dW = dd.T @ c
    da = dc * b + dc + c / a.size     # through c (twice: a*b and +a) and directly in mean(a*c)
    db = (dc * a).sum(axis=0)
    inp = {"a": a.copy(), "b": b.copy(), "W": W.copy()}
    check_grads("04-03 composite", lambda: forward(inp["a"], inp["b"], inp["W"])[2], inp,
                {"a": da, "b": db, "W": dW})
    w = Writer("04-03_composite_graph_reuse.txt", f"""
04-03 Steps 4-5: a small graph in which tensors are reused, so gradients must accumulate.
  c = a * b + a            a [3,4], b [4] broadcast over rows   (a used twice here)
  d = c W^T                W [2,4] -> d [3,2]
  J = sum(tanh(d) * R) + mean(a * c)     R [3,2] is a constant (no grad); mean over all 12 elements
                                          (a and c are both used a second time here)
Expected: out.c, out.d, out.J and grad.a, grad.b, grad.W = dJ/d(.) for the scalar J (seed 1).
Tolerance: {TOL_F32}.
""")
    w.tensor("in.a", a)
    w.tensor("in.b", b)
    w.tensor("in.W", W)
    w.tensor("in.R", R)
    w.tensor("out.c", c)
    w.tensor("out.d", d)
    w.param("out.J", J)
    w.tensor("grad.a", da)
    w.tensor("grad.b", db)
    w.tensor("grad.W", dW)
    w.save()


# =========================================================================== 05-01

def gen_05_01_l2_net():
    for seed in range(5010, 5100):
        r = rng(seed)
        X = q(r.normal(size=(5, 3)))
        y = r.integers(0, 2, size=(5, 1)).astype(float)
        W1 = q(r.normal(size=(4, 3)) * math.sqrt(2 / 3))
        b1 = q(r.normal(size=(4,)) * 0.1)
        W2 = q(r.normal(size=(1, 4)) * math.sqrt(2 / 4))
        b2 = q(r.normal(size=(1,)) * 0.1)
        Z1 = X @ W1.T + b1
        if np.min(np.abs(Z1)) > 0.05 and 0 < y.sum() < 5:
            break
    lam, m = 0.7, 5

    def fwd(W1, b1, W2, b2):
        Z1 = X @ W1.T + b1
        A1 = np.maximum(Z1, 0)
        Z2 = A1 @ W2.T + b2
        Jd = bce_logits_elem(Z2, y).mean()
        pen = lam / (2 * m) * (np.sum(W1 ** 2) + np.sum(W2 ** 2))
        return Z1, A1, Z2, Jd, pen, Jd + pen

    Z1, A1, Z2, Jd, pen, J = fwd(W1, b1, W2, b2)
    dZ2 = (sigmoid(Z2) - y) / m
    dW2 = dZ2.T @ A1 + lam / m * W2
    db2 = dZ2.sum(axis=0)
    dA1 = dZ2 @ W2
    dZ1 = dA1 * (Z1 > 0)
    dW1 = dZ1.T @ X + lam / m * W1
    db1 = dZ1.sum(axis=0)
    inp = {"W1": W1.copy(), "b1": b1.copy(), "W2": W2.copy(), "b2": b2.copy()}
    check_grads("05-01 L2 net", lambda: fwd(inp["W1"], inp["b1"], inp["W2"], inp["b2"])[5], inp,
                {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2})
    w = Writer("05-01_l2_regularized_net.txt", f"""
05-01 Step 9 (L2 penalty, gradcheck of the regularized loss). Tiny 2-layer net, batch m = 5, rows = examples.
  Z1 = X W1^T + b1        X [5,3], W1 [4,3], b1 [4]
  A1 = relu(Z1)           (all |Z1| > 0.05, no kinks)
  Z2 = A1 W2^T + b2       W2 [1,4], b2 [1]  -> logits [5,1]
  J_data  = mean over the 5 examples of BCE-with-logits(Z2, y)
  penalty = lambda/(2m) * (sum W1^2 + sum W2^2)        biases are NOT regularized, m = 5
  J = J_data + penalty
Expected: out.Z1, out.A1, out.Z2, out.J_data, out.penalty, out.J and gradients of the scalar J:
  grad.W1, grad.b1, grad.W2, grad.b2 (dW includes + lambda/m * W).
Tolerance: {TOL_F32}.
""")
    w.tensor("in.X", X)
    w.tensor("in.y", y)
    w.tensor("in.W1", W1)
    w.tensor("in.b1", b1)
    w.tensor("in.W2", W2)
    w.tensor("in.b2", b2)
    w.param("in.lambda", lam)
    w.tensor("out.Z1", Z1)
    w.tensor("out.A1", A1)
    w.tensor("out.Z2", Z2)
    w.param("out.J_data", Jd)
    w.param("out.penalty", pen)
    w.param("out.J", J)
    w.tensor("grad.W1", dW1)
    w.tensor("grad.b1", db1)
    w.tensor("grad.W2", dW2)
    w.tensor("grad.b2", db2)
    w.save()


def gen_05_01_dropout():
    r = rng(5011)
    A = q(r.normal(size=(4, 5)))
    p = 0.3
    D = (r.random(size=(4, 5)) >= p).astype(float)
    dout = q(r.normal(size=(4, 5)))
    out = A * D / (1 - p)
    dA = dout * D / (1 - p)
    inp = {"A": A.copy()}
    check_grads("05-01 dropout", lambda: np.sum(inp["A"] * D / (1 - p) * dout), inp, {"A": dA})
    assert_close(out[D == 0], np.zeros(int((D == 0).sum())), "dropped are zero")
    w = Writer("05-01_dropout_given_mask.txt", f"""
05-01 Step 10: inverted dropout in training mode with a GIVEN mask (so no RNG is involved).
  p = in.p = DROP probability (keep probability k = 1 - p = 0.7).
  in.mask [4,5]: 1 = keep, 0 = drop (this is D in the guide).
  Training forward: out = A * mask / (1 - p). Backward: grad.A = in.dout * mask / (1 - p).
  Eval mode: output == input (no mask, no scaling) - not stored here.
Tolerance: {TOL_F32}.
""")
    w.param("in.p", p)
    w.tensor("in.A", A)
    w.tensor("in.mask", D)
    w.tensor("in.dout", dout)
    w.tensor("out.train", out)
    w.tensor("grad.A", dA)
    w.save()


def gen_05_01_init():
    shapes = [("linear_512x1024", (512, 1024)), ("linear_10x784", (10, 784)),
              ("conv_16x6x5x5", (16, 6, 5, 5)), ("conv_6x1x5x5", (6, 1, 5, 5))]
    w = Writer("05-01_init_fan_std.txt", """
05-01 Step 4: fan computation and initialization scales (no randomness: check your formulas).
Weight shapes: Linear [out, in]; Conv [C_out, C_in, kH, kW] (07-01).
  fan_in  = in            (Linear) | C_in * kH * kW   (Conv)
  fan_out = out           (Linear) | C_out * kH * kW  (Conv; PyTorch's convention - the guide only fixes fan_in)
  he_std            = sqrt(2 / fan_in)                 (he_normal_)
  xavier_std        = sqrt(2 / (fan_in + fan_out))     (xavier_normal_, Glorot)
  xavier_uniform_a  = sqrt(6 / (fan_in + fan_out))     (uniform on [-a, a])
  lecun_std         = sqrt(1 / fan_in)                 (the course's "Xavier" for tanh, Background (1))
For each shape NAME: in.shape.NAME (tensor of dims), out.NAME.fan_in, .fan_out, .he_std, .xavier_std,
.xavier_uniform_a, .lecun_std. A sample of a [512,1024] weight should match its std within a few percent.
Tolerance: 1e-12 relative (these are pure formulas).
""")
    r = rng(5012)
    for name, shp in shapes:
        rf = int(np.prod(shp[2:])) if len(shp) > 2 else 1
        fi, fo = shp[1] * rf, shp[0] * rf
        he = math.sqrt(2 / fi)
        xa = math.sqrt(2 / (fi + fo))
        xu = math.sqrt(6 / (fi + fo))
        le = math.sqrt(1 / fi)
        if name == "linear_512x1024":
            s = r.normal(size=shp) * he
            if abs(s.std() / he - 1) > 0.01:
                fail("init sample std")
            s = r.uniform(-xu, xu, size=shp)
            if abs(s.std() / xa - 1) > 0.01:
                fail("xavier uniform std")
        w.tensor("in.shape." + name, np.array(shp))
        w.param(f"out.{name}.fan_in", fi)
        w.param(f"out.{name}.fan_out", fo)
        w.param(f"out.{name}.he_std", he)
        w.param(f"out.{name}.xavier_std", xa)
        w.param(f"out.{name}.xavier_uniform_a", xu)
        w.param(f"out.{name}.lecun_std", le)
    w.save()


# =========================================================================== 05-02

def run_optimizer(kind, W0, grads, lr, b1=0.9, b2=0.999, eps=1e-8, wd=0.0, decoupled=False):
    W = W0.copy()
    v = np.zeros_like(W)
    s = np.zeros_like(W)
    traj = []
    for t, g in enumerate(grads, start=1):
        g = g.copy()
        if wd and not decoupled:
            g = g + wd * W
        if kind == "sgd":
            W = W - lr * g
        elif kind == "momentum":
            v = b1 * v + (1 - b1) * g
            W = W - lr * v
        elif kind == "rmsprop":
            s = b2 * s + (1 - b2) * g * g
            W = W - lr * g / (np.sqrt(s) + eps)
        elif kind == "adam":
            v = b1 * v + (1 - b1) * g
            s = b2 * s + (1 - b2) * g * g
            vh = v / (1 - b1 ** t)
            sh = s / (1 - b2 ** t)
            step = lr * vh / (np.sqrt(sh) + eps)
            if wd and decoupled:
                step = step + lr * wd * W
            W = W - step
        traj.append(W.copy())
    return np.array(traj)


def unrolled_check(kind, W0, grads, lr, b1=0.9, b2=0.999, eps=1e-8):
    """Second implementation (no weight decay): closed-form EWMA sums."""
    T = len(grads)
    W = W0.copy()
    out = []
    for t in range(1, T + 1):
        gs = grads[:t]
        wv = np.array([(1 - b1) * b1 ** (t - k) for k in range(1, t + 1)])
        ws = np.array([(1 - b2) * b2 ** (t - k) for k in range(1, t + 1)])
        v = np.tensordot(wv, gs, axes=1)
        s = np.tensordot(ws, gs ** 2, axes=1)
        g = gs[-1]
        if kind == "sgd":
            W = W - lr * g
        elif kind == "momentum":
            W = W - lr * v
        elif kind == "rmsprop":
            W = W - lr * g / (np.sqrt(s) + eps)
        elif kind == "adam":
            W = W - lr * (v / wv.sum()) / (np.sqrt(s / ws.sum()) + eps)
        out.append(W.copy())
    return np.array(out)


def gen_05_02_optimizers():
    r = rng(5020)
    W0 = q(r.normal(size=(2, 3)))
    grads = q(r.normal(size=(5, 2, 3)))
    grads[0, 0, 1] = 0.0           # zero gradient on step 1 for one entry
    grads[:, 1, 2] = q(np.array([1e-6, -2e-6, 1.5e-6, 1e-6, -1e-6]), scale=2.0 ** 40)  # tiny: eps matters
    settings = [
        ("sgd", dict(lr=0.1)),
        ("momentum", dict(lr=0.1, b1=0.9)),
        ("rmsprop", dict(lr=0.01, b2=0.999)),
        ("adam", dict(lr=0.01, b1=0.9, b2=0.999)),
        ("adam_l2", dict(lr=0.01, b1=0.9, b2=0.999, wd=0.1, decoupled=False)),
        ("adamw", dict(lr=0.01, b1=0.9, b2=0.999, wd=0.1, decoupled=True)),
    ]
    trajs = {}
    for name, kw in settings:
        kind = "adam" if name.startswith("adam") else name
        trajs[name] = run_optimizer(kind, W0, grads, **kw)
        if name in ("sgd", "momentum", "rmsprop", "adam"):
            kw2 = {k: v for k, v in kw.items() if k in ("lr", "b1", "b2")}
            assert_close(trajs[name], unrolled_check(kind, W0, grads, **kw2), "opt unrolled " + name)
    # Adam first step ~ lr * sign(g)
    step1 = W0 - trajs["adam"][0]
    nz = grads[0] != 0
    if not np.all(np.abs(np.abs(step1[nz]) - 0.01) < 0.01 * 0.011):
        fail("adam first step size")

    # scalar case from the guide: g = 1, 2, -1
    gs = np.array([1.0, 2.0, -1.0]).reshape(3, 1)
    w0s = np.array([1.0])
    strajs = {}
    for name, kw in settings[:4]:
        strajs[name] = run_optimizer(name, w0s, gs, **kw)[:, 0]
        assert_close(strajs[name], unrolled_check(name, w0s, gs, **{k: v for k, v in kw.items()})[:, 0],
                     "scalar unrolled " + name)

    w = Writer("05-02_optimizer_steps.txt", f"""
05-02 Steps 2-3: SGD, Momentum, RMSprop, Adam, Adam + L2-in-gradient, AdamW (decoupled), course forms.
Parameter W0 [2,3]; a FIXED sequence of 5 gradients in.grads [5,2,3] (step t uses in.grads[t-1];
they do not depend on W). Step counter t starts at 1. State v = s = 0 initially.
  sgd:      W <- W - lr*g                                             (lr = 0.1)
  momentum: v <- b1 v + (1-b1) g;  W <- W - lr*v                       (lr = 0.1, b1 = 0.9; NOT PyTorch's v <- b1 v + g)
  rmsprop:  s <- b2 s + (1-b2) g^2;  W <- W - lr*g/(sqrt(s) + eps)     (lr = 0.01, b2 = 0.999, eps = 1e-8, no bias correction)
  adam:     v, s as above; vh = v/(1-b1^t), sh = s/(1-b2^t); W <- W - lr*vh/(sqrt(sh) + eps)
            (lr = 0.01, b1 = 0.9, b2 = 0.999, eps = 1e-8)
  adam_l2:  adam with g <- g + wd*W (W before the step) fed into v and s   (wd = 0.1)
  adamw:    adam on the raw g, plus W <- W - lr*wd*W (W before the step)   (wd = 0.1)
out.traj.NAME [5,2,3] = W after steps 1..5.
Edge entries: grads[0][0][1] = 0 (Adam/RMSprop must not divide 0/0), and entry [1][2] has gradients of size ~1e-6
(there eps = 1e-8 visibly shrinks Adam's first step to ~0.99*lr). Adam's first step on any entry with g != 0 is
~lr * sign(g).
Scalar case from Step 3: w0 = 1, gradients 1, 2, -1; out.scalar.NAME [3] = w after each step (same hyperparameters).
Tolerance: float32: 1e-5 absolute on W (values are O(1)); double: 1e-12.
""")
    w.tensor("in.W0", W0)
    w.tensor("in.grads", grads)
    for name, kw in settings:
        for k, v in kw.items():
            if k != "decoupled":
                w.param(f"in.{name}.{k}", v)
    w.param("in.eps", 1e-8)
    for name, _ in settings:
        w.tensor("out.traj." + name, trajs[name])
    w.param("in.scalar.w0", 1.0)
    w.tensor("in.scalar.grads", gs[:, 0])
    for name, _ in settings[:4]:
        w.tensor("out.scalar." + name, strajs[name])
    w.save()


def gen_05_02_ewma():
    r = rng(5021)
    theta = q(10 + 8 * np.sin(2 * np.pi * np.arange(1, 13) / 365 * 30) + r.normal(size=12) * 3, scale=16)
    w = Writer("05-02_ewma_bias_correction.txt", f"""
05-02 Step 1: exponentially weighted averages of a 12-value series in.theta (t = 1..12).
  v_0 = 0;  v_t = beta v_(t-1) + (1 - beta) theta_t        -> out.v.BETA [12]
  bias-corrected: v_t / (1 - beta^t)                        -> out.vhat.BETA [12]
for beta in {{0.5, 0.9, 0.98}}. The corrected curve starts on the data (vhat_1 = theta_1).
Tolerance: {TOL_F32}.
""")
    w.tensor("in.theta", theta)
    for beta in [0.5, 0.9, 0.98]:
        v, vs = 0.0, []
        for t in range(12):
            v = beta * v + (1 - beta) * theta[t]
            vs.append(v)
        vs = np.array(vs)
        vh = vs / (1 - beta ** np.arange(1, 13))
        # unrolled check
        for t in range(1, 13):
            wts = np.array([(1 - beta) * beta ** (t - k) for k in range(1, t + 1)])
            assert_close(vs[t - 1], wts @ theta[:t], "ewma unrolled")
            assert_close(wts.sum(), 1 - beta ** t, "ewma weight sum")
        assert_close(vh[0], theta[0], "vhat1")
        w.tensor(f"out.v.{beta:g}", vs)
        w.tensor(f"out.vhat.{beta:g}", vh)
    w.save()


def gen_05_02_schedules():
    a0, decay, gamma, k, interval = 0.2, 0.5, 0.95, 1.0, 3
    e = np.arange(10)
    inv = a0 / (1 + decay * e)
    exp = gamma ** e * a0
    isq = k / np.sqrt(e + 1) * a0
    step = a0 / (1 + decay * np.floor(e / interval))
    halve = a0 * 0.5 ** np.floor(e / interval)
    for i in e:
        assert_close(step[i], a0 / (1 + decay * (i // interval)), "step")
    w = Writer("05-02_lr_schedules.txt", """
05-02 Step 5: learning-rate schedules, epoch e = 0..9 (epoch counter starts at 0).
  out.inverse_time = a0 / (1 + decay*e)
  out.exponential  = gamma^e * a0
  out.inverse_sqrt = k / sqrt(e + 1) * a0
  out.step         = a0 / (1 + decay*floor(e / interval))     ("fixed interval scheduling")
  out.halve        = a0 * 0.5^floor(e / interval)             ("halve every N epochs", N = interval)
with a0 = 0.2, decay = 0.5, gamma = 0.95, k = 1, interval = 3.
Tolerance: 1e-12 relative (double) / 1e-6 (float).
""")
    w.param("in.a0", a0)
    w.param("in.decay", decay)
    w.param("in.gamma", gamma)
    w.param("in.k", k)
    w.param("in.interval", interval)
    w.tensor("in.epoch", e)
    w.tensor("out.inverse_time", inv)
    w.tensor("out.exponential", exp)
    w.tensor("out.inverse_sqrt", isq)
    w.tensor("out.step", step)
    w.tensor("out.halve", halve)
    w.save()


def gen_05_02_clip():
    r = rng(5022)
    g1 = q(r.normal(size=(2, 3)) * 2)
    g2 = q(r.normal(size=(4,)) * 2)
    g3 = q(r.normal(size=(3, 1)) * 2)
    gs = [g1, g2, g3]
    total = math.sqrt(sum(float(np.sum(g * g)) for g in gs))
    c = 1.0
    if total <= c:
        fail("clip test needs norm > c")
    clipped = [g * (c / total) for g in gs]
    after = math.sqrt(sum(float(np.sum(g * g)) for g in clipped))
    assert_close(after, c, "clip norm")
    flat0 = np.concatenate([g.ravel() for g in gs])
    flat1 = np.concatenate([g.ravel() for g in clipped])
    assert_close(flat0 @ flat1 / (np.linalg.norm(flat0) * np.linalg.norm(flat1)), 1.0, "cos")
    c2 = 10.0
    if total >= c2:
        fail("second clip case must be below threshold")
    w = Writer("05-02_clip_grad_norm.txt", """
05-02 Step 5: clip_grad_norm over three parameter gradients g1 [2,3], g2 [4], g3 [3,1].
  total = sqrt(sum over all params of ||g_p||^2)  (returned value = the norm BEFORE clipping)
  if total > max_norm: every g_p <- g_p * max_norm / total   (no +1e-6 in the denominator)
Case 1: in.max_norm = 1 -> out.g1, out.g2, out.g3 (clipped; global norm becomes exactly 1, direction unchanged).
Case 2: in.max_norm2 = 10 > total -> gradients unchanged (out.case2_unchanged = 1 means "compare to inputs").
Tolerance: 1e-6 relative (float) / 1e-12 (double).
""")
    w.tensor("in.g1", g1)
    w.tensor("in.g2", g2)
    w.tensor("in.g3", g3)
    w.param("in.max_norm", c)
    w.param("out.total_norm", total)
    w.tensor("out.g1", clipped[0])
    w.tensor("out.g2", clipped[1])
    w.tensor("out.g3", clipped[2])
    w.param("in.max_norm2", c2)
    w.param("out.case2_unchanged", 1)
    w.save()


# =========================================================================== 05-03

def gen_05_03_batchnorm1d():
    r = rng(5030)
    m, n = 6, 4
    Z = q(r.normal(size=(m, n)) * np.array([1.0, 2.0, 0.5, 0.25]) + np.array([0.0, -1.0, 3.0, 50.0]))
    gamma = q(1 + 0.3 * r.normal(size=n))
    beta = q(0.5 * r.normal(size=n))
    dout = q(r.normal(size=(m, n)))
    rm0 = q(r.normal(size=n))
    rv0 = q(1 + 0.5 * r.random(size=n))
    Zeval = q(r.normal(size=(3, n)) + np.array([0.0, -1.0, 3.0, 50.0]))
    eps, mom = 1e-5, 0.9
    out, zhat, mu, var, inv = bn_forward(Z, gamma, beta, eps)
    dZ, dg, db = bn_backward(dout, zhat, gamma, inv)
    # independent forward
    assert_close(var, np.var(Z, axis=0), "np.var biased")
    assert_close(out, gamma * (Z - Z.mean(0)) / np.sqrt(np.var(Z, 0) + eps) + beta, "bn fwd")
    assert_close(dZ.sum(axis=0), np.zeros(n), "sum dZ = 0", tol=1e-12)
    # with eps > 0 the second sanity sum is not exactly 0: sum_i dZ_i zhat_i = inv * sum(dzhat*zhat) * eps/(var+eps)
    assert_close((dZ * zhat).sum(axis=0), inv * (dout * gamma * zhat).sum(axis=0) * eps / (var + eps),
                 "sum dZ zhat closed form", tol=1e-10)
    inp = {"Z": Z.copy(), "gamma": gamma.copy(), "beta": beta.copy()}
    check_grads("05-03 BN1d", lambda: np.sum(bn_forward(inp["Z"], inp["gamma"], inp["beta"], eps)[0] * dout),
                inp, {"Z": dZ, "gamma": dg, "beta": db})
    rm1 = mom * rm0 + (1 - mom) * mu
    rv1 = mom * rv0 + (1 - mom) * var
    ev = gamma * (Zeval - rm0) / np.sqrt(rv0 + eps) + beta
    w = Writer("05-03_batchnorm1d.txt", f"""
05-03 Steps 2-3: BatchNorm1d (fused op) training-mode forward + backward, running-stat update, eval forward.
Input Z [6,4] (rows = examples, per-feature statistics over the 6 rows; feature 3 has mean ~50 and std 0.25).
  mu = mean over rows, var = (1/m) sum (Z - mu)^2 (BIASED), eps = 1e-5
  zhat = (Z - mu)/sqrt(var + eps);  out = gamma*zhat + beta
Backward with upstream in.dout [6,4]: grad.Z, grad.gamma = sum(dout*zhat), grad.beta = sum(dout).
  (Sanity: column sums of grad.Z are 0. Column sums of grad.Z*zhat are 0 only up to eps: exactly they equal
   inv_std * sum(gamma*dout*zhat) * eps/(var + eps), which is ~1e-2 for feature 3 here because its var is small.)
Running stats (momentum convention r <- 0.9 r + 0.1 batch_stat, batch var is the BIASED one):
  from in.running_mean / in.running_var -> out.running_mean / out.running_var after this one training forward.
Eval mode on in.Z_eval [3,4] uses in.running_mean / in.running_var (the values BEFORE the update):
  out.eval = gamma*(Z_eval - running_mean)/sqrt(running_var + eps) + beta.
Tolerance: {TOL_F32}  (float32 zhat of feature 3 loses ~3 digits if you compute var as E[z^2]-E[z]^2: don't).
""")
    w.tensor("in.Z", Z)
    w.tensor("in.gamma", gamma)
    w.tensor("in.beta", beta)
    w.param("in.eps", eps)
    w.param("in.momentum", mom)
    w.tensor("in.dout", dout)
    w.tensor("out.mean", mu)
    w.tensor("out.var", var)
    w.tensor("out.zhat", zhat)
    w.tensor("out.train", out)
    w.tensor("grad.Z", dZ)
    w.tensor("grad.gamma", dg)
    w.tensor("grad.beta", db)
    w.tensor("in.running_mean", rm0)
    w.tensor("in.running_var", rv0)
    w.tensor("out.running_mean", rm1)
    w.tensor("out.running_var", rv1)
    w.tensor("in.Z_eval", Zeval)
    w.tensor("out.eval", ev)
    w.save()


# =========================================================================== 06-03

def masked_bce(z, y, M):
    K = M.sum()
    if K == 0:
        return 0.0, np.zeros_like(z)
    L = (M * bce_logits_elem(z, y)).sum() / K
    return L, M * (sigmoid(z) - y) / K


def gen_06_03_masked_bce():
    r = rng(6030)
    z = q(r.normal(size=(3, 4)) * 2)
    z[0, 1] = 30.0
    z[1, 3] = -30.0
    z[2, 0] = 30.0
    y = r.integers(0, 2, size=(3, 4)).astype(float)
    y[0, 1] = 0.0   # confident wrong at +30
    y[1, 3] = 1.0   # confident wrong at -30
    y[2, 0] = 1.0   # confident right
    M = np.ones((3, 4))
    M[0, 2] = 0
    M[1, 0] = 0
    M[2, 3] = 0
    y[M == 0] = q(np.array([0.37, 0.81, 0.12]))  # arbitrary targets where masked: must be ignored
    L, dz = masked_bce(z, y, M)
    inp = {"z": z.copy()}
    check_grads("06-03 masked BCE", lambda: masked_bce(inp["z"], y, M)[0], inp, {"z": dz}, eps=1e-5)
    if np.any(dz[M == 0] != 0):
        fail("masked entries must have zero grad")
    # all-ones mask == plain mean BCE
    y01 = np.where(M == 0, 1.0, y)
    L1, _ = masked_bce(z, y01, np.ones_like(M))
    assert_close(L1, bce_logits_elem(z, y01).mean(), "all ones mask")
    # changing a masked target changes nothing
    y2 = y.copy()
    y2[M == 0] = 1.0 - y2[M == 0]
    assert_close(masked_bce(z, y2, M)[0], L, "masked target ignored")
    w = Writer("06-03_masked_bce.txt", f"""
06-03 Step 6: bce_with_logits_masked(logits, targets, mask). 3 examples x 4 tasks.
  per entry  L_ij = max(z,0) - z*y + log(1 + exp(-|z|))   (stable form; includes logits +-30)
  J = sum_ij M_ij L_ij / K,  K = sum_ij M_ij   (normalized by the number of UNMASKED entries, here K = 9)
  grad.z = M * (sigmoid(z) - y) / K   (gradient of the scalar J)
in.mask: 1 = label known, 0 = unknown. Masked targets hold arbitrary values (0.37 ...) that must not matter;
their gradient is exactly 0.
Extra cases: out.loss_all_ones = J with an all-ones mask and in.y_all_ones (= mean over all 12 entries);
all-zeros mask: J = 0 and gradient all 0 (guard the division by K = 0) -> out.loss_all_zeros = 0.
Tolerance: {TOL_F32}.
""")
    w.tensor("in.z", z)
    w.tensor("in.y", y)
    w.tensor("in.mask", M)
    w.param("out.K", M.sum())
    w.param("out.loss", L)
    w.tensor("grad.z", dz)
    w.tensor("in.y_all_ones", y01)
    w.param("out.loss_all_ones", L1)
    w.param("out.loss_all_zeros", 0.0)
    w.save()


def generate():
    gen_04_03_scalar_value()
    gen_04_03_linear_broadcast()
    gen_04_03_reductions()
    gen_04_03_fused_losses()
    gen_04_03_composite()
    gen_05_01_l2_net()
    gen_05_01_dropout()
    gen_05_01_init()
    gen_05_02_optimizers()
    gen_05_02_ewma()
    gen_05_02_schedules()
    gen_05_02_clip()
    gen_05_03_batchnorm1d()
    gen_06_03_masked_bce()
