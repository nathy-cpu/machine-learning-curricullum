"""08-01 answer keys: vanilla RNN BPTT, GRU step, LSTM step, bigram NLL, temperature, clipping."""
import math

import numpy as np

from gen_seq_common import (CheckFile, check_grads, log_softmax, require, rel_err, sigmoid,
                            softmax)


# ---------------------------------------------------------------------------------------------
# Vanilla RNN + BPTT
# ---------------------------------------------------------------------------------------------
def rnn_forward(p, xs_ids, ys_ids):
    """Row-major, B = 1. a_t = tanh(x_t W_ax^T + a_{t-1} W_aa^T + b_a); logits = a_t W_ya^T + b_y."""
    V = p["W_ax"].shape[1]
    a = p["a0"]
    A, Z, LOG, YH, L = [], [], [], [], []
    for t, (xi, yi) in enumerate(zip(xs_ids, ys_ids)):
        x = np.zeros((1, V))
        x[0, xi] = 1.0
        z = x @ p["W_ax"].T + a @ p["W_aa"].T + p["b_a"]
        a = np.tanh(z)
        logits = a @ p["W_ya"].T + p["b_y"]
        lsm = log_softmax(logits)
        A.append(a)
        Z.append(z)
        LOG.append(logits)
        YH.append(np.exp(lsm))
        L.append(-lsm[0, yi])
    return np.array(A), np.array(LOG), np.array(YH), np.array(L)


def rnn_bptt(p, xs_ids, ys_ids):
    V = p["W_ax"].shape[1]
    A, LOG, YH, L = rnn_forward(p, xs_ids, ys_ids)
    g = {k: np.zeros_like(v) for k, v in p.items()}
    da_next = np.zeros_like(p["a0"])
    da_total = np.zeros_like(A)
    T = len(xs_ids)
    for t in reversed(range(T)):
        dy = YH[t].copy()
        dy[0, ys_ids[t]] -= 1.0
        a_t = A[t]
        a_prev = A[t - 1] if t > 0 else p["a0"]
        x = np.zeros((1, V))
        x[0, xs_ids[t]] = 1.0
        g["W_ya"] += dy.T @ a_t
        g["b_y"] += dy[0]
        da = dy @ p["W_ya"] + da_next
        da_total[t] = da
        dz = (1 - a_t * a_t) * da
        g["W_ax"] += dz.T @ x
        g["W_aa"] += dz.T @ a_prev
        g["b_a"] += dz[0]
        da_next = dz @ p["W_aa"]
    g["a0"] = da_next
    return A, LOG, YH, L, g, da_total


def gen_rnn_bptt():
    rng = np.random.default_rng(80101)
    V, H, T = 5, 3, 4
    p = {
        "W_aa": rng.normal(0, 0.6, (H, H)),
        "W_ax": rng.normal(0, 0.6, (H, V)),
        "b_a": rng.normal(0, 0.2, (H,)),
        "W_ya": rng.normal(0, 0.6, (V, H)),
        "b_y": rng.normal(0, 0.2, (V,)),
        "a0": rng.normal(0, 0.5, (1, H)),
    }
    xs = [0, 3, 1, 3]
    ys = [3, 1, 3, 0]
    A, LOG, YH, L, g, da_total = rnn_bptt(p, xs, ys)

    def f():
        return rnn_forward(p, xs, ys)[3].sum()

    check_grads(f, p, g, "08-01 rnn bptt")
    # independent check of grad.a: perturb a_t's pre-activation path is awkward; check total
    # derivative w.r.t. a_t by finite differences on a forward that injects a delta into a_t.
    for t in range(T):
        def f_inject(delta, t=t):
            a = p["a0"]
            tot = 0.0
            for s in range(T):
                x = np.zeros((1, V))
                x[0, xs[s]] = 1.0
                a = np.tanh(x @ p["W_ax"].T + a @ p["W_aa"].T + p["b_a"])
                if s == t:
                    a = a + delta
                tot += -log_softmax(a @ p["W_ya"].T + p["b_y"])[0, ys[s]]
            return tot
        d = np.zeros((1, H))
        num = np.zeros((1, H))
        for j in range(H):
            d[0, j] = 1e-6
            fp = f_inject(d)
            d[0, j] = -1e-6
            fm = f_inject(d)
            d[0, j] = 0
            num[0, j] = (fp - fm) / 2e-6
        require(rel_err(num, da_total[t]) < 1e-6, "rnn grad.a check failed")

    cf = CheckFile("08-01_rnn_bptt.txt")
    cf.comment(
        "08-01 Step 4-5 (vanilla RNN forward + BPTT by hand). One sequence (B = 1), T = 4, vocab V = 5, n_a = 3.",
        "Row-major layout: a_t, x_t are 1 x n rows. Weights stored n_out x n_in (docs/CONVENTIONS.md):",
        "  a_t = tanh(x_t W_ax^T + a_{t-1} W_aa^T + b_a)      W_aa [n_a,n_a], W_ax [n_a,V], b_a [n_a]",
        "  logits_t = a_t W_ya^T + b_y, yhat_t = softmax(logits_t)   W_ya [V,n_a], b_y [V]",
        "x_t is the one-hot vector of in.x_ids[t]; targets in.y_ids[t]. a0 is NOT zero here (as with a carried",
        "state in truncated BPTT), so grad.a0 is non-trivial; with a0 = 0 the other values would differ.",
        "Loss L = SUM over t of L_t, L_t = -log yhat_t[y_t] (the guide's derivation; not the mean).",
        "If you use the mean over T instead, divide every grad.* by T (= 4) and out.loss_sum by 4.",
        "Fused form: W_a = [W_aa | W_ax] acting on [a_{t-1}; x_t] gives grad.W_a = [grad.W_aa | grad.W_ax].",
        "Sequence tensors are [T, B, n] with B = 1. grad.a[t] = dL/da_t in total (own step + all future steps),",
        "i.e. the guide's da^<t> = W_ya^T dy^<t> + da_next.",
        "Tolerance: ~1e-10 relative in double, ~1e-5 in float.",
    )
    cf.tensor("in.x_ids", np.array(xs))
    cf.tensor("in.y_ids", np.array(ys))
    for k in ["W_aa", "W_ax", "b_a", "W_ya", "b_y"]:
        cf.tensor("in." + k, p[k])
    cf.tensor("in.a0", p["a0"])
    cf.tensor("out.a", A)
    cf.tensor("out.logits", LOG)
    cf.tensor("out.yhat", YH)
    cf.tensor("out.loss_t", L)
    cf.param("out.loss_sum", L.sum())
    for k in ["W_aa", "W_ax", "b_a", "W_ya", "b_y", "a0"]:
        cf.tensor("grad." + k, g[k])
    cf.tensor("grad.a", da_total)
    cf.save()


# ---------------------------------------------------------------------------------------------
# GRU (course form)
# ---------------------------------------------------------------------------------------------
def gru_forward(p, x, c_prev):
    cat = np.concatenate([c_prev, x], axis=1)
    gr = sigmoid(cat @ p["W_r"].T + p["b_r"])
    gu = sigmoid(cat @ p["W_u"].T + p["b_u"])
    cat2 = np.concatenate([gr * c_prev, x], axis=1)
    ct = np.tanh(cat2 @ p["W_c"].T + p["b_c"])
    c = gu * ct + (1 - gu) * c_prev
    return gr, gu, ct, c


def gru_backward(p, x, c_prev, dc):
    H = c_prev.shape[1]
    gr, gu, ct, c = gru_forward(p, x, c_prev)
    cat = np.concatenate([c_prev, x], axis=1)
    cat2 = np.concatenate([gr * c_prev, x], axis=1)
    g = {}
    dct = dc * gu
    dgu = dc * (ct - c_prev)
    dc_prev = dc * (1 - gu)
    dzc = dct * (1 - ct * ct)
    g["W_c"] = dzc.T @ cat2
    g["b_c"] = dzc.sum(0)
    dcat2 = dzc @ p["W_c"]
    dgr = dcat2[:, :H] * c_prev
    dc_prev += dcat2[:, :H] * gr
    dx = dcat2[:, H:].copy()
    dzu = dgu * gu * (1 - gu)
    dzr = dgr * gr * (1 - gr)
    g["W_u"] = dzu.T @ cat
    g["b_u"] = dzu.sum(0)
    g["W_r"] = dzr.T @ cat
    g["b_r"] = dzr.sum(0)
    dcat = dzu @ p["W_u"] + dzr @ p["W_r"]
    dc_prev += dcat[:, :H]
    dx += dcat[:, H:]
    g["c_prev"] = dc_prev
    g["x"] = dx
    return (gr, gu, ct, c), g


def gen_gru():
    rng = np.random.default_rng(80102)
    B, nx, H = 2, 3, 4
    p = {}
    for k in ["r", "u", "c"]:
        p["W_" + k] = rng.normal(0, 0.5, (H, H + nx))
        p["b_" + k] = rng.normal(0, 0.3, (H,))
    x = rng.normal(0, 1, (B, nx))
    c_prev = rng.normal(0, 0.6, (B, H))
    dc = rng.normal(0, 1, (B, H))
    (gr, gu, ct, c), g = gru_backward(p, x, c_prev, dc)
    allp = dict(p)
    allp["x"] = x
    allp["c_prev"] = c_prev

    def f():
        return float((gru_forward(p, x, c_prev)[3] * dc).sum())

    check_grads(f, allp, g, "08-01 gru")
    # independent forward: per-example loop with explicit column-vector (course) formulas
    for b in range(B):
        cp = c_prev[b][:, None]
        xb = x[b][:, None]
        r = sigmoid(p["W_r"] @ np.vstack([cp, xb]) + p["b_r"][:, None])
        u = sigmoid(p["W_u"] @ np.vstack([cp, xb]) + p["b_u"][:, None])
        cc = np.tanh(p["W_c"] @ np.vstack([r * cp, xb]) + p["b_c"][:, None])
        require(np.allclose((u * cc + (1 - u) * cp)[:, 0], c[b], atol=1e-14), "gru column form")

    cf = CheckFile("08-01_gru_step.txt")
    cf.comment(
        "08-01 Step 9 (GRUCell, course form): one forward step + backward for a given upstream gradient.",
        "B = 2, input size n_x = 3, hidden H = 4. Row-major batch-first; weights n_out x n_in, Z = A W^T + b.",
        "Concatenation order [state; input] (state first): columns 0..H-1 of each W act on the state, H..H+n_x-1 on x.",
        "  Gamma_r = sigmoid([c_prev, x] W_r^T + b_r)",
        "  Gamma_u = sigmoid([c_prev, x] W_u^T + b_u)",
        "  c_tilde = tanh([Gamma_r * c_prev, x] W_c^T + b_c)",
        "  c = Gamma_u * c_tilde + (1 - Gamma_u) * c_prev        (a = c)",
        "Not PyTorch's GRU (which swaps u and 1-u and applies r after the matmul).",
        "Backward: scalar L = sum(in.dc * c), so in.dc is dL/dc for this step. Gradients sum over the batch.",
        "If you fuse W_r and W_u into one [(H+n_x) x 2H] or [2H x (H+n_x)] weight, slice these blocks accordingly.",
        "Tolerance: ~1e-10 relative in double, ~1e-5 in float.",
    )
    cf.tensor("in.x", x)
    cf.tensor("in.c_prev", c_prev)
    for k in ["W_r", "b_r", "W_u", "b_u", "W_c", "b_c"]:
        cf.tensor("in." + k, p[k])
    cf.tensor("in.dc", dc)
    cf.tensor("out.gamma_r", gr)
    cf.tensor("out.gamma_u", gu)
    cf.tensor("out.c_tilde", ct)
    cf.tensor("out.c", c)
    for k in ["W_r", "b_r", "W_u", "b_u", "W_c", "b_c", "c_prev", "x"]:
        cf.tensor("grad." + k, g[k])
    cf.save()


# ---------------------------------------------------------------------------------------------
# LSTM (course form)
# ---------------------------------------------------------------------------------------------
def lstm_forward(p, x, a_prev, c_prev):
    cat = np.concatenate([a_prev, x], axis=1)
    ct = np.tanh(cat @ p["W_c"].T + p["b_c"])
    gu = sigmoid(cat @ p["W_u"].T + p["b_u"])
    gf = sigmoid(cat @ p["W_f"].T + p["b_f"])
    go = sigmoid(cat @ p["W_o"].T + p["b_o"])
    c = gu * ct + gf * c_prev
    a = go * np.tanh(c)
    return ct, gu, gf, go, c, a


def lstm_backward(p, x, a_prev, c_prev, da, dc_in):
    H = a_prev.shape[1]
    ct, gu, gf, go, c, a = lstm_forward(p, x, a_prev, c_prev)
    cat = np.concatenate([a_prev, x], axis=1)
    tc = np.tanh(c)
    dgo = da * tc
    dc = dc_in + da * go * (1 - tc * tc)
    dgu = dc * ct
    dct = dc * gu
    dgf = dc * c_prev
    g = {"c_prev": dc * gf}
    dz = {
        "c": dct * (1 - ct * ct),
        "u": dgu * gu * (1 - gu),
        "f": dgf * gf * (1 - gf),
        "o": dgo * go * (1 - go),
    }
    dcat = np.zeros_like(cat)
    for k, d in dz.items():
        g["W_" + k] = d.T @ cat
        g["b_" + k] = d.sum(0)
        dcat += d @ p["W_" + k]
    g["a_prev"] = dcat[:, :H]
    g["x"] = dcat[:, H:]
    return (ct, gu, gf, go, c, a), g


def gen_lstm():
    rng = np.random.default_rng(80103)
    B, nx, H = 2, 3, 4
    p = {}
    for k in ["c", "u", "f", "o"]:
        p["W_" + k] = rng.normal(0, 0.5, (H, H + nx))
        p["b_" + k] = rng.normal(0, 0.3, (H,))
    p["b_f"] += 1.0  # forget bias around 1, as the guide recommends
    x = rng.normal(0, 1, (B, nx))
    a_prev = rng.normal(0, 0.5, (B, H))
    c_prev = rng.normal(0, 0.8, (B, H))
    da = rng.normal(0, 1, (B, H))
    dc = rng.normal(0, 1, (B, H))
    (ct, gu, gf, go, c, a), g = lstm_backward(p, x, a_prev, c_prev, da, dc)
    allp = dict(p)
    allp.update({"x": x, "a_prev": a_prev, "c_prev": c_prev})

    def f():
        o = lstm_forward(p, x, a_prev, c_prev)
        return float((o[5] * da).sum() + (o[4] * dc).sum())

    check_grads(f, allp, g, "08-01 lstm")
    for b in range(B):
        v = np.concatenate([a_prev[b], x[b]])
        cc = np.tanh(p["W_c"] @ v + p["b_c"])
        u = sigmoid(p["W_u"] @ v + p["b_u"])
        ff = sigmoid(p["W_f"] @ v + p["b_f"])
        oo = sigmoid(p["W_o"] @ v + p["b_o"])
        cn = u * cc + ff * c_prev[b]
        require(np.allclose(oo * np.tanh(cn), a[b], atol=1e-14), "lstm column form")

    cf = CheckFile("08-01_lstm_step.txt")
    cf.comment(
        "08-01 Step 9 (LSTMCell, course form): one forward step + backward for given upstream da and dc.",
        "B = 2, input size n_x = 3, hidden H = 4. Row-major batch-first; weights n_out x n_in, Z = A W^T + b.",
        "Concatenation order [state; input]: columns 0..H-1 of each W act on a_prev, H..H+n_x-1 on x.",
        "Separate per-gate weights (gate order used in this file: c, u, f, o):",
        "  c_tilde = tanh([a_prev, x] W_c^T + b_c)",
        "  Gamma_u = sigmoid([a_prev, x] W_u^T + b_u)   (update / input gate)",
        "  Gamma_f = sigmoid([a_prev, x] W_f^T + b_f)   (forget gate; b_f is around 1 here)",
        "  Gamma_o = sigmoid([a_prev, x] W_o^T + b_o)   (output gate)",
        "  c = Gamma_u * c_tilde + Gamma_f * c_prev ;  a = Gamma_o * tanh(c)",
        "If you fuse the four gates into one weight, the order of the blocks is your choice; slice these in.",
        "Backward: scalar L = sum(in.da * a) + sum(in.dc * c). in.dc is the gradient arriving at c from the",
        "NEXT step (not including the path through a); your total dc = in.dc + in.da * Gamma_o * (1 - tanh(c)^2).",
        "Gradients sum over the batch.",
        "Tolerance: ~1e-10 relative in double, ~1e-5 in float.",
    )
    cf.tensor("in.x", x)
    cf.tensor("in.a_prev", a_prev)
    cf.tensor("in.c_prev", c_prev)
    for k in ["c", "u", "f", "o"]:
        cf.tensor("in.W_" + k, p["W_" + k])
        cf.tensor("in.b_" + k, p["b_" + k])
    cf.tensor("in.da", da)
    cf.tensor("in.dc", dc)
    cf.tensor("out.c_tilde", ct)
    cf.tensor("out.gamma_u", gu)
    cf.tensor("out.gamma_f", gf)
    cf.tensor("out.gamma_o", go)
    cf.tensor("out.c", c)
    cf.tensor("out.a", a)
    for k in ["c", "u", "f", "o"]:
        cf.tensor("grad.W_" + k, g["W_" + k])
        cf.tensor("grad.b_" + k, g["b_" + k])
    for k in ["a_prev", "c_prev", "x"]:
        cf.tensor("grad." + k, g[k])
    cf.save()


# ---------------------------------------------------------------------------------------------
# Bigram baseline
# ---------------------------------------------------------------------------------------------
def gen_bigram():
    chars = "." + "abcdefghijklmnopqrstuvwxyz"
    cid = {c: i for i, c in enumerate(chars)}
    train = ["emma", "olivia", "ava", "isabella", "sophia", "mia", "amelia", "ella"]
    dev = ["evelyn", "abigail", "liam"]
    N = np.zeros((27, 27), dtype=np.int64)
    for w in train:
        s = "." + w + "."
        for a, b in zip(s[:-1], s[1:]):
            N[cid[a], cid[b]] += 1

    def nll(words, k):
        with np.errstate(invalid="ignore", divide="ignore"):  # k = 0: unused empty rows are 0/0
            P = (N + k) / (N.sum(1, keepdims=True) + 27 * k)
        tot, cnt = 0.0, 0
        for w in words:
            s = "." + w + "."
            for a, b in zip(s[:-1], s[1:]):
                tot += -math.log(P[cid[a], cid[b]])
                cnt += 1
        return tot / cnt, cnt

    def nll_loop(words, k):
        # independent: recount from scratch with dicts
        cnt = {}
        for w in train:
            s = "." + w + "."
            for a, b in zip(s[:-1], s[1:]):
                cnt[(a, b)] = cnt.get((a, b), 0) + 1
        row = {a: sum(v for (x, _), v in cnt.items() if x == a) for a in chars}
        tot, n = 0.0, 0
        for w in words:
            s = "." + w + "."
            for a, b in zip(s[:-1], s[1:]):
                tot -= math.log((cnt.get((a, b), 0) + k) / (row[a] + 27 * k))
                n += 1
        return tot / n

    cf = CheckFile("08-01_bigram.txt")
    cf.comment(
        "08-01 Step 2 (bigram baseline with add-k smoothing) on a tiny hand-made corpus.",
        "Vocabulary: '.' + 'a'..'z' sorted, so id('.') = 0, id('a') = 1, ..., id('z') = 26 (V = 27, the full names",
        "vocabulary, even though most letters never occur in this corpus).",
        "Each name w becomes '.' + w + '.', and every adjacent pair is one transition (len(w) + 1 per name).",
        "N[i][j] counts transitions i -> j on the TRAIN names only.",
        "P_k[i][j] = (N[i][j] + k) / (sum_j N[i][j] + 27 k)   (rows with zero counts become uniform 1/27).",
        "NLL per character = (1 / #transitions) * sum over transitions of -ln P_k[prev][next]  (natural log, nats).",
        "train names: " + " ".join(train),
        "dev names:   " + " ".join(dev),
        "With k = 0, dev contains unseen pairs (infinite NLL), so only the train NLL is given for k = 0.",
        "Tolerance: 1e-12 relative (double).",
    )
    cf.text("in.train_names", " ".join(train))
    cf.text("in.dev_names", " ".join(dev))
    cf.tensor("out.N", N)
    nt = None
    for k, tag in [(0.0, "k0"), (0.01, "k0_01"), (0.1, "k0_1"), (1.0, "k1"), (10.0, "k10")]:
        v, nt = nll(train, k)
        require(abs(v - nll_loop(train, k)) < 1e-12, "bigram loop")
        cf.param("out.nll_train_" + tag, v)
        if k > 0:
            vd, nd = nll(dev, k)
            require(abs(vd - nll_loop(dev, k)) < 1e-12, "bigram loop dev")
            cf.param("out.nll_dev_" + tag, vd)
    cf.param("out.num_train_transitions", nt)
    cf.param("out.num_dev_transitions", nll(dev, 1.0)[1])
    P1 = (N + 1.0) / (N.sum(1, keepdims=True) + 27.0)
    cf.comment("Row of P_1 (k = 1) for the previous character '.', i.e. the first-letter distribution:")
    cf.tensor("out.P_k1_row_dot", P1[0])
    cf.comment("Row of P_1 for the previous character 'a':")
    cf.tensor("out.P_k1_row_a", P1[cid["a"]])
    cf.save()


# ---------------------------------------------------------------------------------------------
# Temperature softmax and gradient clipping
# ---------------------------------------------------------------------------------------------
def gen_sampling_clipping():
    rng = np.random.default_rng(80104)
    cf = CheckFile("08-01_sampling_clipping.txt")
    cf.comment(
        "08-01 Step 3 (temperature sampling) and Step 7 (clip-by-value, clip-by-global-norm).",
        "Temperature: p = softmax(z / tau), computed as exp((z - max z)/tau) / sum. tau = 0 means argmax.",
        "out.p_* are the probabilities your sampler should reproduce empirically (and exactly, if you expose",
        "the probability vector). Test 3 uses huge logits: without the max subtraction exp() overflows.",
        "Clip-by-value: g <- min(max(g, -c), c) elementwise, c = 5 (two gradient tensors g1 [2,3], g2 [4]).",
        "Clip-by-norm: global norm over ALL tensors, n = sqrt(sum g1^2 + sum g2^2); scale = min(1, c / n);",
        "  every tensor is multiplied by the same scale. (No epsilon in the denominator. If you use c/(n+1e-6),",
        "  expect differences ~1e-6 relative.) Case A: c = 1 (clipping active). Case B: c = 100 (no change).",
        "Tolerance: 1e-12 relative (double), 1e-6 (float).",
    )
    z = np.array([1.0, 2.0, 3.0])
    cf.tensor("in.logits_123", z)
    for tau, tag in [(1.0, "1"), (0.5, "0_5"), (2.0, "2"), (100.0, "100")]:
        p = softmax(z / tau)
        e = np.exp(z / tau)
        require(np.allclose(p, e / e.sum(), rtol=1e-14), "temp softmax")
        cf.tensor("out.p_123_tau" + tag, p)
    cf.param("out.argmax_123_tau0", 2)
    z2 = rng.normal(0, 1.5, 6)
    cf.tensor("in.logits_rand", z2)
    cf.tensor("out.p_rand_tau0_7", softmax(z2 / 0.7))
    cf.tensor("out.p_rand_tau1_3", softmax(z2 / 1.3))
    cf.param("out.argmax_rand_tau0", int(np.argmax(z2)))
    z3 = np.array([1000.0, 1001.0, 1002.5])
    cf.tensor("in.logits_huge", z3)
    p3 = softmax(z3 / 0.1)
    e3 = np.exp((z3 - 1002.5) / 0.1)
    require(np.allclose(p3, e3 / e3.sum(), rtol=1e-14), "temp huge")
    cf.tensor("out.p_huge_tau0_1", p3)
    cf.tensor("out.p_huge_tau1", softmax(z3))

    g1 = rng.normal(0, 4, (2, 3))
    g1[0, 1] = 7.5
    g1[1, 2] = -9.25
    g2 = rng.normal(0, 4, 4)
    g2[3] = 5.0
    cf.tensor("in.g1", g1)
    cf.tensor("in.g2", g2)
    cf.param("in.clip_value", 5.0)
    cf.tensor("out.g1_clip_value", np.clip(g1, -5, 5))
    cf.tensor("out.g2_clip_value", np.clip(g2, -5, 5))
    n = math.sqrt(float((g1 ** 2).sum() + (g2 ** 2).sum()))
    n2 = math.sqrt(sum(v * v for v in list(g1.ravel()) + list(g2.ravel())))
    require(abs(n - n2) < 1e-12, "norm")
    cf.param("out.global_norm", n)
    for c, tag in [(1.0, "A"), (100.0, "B")]:
        s = min(1.0, c / n)
        cf.param("in.max_norm_" + tag, c)
        cf.param("out.scale_" + tag, s)
        cf.tensor("out.g1_clip_norm_" + tag, g1 * s)
        cf.tensor("out.g2_clip_norm_" + tag, g2 * s)
        if c < n:
            require(abs(math.sqrt(((g1 * s) ** 2).sum() + ((g2 * s) ** 2).sum()) - c) < 1e-12, "clipped norm")
    cf.save()


def generate():
    gen_rnn_bptt()
    gen_gru()
    gen_lstm()
    gen_bigram()
    gen_sampling_clipping()
