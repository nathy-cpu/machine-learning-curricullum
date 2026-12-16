"""08-05 answer keys: SDPA fwd/bwd (causal + padding), MHA fwd/bwd, LayerNorm fwd/bwd,
sinusoidal positional encodings, one pre-LN (and post-LN) block, GPT parameter count."""
import math

import numpy as np

from gen_seq_common import CheckFile, check_grads, require, softmax

NEG = -1e9


# ---------------------------------------------------------------------------------------------
# building blocks with hand-written backward
# ---------------------------------------------------------------------------------------------
def sdpa_fwd(Q, K, V, M):
    dk = Q.shape[-1]
    S = Q @ np.swapaxes(K, -1, -2) / math.sqrt(dk)
    P = softmax(S + M, axis=-1)
    return P @ V, P, S


def sdpa_bwd(Q, K, V, P, dO):
    dk = Q.shape[-1]
    dV = np.swapaxes(P, -1, -2) @ dO
    dP = dO @ np.swapaxes(V, -1, -2)
    dS = P * (dP - (dP * P).sum(-1, keepdims=True))
    dQ = dS @ K / math.sqrt(dk)
    dK = np.swapaxes(dS, -1, -2) @ Q / math.sqrt(dk)
    return dQ, dK, dV


def mha_fwd(x, p, M, h):
    B, T, d = x.shape
    dk = d // h
    qkv = x @ p["W_qkv"].T + p["b_qkv"]
    split = [qkv[..., i * d:(i + 1) * d].reshape(B, T, h, dk).transpose(0, 2, 1, 3) for i in range(3)]
    O, P, S = sdpa_fwd(*split, M)
    concat = O.transpose(0, 2, 1, 3).reshape(B, T, d)
    out = concat @ p["W_o"].T + p["b_o"]
    return out, dict(x=x, split=split, P=P, concat=concat, qkv=qkv)


def mha_bwd(p, cache, dout, h):
    x = cache["x"]
    B, T, d = x.shape
    dk = d // h
    g = {}
    g["W_o"] = np.einsum("bto,bti->oi", dout, cache["concat"])
    g["b_o"] = dout.sum((0, 1))
    dconcat = dout @ p["W_o"]
    dO = dconcat.reshape(B, T, h, dk).transpose(0, 2, 1, 3)
    dQ, dK, dV = sdpa_bwd(*cache["split"], cache["P"], dO)
    dqkv = np.concatenate([t.transpose(0, 2, 1, 3).reshape(B, T, d) for t in (dQ, dK, dV)], axis=-1)
    g["W_qkv"] = np.einsum("bto,bti->oi", dqkv, x)
    g["b_qkv"] = dqkv.sum((0, 1))
    return dqkv @ p["W_qkv"], g


def ln_fwd(x, gamma, beta, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    sh = np.sqrt(var + eps)
    xh = (x - mu) / sh
    return gamma * xh + beta, dict(mu=mu, var=var, xh=xh, sh=sh)


def ln_bwd(gamma, cache, dy):
    xh, sh = cache["xh"], cache["sh"]
    dxh = dy * gamma
    dx = (dxh - dxh.mean(-1, keepdims=True) - xh * (dxh * xh).mean(-1, keepdims=True)) / sh
    red = tuple(range(dy.ndim - 1))
    return dx, (dy * xh).sum(red), dy.sum(red)


def causal(T):
    return np.triu(np.full((T, T), NEG), k=1)


# ---------------------------------------------------------------------------------------------
def gen_sdpa():
    rng = np.random.default_rng(80501)
    cf = CheckFile("08-05_attention_causal.txt")
    cf.comment(
        "08-05 Step 2 (scaled dot-product attention) forward + backward on [B, h, T, d] tensors.",
        "O = softmax(Q K^T / sqrt(d_k) + M) V, softmax over the last axis (keys). M is ADDITIVE: 0 = allowed,",
        "-1e9 = forbidden. out.scores = Q K^T / sqrt(d_k) WITHOUT the mask; out.weights = P (masked entries are",
        "exactly 0 in double, < 1e-30 in float).",
        "Backward: scalar L = sum(in.dout * O). grad.Q, grad.K, grad.V as in the guide:",
        "  dV = P^T dO, dP = dO V^T, dS = P * (dP - rowsum(dP * P)), dQ = dS K / sqrt(d_k), dK = dS^T Q / sqrt(d_k).",
        "Case 'causal': B = 1, h = 1, T = 4, d_k = d_v = 3, causal mask (in.mask_causal, strictly upper",
        "  triangle = -1e9): position t sees keys 0..t only.",
        "Case 'pad': B = 1, h = 1, T_q = 3, T_k = 4, d_k = 3, d_v = 2 (d_v != d_k on purpose), no causal mask,",
        "  key 3 is padding (in.mask_pad column 3 = -1e9 in every row). grad.pad_V row 3 is 0, and changing",
        "  V[3] or K[3] does not change the output.",
        "Tolerance: ~1e-10 relative (double), ~1e-5 (float).",
    )
    for name, (Tq, Tk, dk, dv) in [("causal", (4, 4, 3, 3)), ("pad", (3, 4, 3, 2))]:
        Q = rng.normal(0, 1, (1, 1, Tq, dk))
        K = rng.normal(0, 1, (1, 1, Tk, dk))
        V = rng.normal(0, 1, (1, 1, Tk, dv))
        if name == "causal":
            M = causal(4)
        else:
            M = np.zeros((Tq, Tk))
            M[:, 3] = NEG
        dO = rng.normal(0, 1, (1, 1, Tq, dv))
        O, P, S = sdpa_fwd(Q, K, V, M)
        dQ, dK, dV = sdpa_bwd(Q, K, V, P, dO)
        check_grads(lambda: float((sdpa_fwd(Q, K, V, M)[0] * dO).sum()), {"Q": Q, "K": K, "V": V},
                    {"Q": dQ, "K": dK, "V": dV}, "08-05 sdpa " + name)
        # independent loop version (no mask matrix, explicit allowed set)
        for i in range(Tq):
            allowed = [j for j in range(Tk) if (j <= i if name == "causal" else j != 3)]
            sc = [float(Q[0, 0, i] @ K[0, 0, j]) / math.sqrt(dk) for j in allowed]
            m = max(sc)
            w = [math.exp(s - m) for s in sc]
            o = sum(w[n] / sum(w) * V[0, 0, j] for n, j in enumerate(allowed))
            require(np.allclose(o, O[0, 0, i], atol=1e-14), "sdpa loop")
        cf.comment("---- case %s ----" % name)
        cf.tensor("in.%s_Q" % name, Q)
        cf.tensor("in.%s_K" % name, K)
        cf.tensor("in.%s_V" % name, V)
        cf.tensor("in.mask_" + name, M)
        cf.tensor("in.%s_dout" % name, dO)
        cf.tensor("out.%s_scores" % name, S)
        cf.tensor("out.%s_weights" % name, P)
        cf.tensor("out.%s_O" % name, O)
        cf.tensor("grad.%s_Q" % name, dQ)
        cf.tensor("grad.%s_K" % name, dK)
        cf.tensor("grad.%s_V" % name, dV)
    cf.save()


def gen_mha():
    rng = np.random.default_rng(80502)
    B, T, d, h = 2, 3, 4, 2
    p = {
        "W_qkv": rng.normal(0, 0.5, (3 * d, d)),
        "b_qkv": rng.normal(0, 0.1, (3 * d,)),
        "W_o": rng.normal(0, 0.5, (d, d)),
        "b_o": rng.normal(0, 0.1, (d,)),
    }
    x = rng.normal(0, 1, (B, T, d))
    dout = rng.normal(0, 1, (B, T, d))
    M = causal(T)
    out, cache = mha_fwd(x, p, M, h)
    out_nm, cache_nm = mha_fwd(x, p, np.zeros((T, T)), h)
    dx, g = mha_bwd(p, cache, dout, h)
    g["x"] = dx
    allp = dict(p)
    allp["x"] = x
    check_grads(lambda: float((mha_fwd(x, p, M, h)[0] * dout).sum()), allp, g, "08-05 mha")
    # independent per-head loop with separate W_q, W_k, W_v slices
    dk = d // h
    Wq, Wk, Wv = p["W_qkv"][:d], p["W_qkv"][d:2 * d], p["W_qkv"][2 * d:]
    bq, bk, bv = p["b_qkv"][:d], p["b_qkv"][d:2 * d], p["b_qkv"][2 * d:]
    for b in range(B):
        heads = []
        for i in range(h):
            sl = slice(i * dk, (i + 1) * dk)
            q = x[b] @ Wq[sl].T + bq[sl]
            k = x[b] @ Wk[sl].T + bk[sl]
            v = x[b] @ Wv[sl].T + bv[sl]
            heads.append(sdpa_fwd(q, k, v, M)[0])
        o = np.concatenate(heads, axis=1) @ p["W_o"].T + p["b_o"]
        require(np.allclose(o, out[b], atol=1e-14), "mha per-head loop")
    # h = 1 equals plain single-head attention with the same weights
    o1, _ = mha_fwd(x, p, M, 1)
    q, k, v = (x @ Wq.T + bq), (x @ Wk.T + bk), (x @ Wv.T + bv)
    require(np.allclose(o1, sdpa_fwd(q, k, v, M)[0] @ p["W_o"].T + p["b_o"], atol=1e-14), "h=1")
    # permutation equivariance (no mask)
    perm = [2, 0, 1]
    require(np.allclose(mha_fwd(x[:, perm], p, np.zeros((T, T)), h)[0], out_nm[:, perm], atol=1e-14), "perm")

    cf = CheckFile("08-05_mha.txt")
    cf.comment(
        "08-05 Step 3 (MultiHeadAttention, self-attention) forward + backward. B = 2, T = 3, d_model = 4, h = 2,",
        "d_k = d_v = 2. Weights n_out x n_in, Z = X W^T + b (the guide's X W^Q is X W_q^T here).",
        "Fused projection: qkv = x W_qkv^T + b_qkv, W_qkv [3d, d]. Output features 0..d-1 are Q, d..2d-1 are K,",
        "2d..3d-1 are V (i.e. W_q = W_qkv rows 0..3, W_k = rows 4..7, W_v = rows 8..11; same for b_qkv).",
        "Head split: [B,T,d] -> [B,T,h,d_k] -> [B,h,T,d_k], so head i uses features i*d_k .. i*d_k+d_k-1 of Q, K",
        "and V (head 0 = features 0,1; head 1 = features 2,3). Merge: transpose back and reshape to [B,T,d]",
        "(head i lands in columns 2i, 2i+1 of out.concat). out = concat W_o^T + b_o, W_o [d, d].",
        "Mask: causal (additive -1e9 above the diagonal) for out.*; out.out_nomask is the same without mask.",
        "No dropout. out.weights is [B, h, T, T].",
        "Backward (causal case): scalar L = sum(in.dout * out). Gradients sum over the batch.",
        "Tolerance: ~1e-10 relative (double), ~1e-5 (float).",
    )
    cf.tensor("in.x", x)
    for k in ["W_qkv", "b_qkv", "W_o", "b_o"]:
        cf.tensor("in." + k, p[k])
    cf.tensor("in.mask", M)
    cf.tensor("in.dout", dout)
    cf.tensor("out.qkv", cache["qkv"])
    cf.tensor("out.weights", cache["P"])
    cf.tensor("out.concat", cache["concat"])
    cf.tensor("out.out", out)
    cf.tensor("out.weights_nomask", cache_nm["P"])
    cf.tensor("out.out_nomask", out_nm)
    for k in ["x", "W_qkv", "b_qkv", "W_o", "b_o"]:
        cf.tensor("grad." + k, g[k])
    cf.save()


def gen_layernorm():
    rng = np.random.default_rng(80503)
    x = rng.normal(0, 1.5, (2, 3, 5)) + 0.7
    x[1, 2] = 0.3 + 1e-3 * rng.normal(0, 1, 5)   # nearly constant token: eps matters
    gamma = rng.normal(1, 0.3, 5)
    beta = rng.normal(0, 0.3, 5)
    dy = rng.normal(0, 1, x.shape)
    y, c = ln_fwd(x, gamma, beta)
    dx, dg, db = ln_bwd(gamma, c, dy)
    check_grads(lambda: float((ln_fwd(x, gamma, beta)[0] * dy).sum()),
                {"x": x, "gamma": gamma, "beta": beta}, {"x": dx, "gamma": dg, "beta": db}, "08-05 layernorm")
    for b in range(2):   # loop version
        for t in range(3):
            v = list(x[b, t])
            mu = sum(v) / 5
            var = sum((a - mu) ** 2 for a in v) / 5
            yy = [gamma[i] * (v[i] - mu) / math.sqrt(var + 1e-5) + beta[i] for i in range(5)]
            require(np.allclose(yy, y[b, t], atol=1e-14), "ln loop")
    cf = CheckFile("08-05_layernorm.txt")
    cf.comment(
        "08-05 Step 4 (LayerNorm) forward + backward over the last axis, x [B=2, T=3, d=5].",
        "mu = mean(x), var = mean((x - mu)^2) (biased), xhat = (x - mu) / sqrt(var + eps), eps = 1e-5,",
        "y = gamma * xhat + beta. Token (b=1, t=2) is nearly constant (var ~ 1e-6): there eps dominates and",
        "xhat is far from unit variance; a wrong eps placement (e.g. sqrt(var) + eps) shows up there.",
        "Backward: scalar L = sum(in.dy * y). grad.gamma and grad.beta sum over all B*T tokens.",
        "out.mean and out.var are [B, T, 1].",
        "Tolerance: ~1e-10 relative (double), ~1e-5 (float; the near-constant token may need ~1e-3).",
    )
    cf.tensor("in.x", x)
    cf.tensor("in.gamma", gamma)
    cf.tensor("in.beta", beta)
    cf.param("in.eps", 1e-5)
    cf.tensor("in.dy", dy)
    cf.tensor("out.mean", c["mu"])
    cf.tensor("out.var", c["var"])
    cf.tensor("out.xhat", c["xh"])
    cf.tensor("out.y", y)
    cf.tensor("grad.x", dx)
    cf.tensor("grad.gamma", dg)
    cf.tensor("grad.beta", db)
    cf.save()


def sinusoidal(positions, d):
    pe = np.zeros((len(positions), d))
    for r, pos in enumerate(positions):
        for i in range(d // 2):
            ang = pos / 10000.0 ** (2 * i / d)
            pe[r, 2 * i] = math.sin(ang)
            pe[r, 2 * i + 1] = math.cos(ang)
    return pe


def gen_posenc():
    pe8 = sinusoidal(range(10), 8)
    pos128 = [0, 1, 7, 50, 127]
    pe128 = sinusoidal(pos128, 128)
    # vectorized second implementation
    pos = np.arange(10)[:, None]
    i = np.arange(4)[None, :]
    ang = pos / np.power(10000.0, 2 * i / 8)
    alt = np.zeros((10, 8))
    alt[:, 0::2] = np.sin(ang)
    alt[:, 1::2] = np.cos(ang)
    require(np.allclose(alt, pe8, atol=1e-15), "pe vectorized")
    # rotation property PE[pos+k] = R_k PE[pos] per pair
    k = 3
    for p in range(7):
        for j in range(4):
            w = 1 / 10000.0 ** (2 * j / 8)
            c, s = math.cos(k * w), math.sin(k * w)
            sv, cv = pe8[p, 2 * j], pe8[p, 2 * j + 1]
            require(abs(pe8[p + k, 2 * j] - (sv * c + cv * s)) < 1e-14, "rotation sin")
            require(abs(pe8[p + k, 2 * j + 1] - (cv * c - sv * s)) < 1e-14, "rotation cos")
    G = pe8 @ pe8.T
    require(np.allclose(G[0, 3], G[4, 7]) and np.allclose(G[2, 5], G[5, 2]), "dot depends on |i-j|")
    cf = CheckFile("08-05_posenc.txt")
    cf.comment(
        "08-05 Step 5 (sinusoidal positional encodings), the guide's formula (interleaved sin/cos):",
        "  PE[pos][2i] = sin(pos / 10000^(2i/d)),  PE[pos][2i+1] = cos(pos / 10000^(2i/d)),  pos from 0.",
        "(Not the 'first half sin, second half cos' layout some libraries use.)",
        "out.pe_d8: positions 0..9, d = 8 -> [10, 8]. out.pe_d128: positions in.positions_d128, d = 128.",
        "out.dot_d8 = PE PE^T for d = 8 (depends only on |i - j|: sum_i cos((i-j) w_i)).",
        "Rotation test: PE[pos + k] pair i = [[cos kw, sin kw], [-sin kw, cos kw]] applied to (sin, cos)",
        "  of pos, w = 1/10000^(2i/d); verified for k = 3.",
        "Tolerance: 1e-12 (double), 1e-6 (float; float pow/sin at pos 127 may need 1e-5).",
    )
    cf.tensor("out.pe_d8", pe8)
    cf.tensor("in.positions_d128", np.array(pos128))
    cf.tensor("out.pe_d128", pe128)
    cf.tensor("out.dot_d8", G)
    cf.save()


def block_fwd(x, p, h, pre_ln=True):
    T = x.shape[1]
    M = causal(T)
    c = {}
    if pre_ln:
        l1, c["ln1"] = ln_fwd(x, p["g1"], p["be1"])
        a, c["mha"] = mha_fwd(l1, p, M, h)
        y1 = x + a
        l2, c["ln2"] = ln_fwd(y1, p["g2"], p["be2"])
        z = l2 @ p["W1"].T + p["b1"]
        hid = np.maximum(z, 0)
        f = hid @ p["W2"].T + p["b2"]
        y = y1 + f
        c.update(l1=l1, a=a, y1=y1, l2=l2, z=z, hid=hid, f=f)
        return y, c
    a, _ = mha_fwd(x, p, M, h)
    x1, _ = ln_fwd(x + a, p["g1"], p["be1"])
    hid = np.maximum(x1 @ p["W1"].T + p["b1"], 0)
    y, _ = ln_fwd(x1 + hid @ p["W2"].T + p["b2"], p["g2"], p["be2"])
    return y, dict(a=a, x1=x1, hid=hid)


def block_bwd(p, c, dy, h):
    g = {}
    g["W2"] = np.einsum("bto,bti->oi", dy, c["hid"])
    g["b2"] = dy.sum((0, 1))
    dhid = dy @ p["W2"]
    dz = dhid * (c["z"] > 0)
    g["W1"] = np.einsum("bto,bti->oi", dz, c["l2"])
    g["b1"] = dz.sum((0, 1))
    dl2 = dz @ p["W1"]
    dy1_ln, g["g2"], g["be2"] = ln_bwd(p["g2"], c["ln2"], dl2)
    dy1 = dy + dy1_ln
    dl1, gm = mha_bwd(p, c["mha"], dy1, h)
    g.update(gm)
    dx_ln, g["g1"], g["be1"] = ln_bwd(p["g1"], c["ln1"], dl1)
    g["x"] = dy1 + dx_ln
    return g


def gen_block():
    rng = np.random.default_rng(80504)
    B, T, d, h, F = 1, 4, 4, 2, 16
    p = {
        "g1": rng.normal(1, 0.2, d), "be1": rng.normal(0, 0.1, d),
        "W_qkv": rng.normal(0, 0.5, (3 * d, d)), "b_qkv": rng.normal(0, 0.1, 3 * d),
        "W_o": rng.normal(0, 0.5, (d, d)), "b_o": rng.normal(0, 0.1, d),
        "g2": rng.normal(1, 0.2, d), "be2": rng.normal(0, 0.1, d),
        "W1": rng.normal(0, 0.5, (F, d)), "b1": rng.normal(0, 0.1, F),
        "W2": rng.normal(0, 0.3, (d, F)), "b2": rng.normal(0, 0.1, d),
    }
    x = rng.normal(0, 1, (B, T, d))
    dy = rng.normal(0, 1, (B, T, d))
    y, c = block_fwd(x, p, h)
    require(0 < (c["z"] > 0).mean() < 1, "relu active and inactive units")
    require(np.min(np.abs(c["z"])) > 1e-4, "no relu kinks near 0 (finite differences)")
    g = block_bwd(p, c, dy, h)
    allp = dict(p)
    allp["x"] = x
    check_grads(lambda: float((block_fwd(x, p, h)[0] * dy).sum()), allp, g, "08-05 pre-LN block")
    # causality: changing token 2 leaves outputs 0..1 unchanged
    x2 = x.copy()
    x2[0, 2] += 1.0
    require(np.array_equal(block_fwd(x2, p, h)[0][0, :2], y[0, :2]), "causality")
    y_post, cp = block_fwd(x, p, h, pre_ln=False)
    names = ["g1", "be1", "W_qkv", "b_qkv", "W_o", "b_o", "g2", "be2", "W1", "b1", "W2", "b2"]
    cf = CheckFile("08-05_preln_block.txt")
    cf.comment(
        "08-05 Step 6 (Transformer block, decoder-only / GPT style: causal self-attention + FFN), one block,",
        "B = 1, T = 4, d = 4, h = 2, FFN width 16, ReLU, no dropout, eps = 1e-5. Weights n_out x n_in.",
        "MHA exactly as in checks/08-05_mha.txt (fused W_qkv with [Q; K; V] blocks, head i = features 2i, 2i+1),",
        "with the causal additive mask (-1e9 above the diagonal).",
        "Pre-LN (main):  l1 = LN1(x); a = MHA(l1); y1 = x + a; l2 = LN2(y1);",
        "                hid = relu(l2 W1^T + b1); f = hid W2^T + b2; y = y1 + f.",
        "                (The final LN of the stack is NOT part of the block.)",
        "Post-LN (same weights, for the Step 11 experiment): x1 = LN1(x + MHA(x)); y = LN2(x1 + FFN(x1))",
        "  -> out.y_postln.",
        "Backward of the pre-LN block: scalar L = sum(in.dy * y); grad.* for every parameter and x.",
        "LN1 parameters are g1/be1, LN2 parameters are g2/be2.",
        "Causality: changing x[0][2] leaves y[0][0..1] bit-identical (checked).",
        "Tolerance: ~1e-10 relative (double), ~1e-4 (float).",
    )
    cf.tensor("in.x", x)
    for k in names:
        cf.tensor("in." + k, p[k])
    cf.tensor("in.dy", dy)
    for k in ["l1", "a", "y1", "l2", "hid", "f"]:
        cf.tensor("out." + k, c[k])
    cf.tensor("out.y", y)
    cf.tensor("out.y_postln", y_post)
    for k in names + ["x"]:
        cf.tensor("grad." + k, g[k])
    cf.save()


def gen_param_count():
    V, d, L, F, Tctx = 65, 128, 4, 512, 128
    shapes = []
    shapes += [("tok_emb", V * d), ("pos_emb", Tctx * d)]
    for _ in range(L):
        shapes += [("ln1", 2 * d), ("W_qkv", 3 * d * d + 3 * d), ("W_o", d * d + d), ("ln2", 2 * d),
                   ("W1", F * d + F), ("W2", d * F + d)]
    shapes += [("ln_f", 2 * d), ("head", d * V + V)]
    total = sum(n for _, n in shapes)
    per_block = 12 * d * d + 13 * d
    require(F == 4 * d and total == L * per_block + V * d + Tctx * d + 2 * d + d * V + V, "formula")
    nonemb = L * per_block + 2 * d   # blocks + final LN
    cf = CheckFile("08-05_gpt_param_count.txt")
    cf.comment(
        "08-05 Step 7 (character GPT parameter count). Config from the guide: V = 65, d = 128, 4 pre-LN blocks,",
        "h = 4 (heads do not change the count), FFN 512, context 128, LEARNED positional embedding",
        "Embedding(128, 128), final LN, output head Linear(128, 65) with bias, no weight tying.",
        "Every Linear has a bias; LayerNorm has gamma and beta (2d).",
        "Per block: W_qkv 3d^2 + 3d, W_o d^2 + d, FFN 4d*d + 4d + 4d*d + d, two LNs 4d  ->  12 d^2 + 13 d.",
        "Total = 4 (12 d^2 + 13 d) + V d (token emb) + 128 d (pos emb) + 2d (final LN) + (d V + V) (head).",
        "Variants: weight tying removes V d = 8320 (head bias stays); sinusoidal PE removes 16384;",
        "no biases in the attention/FFN Linears removes 4 * (3d + d + 4d + d) = 4608.",
        "out.nonembedding = blocks + final LN (the N_p of the 6 N_p FLOP estimate, excluding the head).",
        "Tolerance: exact.",
    )
    cf.param("out.params_per_block", per_block)
    cf.param("out.params_blocks", L * per_block)
    cf.param("out.params_tok_emb", V * d)
    cf.param("out.params_pos_emb", Tctx * d)
    cf.param("out.params_final_ln", 2 * d)
    cf.param("out.params_head", d * V + V)
    cf.param("out.params_total", total)
    cf.param("out.nonembedding", nonemb)
    cf.param("out.params_total_tied", total - V * d)
    cf.save()


def generate():
    gen_sdpa()
    gen_mha()
    gen_layernorm()
    gen_posenc()
    gen_block()
    gen_param_count()
