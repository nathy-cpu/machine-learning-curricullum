"""Answer keys for 07-01, 07-02, 07-03 and 07-04."""
import math
import numpy as np

from gen_dl_common import (Writer, q, rng, distinct_values, check_grads, assert_close, fail, sigmoid,
                           out_size, conv2d_loops, conv2d_backward_loops, im2col, col2im, conv2d,
                           conv2d_backward, conv_transpose2d_loops, bn2d_forward, bn2d_backward)

TOL = "float32: |got - expected| <= 1e-5 + 1e-4*|expected|; double build: <= 1e-10 + 1e-9*|expected|"
LAYOUT = "Layout: NCHW, row-major; conv weights [C_out, C_in, kH, kW]; Y[n,k,i,j] = b[k] + sum_{c,u,v} W[k,c,u,v] X[n,c,s*i+u-p, s*j+v-p] (zero padding, cross-correlation, no flip)."


# =========================================================================== 07-01

def _conv_case(fname, title, N, C, K, H, W, f, s, p, seed):
    r = rng(seed)
    x = q(r.normal(size=(N, C, H, W)))
    w = q(r.normal(size=(K, C, f, f)) * math.sqrt(2.0 / (C * f * f)))
    b = q(r.normal(size=(K,)) * 0.1)
    y = conv2d_loops(x, w, b, s, p)
    assert_close(y, conv2d(x, w, b, s, p), fname + " fwd im2col vs loops")
    dy = q(r.normal(size=y.shape))
    dx, dw, db = conv2d_backward_loops(x, w, s, p, dy)
    dx2, dw2, db2 = conv2d_backward(x, w, s, p, dy)
    assert_close(dx, dx2, fname + " dx")
    assert_close(dw, dw2, fname + " dw")
    assert_close(db, db2, fname + " db")
    inp = {"x": x.copy(), "w": w.copy(), "b": b.copy()}
    check_grads(fname, lambda: np.sum(conv2d(inp["x"], inp["w"], inp["b"], s, p) * dy), inp,
                {"x": dx, "w": dw, "b": db})
    Ho, Wo = y.shape[2:]
    cov_h = sorted({s * i + u - p for i in range(Ho) for u in range(f)} & set(range(H)))
    cov_w = sorted({s * j + v - p for j in range(Wo) for v in range(f)} & set(range(W)))
    unc_h = [h for h in range(H) if h not in cov_h]
    unc_w = [c for c in range(W) if c not in cov_w]
    for h in unc_h:
        if np.any(dx[:, :, h, :] != 0):
            fail("uncovered row must have zero grad")
    for c in unc_w:
        if np.any(dx[:, :, :, c] != 0):
            fail("uncovered column must have zero grad")
    extra = ""
    nd = [a for a, n_ in (("H", H), ("W", W)) if (n_ + 2 * p - f) % s]
    if nd:
        extra = f"(n + 2p - f) is not divisible by s along {'/'.join(nd)}. "
        if unc_h or unc_w:
            extra += (f"Input rows {unc_h} / columns {unc_w} are never covered by a window: their grad.x is exactly 0.")
        else:
            extra += "Only the trailing PADDING row/column is never read; every real input pixel is covered."
    wr = Writer(fname, f"""
07-01 Steps 2, 4, 5: {title}.
N = {N}, C_in = {C}, C_out = {K}, input {H}x{W}, kernel {f}x{f}, stride s = {s}, padding p = {p} -> output {Ho}x{Wo}.
{LAYOUT}
Backward with upstream in.dout (same shape as out.y): grad.x = dL/dX, grad.w = dL/dW, grad.b = dL/db for
L = sum(out.y * in.dout). {extra}
Verified: naive loops == im2col+matmul (forward and backward) and central differences (float64).
Tolerance: {TOL}.
""")
    wr.param("in.stride", s)
    wr.param("in.padding", p)
    wr.tensor("in.x", x)
    wr.tensor("in.w", w)
    wr.tensor("in.b", b)
    wr.tensor("out.y", y)
    wr.tensor("in.dout", dy)
    wr.tensor("grad.x", dx)
    wr.tensor("grad.w", dw)
    wr.tensor("grad.b", db)
    wr.save()
    return dx


def gen_07_01_conv():
    _conv_case("07-01_conv2d_stride2_pad1.txt", "Conv2d forward/backward, stride 2, padding 1",
               2, 3, 4, 5, 6, 3, 2, 1, 7011)
    dx = _conv_case("07-01_conv2d_stride2_valid_uncovered.txt",
                    "Conv2d forward/backward, stride 2, no padding, last input column uncovered",
                    2, 3, 4, 5, 6, 3, 2, 0, 7016)
    if np.any(dx[:, :, :, 5] != 0) or not np.any(dx[:, :, :, 4] != 0):
        fail("uncovered column should have zero grad")
    _conv_case("07-01_conv2d_stride1_valid.txt", "Conv2d forward/backward, stride 1, no padding (valid)",
               2, 3, 4, 5, 6, 3, 1, 0, 7012)


def gen_07_01_im2col():
    r = rng(7013)
    C, H, W, f, p, s = 2, 4, 5, 3, 1, 2
    x = q(r.normal(size=(C, H, W)))
    cols = im2col(x, f, p, s)
    Ho, Wo = out_size(H, f, p, s), out_size(W, f, p, s)
    # independent: explicit loops
    ref = np.zeros((C * f * f, Ho * Wo))
    for c in range(C):
        for u in range(f):
            for v in range(f):
                for i in range(Ho):
                    for j in range(Wo):
                        h, w_ = s * i + u - p, s * j + v - p
                        if 0 <= h < H and 0 <= w_ < W:
                            ref[c * f * f + u * f + v, i * Wo + j] = x[c, h, w_]
    assert_close(cols, ref, "im2col loops")
    Y = q(r.normal(size=cols.shape))
    dx = col2im(Y, C, H, W, f, p, s)
    # adjoint test
    assert_close(np.sum(cols * Y), np.sum(x * dx), "im2col adjoint", tol=1e-12)
    for trial in range(5):
        xx = r.normal(size=(3, 6, 7))
        for (ff, pp, ss) in [(1, 0, 1), (3, 1, 1), (3, 0, 2), (2, 0, 2), (5, 2, 3)]:
            cc = im2col(xx, ff, pp, ss)
            yy = r.normal(size=cc.shape)
            assert_close(np.sum(cc * yy), np.sum(xx * col2im(yy, 3, 6, 7, ff, pp, ss)), "adjoint rand", tol=1e-12)
    wr = Writer("07-01_im2col_col2im.txt", f"""
07-01 Step 6: im2col / col2im for ONE image (no batch axis). x [C=2, H=4, W=5], f = 3, p = 1, s = 2
-> Ho = 2, Wo = 3, cols [(C*f*f) = 18, (Ho*Wo) = 6].
Column order (this is the convention the expected values use):
  row r = c*f*f + u*f + v  (channel-major, then kernel row u, then kernel column v; matches W.reshape(C_out, C*f*f))
  col   = i*Wo + j         (output row-major)
  cols[r, col] = x[c, s*i + u - p, s*j + v - p], or 0 when that position is in the padding.
col2im(in.Y) scatter-ADDS each column entry back to its pixel (padding entries are dropped) -> out.col2im [2,4,5].
Adjoint identity: sum(out.cols * in.Y) == sum(in.x * out.col2im) (out.adjoint_lhs).
Tolerance: {TOL}.
""")
    wr.param("in.f", f)
    wr.param("in.p", p)
    wr.param("in.s", s)
    wr.tensor("in.x", x)
    wr.tensor("out.cols", cols)
    wr.tensor("in.Y", Y)
    wr.tensor("out.col2im", dx)
    wr.param("out.adjoint_lhs", np.sum(cols * Y))
    wr.save()


def maxpool_loops(x, f, s):
    N, C, H, W = x.shape
    Ho, Wo = out_size(H, f, 0, s), out_size(W, f, 0, s)
    y = np.zeros((N, C, Ho, Wo))
    arg = np.zeros((N, C, Ho, Wo), dtype=int)
    for n in range(N):
        for c in range(C):
            for i in range(Ho):
                for j in range(Wo):
                    best, bi = -np.inf, -1
                    for u in range(f):
                        for v in range(f):
                            h, w_ = s * i + u, s * j + v
                            if x[n, c, h, w_] > best:
                                best, bi = x[n, c, h, w_], h * W + w_
                    y[n, c, i, j] = best
                    arg[n, c, i, j] = bi
    return y, arg


def maxpool_backward(dy, arg, shape):
    N, C, H, W = shape
    dx = np.zeros(shape)
    for n in range(N):
        for c in range(C):
            for i in range(dy.shape[2]):
                for j in range(dy.shape[3]):
                    a = arg[n, c, i, j]
                    dx[n, c, a // W, a % W] += dy[n, c, i, j]
    return dx


def pool_gather(x, f, s):
    """Second implementation: windows via strided gathering -> [N,C,Ho,Wo,f*f]."""
    N, C, H, W = x.shape
    Ho, Wo = out_size(H, f, 0, s), out_size(W, f, 0, s)
    win = np.zeros((N, C, Ho, Wo, f, f))
    for u in range(f):
        for v in range(f):
            win[:, :, :, :, u, v] = x[:, :, u:u + s * (Ho - 1) + 1:s, v:v + s * (Wo - 1) + 1:s]
    return win.reshape(N, C, Ho, Wo, f * f)


def avgpool(x, f, s):
    return pool_gather(x, f, s).mean(axis=-1)


def avgpool_backward(dy, shape, f, s):
    N, C, H, W = shape
    dx = np.zeros(shape)
    Ho, Wo = dy.shape[2:]
    for i in range(Ho):
        for j in range(Wo):
            dx[:, :, s * i:s * i + f, s * j:s * j + f] += dy[:, :, i:i + 1, j:j + 1] / (f * f)
    return dx


def gen_07_01_pooling():
    r = rng(7014)
    wr = Writer("07-01_pooling.txt", f"""
07-01 Step 8: MaxPool2d and AvgPool2d forward/backward (no padding). All inputs are distinct (no max ties;
neighbouring values differ by >= 1/16, so finite differences are safe).
Case A: x_a [2,2,4,6], window f = 2, stride s = 2 -> [2,2,2,3] (non-overlapping).
Case B: x_b [1,2,5,7], window f = 3, stride s = 2 -> [1,2,2,3] (OVERLAPPING windows: an input that is the max
  of two windows receives the sum of both upstream gradients; avg backward accumulates dY/f^2 from every window).
For each case X in {{a, b}}:
  out.max_X, out.argmax_X (flat index h*W + w inside the H x W plane of that (n, c)), in.dout_X (upstream for both
  pools), grad.max_X, out.avg_X, grad.avg_X  (gradients of sum(out * dout)).
Tolerance: {TOL}.
""")
    for tag, shape, f, s in [("a", (2, 2, 4, 6), 2, 2), ("b", (1, 2, 5, 7), 3, 2)]:
        x = distinct_values(r, shape, step=0.0625)
        if tag == "b":
            # make one centre-column element the max of two overlapping windows
            x[0, 0, 2, 2] = x.max() + 0.5
        y, arg = maxpool_loops(x, f, s)
        assert_close(y, pool_gather(x, f, s).max(axis=-1), "maxpool gather " + tag)
        dy = q(r.normal(size=y.shape))
        dxm = maxpool_backward(dy, arg, shape)
        ya = avgpool(x, f, s)
        dxa = avgpool_backward(dy, shape, f, s)
        inp = {"x": x.copy()}
        check_grads("maxpool " + tag, lambda: np.sum(pool_gather(inp["x"], f, s).max(axis=-1) * dy), inp,
                    {"x": dxm}, eps=1e-6)
        inp2 = {"x": x.copy()}
        check_grads("avgpool " + tag, lambda: np.sum(avgpool(inp2["x"], f, s) * dy), inp2, {"x": dxa})
        if tag == "b":
            cnt = np.zeros(shape)
            for a_ in arg[0, 0].ravel():
                cnt[0, 0, a_ // shape[3], a_ % shape[3]] += 1
            if cnt.max() < 2:
                fail("overlap case should route two gradients into one input")
        wr.tensor("in.x_" + tag, x)
        wr.param(f"in.f_{tag}", f)
        wr.param(f"in.s_{tag}", s)
        wr.tensor("out.max_" + tag, y)
        wr.tensor("out.argmax_" + tag, arg)
        wr.tensor("in.dout_" + tag, dy)
        wr.tensor("grad.max_" + tag, dxm)
        wr.tensor("out.avg_" + tag, ya)
        wr.tensor("grad.avg_" + tag, dxa)
    wr.save()


def gen_07_01_bn2d():
    r = rng(7015)
    N, C, H, W = 2, 3, 3, 4
    x = q(r.normal(size=(N, C, H, W)) * np.array([1.0, 3.0, 0.5])[None, :, None, None]
          + np.array([0.5, -2.0, 10.0])[None, :, None, None])
    g = q(1 + 0.3 * r.normal(size=C))
    be = q(0.5 * r.normal(size=C))
    dout = q(r.normal(size=x.shape))
    rm0 = q(r.normal(size=C))
    rv0 = q(1 + r.random(size=C))
    xe = q(r.normal(size=(1, C, H, W)))
    eps, mom = 1e-5, 0.9
    out, xhat, mu, var, inv = bn2d_forward(x, g, be, eps)
    # independent forward: per channel directly
    for c in range(C):
        xc = x[:, c]
        assert_close(out[:, c], g[c] * (xc - xc.mean()) / np.sqrt(xc.var() + eps) + be[c], "bn2d direct")
    dx, dg, db = bn2d_backward(dout, xhat, g, inv)
    inp = {"x": x.copy(), "g": g.copy(), "be": be.copy()}
    check_grads("07-01 BN2d", lambda: np.sum(bn2d_forward(inp["x"], inp["g"], inp["be"], eps)[0] * dout), inp,
                {"x": dx, "g": dg, "be": db})
    ev = g[None, :, None, None] * (xe - rm0[None, :, None, None]) / np.sqrt(rv0[None, :, None, None] + eps) \
        + be[None, :, None, None]
    wr = Writer("07-01_batchnorm2d.txt", f"""
07-01 Step 9: BatchNorm2d, training mode forward + backward, running stats, eval mode.
x [N=2, C=3, H=3, W=4]; statistics PER CHANNEL over (N, H, W) = 24 values; biased variance; eps = 1e-5.
  xhat = (x - mean_c)/sqrt(var_c + eps);  out = gamma_c * xhat + beta_c
Backward with upstream in.dout: grad.x, grad.gamma (sum over N,H,W of dout*xhat), grad.beta (sum of dout).
Running stats: r <- 0.9 r + 0.1 batch_stat (biased batch var) starting from in.running_mean / in.running_var.
Eval: in.x_eval [1,3,3,4] normalized with in.running_mean / in.running_var (values BEFORE the update) -> out.eval.
Tolerance: {TOL}.
""")
    wr.tensor("in.x", x)
    wr.tensor("in.gamma", g)
    wr.tensor("in.beta", be)
    wr.param("in.eps", eps)
    wr.param("in.momentum", mom)
    wr.tensor("out.mean", mu)
    wr.tensor("out.var", var)
    wr.tensor("out.train", out)
    wr.tensor("in.dout", dout)
    wr.tensor("grad.x", dx)
    wr.tensor("grad.gamma", dg)
    wr.tensor("grad.beta", db)
    wr.tensor("in.running_mean", rm0)
    wr.tensor("in.running_var", rv0)
    wr.tensor("out.running_mean", mom * rm0 + (1 - mom) * mu)
    wr.tensor("out.running_var", mom * rv0 + (1 - mom) * var)
    wr.tensor("in.x_eval", xe)
    wr.tensor("out.eval", ev)
    wr.save()


# =========================================================================== 07-02

def depthwise_loops(x, w, b, s, p):
    N, C, H, W = x.shape
    f = w.shape[2]
    Ho, Wo = out_size(H, f, p, s), out_size(W, f, p, s)
    y = np.zeros((N, C, Ho, Wo))
    for n in range(N):
        for c in range(C):
            for i in range(Ho):
                for j in range(Wo):
                    acc = b[c]
                    for u in range(f):
                        for v in range(f):
                            h, w_ = s * i + u - p, s * j + v - p
                            if 0 <= h < H and 0 <= w_ < W:
                                acc += w[c, 0, u, v] * x[n, c, h, w_]
                    y[n, c, i, j] = acc
    return y


def blockdiag(w):
    C, _, f, _ = w.shape
    full = np.zeros((C, C, f, f))
    for c in range(C):
        full[c, c] = w[c, 0]
    return full


def gen_07_02_gap_depthwise():
    r = rng(7021)
    x = q(r.normal(size=(2, 3, 4, 5)))
    y = x.mean(axis=(2, 3))
    dy = q(r.normal(size=y.shape))
    dx = np.broadcast_to(dy[:, :, None, None], x.shape) / 20.0
    inp = {"x": x.copy()}
    check_grads("GAP", lambda: np.sum(inp["x"].mean(axis=(2, 3)) * dy), inp, {"x": dx})
    wr = Writer("07-02_gap_depthwise_conv.txt", f"""
07-02 Steps 5 and 10: GlobalAvgPool and depthwise convolution (groups = C), forward + backward.
Part 1 GlobalAvgPool: in.gap_x [2,3,4,5] -> out.gap_y [2,3] (mean over H*W = 20); upstream in.gap_dout [2,3];
  grad.gap_x = dout/(H*W) broadcast over H, W.
Part 2 depthwise conv: x [N=2, C=3, 5, 5], weight in.dw_w [C, 1, 3, 3] (one 3x3 filter per channel, PyTorch's
  layout for groups = C), bias in.dw_b [3]:
  Y[n,c,i,j] = b[c] + sum_{{u,v}} w[c,0,u,v] X[n,c,s*i+u-p, s*j+v-p]   (no channel mixing)
  Case s1: stride 1, padding 1 -> [2,3,5,5].   Case s2: stride 2, padding 1 -> [2,3,3,3].
  For each case K: out.dw_y_K, in.dw_dout_K, grad.dw_x_K, grad.dw_w_K, grad.dw_b_K (gradients of sum(Y*dout)).
Verified against a full conv with a block-diagonal [C, C, 3, 3] weight, and finite differences.
Tolerance: {TOL}.
""")
    wr.tensor("in.gap_x", x)
    wr.tensor("out.gap_y", y)
    wr.tensor("in.gap_dout", dy)
    wr.tensor("grad.gap_x", dx)

    xd = q(r.normal(size=(2, 3, 5, 5)))
    wd = q(r.normal(size=(3, 1, 3, 3)) * 0.4)
    bd = q(r.normal(size=(3,)) * 0.1)
    wr.tensor("in.dw_x", xd)
    wr.tensor("in.dw_w", wd)
    wr.tensor("in.dw_b", bd)
    for tag, s in [("s1", 1), ("s2", 2)]:
        p = 1
        yd = depthwise_loops(xd, wd, bd, s, p)
        full = blockdiag(wd)
        assert_close(yd, conv2d(xd, full, bd, s, p), "depthwise vs blockdiag")
        dyd = q(r.normal(size=yd.shape))
        gx, gfull, gb = conv2d_backward(xd, full, s, p, dyd)
        gw = np.stack([gfull[c, c] for c in range(3)])[:, None]
        inp = {"x": xd.copy(), "w": wd.copy(), "b": bd.copy()}
        check_grads("depthwise " + tag, lambda: np.sum(depthwise_loops(inp["x"], inp["w"], inp["b"], s, p) * dyd),
                    inp, {"x": gx, "w": gw, "b": gb})
        wr.param(f"in.dw_stride_{tag}", s)
        wr.param(f"in.dw_padding_{tag}", p)
        wr.tensor("out.dw_y_" + tag, yd)
        wr.tensor("in.dw_dout_" + tag, dyd)
        wr.tensor("grad.dw_x_" + tag, gx)
        wr.tensor("grad.dw_w_" + tag, gw)
        wr.tensor("grad.dw_b_" + tag, gb)
    wr.save()


def block_forward(x, P, stride, proj, eps=1e-5):
    z1 = conv2d(x, P["w1"], None, stride, 1)
    b1, h1, _, _, i1 = bn2d_forward(z1, P["g1"], P["be1"], eps)
    a1 = np.maximum(b1, 0)
    z2 = conv2d(a1, P["w2"], None, 1, 1)
    b2, h2, _, _, i2 = bn2d_forward(z2, P["g2"], P["be2"], eps)
    if proj:
        zs = conv2d(x, P["ws"], None, stride, 0)
        sc, hs, _, _, is_ = bn2d_forward(zs, P["gs"], P["bes"], eps)
    else:
        sc, hs, is_ = x, None, None
    pre = b2 + sc
    out = np.maximum(pre, 0)
    cache = dict(z1=z1, b1=b1, h1=h1, i1=i1, a1=a1, z2=z2, h2=h2, i2=i2, hs=hs, is_=is_, pre=pre)
    return out, cache


def block_backward(x, P, stride, proj, cache, dout):
    G = {}
    dpre = dout * (cache["pre"] > 0)
    dz2, G["g2"], G["be2"] = bn2d_backward(dpre, cache["h2"], P["g2"], cache["i2"])
    da1, G["w2"], _ = conv2d_backward(cache["a1"], P["w2"], 1, 1, dz2)
    db1 = da1 * (cache["b1"] > 0)
    dz1, G["g1"], G["be1"] = bn2d_backward(db1, cache["h1"], P["g1"], cache["i1"])
    dx, G["w1"], _ = conv2d_backward(x, P["w1"], stride, 1, dz1)
    if proj:
        dzs, G["gs"], G["bes"] = bn2d_backward(dpre, cache["hs"], P["gs"], cache["is_"])
        dxs, G["ws"], _ = conv2d_backward(x, P["ws"], stride, 0, dzs)
        dx = dx + dxs
    else:
        dx = dx + dpre
    G["x"] = dx
    return G


def gen_07_02_block(fname, cin, cout, stride, proj, seed0):
    for seed in range(seed0, seed0 + 200):
        r = rng(seed)
        x = q(r.normal(size=(2, cin, 6, 6)))
        P = {"w1": q(r.normal(size=(cout, cin, 3, 3)) * math.sqrt(2 / (cin * 9))),
             "g1": q(1 + 0.2 * r.normal(size=cout)), "be1": q(0.2 * r.normal(size=cout)),
             "w2": q(r.normal(size=(cout, cout, 3, 3)) * math.sqrt(2 / (cout * 9))),
             "g2": q(1 + 0.2 * r.normal(size=cout)), "be2": q(0.2 * r.normal(size=cout))}
        if proj:
            P["ws"] = q(r.normal(size=(cout, cin, 1, 1)) * math.sqrt(2 / cin))
            P["gs"] = q(1 + 0.2 * r.normal(size=cout))
            P["bes"] = q(0.2 * r.normal(size=cout))
        out, cache = block_forward(x, P, stride, proj)
        if np.min(np.abs(cache["b1"])) > 2e-3 and np.min(np.abs(cache["pre"])) > 2e-3:
            break
    else:
        fail("could not find kink-free block inputs")
    dout = q(r.normal(size=out.shape))
    G = block_backward(x, P, stride, proj, cache, dout)
    # independent forward check of the convs (loops)
    assert_close(cache["z1"], conv2d_loops(x, P["w1"], None, stride, 1), "block conv1 loops")
    inp = dict(P)
    inp = {k: v.copy() for k, v in inp.items()}
    inp["x"] = x.copy()
    names = list(G.keys())
    check_grads(fname, lambda: np.sum(block_forward(inp["x"], inp, stride, proj)[0] * dout), inp,
                {k: G[k] for k in names}, eps=1e-6)
    # gamma2 = 0 => block == relu(shortcut(x))
    P0 = dict(P)
    P0["g2"] = np.zeros(cout)
    P0["be2"] = np.zeros(cout)
    o0, c0 = block_forward(x, P0, stride, proj)
    sc = (bn2d_forward(conv2d(x, P["ws"], None, stride, 0), P["gs"], P["bes"])[0] if proj else x)
    assert_close(o0, np.maximum(sc, 0), "gamma2=0 identity")

    ho = out.shape[2]
    shortcut = ("projection: zs = conv1x1(x, ws, stride 2, pad 0); sc = BN_s(zs; gs, bes)" if proj
                else "identity: sc = x")
    wr = Writer(fname, f"""
07-02 Step 6: BasicBlock forward + backward, BatchNorm in TRAINING mode (batch statistics, biased var, eps = 1e-5).
x [2, {cin}, 6, 6] -> out [2, {cout}, {ho}, {ho}], stride {stride}, {"projection" if proj else "identity"} shortcut.
All convs have NO bias (BN follows each one). {LAYOUT}
  z1 = conv3x3(x, w1, stride {stride}, pad 1);  a1 = relu(BN1(z1; g1, be1))
  z2 = conv3x3(a1, w2, stride 1, pad 1);       b2 = BN2(z2; g2, be2)
  {shortcut}
  out = relu(b2 + sc)
(Inputs chosen so no ReLU input is within 2e-3 of 0.)
Upstream in.dout; expected gradients of L = sum(out * dout) for x and every parameter: grad.x, grad.w1, grad.g1,
grad.be1, grad.w2, grad.g2, grad.be2{", grad.ws, grad.gs, grad.bes" if proj else ""}. The gradient reaches x through BOTH
branches. Also verified: with g2 = be2 = 0 the block outputs exactly relu(sc).
Tolerance: {TOL} (BN backward in float32 may need 1e-4 relative).
""")
    wr.param("in.stride", stride)
    wr.tensor("in.x", x)
    for k in ["w1", "g1", "be1", "w2", "g2", "be2"] + (["ws", "gs", "bes"] if proj else []):
        wr.tensor("in." + k, P[k])
    wr.tensor("out.y", out)
    wr.tensor("in.dout", dout)
    for k in ["x", "w1", "g1", "be1", "w2", "g2", "be2"] + (["ws", "gs", "bes"] if proj else []):
        wr.tensor("grad." + k, G[k])
    wr.save()


def conv_cost(cin, cout, f, hout, wout, groups=1, bias=False):
    params = cout * (cin // groups) * f * f + (cout if bias else 0)
    macs = hout * wout * cout * (cin // groups) * f * f
    return params, macs


def gen_07_02_counts():
    # --- one BasicBlock 16->32 stride 2 with projection, at 32x32 input
    layers = []
    def add(name, p, m):
        layers.append((name, p, m))
    p, m = conv_cost(16, 32, 3, 16, 16); add("conv1", p, m)
    add("bn1", 2 * 32, 0)
    p, m = conv_cost(32, 32, 3, 16, 16); add("conv2", p, m)
    add("bn2", 2 * 32, 0)
    p, m = conv_cost(16, 32, 1, 16, 16); add("proj", p, m)
    add("bn_proj", 2 * 32, 0)
    blk_params = sum(l[1] for l in layers)
    blk_macs = sum(l[2] for l in layers)
    assert blk_params == 4608 + 9216 + 512 + 3 * 64
    assert blk_macs == 16 * 16 * 32 * (16 * 9 + 32 * 9 + 16)

    # --- ResNet-20 (n = 3), widths 16-32-64, projection shortcuts, convs without bias, BN after each conv
    conv_p = conv_m = bn_p = 0
    def conv(cin, cout, f, hw):
        nonlocal conv_p, conv_m, bn_p
        pp, mm = conv_cost(cin, cout, f, hw, hw)
        conv_p += pp
        conv_m += mm
        bn_p += 2 * cout
    conv(3, 16, 3, 32)
    proj_bn = 0
    for stage, (c, hw) in enumerate([(16, 32), (32, 16), (64, 8)]):
        for blk in range(3):
            cin = c if (stage == 0 or blk > 0) else c // 2
            conv(cin, c, 3, hw)
            conv(c, c, 3, hw)
            if cin != c:
                conv(cin, c, 1, hw)
                proj_bn += 2 * c
    fc_p, fc_m = 64 * 10 + 10, 64 * 10
    r20_noBN = conv_p + fc_p
    r20_all = r20_noBN + bn_p
    r20_macs = conv_m + fc_m
    # closed form from the guide's derivation
    guide = 432 + 6 * 2304 + 4608 + 5 * 9216 + 512 + 18432 + 5 * 36864 + 2048 + 650
    assert r20_noBN == guide == 270906, (r20_noBN, guide)
    assert abs(r20_macs / 41e6 - 1) < 0.02

    # --- LeNet-5 (07-01 table)
    lenet = [conv_cost(1, 6, 5, 28, 28, bias=True), conv_cost(6, 16, 5, 10, 10, bias=True),
             (400 * 120 + 120, 400 * 120), (120 * 84 + 84, 120 * 84), (84 * 10 + 10, 84 * 10)]
    le_p = sum(a for a, _ in lenet)
    le_m = sum(b for _, b in lenet)
    assert le_p == 61706
    # --- separable example and inception bottleneck
    normal = conv_cost(3, 5, 3, 4, 4)[1]
    dw = conv_cost(3, 3, 3, 4, 4, groups=3)[1]
    pw = conv_cost(3, 5, 1, 4, 4)[1]
    assert (normal, dw, pw) == (2160, 432, 240)
    inc_direct = conv_cost(192, 32, 5, 28, 28)[1]
    inc_b1 = conv_cost(192, 16, 1, 28, 28)[1]
    inc_b2 = conv_cost(16, 32, 5, 28, 28)[1]

    wr = Writer("07-02_param_flop_counts.txt", """
07-02 Steps 3, 7, 10: parameter and multiply-add (MAC) counts for model_summary.
Conventions: conv MACs = H_out*W_out*C_out*(C_in/groups)*f^2 ; linear MACs = in*out ; BN/ReLU/pool/add cost 0 MACs.
Convs followed by BN have NO bias (ResNet); LeNet convs and all Linear layers have a bias. BN has 2C params (gamma, beta;
running stats are buffers, not parameters).
block.*: one BasicBlock 16 -> 32, stride 2, projection shortcut (1x1 conv stride 2 + BN), input 16x32x32 -> 32x16x16.
  rows of out.block.layers: [params, MACs] for conv1, bn1, conv2, bn2, proj, bn_proj.
resnet20.*: CIFAR ResNet-20 (n = 3), widths 16-32-64, projection shortcuts at the first block of stages 2 and 3,
  stem conv 3->16 + BN, GAP, FC 64->10 (with bias), input 3x32x32.
  params_no_bn = conv + FC weights (the guide's ~270,900); bn_params = all BN gammas/betas INCLUDING the two
  projection BNs (out.resnet20.bn_params_projection is their share); params_total = sum.
lenet.*: 07-01's modern LeNet-5 (61,706 params, ~0.42M MACs).
separable.*: 6x6x3 input, 3x3 filters, 5 output channels, valid: normal vs depthwise + pointwise MACs.
inception.*: 28x28x192 -> 28x28x32 with a 5x5 same conv, directly vs through a 1x1 bottleneck to 16 channels.
Tolerance: exact integers.
""")
    wr.tensor("out.block.layers", np.array([[l[1], l[2]] for l in layers]))
    wr.param("out.block.params", blk_params)
    wr.param("out.block.macs", blk_macs)
    wr.param("out.resnet20.params_no_bn", r20_noBN)
    wr.param("out.resnet20.bn_params", bn_p)
    wr.param("out.resnet20.bn_params_projection", proj_bn)
    wr.param("out.resnet20.params_total", r20_all)
    wr.param("out.resnet20.macs", r20_macs)
    wr.param("out.lenet.params", le_p)
    wr.param("out.lenet.macs", le_m)
    wr.param("out.separable.normal_macs", normal)
    wr.param("out.separable.depthwise_macs", dw)
    wr.param("out.separable.pointwise_macs", pw)
    wr.param("out.separable.ratio", (dw + pw) / normal)
    wr.param("out.inception.direct_macs", inc_direct)
    wr.param("out.inception.bottleneck_1x1_macs", inc_b1)
    wr.param("out.inception.bottleneck_5x5_macs", inc_b2)
    wr.save()
    return r20_noBN, bn_p, proj_bn


# =========================================================================== 07-03

def gen_07_03_convT():
    r = rng(7031)
    N, Ci, H, W, Co, f, s, p = 2, 4, 3, 4, 3, 3, 2, 1
    x = q(r.normal(size=(N, Ci, H, W)))
    w = q(r.normal(size=(Ci, Co, f, f)) * 0.4)
    b = q(r.normal(size=(Co,)) * 0.1)
    y = conv_transpose2d_loops(x, w, b, s, p)
    Ho, Wo = y.shape[2:]
    if (Ho, Wo) != ((H - 1) * s - 2 * p + f, (W - 1) * s - 2 * p + f):
        fail("convT size")
    # second implementation: convT(x) = input-gradient of conv with weight w viewed as [C_out_conv=Ci, C_in_conv=Co]
    xin = np.zeros((N, Co, Ho, Wo))
    dconv, _, _ = conv2d_backward(xin, w, s, p, x)
    assert_close(y, dconv + b[None, :, None, None], "convT == conv input-grad")
    # adjoint test <conv(z), x> == <z, convT(x)> (no bias)
    z = r.normal(size=(N, Co, Ho, Wo))
    lhs = np.sum(conv2d(z, w, None, s, p) * x)
    rhs = np.sum(z * conv_transpose2d_loops(x, w, None, s, p))
    assert_close(lhs, rhs, "adjoint", tol=1e-12)
    dy = q(r.normal(size=y.shape))
    dx = conv2d(dy, w, None, s, p)                       # backward-to-input is a regular conv
    dw = np.zeros_like(w)
    for ci in range(Ci):
        for co in range(Co):
            for u in range(f):
                for v in range(f):
                    acc = 0.0
                    for n in range(N):
                        for i in range(H):
                            for j in range(W):
                                h, ww = s * i + u - p, s * j + v - p
                                if 0 <= h < Ho and 0 <= ww < Wo:
                                    acc += x[n, ci, i, j] * dy[n, co, h, ww]
                    dw[ci, co, u, v] = acc
    db = dy.sum(axis=(0, 2, 3))
    inp = {"x": x.copy(), "w": w.copy(), "b": b.copy()}
    check_grads("convT", lambda: np.sum(conv_transpose2d_loops(inp["x"], inp["w"], inp["b"], s, p) * dy), inp,
                {"x": dx, "w": dw, "b": db})

    # U-Net case f = s = 2, p = 0
    x2 = q(r.normal(size=(1, 2, 2, 3)))
    w2 = q(r.normal(size=(2, 3, 2, 2)) * 0.5)
    y2 = conv_transpose2d_loops(x2, w2, None, 2, 0)
    assert_close(y2, conv2d_backward(np.zeros((1, 3, 4, 6)), w2, 2, 0, x2)[0], "convT unet")
    # checkerboard counts
    ones = np.ones((1, 1, 4, 4))
    cb = conv_transpose2d_loops(ones, np.ones((1, 1, 3, 3)), None, 2, 0)

    wr = Writer("07-03_conv_transpose2d.txt", f"""
07-03 Step 13: ConvTranspose2d forward/backward and its relation to Conv2d.
Weight layout (C_in, C_out, f, f) as in the guide. Each input value scatters a weighted copy of the kernel:
  Y[n,co, s*i+u-p, s*j+v-p] += X[n,ci,i,j] * W[ci,co,u,v]   (positions outside the output are dropped), plus b[co].
  Output size (n-1)*s - 2p + f (no output_padding).
Case 1: x [2,4,3,4], w [4,3,3,3], b [3], s = 2, p = 1 -> out.y [2,3,5,7]. Upstream in.dout [2,3,5,7]:
  grad.x = Conv2d(dout, W, stride 2, pad 1) (W read as a conv weight [C_out_conv=4, C_in_conv=3, 3, 3], no bias),
  grad.w, grad.b (gradients of sum(out.y * in.dout)).
  out.y - b equals the input-gradient of Conv2d(weight W, s = 2, p = 1) on a [2,3,5,7] input with dY = x.
  Adjoint test (verified): <Conv2d(z; W), x> == <z, ConvT2d(x; W)> for any z [2,3,5,7] (biases off).
Case 2 (U-Net up-sampling, f = s = 2, p = 0, no bias): in.x2 [1,2,2,3], in.w2 [2,3,2,2] -> out.y2 [1,3,4,6].
Case 3 (checkerboard): all-ones 1x1x4x4 input, all-ones 1x1x3x3 kernel, s = 2, p = 0 -> out.checkerboard [1,1,9,9]
  = number of contributions per output pixel (1, 2 or 4).
Tolerance: {TOL}.
""")
    wr.param("in.stride", s)
    wr.param("in.padding", p)
    wr.tensor("in.x", x)
    wr.tensor("in.w", w)
    wr.tensor("in.b", b)
    wr.tensor("out.y", y)
    wr.tensor("in.dout", dy)
    wr.tensor("grad.x", dx)
    wr.tensor("grad.w", dw)
    wr.tensor("grad.b", db)
    wr.tensor("in.x2", x2)
    wr.tensor("in.w2", w2)
    wr.tensor("out.y2", y2)
    wr.tensor("out.checkerboard", cb)
    wr.save()


def gen_07_03_concat_pixel_ce():
    r = rng(7032)
    A = q(r.normal(size=(2, 2, 2, 3)))
    B = q(r.normal(size=(2, 3, 2, 3)))
    Y = np.concatenate([A, B], axis=1)
    dY = q(r.normal(size=Y.shape))
    inp = {"A": A.copy(), "B": B.copy()}
    check_grads("concat", lambda: np.sum(np.concatenate([inp["A"], inp["B"]], axis=1) * dY), inp,
                {"A": dY[:, :2].copy(), "B": dY[:, 2:].copy()})

    Z = q(r.normal(size=(2, 3, 2, 3)) * 2)
    lab = r.integers(0, 3, size=(2, 2, 3))

    def pce(Z):
        mx = Z.max(axis=1, keepdims=True)
        lse = mx[:, 0] + np.log(np.exp(Z - mx).sum(axis=1))
        n, h, w = np.meshgrid(np.arange(2), np.arange(2), np.arange(3), indexing="ij")
        return (lse - Z[n, lab, h, w]).mean()

    L = pce(Z)
    e = np.exp(Z - Z.max(axis=1, keepdims=True))
    P = e / e.sum(axis=1, keepdims=True)
    oh = np.zeros_like(Z)
    for n in range(2):
        for h in range(2):
            for w_ in range(3):
                oh[n, lab[n, h, w_], h, w_] = 1
    dZ = (P - oh) / 12
    # independent: loop
    Ll = 0.0
    for n in range(2):
        for h in range(2):
            for w_ in range(3):
                zz = Z[n, :, h, w_]
                Ll += -math.log(math.exp(zz[lab[n, h, w_]]) / sum(math.exp(t) for t in zz))
    assert_close(L, Ll / 12, "pixel CE loops")
    inp2 = {"Z": Z.copy()}
    check_grads("pixel CE", lambda: pce(inp2["Z"]), inp2, {"Z": dZ})
    wr = Writer("07-03_concat_pixel_softmax_ce.txt", f"""
07-03 Step 13: concat along channels and per-pixel softmax cross-entropy.
Part 1: Y = concat([A, B], dim = 1), A [2,2,2,3], B [2,3,2,3] -> out.Y [2,5,2,3]. Upstream in.dY:
  grad.A = dY[:, 0:2], grad.B = dY[:, 2:5].
Part 2: logits in.Z [N=2, K=3, H=2, W=3] (NCHW, classes on axis 1), integer labels in.labels [2,2,3] (0-based).
  J = mean over the N*H*W = 12 pixels of (logsumexp_k Z[n,:,h,w] - Z[n, y, h, w])  (no class weights)
  grad.Z = (softmax over axis 1 - onehot) / 12   (gradient of the scalar J).
Tolerance: {TOL}.
""")
    wr.tensor("in.A", A)
    wr.tensor("in.B", B)
    wr.tensor("out.Y", Y)
    wr.tensor("in.dY", dY)
    wr.tensor("grad.A", dY[:, :2])
    wr.tensor("grad.B", dY[:, 2:])
    wr.tensor("in.Z", Z)
    wr.tensor("in.labels", lab)
    wr.param("out.loss", L)
    wr.tensor("grad.Z", dZ)
    wr.save()


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def iou_raster(a, b, res=64):
    """Independent IoU by counting cells of a res x res grid (exact for multiples of 1/res)."""
    g = (np.arange(res) + 0.5) / res
    X, Y = np.meshgrid(g, g)
    ma = (X > a[0]) & (X < a[2]) & (Y > a[1]) & (Y < a[3])
    mb = (X > b[0]) & (X < b[2]) & (Y > b[1]) & (Y < b[3])
    u = (ma | mb).sum()
    return (ma & mb).sum() / u if u else 0.0


def gen_07_03_iou():
    s = 1 / 64
    pairs = [
        ((8, 8, 24, 24), (8, 8, 24, 24), "identical"),
        ((2, 2, 10, 10), (20, 20, 30, 30), "disjoint"),
        ((2, 2, 10, 10), (10, 2, 18, 10), "touching edge (shared side x = 10/64)"),
        ((10, 10, 40, 40), (16, 20, 28, 30), "B inside A (IoU = area ratio)"),
        ((4, 6, 24, 30), (12, 10, 36, 40), "partial overlap"),
        ((20, 4, 30, 60), (4, 26, 60, 34), "cross shape (neither corner inside the other)"),
        ((32, 32, 64, 64), (40, 0, 48, 36), "partial overlap at the image border"),
        ((0, 0, 64, 64), (16, 16, 48, 48), "full image vs centre box"),
    ]
    A = np.array([p[0] for p in pairs], dtype=float) * s
    B = np.array([p[1] for p in pairs], dtype=float) * s
    ious = np.array([iou(a, b) for a, b in zip(A, B)])
    for k in range(len(pairs)):
        assert_close(ious[k], iou_raster(A[k], B[k]), "iou raster " + pairs[k][2])
    assert ious[0] == 1 and ious[1] == 0 and ious[2] == 0
    assert_close(ious[3], (12 * 10) / (30 * 30), "inside ratio")

    def to_cxcywh(b):
        return np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2, b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]], 1)

    ca = to_cxcywh(A)
    back = np.stack([ca[:, 0] - ca[:, 2] / 2, ca[:, 1] - ca[:, 3] / 2, ca[:, 0] + ca[:, 2] / 2, ca[:, 1] + ca[:, 3] / 2], 1)
    assert_close(back, A, "box roundtrip")
    lines = "\n".join(f"  pair {k}: {p[2]}" for k, p in enumerate(pairs))
    wr = Writer("07-03_iou_box_formats.txt", f"""
07-03 Step 2: box formats and IoU. Coordinates are normalized image coordinates (top-left (0,0), bottom-right (1,1),
x = column direction, y = row direction), continuous: area = (x2 - x1)*(y2 - y1) (NO +1 pixel convention).
in.A, in.B [8,4]: corner format (x1, y1, x2, y2), all multiples of 1/64.
out.iou [8]: IoU(A_k, B_k) = |A n B| / |A u B| (0 when the boxes only touch).
out.A_cxcywh [8,4]: A converted to centre format (cx, cy, w, h); converting back must give in.A exactly.
{lines}
Verified against an independent count of 1/64 grid cells.
Tolerance: 1e-6 (float) / 1e-12 (double).
""")
    wr.tensor("in.A", A)
    wr.tensor("in.B", B)
    wr.tensor("out.iou", ious)
    wr.tensor("out.A_cxcywh", ca)
    wr.save()


def nms(boxes, scores, thr, classes=None):
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    keep = []
    for i in order:
        ok = True
        for k in keep:
            if classes is not None and classes[k] != classes[i]:
                continue
            if iou(boxes[i], boxes[k]) >= thr:
                ok = False
                break
        if ok:
            keep.append(i)
    return keep


def gen_07_03_nms():
    s = 1 / 64
    raw = [((10, 10, 30, 30), .90, 0), ((12, 11, 31, 32), .80, 0), ((11, 12, 31, 31), .70, 1),
           ((50, 50, 60, 62), .85, 0), ((52, 49, 61, 60), .65, 0), ((40, 10, 55, 25), .55, 1),
           ((13, 13, 33, 33), .62, 0), ((24, 24, 44, 44), .75, 0), ((14, 15, 33, 36), .50, 0)]
    boxes = np.array([r_[0] for r_ in raw], dtype=float) * s
    scores = np.array([r_[1] for r_ in raw])
    cls = np.array([r_[2] for r_ in raw])
    thr = 0.5
    n = len(raw)
    M = np.array([[iou(boxes[i], boxes[j]) for j in range(n)] for i in range(n)])
    off = ~np.eye(n, dtype=bool)
    if np.any(np.abs(M[off] - thr) < 0.02):
        fail("NMS example has an IoU too close to the threshold")
    k_ag = nms(boxes, scores, thr)
    k_pc = nms(boxes, scores, thr, cls)
    sel = [i for i in range(n) if scores[i] > 0.6]
    k_th = [sel[i] for i in nms(boxes[sel], scores[sel], thr, cls[sel])]
    # characterization: i kept <=> no kept j (same class if per-class) with higher score and IoU >= thr
    for keep, use_cls, cand in [(k_ag, False, range(n)), (k_pc, True, range(n)), (k_th, True, sel)]:
        for i in cand:
            blocked = any(scores[j] > scores[i] and M[i, j] >= thr and (not use_cls or cls[i] == cls[j])
                          for j in keep)
            if blocked == (i in keep):
                fail("NMS characterization")
    if 8 not in k_ag:
        fail("box 8 should survive (only overlaps a suppressed box)")
    wr = Writer("07-03_nms.txt", f"""
07-03 Step 2: greedy non-max suppression on one image. in.boxes [9,4] corner format (x1,y1,x2,y2), normalized,
in.scores [9] (all distinct), in.classes [9]. IoU threshold 0.5: a remaining box is DISCARDED if IoU >= 0.5 with the
selected box. (No IoU in this example is within 0.02 of 0.5, so >= vs > does not matter here.)
Kept indices (0-based), listed in selection order (= descending score):
  out.keep_agnostic: one NMS over all boxes, classes ignored.
  out.keep_per_class: NMS separately per class (a box is only suppressed by a kept box of its own class), merged and
    listed by descending score. Box 2 (class 1) survives here although it overlaps box 0 (class 0).
  out.keep_per_class_thr: first drop boxes with score <= 0.6 (the course's p_c threshold), then per-class NMS.
Note box 8: it overlaps box 1 with IoU > 0.5, but box 1 is suppressed by box 0 first, so box 8 is kept (greedy order
matters; a pairwise "suppress anything overlapping a higher-scored box" rule is wrong).
out.iou_matrix [9,9] = pairwise IoU (for debugging).
Tie-break (not exercised: scores are distinct): equal scores keep the lower index first.
Tolerance: exact indices; IoU matrix 1e-6.
""")
    wr.tensor("in.boxes", boxes)
    wr.tensor("in.scores", scores)
    wr.tensor("in.classes", cls)
    wr.param("in.iou_threshold", thr)
    wr.param("in.score_threshold", 0.6)
    wr.tensor("out.keep_agnostic", np.array(k_ag))
    wr.tensor("out.keep_per_class", np.array(k_pc))
    wr.tensor("out.keep_per_class_thr", np.array(k_th))
    wr.tensor("out.iou_matrix", M)
    wr.save()


def ap_voc(tp, n_gt):
    tp = np.asarray(tp, dtype=float)
    ctp = np.cumsum(tp)
    cfp = np.cumsum(1 - tp)
    rec = ctp / n_gt if n_gt else np.zeros_like(ctp)
    prec = ctp / np.maximum(ctp + cfp, 1e-300)
    mrec = np.concatenate([[0.0], rec, [1.0]])
    mpre = np.concatenate([[0.0], prec, [0.0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1])), prec, rec


def ap_bruteforce(tp, n_gt):
    """Sum over TP detections of (1/n_gt) * max precision at any rank >= that one."""
    tp = list(tp)
    if not tp or n_gt == 0:
        return 0.0
    prec = [sum(tp[:k + 1]) / (k + 1) for k in range(len(tp))]
    return sum(max(prec[k:]) / n_gt for k in range(len(tp)) if tp[k])


def ap_11pt(prec, rec):
    out = 0.0
    for t in np.linspace(0, 1, 11):
        ps = [p for p, r_ in zip(prec, rec) if r_ >= t - 1e-12]
        out += (max(ps) if ps else 0.0) / 11
    return out


def match(dets, gts, cls, thr=0.5):
    """dets: rows [img, cls, score, x1,y1,x2,y2]; gts: rows [img, cls, x1,y1,x2,y2].
    Returns TP flags in descending score order, plus the matched GT index per detection (-1 = FP)."""
    D = sorted([d for d in dets if d[1] == cls], key=lambda d: -d[2])
    G = [(gi, g) for gi, g in enumerate(gts) if g[1] == cls]
    used = set()
    tps, which = [], []
    for d in D:
        cands = [(iou(d[3:], g[2:]), gi) for gi, g in G if g[0] == d[0]]
        over = [(v, gi) for v, gi in cands if v >= thr]
        if len(over) > 1:
            fail("AP example must not have a detection overlapping two GTs (matching rules would differ)")
        if any(abs(v - thr) < 0.02 for v, _ in cands):
            fail("AP example IoU too close to threshold")
        if over and over[0][1] not in used:
            used.add(over[0][1])
            tps.append(1)
            which.append(over[0][1])
        else:
            tps.append(0)
            which.append(-1)
    return D, tps, which, len(G)


def gen_07_03_ap():
    s = 1 / 64
    gts = [  # img, cls, x1, y1, x2, y2  (in 64ths)
        (0, 0, 6, 6, 26, 26), (0, 0, 38, 38, 58, 61), (1, 0, 13, 19, 32, 45), (2, 0, 3, 32, 19, 51),
        (2, 0, 35, 6, 54, 22),
        (0, 1, 40, 6, 60, 20), (2, 1, 20, 20, 40, 40),
        (1, 2, 2, 2, 12, 12),
    ]
    dets = [  # img, cls, score, x1, y1, x2, y2
        (0, 0, .95, 7, 5, 27, 25), (1, 0, .90, 14, 20, 33, 44), (0, 0, .85, 8, 9, 28, 28),
        (2, 0, .80, 10, 38, 26, 56), (2, 0, .70, 36, 8, 55, 24), (0, 0, .60, 40, 41, 61, 63),
        (1, 0, .40, 45, 5, 60, 20), (2, 0, .30, 4, 33, 18, 50),
        (2, 1, .88, 21, 22, 41, 41), (0, 1, .75, 2, 40, 20, 60), (0, 1, .50, 41, 7, 58, 22),
    ]
    G = np.array([[g[0], g[1]] + [v * s for v in g[2:]] for g in gts])
    D = np.array([[d[0], d[1], d[2]] + [v * s for v in d[3:]] for d in dets])
    wr = Writer("07-03_average_precision.txt", """
07-03 Step 3: AP per class and mAP@0.5 over a 3-image "dev set".
in.gts [8,6]: rows (image_id, class, x1, y1, x2, y2); in.dets [11,7]: rows (image_id, class, score, x1, y1, x2, y2).
Boxes: corner format, normalized, multiples of 1/64. All scores distinct.
Matching (per class, PASCAL VOC rule): sort that class's detections by score over ALL images (descending); for
each detection take the GT box of the same class in the same image with the highest IoU; it is a TP if that IoU
>= 0.5 and that GT box is not yet matched, else FP (duplicates are FPs).
(In this example no detection has IoU >= 0.5 with two GT boxes and no IoU is within 0.02 of 0.5, so the
"best-IoU GT" rule and the looser "any unmatched GT" rule give the same result.)
AP = all-point interpolated area (PASCAL VOC 2010+): precision made non-increasing from right to left
(p_interp(r) = max precision at recall >= r), then summed over the recall steps.
For class C: out.order.C = indices into in.dets in score order; out.tp.C (1/0 per ranked detection);
out.precision.C, out.recall.C (cumulative, per ranked detection); out.ap.C.
Class 2 has one GT and no detections -> AP = 0 and it still counts in the mean.
out.map = mean of AP over classes 0, 1, 2 (classes that have at least one GT).
out.ap_11point.C: VOC2007 11-point interpolation, for reference only (NOT what the guide uses).
Expected class 0: TP TP FP(duplicate) FP(IoU 0.25) TP TP FP TP.
Tolerance: 1e-6 (float) / 1e-12 (double).
""")
    wr.tensor("in.gts", G)
    wr.tensor("in.dets", D)
    aps = []
    for c in [0, 1, 2]:
        Ds, tps, which, ngt = match([tuple(r_) for r_ in D], [tuple(r_) for r_ in G], c)
        a1, prec, rec = ap_voc(tps, ngt)
        a2 = ap_bruteforce(tps, ngt)
        assert_close(a1, a2, f"AP class {c}")
        a11 = ap_11pt(prec, rec) if tps else 0.0
        order = [next(i for i, d in enumerate(D) if tuple(d) == tuple(x)) for x in Ds]
        aps.append(a1)
        wr.param(f"out.num_dets.{c}", len(tps))
        wr.param(f"out.num_gt.{c}", ngt)
        if tps:  # class 2 has no detections: no ranked lists are written for it
            wr.tensor(f"out.order.{c}", np.array(order))
            wr.tensor(f"out.tp.{c}", np.array(tps))
            wr.tensor(f"out.precision.{c}", prec)
            wr.tensor(f"out.recall.{c}", rec)
        wr.param(f"out.ap.{c}", a1)
        wr.param(f"out.ap_11point.{c}", a11)
    assert_close(aps[0], (0.2 + 0.2 + 0.2 * 2 / 3 * 2 + 0.2 * 5 / 8), "AP0 hand")
    assert_close(aps[1], 0.5 + 0.5 * 2 / 3, "AP1 hand")
    wr.param("out.map", np.mean(aps))
    # perfect detections -> AP 1
    if ap_voc([1, 1, 1], 3)[0] != 1.0:
        fail("perfect AP")
    wr.save()


def centred_iou(w1, h1, w2, h2):
    inter = min(w1, w2) * min(h1, h2)
    return inter / (w1 * h1 + w2 * h2 - inter)


def gen_07_03_yolo():
    S, C = 6, 4
    anchors = np.array([[1.25, 1.25], [2.5, 1.0]])  # (p_w, p_h) in grid units
    objs = np.array([  # cx, cy, w, h (normalized, multiples of 1/64), class
        [19, 29, 13, 12, 0], [46, 13, 26, 10, 1], [16, 26, 16, 14, 2], [48, 16, 8, 9, 3], [61, 59, 5, 6, 3],
    ], dtype=float)
    objs[:, :4] /= 64.0
    A = len(anchors)
    T = np.zeros((S, S, A, 5 + C))
    pos = np.zeros((S, S, A))
    owner_area = {}
    owner = {}
    assign = []
    aiou = []
    collisions = 0
    for k, (cx, cy, w, h, c) in enumerate(objs):
        gx, gy, gw, gh = cx * S, cy * S, w * S, h * S
        col, row = int(math.floor(gx)), int(math.floor(gy))
        ious = [centred_iou(gw, gh, pw, ph) for pw, ph in anchors]
        srt = sorted(ious)
        if srt[-1] - srt[-2] < 0.02:
            fail("anchor IoUs too close")
        if min(gx - col, gy - row, col + 1 - gx, row + 1 - gy) < 0.02:
            fail("centre too close to a cell boundary")
        a = int(np.argmax(ious))
        aiou.append(ious)
        assign.append([row, col, a])
        key = (row, col, a)
        if key in owner:
            collisions += 1
            if gw * gh <= owner_area[key]:
                continue  # keep the larger, existing one
        owner[key] = k
        owner_area[key] = gw * gh
        vec = np.zeros(5 + C)
        vec[0] = 1.0
        vec[1] = gx - col
        vec[2] = gy - row
        vec[3] = math.log(gw / anchors[a, 0])
        vec[4] = math.log(gh / anchors[a, 1])
        vec[5 + int(c)] = 1.0
        T[row, col, a] = vec
        pos[row, col, a] = 1
    kept = sorted(owner.values())
    # round-trip: decode targets back to normalized boxes
    dec = []
    for row in range(S):
        for col in range(S):
            for a in range(A):
                if pos[row, col, a]:
                    v = T[row, col, a]
                    bx = (v[1] + col) / S
                    by = (v[2] + row) / S
                    bw = anchors[a, 0] * math.exp(v[3]) / S
                    bh = anchors[a, 1] * math.exp(v[4]) / S
                    dec.append((bx, by, bw, bh, int(np.argmax(v[5:]))))
    dec = np.array(sorted(dec))
    ref = np.array(sorted([tuple(objs[k]) for k in kept]))
    assert_close(dec, ref, "yolo round trip")
    if collisions != 1 or kept != [1, 2, 3, 4]:
        fail(f"yolo scene expectations changed: {collisions} {kept}")
    wr = Writer("07-03_yolo_target_encoding.txt", """
07-03 Step 8: YOLO target encoding for one scene. Grid S = 6, A = 2 anchors, C = 4 classes.
in.objects [5,5]: rows (cx, cy, w, h, class) in NORMALIZED image coordinates (multiples of 1/64).
in.anchors [2,2]: rows (p_w, p_h) in GRID units (1 unit = one cell = 1/S of the image).
Encoding (grid units: g = normalized * S):
  cell column c_x = floor(g_x), cell row c_y = floor(g_y)
  anchor = argmax over anchors of the centred IoU min(w1,w2)min(h1,h2) / (w1 h1 + w2 h2 - min(w1,w2)min(h1,h2))
  targets: tau_x = g_x - c_x, tau_y = g_y - c_y (targets for sigmoid(t_x), sigmoid(t_y)),
           tau_w = ln(g_w / p_w), tau_h = ln(g_h / p_h)  (targets for t_w, t_h)
out.target [S, S, A, 5 + C] indexed [c_y (row), c_x (col), anchor, k] with k = (objectness, tau_x, tau_y, tau_w, tau_h,
  one-hot class c_0..c_3). Slots without an object are all 0. out.pos_mask [S, S, A] (1 = slot owns an object).
Collision rule: if two objects land in the same (cell, anchor) slot, keep the LARGER one (area g_w*g_h).
Here objects 0 and 2 collide in cell (row 2, col 1), anchor 0; object 2 is larger and wins -> out.collisions = 1.
Objects 1 and 3 share cell (row 1, col 4) but use different anchors (no collision).
out.assign [5,3]: (row, col, anchor) per object (before collision resolution); out.anchor_iou [5,2]: centred IoUs.
Self-check done in the generator: decoding the targets (b_x = (tau_x + c_x)/S, b_w = p_w e^{tau_w}/S, ...) gives
back objects 1..4 exactly (object 0 is the dropped collision).
Tolerance: 1e-6 (float) / 1e-12 (double).
""")
    wr.param("in.S", S)
    wr.param("in.C", C)
    wr.tensor("in.objects", objs)
    wr.tensor("in.anchors", anchors)
    wr.tensor("out.assign", np.array(assign))
    wr.tensor("out.anchor_iou", np.array(aiou))
    wr.param("out.collisions", collisions)
    wr.tensor("out.pos_mask", pos)
    wr.tensor("out.target", T)
    wr.save()


# =========================================================================== 07-04

L2EPS = 1e-12


def l2n(X):
    n = np.sqrt((X * X).sum(axis=1, keepdims=True))
    return X / (n + L2EPS), n


def l2n_backward(dY, Y, n):
    return (dY - Y * (Y * dY).sum(axis=1, keepdims=True)) / (n + L2EPS)


def batch_all(E, labels, alpha):
    D = ((E[:, None, :] - E[None, :, :]) ** 2).sum(-1)
    terms = []
    m = len(labels)
    for a in range(m):
        for p in range(m):
            if p == a or labels[p] != labels[a]:
                continue
            for n in range(m):
                if labels[n] == labels[a]:
                    continue
                terms.append((a, p, n, D[a, p] - D[a, n] + alpha))
    return D, terms


def triplet_loss_from_X(X, labels, alpha):
    E, _ = l2n(X)
    _, terms = batch_all(E, labels, alpha)
    return sum(max(t[3], 0.0) for t in terms) / len(terms)


def gen_07_04_triplet():
    alpha = 0.2
    labels = np.array([0, 0, 0, 1, 1, 1])
    for seed in range(7041, 7400):
        r = rng(seed)
        X = q(r.normal(size=(6, 4)))
        E, nrm = l2n(X)
        D, terms = batch_all(E, labels, alpha)
        vals = np.array([t[3] for t in terms])
        if np.min(np.abs(vals)) > 1e-3 and 0.3 < np.mean(vals > 0) < 0.95:
            break
    else:
        fail("triplet seed search")
    T = len(terms)
    active = vals > 0
    loss = np.sum(vals[active]) / T
    # gradient wrt E using d = ||e_i - e_j||^2
    dE = np.zeros_like(E)
    for (a, p, n, v) in terms:
        if v > 0:
            dE[a] += 2 * (E[n] - E[p]) / T
            dE[p] += 2 * (E[p] - E[a]) / T
            dE[n] += 2 * (E[a] - E[n]) / T
    # gradient wrt E using D = 2 - 2 E E^T (differs off the sphere!)
    dEg = np.zeros_like(E)
    for (a, p, n, v) in terms:
        if v > 0:
            dEg[a] += -2 * (E[p] - E[n]) / T
            dEg[p] += -2 * E[a] / T
            dEg[n] += 2 * E[a] / T
    dX = l2n_backward(dE, E, nrm)
    dX2 = l2n_backward(dEg, E, nrm)
    assert_close(dX, dX2, "both distance forms agree through the normalization", tol=1e-12)
    inpE = {"E": E.copy()}
    check_grads("triplet dE sqdiff", lambda: sum(max(t[3], 0) for t in batch_all(inpE["E"], labels, alpha)[1]) / T,
                inpE, {"E": dE})

    def loss_gram(Ev):
        Dg = 2 - 2 * Ev @ Ev.T
        tot = 0.0
        for (a, p, n, _) in terms:
            tot += max(Dg[a, p] - Dg[a, n] + alpha, 0)
        return tot / T

    inpG = {"E": E.copy()}
    check_grads("triplet dE gram", lambda: loss_gram(inpG["E"]), inpG, {"E": dEg})
    inpX = {"X": X.copy()}
    check_grads("triplet dX", lambda: triplet_loss_from_X(inpX["X"], labels, alpha), inpX, {"X": dX})
    assert_close(D, 2 - 2 * E @ E.T, "D vs gram", tol=1e-10)

    # l2_normalize VJP with a random upstream, including a nearly-zero row
    r2 = rng(7042)
    Xn = q(r2.normal(size=(3, 4)))
    Xn[2] = q(np.array([1e-3, -2e-3, 0.5e-3, 1.5e-3]), scale=2.0 ** 20)
    Yn, nn_ = l2n(Xn)
    dYn = q(r2.normal(size=Yn.shape))
    dXn = l2n_backward(dYn, Yn, nn_)
    inpN = {"X": Xn.copy()}
    check_grads("l2norm", lambda: np.sum(l2n(inpN["X"])[0] * dYn), inpN, {"X": dXn}, eps=1e-9)

    # single triplets (no normalization)
    def single(fa, fp, fn):
        return max(np.sum((fa - fp) ** 2) - np.sum((fa - fn) ** 2) + alpha, 0.0)
    for _ in range(100):
        fa = q(r2.normal(size=4) * 0.5)
        fp = q(fa + r2.normal(size=4) * 0.3)
        fn = q(fa + r2.normal(size=4) * 0.3)
        L1 = single(fa, fp, fn)
        if 0.05 < L1:
            break
    else:
        fail("single triplet should be active")
    g = {"fa": 2 * (fn - fp), "fp": 2 * (fp - fa), "fn": 2 * (fa - fn)}
    inpS = {"fa": fa.copy(), "fp": fp.copy(), "fn": fn.copy()}
    check_grads("single triplet", lambda: single(inpS["fa"], inpS["fp"], inpS["fn"]), inpS, g)

    wr = Writer("07-04_triplet_loss.txt", f"""
07-04 Steps 2-3: l2_normalize, pairwise distances and the batch-all triplet loss, with gradients.
Part 1 (batch-all, P = 2 identities x K = 3 images, 4-d embeddings, margin alpha = 0.2):
  in.X [6,4] raw encoder outputs, in.labels [6]. E = l2_normalize(X) row-wise: E_i = X_i / (||X_i|| + 1e-12)
  (for these inputs any eps <= 1e-8, inside or outside the sqrt, changes nothing at float/double tolerance).
  out.E [6,4]; out.D [6,6] = squared distances ||E_i - E_j||^2 (= 2 - 2 E E^T on the sphere).
  Valid triplets: ORDERED (a, p) with a != p, same label, and n with a different label: 6*2*3 = 36 triplets.
  loss = (1/36) * sum over ALL 36 valid triplets of max(D[a,p] - D[a,n] + alpha, 0)
    (divide by the number of valid triplets, active or not); out.active_fraction = #(term > 0)/36.
  grad.X [6,4]: d loss / d X (through the normalization). This is the robust check.
  grad.E_sqdiff [6,4]: d loss / d E if D is computed as ||E_i - E_j||^2;
  grad.E_gram [6,4]:   d loss / d E if D is computed as 2 - 2 E E^T.
  The two dE differ (they disagree off the unit sphere) but give the SAME grad.X after the normalization VJP.
  No margin term is within 1e-3 of 0 (no kinks).
Part 2 (l2_normalize VJP): in.Xn [3,4] (row 2 is nearly zero, norm ~2.7e-3), upstream in.dYn:
  out.Yn, grad.Xn = (dY - Y (Y . dY)) / (||x|| + eps)  per row.
Part 3 (one active triplet, no normalization): in.fa, in.fp, in.fn [4]:
  out.single_loss = max(||fa-fp||^2 - ||fa-fn||^2 + alpha, 0); grad.fa = 2(fn - fp), grad.fp = 2(fp - fa), grad.fn = 2(fa - fn).
Tolerance: {TOL} (grad.Xn row 2 is large, compare relatively).
""")
    wr.param("in.alpha", alpha)
    wr.tensor("in.X", X)
    wr.tensor("in.labels", labels)
    wr.tensor("out.E", E)
    wr.tensor("out.D", D)
    wr.param("out.num_triplets", T)
    wr.param("out.active_fraction", float(np.mean(active)))
    wr.param("out.loss", loss)
    wr.tensor("grad.X", dX)
    wr.tensor("grad.E_sqdiff", dE)
    wr.tensor("grad.E_gram", dEg)
    wr.tensor("in.Xn", Xn)
    wr.tensor("in.dYn", dYn)
    wr.tensor("out.Yn", Yn)
    wr.tensor("grad.Xn", dXn)
    wr.tensor("in.fa", fa)
    wr.tensor("in.fp", fp)
    wr.tensor("in.fn", fn)
    wr.param("out.single_loss", L1)
    wr.tensor("grad.fa", g["fa"])
    wr.tensor("grad.fp", g["fp"])
    wr.tensor("grad.fn", g["fn"])
    wr.save()


def gram(a):
    N, C, H, W = a.shape
    A = a.reshape(C, H * W)
    return A @ A.T


def style_cost(aS, aG):
    _, C, H, W = aG.shape
    c = 1.0 / (2 * H * W * C) ** 2
    return c * np.sum((gram(aS) - gram(aG)) ** 2)


def content_cost(aC, aG):
    _, C, H, W = aG.shape
    return np.sum((aC - aG) ** 2) / (4 * H * W * C)


def tv_loss(x):
    return np.sum((x[:, :, 1:, :] - x[:, :, :-1, :]) ** 2) + np.sum((x[:, :, :, 1:] - x[:, :, :, :-1]) ** 2)


def gen_07_04_style():
    r = rng(7043)
    C, H, W = 3, 2, 4
    aS = q(np.abs(r.normal(size=(1, C, H, W))))   # post-ReLU-like activations
    aG = q(np.abs(r.normal(size=(1, C, H, W))))
    aC = q(np.abs(r.normal(size=(1, C, H, W))))
    GS, GG = gram(aS), gram(aG)
    # independent Gram via loops
    for k in range(C):
        for k2 in range(C):
            assert_close(GG[k, k2], sum(aG[0, k, i, j] * aG[0, k2, i, j] for i in range(H) for j in range(W)), "gram")
    Js = style_cost(aS, aG)
    c = 1.0 / (2 * H * W * C) ** 2
    dGs = (4 * c * (GG - GS) @ aG.reshape(C, H * W)).reshape(aG.shape)
    Jc = content_cost(aC, aG)
    dGc = (aG - aC) / (2 * H * W * C)
    inp = {"aG": aG.copy()}
    check_grads("style", lambda: style_cost(aS, inp["aG"]), inp, {"aG": dGs})
    inp2 = {"aG": aG.copy()}
    check_grads("content", lambda: content_cost(aC, inp2["aG"]), inp2, {"aG": dGc})
    x = q(r.random(size=(1, 3, 4, 5)))
    tv = tv_loss(x)
    dtv = np.zeros_like(x)
    dh = x[:, :, 1:, :] - x[:, :, :-1, :]
    dtv[:, :, 1:, :] += 2 * dh
    dtv[:, :, :-1, :] -= 2 * dh
    dw = x[:, :, :, 1:] - x[:, :, :, :-1]
    dtv[:, :, :, 1:] += 2 * dw
    dtv[:, :, :, :-1] -= 2 * dw
    inp3 = {"x": x.copy()}
    check_grads("tv", lambda: tv_loss(inp3["x"]), inp3, {"x": dtv})
    # 2x3 hand example: A (n_C = 2, n_H*n_W = 3)
    Ah = np.array([[1.0, 2.0, 0.0], [-1.0, 1.0, 3.0]])
    Gh = Ah @ Ah.T
    assert Gh.tolist() == [[5.0, 1.0], [1.0, 11.0]]
    GhS = np.array([[4.0, 0.0], [0.0, 9.0]])
    ch = 0.5
    dAh = 4 * ch * (Gh - GhS) @ Ah
    inp4 = {"A": Ah.copy()}
    check_grads("gram hand", lambda: ch * np.sum((inp4["A"] @ inp4["A"].T - GhS) ** 2), inp4, {"A": dAh})
    wr = Writer("07-04_gram_style_content_tv.txt", f"""
07-04 Steps 12-13 (+ the total-variation stretch goal): Gram matrix, style cost, content cost, TV loss.
Activations are NCHW with N = 1: a [1, n_C=3, n_H=2, n_W=4]. A = a reshaped to [n_C, n_H*n_W] (row k = channel k
flattened row-major); Gram G = A A^T [3,3] (UNNORMALIZED; the normalization lives in the cost).
  out.gram_S = G(in.a_S), out.gram_G = G(in.a_G)
  out.J_style   = 1/(2 n_H n_W n_C)^2 * sum_{{k,k'}} (G_S - G_G)^2          (one layer, lambda = 1)
  grad.a_G_style = 4c (G_G - G_S) A_G reshaped to [1,3,2,4], c = 1/(2 n_H n_W n_C)^2
  out.J_content = 1/(4 n_H n_W n_C) * sum (a_C - a_G)^2
  grad.a_G_content = (a_G - a_C) / (2 n_H n_W n_C)
Hand example (the guide's 2x3 case): in.A_hand [2,3], in.GS_hand [2,2], J = c_hand * ||A A^T - G_S||_F^2 with
  c_hand = 0.5: out.gram_hand = A A^T, out.J_hand, grad.A_hand = 4 c (A A^T - G_S) A.
TV loss (stretch goal, gamma = 1, summed over channels, each difference counted once):
  TV(x) = sum_{{c, i < H-1, j}} (x[c,i+1,j] - x[c,i,j])^2 + sum_{{c, i, j < W-1}} (x[c,i,j+1] - x[c,i,j])^2
  in.tv_x [1,3,4,5] -> out.tv, grad.tv_x.
Tolerance: {TOL}.
""")
    wr.tensor("in.a_S", aS)
    wr.tensor("in.a_G", aG)
    wr.tensor("in.a_C", aC)
    wr.tensor("out.gram_S", GS)
    wr.tensor("out.gram_G", GG)
    wr.param("out.J_style", Js)
    wr.tensor("grad.a_G_style", dGs)
    wr.param("out.J_content", Jc)
    wr.tensor("grad.a_G_content", dGc)
    wr.tensor("in.A_hand", Ah)
    wr.tensor("in.GS_hand", GhS)
    wr.param("in.c_hand", ch)
    wr.tensor("out.gram_hand", Gh)
    wr.param("out.J_hand", ch * np.sum((Gh - GhS) ** 2))
    wr.tensor("grad.A_hand", dAh)
    wr.tensor("in.tv_x", x)
    wr.param("out.tv", tv)
    wr.tensor("grad.tv_x", dtv)
    wr.save()


def generate():
    gen_07_01_conv()
    gen_07_01_im2col()
    gen_07_01_pooling()
    gen_07_01_bn2d()
    gen_07_02_gap_depthwise()
    gen_07_02_block("07-02_basic_block_identity.txt", 4, 4, 1, False, 7022)
    gen_07_02_block("07-02_basic_block_projection.txt", 4, 6, 2, True, 7023)
    gen_07_02_counts()
    gen_07_03_convT()
    gen_07_03_concat_pixel_ce()
    gen_07_03_iou()
    gen_07_03_nms()
    gen_07_03_ap()
    gen_07_03_yolo()
    gen_07_04_triplet()
    gen_07_04_style()
