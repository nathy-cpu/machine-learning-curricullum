"""Shared helpers for the deep-learning answer-key generators (gen_dl*.py).

Everything here is float64 numpy. Nothing in this file is meant to be read as a C++
solution; it is a test oracle.
"""
import os
import numpy as np

CHECKS_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

WRITTEN = []


class SelfCheckError(AssertionError):
    pass


def fail(msg):
    raise SelfCheckError(msg)


# --------------------------------------------------------------------------- values

def q(x, scale=1024.0):
    """Round to a multiple of 1/scale: exactly representable in float32 and float64,
    so the float and double builds start from bit-identical inputs."""
    return np.round(np.asarray(x, dtype=np.float64) * scale) / scale


def rng(seed):
    return np.random.default_rng(seed)


def distinct_values(r, shape, step=0.0625, offset=0.0):
    """Random permutation of distinct multiples of `step` (no ties anywhere)."""
    n = int(np.prod(shape))
    vals = (np.arange(n) - n // 2) * step + offset
    return q(r.permutation(vals).reshape(shape))


# --------------------------------------------------------------------------- writer

def _fmt(v):
    v = float(v)
    if v == 0.0:
        v = 0.0  # no "-0"
    return "%.17g" % v


class Writer:
    def __init__(self, filename, header):
        self.path = os.path.join(CHECKS_DIR, filename)
        self.lines = []
        for h in header.strip("\n").split("\n"):
            self.lines.append("# " + h if h.strip() else "#")
        self.names = set()

    def _name(self, name):
        if name in self.names:
            fail(f"{self.path}: duplicate name {name}")
        if any(c.isspace() for c in name):
            fail(f"bad name {name!r}")
        self.names.add(name)

    def comment(self, text):
        for t in text.strip("\n").split("\n"):
            self.lines.append("# " + t if t.strip() else "#")

    def param(self, name, value):
        self._name(name)
        if not np.isfinite(float(value)):
            fail(f"non-finite param {name}")
        self.lines.append(f"param {name} {_fmt(value)}")

    def text(self, name, s):
        self._name(name)
        if "\n" in s:
            fail("text must be one line")
        self.lines.append(f"text {name} {s}")

    def tensor(self, name, arr):
        self._name(name)
        a = np.asarray(arr, dtype=np.float64)
        if not np.all(np.isfinite(a)):
            fail(f"non-finite tensor {name}")
        dims = " ".join(str(d) for d in a.shape)
        self.lines.append(f"tensor {name} {a.ndim} {dims}".rstrip())
        flat = a.reshape(-1)
        for i in range(0, flat.size, 6):
            self.lines.append(" ".join(_fmt(v) for v in flat[i:i + 6]))

    def save(self):
        data = "\n".join(self.lines) + "\n"
        if len(data.encode()) > 50 * 1024:
            fail(f"{self.path} is {len(data)} bytes (> 50 KB)")
        with open(self.path, "w") as f:
            f.write(data)
        WRITTEN.append((os.path.basename(self.path), len(data)))


# --------------------------------------------------------------------------- checking

def rel_err(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na + nb < 1e-300:
        return 0.0
    return float(np.linalg.norm(a - b) / (na + nb))


def assert_close(a, b, label, tol=1e-12):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        fail(f"[{label}] shape mismatch {a.shape} vs {b.shape}")
    scale = max(1.0, float(np.max(np.abs(b))) if b.size else 1.0)
    d = float(np.max(np.abs(a - b))) if a.size else 0.0
    if d > tol * scale:
        fail(f"[{label}] max abs diff {d:.3e} > {tol:.1e} * {scale:.3g}")


def numgrad(f, x, eps):
    g = np.zeros_like(x)
    flat = x.reshape(-1)
    gf = g.reshape(-1)
    for i in range(flat.size):
        orig = flat[i]
        flat[i] = orig + eps
        fp = f()
        flat[i] = orig - eps
        fm = f()
        flat[i] = orig
        gf[i] = (fp - fm) / (2.0 * eps)
    return g


def check_grads(label, f, inputs, analytic, eps=1e-6, tol=1e-6):
    """f() -> scalar; it must read the arrays in `inputs` (mutated in place).
    analytic: dict name -> gradient array. Central differences, float64,
    relative error ||g - g_num|| / (||g|| + ||g_num||) < tol."""
    for name, g in analytic.items():
        x = inputs[name]
        if x.shape != np.shape(g):
            fail(f"[{label}] grad shape {np.shape(g)} != input shape {x.shape} for {name}")
        gn = numgrad(f, x, eps)
        e = rel_err(g, gn)
        if not e < tol:
            fail(f"[{label}] gradient check failed for {name}: rel err {e:.3e}")
    return True


def sigmoid(z):
    z = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def bce_logits_elem(z, y):
    return np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z)))


# --------------------------------------------------------------------------- convolution

def out_size(n, f, p, s):
    return (n + 2 * p - f) // s + 1


def conv2d_loops(x, w, b, s, p):
    """Reference: explicit loops, bounds checks instead of padding. w: [K, C, f, f]."""
    N, C, H, W = x.shape
    K, C2, fh, fw = w.shape
    assert C == C2
    Ho, Wo = out_size(H, fh, p, s), out_size(W, fw, p, s)
    y = np.zeros((N, K, Ho, Wo))
    for n in range(N):
        for k in range(K):
            for i in range(Ho):
                for j in range(Wo):
                    acc = 0.0 if b is None else b[k]
                    for c in range(C):
                        for u in range(fh):
                            h = s * i + u - p
                            if h < 0 or h >= H:
                                continue
                            for v in range(fw):
                                ww = s * j + v - p
                                if ww < 0 or ww >= W:
                                    continue
                                acc += w[k, c, u, v] * x[n, c, h, ww]
                    y[n, k, i, j] = acc
    return y


def conv2d_backward_loops(x, w, s, p, dy):
    N, C, H, W = x.shape
    K, _, fh, fw = w.shape
    _, _, Ho, Wo = dy.shape
    dx = np.zeros_like(x)
    dw = np.zeros_like(w)
    db = np.zeros(K)
    for n in range(N):
        for k in range(K):
            for i in range(Ho):
                for j in range(Wo):
                    g = dy[n, k, i, j]
                    db[k] += g
                    for c in range(C):
                        for u in range(fh):
                            h = s * i + u - p
                            if h < 0 or h >= H:
                                continue
                            for v in range(fw):
                                ww = s * j + v - p
                                if ww < 0 or ww >= W:
                                    continue
                                dw[k, c, u, v] += g * x[n, c, h, ww]
                                dx[n, c, h, ww] += g * w[k, c, u, v]
    return dx, dw, db


def im2col(x1, f, p, s):
    """One image x1 [C, H, W] -> cols [(C*f*f), (Ho*Wo)].
    Row index r = c*f*f + u*f + v, column index = i*Wo + j."""
    C, H, W = x1.shape
    Ho, Wo = out_size(H, f, p, s), out_size(W, f, p, s)
    xp = np.zeros((C, H + 2 * p, W + 2 * p))
    xp[:, p:p + H, p:p + W] = x1
    cols = np.zeros((C, f, f, Ho, Wo))
    for u in range(f):
        for v in range(f):
            cols[:, u, v] = xp[:, u:u + s * (Ho - 1) + 1:s, v:v + s * (Wo - 1) + 1:s]
    return cols.reshape(C * f * f, Ho * Wo)


def col2im(cols, C, H, W, f, p, s):
    Ho, Wo = out_size(H, f, p, s), out_size(W, f, p, s)
    c6 = cols.reshape(C, f, f, Ho, Wo)
    xp = np.zeros((C, H + 2 * p, W + 2 * p))
    for u in range(f):
        for v in range(f):
            xp[:, u:u + s * (Ho - 1) + 1:s, v:v + s * (Wo - 1) + 1:s] += c6[:, u, v]
    return xp[:, p:p + H, p:p + W].copy()


def conv2d(x, w, b, s, p):
    """Fast path: im2col + matmul per image."""
    N, C, H, W = x.shape
    K, _, f, _ = w.shape
    Ho, Wo = out_size(H, f, p, s), out_size(W, f, p, s)
    wm = w.reshape(K, -1)
    y = np.zeros((N, K, Ho, Wo))
    for n in range(N):
        y[n] = (wm @ im2col(x[n], f, p, s)).reshape(K, Ho, Wo)
    if b is not None:
        y += b[None, :, None, None]
    return y


def conv2d_backward(x, w, s, p, dy):
    N, C, H, W = x.shape
    K, _, f, _ = w.shape
    wm = w.reshape(K, -1)
    dx = np.zeros_like(x)
    dwm = np.zeros_like(wm)
    for n in range(N):
        cols = im2col(x[n], f, p, s)
        dyn = dy[n].reshape(K, -1)
        dwm += dyn @ cols.T
        dx[n] = col2im(wm.T @ dyn, C, H, W, f, p, s)
    return dx, dwm.reshape(w.shape), dy.sum(axis=(0, 2, 3))


def conv_transpose2d_loops(x, w, b, s, p):
    """x: [N, Cin, H, W], w: [Cin, Cout, f, f] (ConvTranspose2d layout).
    Each input value scatters x * w[ci, :, :, :] to out[:, s*i+u-p, s*j+v-p]."""
    N, Ci, H, W = x.shape
    Ci2, Co, f, _ = w.shape
    assert Ci == Ci2
    Ho, Wo = (H - 1) * s - 2 * p + f, (W - 1) * s - 2 * p + f
    y = np.zeros((N, Co, Ho, Wo))
    for n in range(N):
        for ci in range(Ci):
            for i in range(H):
                for j in range(W):
                    for co in range(Co):
                        for u in range(f):
                            h = s * i + u - p
                            if h < 0 or h >= Ho:
                                continue
                            for v in range(f):
                                ww = s * j + v - p
                                if ww < 0 or ww >= Wo:
                                    continue
                                y[n, co, h, ww] += x[n, ci, i, j] * w[ci, co, u, v]
    if b is not None:
        y += b[None, :, None, None]
    return y


# --------------------------------------------------------------------------- batch norm

def bn_forward(z, gamma, beta, eps=1e-5):
    """z: [m, n]; per-column statistics, biased variance."""
    mu = z.mean(axis=0)
    var = ((z - mu) ** 2).mean(axis=0)
    inv = 1.0 / np.sqrt(var + eps)
    zhat = (z - mu) * inv
    return gamma * zhat + beta, zhat, mu, var, inv


def bn_backward(dout, zhat, gamma, inv):
    m = dout.shape[0]
    dbeta = dout.sum(axis=0)
    dgamma = (dout * zhat).sum(axis=0)
    dzh = dout * gamma
    dz = inv / m * (m * dzh - dzh.sum(axis=0) - zhat * (dzh * zhat).sum(axis=0))
    return dz, dgamma, dbeta


def nchw_to_rows(x):
    N, C, H, W = x.shape
    return x.transpose(0, 2, 3, 1).reshape(-1, C)


def rows_to_nchw(r, shape):
    N, C, H, W = shape
    return r.reshape(N, H, W, C).transpose(0, 3, 1, 2).copy()


def bn2d_forward(x, gamma, beta, eps=1e-5):
    out, zhat, mu, var, inv = bn_forward(nchw_to_rows(x), gamma, beta, eps)
    return rows_to_nchw(out, x.shape), rows_to_nchw(zhat, x.shape), mu, var, inv


def bn2d_backward(dout, xhat, gamma, inv):
    dz, dg, db = bn_backward(nchw_to_rows(dout), nchw_to_rows(xhat), gamma, inv)
    return rows_to_nchw(dz, dout.shape), dg, db
