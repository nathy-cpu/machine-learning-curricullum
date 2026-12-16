"""Shared helpers for the classical-ML answer-key generators (01-xx, 02-xx, 03-xx, 04-01 gemm,
04-02, 09-01, 09-02).

File format (shared with the DL generators):
    # comment lines
    param <name> <number>
    text <name> <string>
    tensor <name> <ndim> <d0> <d1> ...
    <values, row-major, %.17g, at most 6 per line>
"""

import os
import numpy as np

CHECKS_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

WRITTEN = []


class CheckFailed(AssertionError):
    pass


def require(cond, msg):
    if not cond:
        raise CheckFailed(msg)


def fmt(v):
    v = float(v)
    if not np.isfinite(v):
        raise CheckFailed("refusing to write non-finite value %r" % v)
    s = "%.17g" % v
    if s == "-0":
        s = "0"
    return s


class CheckFile:
    def __init__(self, name, comments):
        self.name = name
        self.lines = []
        for c in comments.strip("\n").split("\n"):
            c = c.rstrip()
            self.lines.append("# " + c if c else "#")

    def comment(self, text):
        for c in text.strip("\n").split("\n"):
            c = c.rstrip()
            self.lines.append("# " + c if c else "#")

    def param(self, name, value):
        self.lines.append("param %s %s" % (name, fmt(value)))

    def text(self, name, s):
        require("\n" not in s, "text value must be one line")
        require(s != "" and s == s.strip(), "text value must be non-empty without surrounding blanks: %r" % s)
        self.lines.append("text %s %s" % (name, s))

    def tensor(self, name, arr):
        a = np.asarray(arr, dtype=np.float64)
        if a.ndim == 0:
            a = a.reshape(1)
        self.lines.append("tensor %s %d %s" % (name, a.ndim, " ".join(str(d) for d in a.shape)))
        flat = a.reshape(-1)
        for k in range(0, flat.size, 6):
            self.lines.append(" ".join(fmt(v) for v in flat[k:k + 6]))

    def write(self):
        path = os.path.join(CHECKS_DIR, self.name)
        data = "\n".join(self.lines) + "\n"
        require(len(data.encode()) < 50_000, "%s is too large (%d bytes)" % (self.name, len(data)))
        with open(path, "w") as f:
            f.write(data)
        WRITTEN.append((self.name, len(data)))


# ----------------------------------------------------------------------------------------------
# verification helpers
# ----------------------------------------------------------------------------------------------

def close(a, b, rtol=1e-12, atol=1e-12, what=""):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    require(a.shape == b.shape, "%s: shape mismatch %s vs %s" % (what, a.shape, b.shape))
    ok = np.all(np.abs(a - b) <= atol + rtol * np.maximum(np.abs(a), np.abs(b)))
    if not ok:
        raise CheckFailed("%s: mismatch, max abs diff %g\n%s\n%s" % (what, np.max(np.abs(a - b)), a, b))


def fd_grad(f, params, h=1e-5):
    """Central finite differences of scalar f(params) w.r.t. every array in the dict `params`
    (arrays are perturbed in place and restored)."""
    grads = {}
    for k, p in params.items():
        g = np.zeros_like(p, dtype=np.float64)
        it = np.nditer(p, flags=["multi_index"])
        for _ in it:
            idx = it.multi_index
            old = p[idx]
            p[idx] = old + h
            fp = f()
            p[idx] = old - h
            fm = f()
            p[idx] = old
            g[idx] = (fp - fm) / (2 * h)
        grads[k] = g
    return grads


def check_grads(analytic, numeric, what, tol=1e-6, floor=1e-7):
    """Element-wise relative error |a-n| / max(|a|,|n|) < tol, where entries with both |a|,|n|
    below `floor` are compared absolutely (they are essentially zero)."""
    for k in analytic:
        a = np.asarray(analytic[k], dtype=np.float64)
        n = np.asarray(numeric[k], dtype=np.float64)
        require(a.shape == n.shape, "%s/%s: grad shape mismatch %s vs %s" % (what, k, a.shape, n.shape))
        denom = np.maximum(np.maximum(np.abs(a), np.abs(n)), floor)
        rel = np.abs(a - n) / denom
        worst = float(np.max(rel)) if rel.size else 0.0
        require(worst < tol, "%s: gradient check failed for %s, worst rel err %g\nanalytic\n%s\nnumeric\n%s"
                % (what, k, worst, a, n))


def rng(seed):
    return np.random.default_rng(seed)


def stable_log1pexp(z):
    """log(1 + e^z), stable."""
    z = np.asarray(z, dtype=np.float64)
    return np.maximum(z, 0) + np.log1p(np.exp(-np.abs(z)))


def stable_sigmoid(z):
    z = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def sign_normalize_columns(V):
    """Flip each column so that its largest-magnitude component is positive (ties: first index)."""
    V = V.copy()
    for k in range(V.shape[1]):
        i = int(np.argmax(np.abs(V[:, k])))
        if V[i, k] < 0:
            V[:, k] = -V[:, k]
    return V
