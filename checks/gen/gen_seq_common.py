"""Shared helpers for the 08-xx answer-key generators (file writer, finite differences)."""
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DIR = os.path.join(ROOT, "checks")


def fmt(v):
    if isinstance(v, (bool, np.bool_)):
        return str(int(v))
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    return "%.17g" % float(v)


class CheckFile:
    """Writes one answer-key file in the shared line-oriented format."""

    def __init__(self, name):
        self.name = name
        self.lines = []

    def comment(self, *lines):
        for block in lines:
            for ln in block.split("\n"):
                self.lines.append(("# " + ln).rstrip())

    def param(self, name, v):
        self.lines.append("param %s %s" % (name, fmt(v)))

    def text(self, name, s):
        assert "\n" not in s
        self.lines.append("text %s %s" % (name, s))

    def tensor(self, name, arr, integer=None):
        a = np.asarray(arr)
        if integer is None:
            integer = np.issubdtype(a.dtype, np.integer) or a.dtype == np.bool_
        if a.ndim == 0:
            a = a.reshape(1)
        self.lines.append("tensor %s %d %s" % (name, a.ndim, " ".join(str(d) for d in a.shape)))
        flat = a.reshape(-1)
        if integer:
            vals = [str(int(v)) for v in flat]
        else:
            assert np.all(np.isfinite(flat.astype(np.float64))), name
            vals = ["%.17g" % float(v) for v in flat]
        for i in range(0, len(vals), 6):
            self.lines.append(" ".join(vals[i:i + 6]))

    def save(self):
        os.makedirs(OUT_DIR, exist_ok=True)
        path = os.path.join(OUT_DIR, self.name)
        data = "\n".join(self.lines) + "\n"
        assert len(data) < 52000, "%s too large (%d bytes)" % (self.name, len(data))
        with open(path, "w", encoding="utf-8") as f:
            f.write(data)
        print("wrote checks/%s (%d bytes)" % (self.name, len(data)))


def num_grad(f, x, h=1e-6):
    """Central-difference gradient of scalar f() w.r.t. array x (modified in place, restored)."""
    g = np.zeros_like(x, dtype=np.float64)
    it = np.nditer(x, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        old = x[i]
        x[i] = old + h
        fp = f()
        x[i] = old - h
        fm = f()
        x[i] = old
        g[i] = (fp - fm) / (2 * h)
    return g


def rel_err(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    den = np.linalg.norm(a) + np.linalg.norm(b)
    if den == 0:
        return 0.0
    return np.linalg.norm(a - b) / den


def check_grads(f, params, grads, label, tol=1e-6):
    """Compare analytic grads (dict name->array) with central differences of scalar f()."""
    for k, x in params.items():
        n = num_grad(f, x)
        e = rel_err(grads[k], n)
        if not (e < tol):
            raise AssertionError("%s: gradient check failed for %s (rel err %.3e)" % (label, k, e))


def require(cond, msg):
    if not cond:
        raise AssertionError(msg)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def log_softmax(z, axis=-1):
    m = z.max(axis=axis, keepdims=True)
    return z - m - np.log(np.exp(z - m).sum(axis=axis, keepdims=True))
