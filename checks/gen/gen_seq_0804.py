"""08-04 answer keys: FFT vs DFT, STFT log-power, WAV bytes, mel filterbank, label construction."""
import io
import math
import struct
import wave

import numpy as np

from gen_seq_common import CheckFile, require

FS, WIN, HOP, NFFT = 16000, 400, 160, 512
EPS = 1e-10


def fft_iter(x):
    """Iterative radix-2 Cooley-Tukey (bit reversal + butterflies), e^{-2 pi i k n / N}."""
    a = np.array(x, dtype=np.complex128)
    n = len(a)
    require(n & (n - 1) == 0, "power of two")
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j |= bit
        if i < j:
            a[i], a[j] = a[j], a[i]
    length = 2
    while length <= n:
        w = np.exp(-2j * np.pi * np.arange(length // 2) / length)
        for s in range(0, n, length):
            for k in range(length // 2):
                u = a[s + k]
                v = a[s + k + length // 2] * w[k]
                a[s + k] = u + v
                a[s + k + length // 2] = u - v
        length *= 2
    return a


def dft_naive(x):
    x = np.asarray(x, dtype=np.complex128)
    n = len(x)
    out = np.zeros(n, dtype=np.complex128)
    for k in range(n):
        s = 0j
        for t in range(n):
            s += x[t] * complex(math.cos(-2 * math.pi * k * t / n), math.sin(-2 * math.pi * k * t / n))
        out[k] = s
    return out


def gen_fft():
    rng = np.random.default_rng(80401)
    cf = CheckFile("08-04_fft.txt")
    cf.comment(
        "08-04 Step 2 (radix-2 FFT vs naive DFT). Forward transform X_k = sum_n x_n exp(-2 pi i k n / N),",
        "no normalization (the inverse would carry the 1/N). Complex values are split into .re / .im tensors.",
        "Cases: x8 (N = 8 complex), x16 (N = 16 complex), r16 (N = 16 real input, imaginary part 0),",
        "tone16: x_n = cos(2 pi 3 n / 16) -> X_3 = X_13 = 8, all other bins 0 (up to rounding).",
        "Parseval: sum |x|^2 = (1/N) sum |X|^2 (out.*_energy is sum |x|^2).",
        "Tolerance: ~1e-12 absolute in double, ~1e-5 relative to max |X| in float.",
    )
    cases = {
        "x8": rng.normal(0, 1, 8) + 1j * rng.normal(0, 1, 8),
        "x16": rng.normal(0, 1, 16) + 1j * rng.normal(0, 1, 16),
        "r16": rng.normal(0, 1, 16) + 0j,
        "tone16": np.cos(2 * np.pi * 3 * np.arange(16) / 16) + 0j,
    }
    for name, x in cases.items():
        X = fft_iter(x)
        require(np.allclose(X, dft_naive(x), atol=1e-12), "fft vs dft " + name)
        require(np.allclose(X, np.fft.fft(x), atol=1e-12), "fft vs numpy " + name)
        require(abs((abs(x) ** 2).sum() - (abs(X) ** 2).sum() / len(x)) < 1e-12, "parseval")
        if name == "tone16":
            X = np.where(abs(X) < 1e-12, 0.0, X)   # print exact zeros for rounding noise
            X = np.round(X.real, 12) + 1j * np.round(X.imag, 12)
            require(np.allclose(abs(X), [8 if k in (3, 13) else 0 for k in range(16)], atol=1e-12), "tone")
        cf.tensor("in.%s.re" % name, x.real)
        cf.tensor("in.%s.im" % name, x.imag)
        cf.tensor("out.%s_X.re" % name, X.real)
        cf.tensor("out.%s_X.im" % name, X.imag)
        cf.param("out.%s_energy" % name, float((abs(x) ** 2).sum()))
    cf.save()


def hann(L):
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(L) / (L - 1))


def make_signal():
    rng = np.random.default_rng(80402)
    n = np.arange(2000)
    x = 0.5 * np.sin(2 * np.pi * 1000 * n / FS) + 0.25 * np.sin(2 * np.pi * 2750 * n / FS + 0.4) \
        + 0.01 * rng.normal(0, 1, n.size)
    return np.clip(np.round(x * 32768), -32768, 32767).astype(np.int64)


def stft_logpow(x):
    nfr = 1 + (len(x) - WIN) // HOP
    w = hann(WIN)
    out = np.zeros((nfr, NFFT // 2 + 1))
    for f in range(nfr):
        buf = np.zeros(NFFT)
        buf[:WIN] = x[f * HOP:f * HOP + WIN] * w
        X = np.fft.rfft(buf)
        out[f] = np.log(np.abs(X) ** 2 + EPS)
    return out


def gen_stft():
    s16 = make_signal()
    x = s16 / 32768.0
    S = stft_logpow(x)
    nfr = S.shape[0]
    require(nfr == 11, "frame count")
    # independent: our own FFT for every frame, plus naive DFT for frame 5
    w = np.array([0.5 - 0.5 * math.cos(2 * math.pi * i / 399) for i in range(400)])
    for f in range(nfr):
        buf = np.concatenate([x[160 * f:160 * f + 400] * w, np.zeros(112)])
        X = fft_iter(buf)[:257]
        require(np.allclose(np.log(np.abs(X) ** 2 + EPS), S[f], atol=1e-9), "stft own fft")
        if f == 5:
            Xn = dft_naive(buf)[:257]
            require(np.allclose(np.log(np.abs(Xn) ** 2 + EPS), S[f], atol=1e-8), "stft dft")
    peaks = S.argmax(1)
    require(np.all(peaks == 32), "1 kHz peak at bin 32")
    idx = np.array([0, 1, 100, 199, 200, 399])
    cf = CheckFile("08-04_stft.txt")
    cf.comment(
        "08-04 Step 3 (STFT, log power). Signal: 2000 int16 samples at 16 kHz (in.samples), x[n] = s[n] / 32768.",
        "(Generated as 0.5 sin(2 pi 1000 n/fs) + 0.25 sin(2 pi 2750 n/fs + 0.4) + small noise, then quantized;",
        "use the given integers, not the formula.)",
        "Frames: 400 samples, hop 160, NO padding of the signal: frame f covers x[160 f .. 160 f + 399];",
        "  number of frames = 1 + floor((2000 - 400) / 160) = 11.",
        "Window: symmetric Hann w[n] = 0.5 - 0.5 cos(2 pi n / 399), n = 0..399 (out.window_at, at in.window_idx).",
        "Each windowed frame is zero-padded AT THE END to n_fft = 512, FFT'd (no normalization), and the",
        "257 bins k = 0..256 kept: logpow[f][k] = ln(|X_k|^2 + 1e-10) (natural log; eps = 1e-10).",
        "Bin k is frequency k * 16000 / 512 = 31.25 k Hz, so 1 kHz is bin 32 (out.peak_bin, every frame).",
        "out.logpow_frames holds frames 0, 5 and 10 (rows in that order). The noise keeps every bin far above",
        "eps, so another small eps (e.g. 1e-12) changes nothing visible.",
        "Tolerance: ~1e-9 absolute in double; ~1e-3 absolute in float (low-power bins are the most sensitive).",
    )
    cf.tensor("in.samples", s16)
    cf.param("out.num_frames", nfr)
    cf.tensor("in.window_idx", idx)
    cf.tensor("out.window_at", hann(WIN)[idx])
    cf.tensor("out.peak_bin", peaks)
    cf.tensor("out.logpow_frames", S[[0, 5, 10]])
    cf.save()
    return S


# ---------------------------------------------------------------------------------------------
# WAV
# ---------------------------------------------------------------------------------------------
def wav_bytes(samples, extra_chunks=()):
    data = struct.pack("<%dh" % len(samples), *samples)
    fmt = struct.pack("<HHIIHH", 1, 1, FS, FS * 2, 2, 16)
    body = b"WAVE" + b"fmt " + struct.pack("<I", 16) + fmt
    for cid, payload in extra_chunks:
        body += cid + struct.pack("<I", len(payload)) + payload + (b"\x00" if len(payload) % 2 else b"")
    body += b"data" + struct.pack("<I", len(data)) + data
    return b"RIFF" + struct.pack("<I", len(body)) + body


def parse_wav(b):
    """Independent chunk walker."""
    require(b[:4] == b"RIFF" and b[8:12] == b"WAVE", "magic")
    pos, fmt, data = 12, None, None
    while pos + 8 <= len(b):
        cid = b[pos:pos + 4]
        size = int.from_bytes(b[pos + 4:pos + 8], "little")
        payload = b[pos + 8:pos + 8 + size]
        if cid == b"fmt ":
            fmt = payload
        elif cid == b"data":
            data = payload
        pos += 8 + size + (size & 1)
    af, ch, sr, br, ba, bits = struct.unpack("<HHIIHH", fmt[:16])
    require((af, ch, sr, bits) == (1, 1, FS, 16), "fmt")
    return [int.from_bytes(data[i:i + 2], "little", signed=True) for i in range(0, len(data), 2)]


def to_int16(v):
    r = math.floor(abs(v) * 32768 + 0.5) * (1 if v >= 0 else -1)   # round half away from zero
    return max(-32768, min(32767, r))


def gen_wav():
    cf = CheckFile("08-04_wav.txt")
    cf.comment(
        "08-04 Step 1 (WAV reader/writer). Files are given as hex strings (text in.*_hex, 2 hex digits per byte).",
        "All are RIFF/WAVE, PCM (format 1), mono, 16 kHz, 16-bit, little-endian.",
        "Decoding: int16 s -> float s / 32768 (range [-1, 1)).",
        "fileA: the minimal 44-byte header + 8 samples (also exactly what write_wav should emit for those",
        "  samples: RIFF size = 36 + data bytes, fmt size 16, byte rate 32000, block align 2).",
        "fileB: an odd-sized LIST chunk (5 bytes + 1 pad byte) between 'fmt ' and 'data'; the reader must skip",
        "  it including the pad byte. RIFF size = file length - 8.",
        "Writer float -> int16 convention used here: s = round_half_away_from_zero(x * 32768), clamped to",
        "  [-32768, 32767] (so 1.0 -> 32767 and reading-then-writing is bit-exact). out.write_int16 lists the",
        "  results for in.write_floats; out.fileC_hex is write_wav of those floats.",
        "  (Scaling by 32767 or truncating instead of rounding gives different values, e.g. for 0.1.)",
        "Tolerance: exact (integers / bytes); floats are exact in float32 too.",
    )
    sA = [0, 1, -1, 32767, -32768, 1000, -12345, 256]
    bA = wav_bytes(sA)
    require(len(bA) == 44 + 16, "44-byte header")
    sB = [3, -3, 20000, -20000, 7]
    bB = wav_bytes(sB, [(b"LIST", b"INFOx")])
    for b, s in [(bA, sA), (bB, sB)]:
        require(parse_wav(b) == s, "own parser")
        with wave.open(io.BytesIO(b)) as wf:
            require(wf.getnchannels() == 1 and wf.getframerate() == FS and wf.getsampwidth() == 2, "wave")
            require(list(struct.unpack("<%dh" % len(s), wf.readframes(len(s)))) == s, "wave module")
    floats = [0.0, 0.5, -0.5, 0.1, -0.1, 0.25003, 0.99999, 1.0, 1.5, -1.0, -2.0, 1.0 / 32768]
    ints = [to_int16(v) for v in floats]
    require(ints[3] == 3277 and ints[7] == 32767 and ints[9] == -32768, "to_int16")
    bC = wav_bytes(ints)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:   # stdlib writer as the independent reference
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(FS)
        wf.writeframes(struct.pack("<%dh" % len(ints), *ints))
    require(buf.getvalue() == bC, "wave writer matches")
    cf.text("in.fileA_hex", bA.hex())
    cf.param("out.fileA_num_samples", len(sA))
    cf.tensor("out.fileA_int16", np.array(sA))
    cf.tensor("out.fileA_float", np.array(sA) / 32768.0)
    cf.text("in.fileB_hex", bB.hex())
    cf.param("out.fileB_riff_size", len(bB) - 8)
    cf.tensor("out.fileB_int16", np.array(sB))
    cf.tensor("out.fileB_float", np.array(sB) / 32768.0)
    cf.tensor("in.write_floats", np.array(floats))
    cf.tensor("out.write_int16", np.array(ints))
    cf.text("out.fileC_hex", bC.hex())
    cf.save()


# ---------------------------------------------------------------------------------------------
# Mel filterbank
# ---------------------------------------------------------------------------------------------
def hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f) / 700.0)


def mel_to_hz(m):
    return 700.0 * (10.0 ** (np.asarray(m) / 2595.0) - 1.0)


def mel_fb(n_mels=40, fmin=0.0, fmax=8000.0):
    edges = mel_to_hz(np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2))
    fk = np.arange(NFFT // 2 + 1) * FS / NFFT
    W = np.zeros((n_mels, fk.size))
    for m in range(n_mels):
        lo, c, hi = edges[m], edges[m + 1], edges[m + 2]
        up = (fk - lo) / (c - lo)
        down = (hi - fk) / (hi - c)
        W[m] = np.maximum(0.0, np.minimum(up, down))
    return edges, W


def gen_mel():
    edges, W = mel_fb()
    # independent loop implementation
    for m in range(40):
        for k in range(257):
            f = k * 31.25
            lo, c, hi = edges[m], edges[m + 1], edges[m + 2]
            if lo <= f <= c:
                w = (f - lo) / (c - lo)
            elif c < f <= hi:
                w = (hi - f) / (hi - c)
            else:
                w = 0.0
            require(abs(w - W[m, k]) < 1e-14, "mel loop")
    require(np.all(W.sum(1) > 0), "no empty filter")
    nz = np.argwhere(W > 0)
    trip = np.array([[m, k, W[m, k]] for m, k in nz])
    power = 1.0 + np.arange(257) / 256.0
    E = W @ power
    cf = CheckFile("08-04_mel.txt")
    cf.comment(
        "08-04 Background 'Log-mel' / Step 3 mel_filterbank(40, 512, 16000).",
        "mel(f) = 2595 log10(1 + f/700); 42 points equally spaced in mel from mel(0) to mel(8000), converted",
        "back to Hz: out.edges_hz[0..41]. Filter m (0-based, m = 0..39) is a triangle with lower edge",
        "edges_hz[m], peak 1 at edges_hz[m+1], upper edge edges_hz[m+2], evaluated at the bin frequencies",
        "f_k = k * 16000 / 512 (k = 0..256):  w = max(0, min((f_k - lo)/(c - lo), (hi - f_k)/(hi - c))).",
        "No area normalization (peak height 1). This is the HTK-style continuous triangle (librosa htk=True,",
        "norm=None). Implementations that first round the edges to FFT bins (floor((n_fft+1) f / fs)) give",
        "different weights; the guide does not fix this, so compare only if you chose this variant.",
        "out.fb_nonzero: one row per nonzero weight: (filter m, bin k, weight), sorted by m then k.",
        "Application test: power[k] = 1 + k/256 -> out.mel_energy = W power (40 values), out.log_mel = ln(E + 1e-10).",
        "Tolerance: 1e-12 (double), 1e-5 relative (float).",
    )
    cf.tensor("out.edges_hz", edges)
    cf.param("out.num_nonzero", len(trip))
    cf.tensor("out.fb_nonzero", trip)
    cf.tensor("out.mel_energy", E)
    cf.tensor("out.log_mel", np.log(E + EPS))
    cf.save()


# ---------------------------------------------------------------------------------------------
# Frame/step arithmetic and labels
# ---------------------------------------------------------------------------------------------
def gen_labels():
    def nframes(n):
        return 1 + (n - WIN) // HOP

    def ty(tx, k=15, s=4):
        return (tx - k) // s + 1

    lens = np.array([400, 559, 560, 16000, 160000])
    frs = np.array([nframes(n) for n in lens])
    txs = np.array([15, 18, 19, 98, 998, 1000])
    tys = np.array([ty(t) for t in txs])
    require(nframes(160000) == 998 and ty(998) == 246 and ty(98) == 21, "frame arithmetic")
    N = 160000
    Tx = nframes(N)
    Ty = ty(Tx)
    ends = np.array([23456, 70000, 75000, 153700])
    frame = ends // HOP
    step = frame // 4
    step_course = ends * Ty // N
    y = np.zeros(Ty, dtype=np.int64)
    for st in step:
        y[st:min(Ty, st + 10)] = 1
    # independent: per-step test
    y2 = np.array([int(any(0 <= j - (e // 640) < 10 for e in ends)) for j in range(Ty)])
    require(np.array_equal(y, y2), "labels")
    cf = CheckFile("08-04_labels.txt")
    cf.comment(
        "08-04 Steps 3, 5, 7 (frame / output-step arithmetic and per-step labels).",
        "STFT frames without padding: n_frames(n) = 1 + floor((n - 400) / 160)  (out.num_frames for in.num_samples).",
        "Conv1d k = 15, s = 4, no padding: T_y = floor((T_x - 15) / 4) + 1  (out.Ty for in.Tx).",
        "Labels for a 10 s clip (160000 samples -> T_x = 998 frames -> T_y = 246 steps), positives ending at",
        "sample indices in.end_samples. Conversion used (sample -> frame -> step, as in the guide's Step 5):",
        "  frame = floor(end / 160)  (the last frame that STARTS at or before the end sample),",
        "  step  = floor(frame / 4)  (= floor(end / 640)),",
        "  y[step .. step + 9] = 1 (10 steps), cut at T_y; overlapping windows just stay 1.",
        "The guide leaves this mapping open; the course notebook instead uses step = floor(end * T_y / N)",
        "  (out.step_course) and starts the 1s at step + 1. The two differ by up to ~4 steps at the end of the clip,",
        "  so the unit test 'within one output step' depends on which mapping you pick.",
        "Tolerance: exact (integers).",
    )
    cf.tensor("in.num_samples", lens)
    cf.tensor("out.num_frames", frs)
    cf.tensor("in.Tx", txs)
    cf.tensor("out.Ty", tys)
    cf.param("in.clip_samples", N)
    cf.param("out.clip_Tx", Tx)
    cf.param("out.clip_Ty", Ty)
    cf.tensor("in.end_samples", ends)
    cf.tensor("out.end_frame", frame)
    cf.tensor("out.end_step", step)
    cf.tensor("out.step_course", step_course)
    cf.tensor("out.y", y)
    cf.param("out.num_positive_steps", int(y.sum()))
    cf.save()


def generate():
    gen_fft()
    gen_stft()
    gen_wav()
    gen_mel()
    gen_labels()
