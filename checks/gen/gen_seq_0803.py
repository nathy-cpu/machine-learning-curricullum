"""08-03 answer keys: additive (Bahdanau) attention fwd/bwd, beam search on a toy model, BLEU."""
import itertools
import math
from collections import Counter

import numpy as np

from gen_seq_common import CheckFile, check_grads, require, softmax

NEG = -1e9


# ---------------------------------------------------------------------------------------------
# Additive attention
# ---------------------------------------------------------------------------------------------
def add_attn_forward(p, s, keys, mask):
    proj = keys @ p["W_a"].T                                  # [B,Tx,Dh] (no bias)
    pre = proj + (s @ p["W_s"].T)[:, None, :] + p["b"]        # [B,Tx,Dh]
    h = np.tanh(pre)
    e = h @ p["v"]                                            # [B,Tx]
    em = np.where(mask > 0, e, NEG)
    alpha = softmax(em, axis=1)
    ctx = np.einsum("bt,btk->bk", alpha, keys)
    return proj, h, e, alpha, ctx


def add_attn_backward(p, s, keys, mask, dctx):
    proj, h, e, alpha, ctx = add_attn_forward(p, s, keys, mask)
    g = {}
    dalpha = np.einsum("bk,btk->bt", dctx, keys)
    de = alpha * (dalpha - (alpha * dalpha).sum(1, keepdims=True))
    de = np.where(mask > 0, de, 0.0)
    g["v"] = np.einsum("bt,btd->d", de, h)
    dpre = de[:, :, None] * p["v"][None, None, :] * (1 - h * h)
    g["b"] = dpre.sum((0, 1))
    g["W_a"] = np.einsum("btd,btk->dk", dpre, keys)
    dpre_s = dpre.sum(1)                                      # [B,Dh]
    g["W_s"] = dpre_s.T @ s
    g["s"] = dpre_s @ p["W_s"]
    g["keys"] = alpha[:, :, None] * dctx[:, None, :] + dpre @ p["W_a"]
    return (proj, h, e, alpha, ctx), g, de


def gen_additive_attention():
    rng = np.random.default_rng(80301)
    B, Tx, Dq, Dk, Dh = 2, 5, 3, 4, 6
    p = {
        "W_s": rng.normal(0, 0.6, (Dh, Dq)),
        "W_a": rng.normal(0, 0.6, (Dh, Dk)),
        "b": rng.normal(0, 0.3, (Dh,)),
        "v": rng.normal(0, 0.8, (Dh,)),
    }
    s = rng.normal(0, 1, (B, Dq))
    keys = rng.normal(0, 1, (B, Tx, Dk))
    mask = np.array([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]])
    dctx = rng.normal(0, 1, (B, Dk))
    (proj, h, e, alpha, ctx), g, de = add_attn_backward(p, s, keys, mask, dctx)
    allp = dict(p)
    allp["s"] = s
    allp["keys"] = keys
    check_grads(lambda: float((add_attn_forward(p, s, keys, mask)[4] * dctx).sum()), allp, g,
                "08-03 additive attention")
    # independent loop implementation of the forward
    for b in range(B):
        en = []
        for t in range(Tx):
            if mask[b, t]:
                en.append(float(p["v"] @ np.tanh(p["W_s"] @ s[b] + p["W_a"] @ keys[b, t] + p["b"])))
            else:
                en.append(None)
        mx = max(x for x in en if x is not None)
        w = [math.exp(x - mx) if x is not None else 0.0 for x in en]
        z = sum(w)
        c = sum(w[t] / z * keys[b, t] for t in range(Tx))
        require(np.allclose(c, ctx[b], atol=1e-14), "additive attention loop")
    require(np.allclose(alpha.sum(1), 1, atol=1e-15), "alpha sum")
    # mask invariance
    k2 = keys.copy()
    k2[1, 3:] = rng.normal(0, 5, (2, Dk))
    require(np.array_equal(add_attn_forward(p, s, k2, mask)[4][1], ctx[1]) or
            np.allclose(add_attn_forward(p, s, k2, mask)[4][1], ctx[1], atol=1e-15), "mask invariance")

    cf = CheckFile("08-03_additive_attention.txt")
    cf.comment(
        "08-03 Step 5 (AdditiveAttention, Bahdanau form) forward + backward with a padding mask.",
        "B = 2, T_x = 5, query (decoder state s^<t-1>) dim Dq = 3, key (encoder a^<t'>) dim Dk = 4, hidden Dh = 6.",
        "Weights n_out x n_in, row-major batch-first:",
        "  projected_keys[b,t'] = keys[b,t'] W_a^T                 (precompute_keys; NO bias here)",
        "  e[b,t'] = v . tanh(projected_keys[b,t'] + s[b] W_s^T + bias)     W_s [Dh,Dq], W_a [Dh,Dk], bias [Dh], v [Dh]",
        "  masked: e[b,t'] replaced by -1e9 where in.mask[b,t'] = 0 (1 = valid). alpha = softmax over t'.",
        "  context[b] = sum_t' alpha[b,t'] keys[b,t']",
        "(If your precompute_keys folds the bias in, add in.bias to out.projected_keys before comparing.)",
        "This is the guide's Bahdanau form; the course's Dense(10,tanh) -> Dense(1,relu) on [s; a] is different",
        "(its W on [s; a] splits into W_s | W_a, but it has a ReLU and a bias on the last layer).",
        "out.energies are the raw energies BEFORE masking (masked positions are still computed there).",
        "Backward: scalar L = sum(in.dcontext * context) (no upstream on alpha). grad.energies = dL/de",
        "(exactly 0 at masked positions). grad.keys includes both the context path (alpha * dcontext) and the",
        "energy path. Parameter gradients sum over batch and positions.",
        "Tolerance: ~1e-10 relative (double), ~1e-5 (float); alpha at masked positions must be < 1e-6 (here 0).",
    )
    cf.tensor("in.query", s)
    cf.tensor("in.keys", keys)
    cf.tensor("in.mask", mask)
    cf.tensor("in.W_s", p["W_s"])
    cf.tensor("in.W_a", p["W_a"])
    cf.tensor("in.bias", p["b"])
    cf.tensor("in.v", p["v"])
    cf.tensor("in.dcontext", dctx)
    cf.tensor("out.projected_keys", proj)
    cf.tensor("out.energies", e)
    cf.tensor("out.alpha", alpha)
    cf.tensor("out.context", ctx)
    cf.tensor("grad.energies", de)
    cf.tensor("grad.query", g["s"])
    cf.tensor("grad.keys", g["keys"])
    cf.tensor("grad.W_s", g["W_s"])
    cf.tensor("grad.W_a", g["W_a"])
    cf.tensor("grad.bias", g["b"])
    cf.tensor("grad.v", g["v"])
    cf.save()


# ---------------------------------------------------------------------------------------------
# Beam search on a toy model
# ---------------------------------------------------------------------------------------------
EOS, VOC, MAXLEN = 0, 4, 4
TOK = ".ABC"   # token 0 = </s> (printed '.'), 1 = A, 2 = B, 3 = C


def build_toy():
    prefixes = [()]
    for L in range(1, MAXLEN):
        prefixes += list(itertools.product(range(1, VOC), repeat=L))
    idx = {pr: i for i, pr in enumerate(prefixes)}
    rng = np.random.default_rng(80302)
    P = np.zeros((len(prefixes), VOC))
    for pr, i in idx.items():
        P[i] = rng.dirichlet(np.ones(VOC) * 6.0)   # generic, fairly flat distributions
    special = {
        (): [0.10, 0.60, 0.25, 0.05],          # greedy takes A (0.6) ...
        (1,): [0.24, 0.31, 0.26, 0.19],        # ... which is a dead end (flat continuation)
        (2,): [0.70, 0.25, 0.03, 0.02],        # B then </s> is the most probable sentence
        (1, 1): [0.40, 0.35, 0.15, 0.10],
        (1, 2): [0.05, 0.80, 0.10, 0.05],      # A B A </s> wins under length normalization
    }
    for pr, dist in special.items():
        P[idx[pr]] = dist
    LP = np.log(P)
    for pr, i in idx.items():
        if len(pr) == MAXLEN - 1:                # depth-3 prefixes: </s> is certain
            LP[i] = [0.0, NEG, NEG, NEG]
    child = -np.ones((len(prefixes), VOC), dtype=np.int64)
    for pr, i in idx.items():
        for tok in range(1, VOC):
            if pr + (tok,) in idx:
                child[i, tok] = idx[pr + (tok,)]
    return prefixes, idx, LP, child


def seq_score(seq, idx, LP):
    return sum(LP[idx[tuple(seq[:t])], tok] for t, tok in enumerate(seq))


def beam_search(idx, LP, B, variant=1):
    """variant 1 = the algorithm specified in the file; variant 2 = refill live beam to B."""
    live = [((), 0.0)]
    fin = []
    for step in range(MAXLEN):
        cands = []
        for bi, (pr, sc) in enumerate(live):
            for tok in range(VOC):
                cands.append((sc + LP[idx[pr], tok], bi, tok, pr + (tok,)))
        cands.sort(key=lambda c: (-c[0], c[1], c[2]))
        newlive = []
        if variant == 1:
            for sc, bi, tok, seq in cands[:B]:
                (fin if tok == EOS else newlive).append((seq, sc))
        else:
            for sc, bi, tok, seq in cands:
                if len(newlive) >= B:
                    break
                (fin if tok == EOS else newlive).append((seq, sc))
        live = [(pr, sc) for pr, sc in newlive if len(pr) < MAXLEN and sc > NEG / 2]
        if not live:
            break
    return fin


def norm_score(seq, sc, alpha, count_eos=True):
    n = len(seq) if count_eos else len(seq) - 1
    if n == 0:
        return -math.inf
    return sc / n ** alpha


def tostr(seq):
    return "".join(TOK[t] for t in seq)


def gen_beam():
    prefixes, idx, LP, child = build_toy()
    allseq = [pr + (EOS,) for pr in prefixes]
    sc = {s: seq_score(s, idx, LP) for s in allseq}
    best_raw = max(allseq, key=lambda s: sc[s])
    best_norm = max(allseq, key=lambda s: norm_score(s, sc[s], 0.7))
    results = {}
    for v in (1, 2):
        for B in (1, 2, 3):
            fin = beam_search(idx, LP, B, v)
            results[(v, "fin", B)] = fin
            for a in (0.0, 0.7):
                results[(v, B, a)] = max(fin, key=lambda f: norm_score(f[0], f[1], a))
    agree = {(B, a): results[(1, B, a)][0] == results[(2, B, a)][0] for B in (1, 2, 3) for a in (0.0, 0.7)}
    # designed properties, checked against brute force
    for v in (1, 2):
        greedy = results[(v, 1, 0.0)][0]
        require(greedy[0] == 1 and math.isclose(math.exp(LP[0, 1]), 0.6), "greedy starts with A (p = 0.6)")
        require(sc[greedy] < sc[best_raw] - 0.5, "greedy is worse")
        require(results[(v, 2, 0.0)][0] == best_raw and results[(v, 3, 0.0)][0] == best_raw, "B>=2 argmax")
        require(results[(v, 3, 0.7)][0] == best_norm and len(best_norm) > len(best_raw), "normalization")
        for B in (1, 2, 3):   # no near-ties among finished hypotheses
            vals = sorted(f[1] for f in results[(v, "fin", B)])
            require(all(b - a > 1e-3 for a, b in zip(vals, vals[1:])), "ties")
    require(results[(1, 2, 0.7)][0] != results[(1, 3, 0.7)][0], "B=3 better normalized than B=2")
    require(all(agree[(B, 0.0)] for B in (1, 2, 3)) and agree[(3, 0.7)], "variants must agree here")
    raw_sorted = sorted(sc.values(), reverse=True)
    nrm_sorted = sorted((norm_score(s, sc[s], 0.7) for s in allseq), reverse=True)
    require(raw_sorted[0] - raw_sorted[1] > 0.1 and nrm_sorted[0] - nrm_sorted[1] > 0.1, "margins")
    alt_best = max(results[(1, "fin", 3)], key=lambda f: norm_score(f[0], f[1], 0.7, count_eos=False))
    differ = ", ".join("B = %d alpha = %g" % k for k, ok in agree.items() if not ok)

    cf = CheckFile("08-03_beam_search.txt")
    cf.comment(
        "08-03 Step 8 (beam search) on an explicit toy model; brute-force enumeration included.",
        "Tokens: 0 = </s>, 1 = A, 2 = B, 3 = C. <s> is only the initial input (never emitted; if your StepFn",
        "returns a log-prob for <s>, make it -1e9). Strings below print </s> as '.', e.g. 'ABA.'.",
        "Model = a prefix tree. State 0 is the empty prefix. in.logp[state][tok] = log P(tok | prefix of state);",
        "in.child[state][tok] = state id of prefix+tok (-1 for tok = </s> or beyond depth 3).",
        "Prefixes of length 3 have log P(</s>) = 0 and -1e9 for every other token, so no sentence is longer",
        "than 4 emitted tokens. max_len = 4 (emitted tokens, </s> included).",
        "Algorithm, variant 'shrink' (the guide's wording, made precise):",
        "  live = [(empty, 0)]; finished = []",
        "  repeat max_len times: expand every live hypothesis by every token (score += logp); sort all",
        "    candidates by raw score (descending; ties never occur here); keep the top B; those ending in </s>",
        "    move to finished, the others form the new live list (it can shrink below B); stop when live is empty.",
        "  Hypotheses still unfinished after max_len steps are discarded (here they all have score ~ -1e9).",
        "Variant 'refill': same, but walk down the sorted candidates moving </s>-candidates to finished until",
        "  the live list holds B non-</s> hypotheses again (also a common implementation).",
        "Both variants agree on the final best for alpha = 0 (all B) and for B = 3, alpha = 0.7; they differ for",
        "  " + differ + " (finished lists of both are given).",
        "Pruning always uses RAW log-prob sums; alpha only affects the final ranking of finished hypotheses:",
        "  score_alpha = (1 / T_y^alpha) * sum_t log P(y_t | x, y_<t), with T_y = number of emitted tokens",
        "  INCLUDING </s> (e.g. 'B.' has T_y = 2).",
        "B = 1 is greedy: it takes A (p = 0.6), a dead end. B >= 2 finds the exact argmax 'B.'.",
        ("If T_y excluded </s> (and '.' alone were skipped), B = 3 with alpha = 0.7 would pick '%s' instead of '%s'."
         % (tostr(alt_best[0]), tostr(results[(1, 3, 0.7)][0]))
         if alt_best[0] != results[(1, 3, 0.7)][0] else
         "If T_y excluded </s>, the B = 3, alpha = 0.7 winner would still be '%s' (scores differ)."
         % tostr(alt_best[0])),
        "Tolerance: 1e-12 (double); scores in float ~1e-6.",
    )
    cf.tensor("in.logp", LP)
    cf.tensor("in.child", child)
    cf.comment("Prefix of each state, in state order ('-' = empty prefix):")
    cf.text("in.state_prefixes", " ".join(tostr(pr) or "-" for pr in prefixes))
    cf.param("in.max_len", MAXLEN)
    cf.param("in.alpha", 0.7)
    for v, vname in [(1, "shrink"), (2, "refill")]:
        for B in (1, 2, 3):
            fin = results[(v, "fin", B)]
            cf.comment("variant %s, B = %d: finished hypotheses in the order they were finished:" % (vname, B))
            pre = "out.%s_B%d" % (vname, B)
            cf.text(pre + "_finished", " ".join(tostr(f[0]) for f in fin))
            cf.tensor(pre + "_finished_raw", np.array([f[1] for f in fin]))
            cf.tensor(pre + "_finished_norm0_7", np.array([norm_score(f[0], f[1], 0.7) for f in fin]))
            for a, tag in [(0.0, "alpha0"), (0.7, "alpha0_7")]:
                bst = results[(v, B, a)]
                cf.text("%s_best_%s" % (pre, tag), tostr(bst[0]))
                cf.param("%s_best_%s_score" % (pre, tag), norm_score(bst[0], bst[1], a))
    cf.comment("Brute force over all %d complete sentences (exact argmax, independent of the search):" % len(allseq))
    cf.text("out.exact_best_raw", tostr(best_raw))
    cf.param("out.exact_best_raw_score", sc[best_raw])
    cf.text("out.exact_best_norm0_7", tostr(best_norm))
    cf.param("out.exact_best_norm0_7_score", norm_score(best_norm, sc[best_norm], 0.7))
    top = sorted(allseq, key=lambda s: -sc[s])[:8]
    cf.comment("The 8 most probable sentences (raw log-prob):")
    cf.text("out.top8", " ".join(tostr(s) for s in top))
    cf.tensor("out.top8_raw", np.array([sc[s] for s in top]))
    cf.save()


# ---------------------------------------------------------------------------------------------
# BLEU
# ---------------------------------------------------------------------------------------------
def ngrams(toks, n):
    return [tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)]


def closest_ref_len(c, refs):
    return min((abs(len(r) - c), len(r)) for r in refs)[1]   # tie -> shorter reference


def bleu_stats(cand, refs, N=4):
    cand = cand.lower().split()
    refs = [r.lower().split() for r in refs]
    clip, tot = [], []
    for n in range(1, N + 1):
        cc = Counter(ngrams(cand, n))
        mx = Counter()
        for r in refs:
            for k, v in Counter(ngrams(r, n)).items():
                mx[k] = max(mx[k], v)
        clip.append(sum(min(v, mx[k]) for k, v in cc.items()))
        tot.append(max(len(cand) - n + 1, 0))
    return clip, tot, len(cand), closest_ref_len(len(cand), refs)


def bleu_from(clip, tot, c, r):
    if min(clip) == 0:
        return 0.0, 1.0 if c > r else math.exp(1 - r / c)
    bp = 1.0 if c > r else math.exp(1 - r / c)
    return bp * math.exp(sum(0.25 * math.log(a / b) for a, b in zip(clip, tot))), bp


def bleu_stats_naive(cand, refs):
    """Second implementation: list.count based, no Counter."""
    cand = cand.lower().split()
    refs = [r.lower().split() for r in refs]
    clip, tot = [], []
    for n in range(1, 5):
        cg = ngrams(cand, n)
        seen, m = [], 0
        for gram in cg:
            if gram in seen:
                continue
            seen.append(gram)
            m += min(cg.count(gram), max(ngrams(r, n).count(gram) for r in refs))
        clip.append(m)
        tot.append(len(cg))
    best = None
    for r in refs:
        if best is None or abs(len(r) - len(cand)) < abs(best - len(cand)) or \
                (abs(len(r) - len(cand)) == abs(best - len(cand)) and len(r) < best):
            best = len(r)
    return clip, tot, len(cand), best


def gen_bleu():
    R1 = ["The cat is on the mat", "There is a cat on the mat"]
    cases = [
        ("papineni", "the the the the the the the", R1),
        ("course", "the cat the cat on the mat", R1),
        ("identical", "There is a cat on the mat", R1),
        ("short", "the cat on the mat", R1),
        ("tie", "the cat sat on the mat", ["the cat sat on mat", "a cat was sitting on the mat"]),
        ("partial", "a cat is sitting on the red mat today",
         ["a cat is sitting on the mat", "there is a cat sitting on the red mat"]),
    ]
    cf = CheckFile("08-03_bleu.txt")
    cf.comment(
        "08-03 Step 10 (BLEU) unit tests. Tokens: lowercase, then split on whitespace (word-level BLEU).",
        "Modified n-gram precision p_n = sum_g min(count_cand(g), max_r count_r(g)) / (number of cand n-grams).",
        "BLEU-4, uniform weights 1/4, NO smoothing: if any clipped count is 0 the BLEU is 0 (the p_n are still",
        "reported). BP = 1 if c > r else exp(1 - r/c), r = reference length closest to c; on a tie (equal",
        "distance above and below) the SHORTER reference is used (as NLTK / the usual BLEU scripts do).",
        "Sentence-level: out.<case>_clip[n-1], out.<case>_total[n-1] for n = 1..4, c, r, BP, BLEU.",
        "Corpus-level (cases course, short, partial as a 3-sentence corpus): sum the clipped counts and totals",
        "over sentences per n, sum c and r over sentences, then one BP and one geometric mean. It is NOT the",
        "mean of the sentence BLEUs (out.corpus_mean_sentence_bleu shows that different number).",
        "Hand-countable values: papineni p1 = 2/7; course p1 = 5/7, p2 = 4/6, p3 = 2/5, p4 = 1/4;",
        "identical -> BLEU 1; short (c = 5 < r = 6) -> BP = exp(-0.2).",
        "tie: c = 6, references of length 5 and 7 -> r = 5, BP = 1 (with the longer one, BP = exp(1 - 7/6)).",
        "Tolerance: 1e-12.",
    )
    sent = {}
    for name, cand, refs in cases:
        st = bleu_stats(cand, refs)
        require(st == bleu_stats_naive(cand, refs), "bleu naive " + name)
        bl, bp = bleu_from(*st)
        sent[name] = (st, bl)
        cf.comment("---- %s ----" % name)
        cf.text("in.%s_candidate" % name, cand)
        for i, r in enumerate(refs):
            cf.text("in.%s_ref%d" % (name, i), r)
        cf.tensor("out.%s_clip" % name, np.array(st[0]))
        cf.tensor("out.%s_total" % name, np.array(st[1]))
        cf.tensor("out.%s_p" % name, np.array([a / b for a, b in zip(st[0], st[1])]))
        cf.param("out.%s_c" % name, st[2])
        cf.param("out.%s_r" % name, st[3])
        cf.param("out.%s_bp" % name, bp)
        cf.param("out.%s_bleu" % name, bl)
    require(sent["papineni"][0][0][0] == 2 and sent["papineni"][0][1][0] == 7, "2/7")
    c = sent["course"][0]
    require(c[0] == [5, 4, 2, 1] and c[1] == [7, 6, 5, 4], "course counts")
    require(abs(sent["course"][1] - (5 / 7 * 4 / 6 * 2 / 5 * 1 / 4) ** 0.25) < 1e-15, "course bleu")
    require(abs(sent["identical"][1] - 1.0) < 1e-15, "identical")
    require(abs(bleu_from(*sent["short"][0])[1] - math.exp(-0.2)) < 1e-15, "short bp")
    require(sent["tie"][0][3] == 5, "tie")
    names = ["course", "short", "partial"]
    clip = [sum(sent[n][0][0][k] for n in names) for k in range(4)]
    tot = [sum(sent[n][0][1][k] for n in names) for k in range(4)]
    cc = sum(sent[n][0][2] for n in names)
    rr = sum(sent[n][0][3] for n in names)
    cb, cbp = bleu_from(clip, tot, cc, rr)
    cf.comment("---- corpus = [course, short, partial] ----")
    cf.tensor("out.corpus_clip", np.array(clip))
    cf.tensor("out.corpus_total", np.array(tot))
    cf.param("out.corpus_c", cc)
    cf.param("out.corpus_r", rr)
    cf.param("out.corpus_bp", cbp)
    cf.param("out.corpus_bleu", cb)
    cf.param("out.corpus_mean_sentence_bleu", sum(sent[n][1] for n in names) / 3)
    cf.save()


def generate():
    gen_additive_attention()
    gen_beam()
    gen_bleu()
