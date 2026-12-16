"""08-02 answer keys: SGNS loss/gradients/update, cosine + 3CosAdd analogies, neutralize/equalize."""
import math

import numpy as np

from gen_seq_common import CheckFile, check_grads, rel_err, require, sigmoid


# ---------------------------------------------------------------------------------------------
# SGNS
# ---------------------------------------------------------------------------------------------
def sgns_loss(E, TH, c, t, negs):
    ec = E[c]
    L = -math.log(sigmoid(TH[t] @ ec))
    for n in negs:
        L -= math.log(sigmoid(-(TH[n] @ ec)))
    return L


def sgns_grad(E, TH, c, t, negs):
    ec = E[c]
    gt = sigmoid(TH[t] @ ec) - 1.0
    gi = np.array([sigmoid(TH[n] @ ec) for n in negs])
    dE = np.zeros_like(E)
    dTH = np.zeros_like(TH)
    dTH[t] += gt * ec
    for g, n in zip(gi, negs):
        dTH[n] += g * ec
    dE[c] = gt * TH[t] + sum(g * TH[n] for g, n in zip(gi, negs))
    return gt, gi, dE, dTH


def sgns_update(E, TH, c, t, negs, lr):
    """word2vec order: theta updates use the old e_c; grad_e_c is accumulated and applied last."""
    E = E.copy()
    TH = TH.copy()
    ec = E[c].copy()
    buf = np.zeros_like(ec)
    for n, label in [(t, 1.0)] + [(n, 0.0) for n in negs]:
        g = sigmoid(TH[n] @ ec) - label
        buf += g * TH[n]          # uses theta_n BEFORE its own update
        TH[n] -= lr * g * ec
    E[c] -= lr * buf
    return E, TH


def gen_sgns():
    rng = np.random.default_rng(80201)
    V, d = 10, 8
    lr = 0.025
    cf = CheckFile("08-02_sgns.txt")
    cf.comment(
        "08-02 Step 3 (skip-gram with negative sampling): loss, gradients and one SGD update for one",
        "(context c, target t) pair with k = 5 negatives. Embedding tables are V x d = 10 x 8, row j = word j:",
        "in.E holds the 'input' vectors e_j, in.Theta the 'output' vectors theta_j (both random here; theta = 0",
        "at real init would make everything trivial).",
        "  L = -log sigmoid(theta_t . e_c) - sum_i log sigmoid(-theta_{n_i} . e_c)",
        "  g_t = sigmoid(theta_t . e_c) - 1,  g_i = sigmoid(theta_{n_i} . e_c)",
        "  dL/dtheta_t = g_t e_c,  dL/dtheta_{n_i} = g_i e_c,  dL/de_c = g_t theta_t + sum_i g_i theta_{n_i}",
        "grad.E and grad.Theta are the gradients w.r.t. the full tables (only the touched rows are non-zero).",
        "Example 2 repeats negative word 1 twice: its two contributions ADD in grad.Theta row 1.",
        "Update (lr = 0.025), word2vec order: for the target and then each negative in the listed order,",
        "  g = sigmoid(theta_j . e_c_old) - label;  buf += g * theta_j (theta_j before its own update);",
        "  theta_j -= lr * g * e_c_old;  finally e_c -= lr * buf.",
        "For distinct words this equals one plain gradient step. With the repeated negative (example 2) the",
        "second occurrence sees the already-updated theta_1, exactly like the C word2vec code; a plain",
        "gradient step would differ slightly (out.ex2_*_plainstep shows that variant).",
        "Tolerance: 1e-12 relative (double); about 1e-6 in float.",
    )
    for ex, negs in [("ex1", [1, 5, 9, 0, 6]), ("ex2", [1, 5, 1, 0, 6])]:
        E = rng.uniform(-0.6, 0.6, (V, d))
        TH = rng.normal(0, 0.4, (V, d))
        c, t = 3, 7
        L = sgns_loss(E, TH, c, t, negs)
        gt, gi, dE, dTH = sgns_grad(E, TH, c, t, negs)
        check_grads(lambda: sgns_loss(E, TH, c, t, negs), {"E": E, "TH": TH},
                    {"E": dE, "TH": dTH}, "08-02 sgns " + ex)
        E2, TH2 = sgns_update(E, TH, c, t, negs, lr)
        if len(set(negs)) == len(negs):
            require(np.allclose(E2, E - lr * dE, rtol=0, atol=1e-15), "sgns update e")
            require(np.allclose(TH2, TH - lr * dTH, rtol=0, atol=1e-15), "sgns update theta")
        cf.comment("---- %s ----" % ex)
        cf.tensor("in.%s_E" % ex, E)
        cf.tensor("in.%s_Theta" % ex, TH)
        cf.param("in.%s_c" % ex, c)
        cf.param("in.%s_t" % ex, t)
        cf.tensor("in.%s_negs" % ex, np.array(negs))
        if ex == "ex1":
            cf.param("in.lr", lr)
        cf.param("out.%s_loss" % ex, L)
        cf.param("out.%s_g_t" % ex, gt)
        cf.tensor("out.%s_g_neg" % ex, gi)
        cf.tensor("grad.%s_e_c" % ex, dE[c])
        cf.tensor("grad.%s_E" % ex, dE)
        cf.tensor("grad.%s_Theta" % ex, dTH)
        cf.tensor("out.%s_E_after" % ex, E2)
        cf.tensor("out.%s_Theta_after" % ex, TH2)
        if ex == "ex2":
            cf.tensor("out.ex2_Theta_after_plainstep", TH - lr * dTH)
    cf.comment("Sanity value: with Theta = 0 the loss is (k+1) ln 2 for any e_c:")
    cf.param("out.loss_at_theta0_k5", 6 * math.log(2))
    require(abs(sgns_loss(E, np.zeros_like(TH), 3, 7, [1, 5, 9, 0, 6]) - 6 * math.log(2)) < 1e-14, "ln2")
    cf.save()


# ---------------------------------------------------------------------------------------------
# Cosine similarity, nearest neighbours, 3CosAdd
# ---------------------------------------------------------------------------------------------
def gen_analogy():
    words = ["man", "woman", "king", "queen", "boy", "girl", "apple", "prince"]
    wid = {w: i for i, w in enumerate(words)}
    # search a seed where exclusion matters and raw/normalized queries agree on the answer
    for seed in range(1000):
        rng = np.random.default_rng(80202 + seed)
        d = 4
        E = np.zeros((8, d))
        E[wid["man"]] = rng.normal(0, 1, d)
        gender = rng.normal(0, 0.6, d)
        royal = rng.normal(0, 1, d)
        E[wid["woman"]] = E[wid["man"]] + gender + rng.normal(0, 0.2, d)
        E[wid["king"]] = E[wid["man"]] + royal + rng.normal(0, 0.2, d)
        E[wid["queen"]] = E[wid["king"]] + gender + rng.normal(0, 0.45, d)
        E[wid["boy"]] = E[wid["man"]] * 0.8 + rng.normal(0, 0.4, d)
        E[wid["girl"]] = E[wid["boy"]] + gender + rng.normal(0, 0.3, d)
        E[wid["apple"]] = rng.normal(0, 1, d)
        E[wid["prince"]] = E[wid["king"]] * 0.9 + rng.normal(0, 0.3, d)
        E = np.round(E, 3)  # short, exactly printable inputs
        En = E / np.linalg.norm(E, axis=1, keepdims=True)
        a, b, c = wid["man"], wid["woman"], wid["king"]
        q_n = En[b] - En[a] + En[c]
        q_r = E[b] - E[a] + E[c]
        s_n = En @ (q_n / np.linalg.norm(q_n))
        s_r = (E @ q_r) / (np.linalg.norm(E, axis=1) * np.linalg.norm(q_r))
        excl = np.array([i in (a, b, c) for i in range(8)])
        ans_n = int(np.argmax(np.where(excl, -np.inf, s_n)))
        ans_r = int(np.argmax(np.where(excl, -np.inf, s_r)))
        noex = int(np.argmax(s_n))
        if ans_n == wid["queen"] and ans_r == wid["queen"] and noex in (b, c):
            srt = np.sort(np.where(excl, -np.inf, s_n))[::-1]
            if srt[0] - srt[1] > 0.02:
                break
    else:
        raise AssertionError("no analogy seed found")
    # independent loop implementation
    def cos(u, v):
        return sum(x * y for x, y in zip(u, v)) / math.sqrt(sum(x * x for x in u) * sum(y * y for y in v))
    C = np.array([[cos(E[i], E[j]) for j in range(8)] for i in range(8)])
    require(np.allclose(C, En @ En.T, atol=1e-14), "cos matrix")
    qq = [En[b][k] - En[a][k] + En[c][k] for k in range(4)]
    require(np.allclose([cos(E[i] / np.linalg.norm(E[i]), qq) for i in range(8)], s_n, atol=1e-14), "cos q")
    nn_king = [int(i) for i in np.argsort(-C[wid["king"]]) if i != wid["king"]][:3]

    cf = CheckFile("08-02_cosine_analogy.txt")
    cf.comment(
        "08-02 Steps 5-6 (cosine similarity, nearest neighbours, 3CosAdd analogies) on an 8-word, d = 4 table.",
        "in.E rows are word vectors in the order of in.words (ids 0..7). cos(u,v) = u.v / (|u| |v|).",
        "Analogy 'a is to b as c is to ?' with a = man, b = woman, c = king:",
        "  answer = argmax over w not in {a, b, c} of cos(e_w, e_b - e_a + e_c).",
        "Main convention (word2vec / guide 'normalize all vectors once'): the query is built from the",
        "UNIT-NORMALIZED vectors, q = n_b - n_a + n_c. out.scores_norm[w] = cos(e_w, q).",
        "Variant: query from the raw vectors, q_raw = e_b - e_a + e_c -> out.scores_raw (same answer here,",
        "but the scores differ; on real embeddings the answers can differ too).",
        "Without excluding the three query words the argmax is a query word (out.answer_no_exclusion).",
        "out.nearest_king = the 3 nearest neighbours of 'king' by cosine, excluding 'king' itself.",
        "Tolerance: 1e-12 (double), 1e-6 (float).",
    )
    cf.text("in.words", " ".join(words))
    cf.tensor("in.E", E)
    cf.param("in.a", a)
    cf.param("in.b", b)
    cf.param("in.c", c)
    cf.tensor("out.cos", C)
    cf.tensor("out.query_norm", q_n)
    cf.tensor("out.scores_norm", s_n)
    cf.param("out.answer", ans_n)
    cf.text("out.answer_word", words[ans_n])
    cf.param("out.answer_no_exclusion", noex)
    cf.tensor("out.scores_raw", s_r)
    cf.param("out.answer_raw", ans_r)
    cf.tensor("out.nearest_king", np.array(nn_king))
    cf.save()


# ---------------------------------------------------------------------------------------------
# Debiasing: neutralize / equalize
# ---------------------------------------------------------------------------------------------
def proj(e, g):
    return (e @ g) / (g @ g) * g


def equalize(e1, e2, g, course_denominator=False):
    e1 = e1 / np.linalg.norm(e1)
    e2 = e2 / np.linalg.norm(e2)
    mu = (e1 + e2) / 2
    muB = proj(mu, g)
    mup = mu - muB
    out = []
    for e in (e1, e2):
        eB = proj(e, g)
        if course_denominator:
            den = np.linalg.norm((e - mup) - muB)
        else:
            den = np.linalg.norm(eB - muB)
        corr = math.sqrt(abs(1 - mup @ mup)) * (eB - muB) / den
        out.append(corr + mup)
    return np.array(out)


def gen_debias():
    rng = np.random.default_rng(80203)
    d = 6
    names = ["woman", "man", "mother", "father", "girl", "boy", "receptionist", "engineer", "actress", "actor"]
    gdir = rng.normal(0, 1, d)
    gdir /= np.linalg.norm(gdir)
    E = {}
    for f, m in [("woman", "man"), ("mother", "father"), ("girl", "boy")]:
        base = rng.normal(0, 0.5, d)
        E[f] = base + 0.35 * gdir + rng.normal(0, 0.08, d)
        E[m] = base - 0.35 * gdir + rng.normal(0, 0.08, d)
    E["receptionist"] = rng.normal(0, 0.5, d) + 0.3 * gdir
    E["engineer"] = rng.normal(0, 0.5, d) - 0.25 * gdir
    base = rng.normal(0, 0.5, d)
    E["actress"] = base + 0.3 * gdir + rng.normal(0, 0.1, d)
    E["actor"] = base - 0.25 * gdir + rng.normal(0, 0.1, d)
    for k in E:
        E[k] = np.round(E[k], 4)
    Em = np.array([E[n] for n in names])
    g = ((E["woman"] - E["man"]) + (E["mother"] - E["father"]) + (E["girl"] - E["boy"])) / 3

    def cosv(u, v):
        return (u @ v) / (np.linalg.norm(u) * np.linalg.norm(v))

    cos_before = np.array([cosv(Em[i], g) for i in range(len(names))])
    neut = {}
    for w in ["receptionist", "engineer"]:
        neut[w] = E[w] - proj(E[w], g)
        require(abs(cosv(neut[w], g)) < 1e-12, "neutralize")
    eq = equalize(E["actress"], E["actor"], g)
    eq_course = equalize(E["actress"], E["actor"], g, course_denominator=True)
    # self-checks from the guide
    require(np.allclose(np.linalg.norm(eq, axis=1), 1.0, atol=1e-14), "equalize unit norm")
    require(abs(cosv(eq[0], g) + cosv(eq[1], g)) < 1e-14, "equalize opposite")
    perp0 = eq[0] - proj(eq[0], g)
    perp1 = eq[1] - proj(eq[1], g)
    require(np.allclose(perp0, perp1, atol=1e-15), "equalize same orthogonal part")
    for w in neut:
        d0 = np.linalg.norm(neut[w] - eq[0])
        d1 = np.linalg.norm(neut[w] - eq[1])
        require(abs(d0 - d1) < 1e-14, "equidistant")
        nn = neut[w] / np.linalg.norm(neut[w])
        require(abs(np.linalg.norm(nn - eq[0]) - np.linalg.norm(nn - eq[1])) < 1e-14, "equidistant n")
    require(abs(cosv(eq_course[0], g) + cosv(eq_course[1], g)) < 1e-14, "course opposite")
    # independent check of equalize closed form: mu_perp +- sqrt(1-|mu_perp|^2) * g_hat * sign
    gh = g / np.linalg.norm(g)
    n1 = E["actress"] / np.linalg.norm(E["actress"])
    n2 = E["actor"] / np.linalg.norm(E["actor"])
    mu = (n1 + n2) / 2
    mup = mu - (mu @ gh) * gh
    s = np.sign((n1 - n2) @ gh)
    alt = np.array([mup + s * math.sqrt(1 - mup @ mup) * gh, mup - s * math.sqrt(1 - mup @ mup) * gh])
    require(np.allclose(alt, eq, atol=1e-14), "equalize closed form")

    cf = CheckFile("08-02_debias.txt")
    cf.comment(
        "08-02 Step 8 (debiasing, course version of Bolukbasi et al.) on d = 6 toy vectors.",
        "in.E rows follow in.words. Bias direction g = mean of (woman - man), (mother - father), (girl - boy),",
        "computed from the RAW (unnormalized) vectors; g itself is not normalized.",
        "Neutralize (raw vector, as in the guide): e_bias = (e.g / |g|^2) g ; e_debiased = e - e_bias.",
        "Equalize (actress, actor), guide version: both vectors unit-normalized FIRST, then",
        "  mu = (e1 + e2)/2, mu_B = (mu.g/|g|^2) g, mu_perp = mu - mu_B, e_iB = (e_i.g/|g|^2) g,",
        "  e_iB_corr = sqrt(|1 - |mu_perp|^2|) (e_iB - mu_B) / |e_iB - mu_B| ;  e_i <- e_iB_corr + mu_perp",
        "out.equalized: rows (actress, actor) after the guide version (exactly unit norm).",
        "out.equalized_course: same, but with the course notebook denominator |(e_i - mu_perp) - mu_B|",
        "  (still applied to the unit-normalized vectors; not unit norm in general).",
        "out.cos_g_* are cos(e, g). After neutralizing, cos is ~0; after equalizing, the pair's cosines are",
        "equal and opposite, and a neutralized word is equidistant from both equalized words.",
        "Tolerance: 1e-12 (double), 1e-6 (float).",
    )
    cf.text("in.words", " ".join(names))
    cf.tensor("in.E", Em)
    cf.tensor("out.g", g)
    cf.tensor("out.cos_g_before", cos_before)
    cf.tensor("out.neutralized_receptionist", neut["receptionist"])
    cf.tensor("out.neutralized_engineer", neut["engineer"])
    cf.tensor("out.equalized", eq)
    cf.tensor("out.cos_g_equalized", np.array([cosv(eq[0], g), cosv(eq[1], g)]))
    cf.tensor("out.equalized_course", eq_course)
    cf.tensor("out.cos_g_equalized_course", np.array([cosv(eq_course[0], g), cosv(eq_course[1], g)]))
    cf.param("out.dist_receptionist_to_equalized", float(np.linalg.norm(neut["receptionist"] - eq[0])))
    cf.save()


def generate():
    gen_sgns()
    gen_analogy()
    gen_debias()
