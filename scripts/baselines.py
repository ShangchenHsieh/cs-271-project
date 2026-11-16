"""Baseline results on the validation split.

These are the control group and the reference points for the difficulty-aware allocator.
Nothing here reads the LM's hidden state. The hidden-state probe and the allocators that use it
(joint, N-only, B-only, 3-configuration selector) come next.

RQ1: predict one sample's success at budget B before generation. Predictors are fit on
probe_train and scored on val, per sample (a problem with K samples and success rate y counts
as y positives and 1 - y negatives):
  constant base rate | prompt length | MATH level (metadata, reference only) |
  text-only probe (TF-IDF of the question + log prompt length, logistic regression)
  Metrics: AUROC, mean AUROC inside each level, Brier, ECE. Brier and ECE are given raw and after
  isotonic recalibration cross-fitted on val (the calibration step the method fits on val).
  Both splits are level-balanced; MATH-500 is not, so calibration may shift on the test set.
RQ2: choose one (N, B) per problem; scored by measured accuracy at equal mean tokens per problem:
  best uniform | uniform with N = 1 | text-only allocator | level allocator (reference) |
  oracle in-sample (joint) | oracle split-half (choose on 2 samples, score on the other 2;
  all 3 pairings, both directions): joint, N-only, B-only (N = 1)
  Paired bootstrap 95% CIs over questions.

Run:  python scripts/baselines.py --outdir runs/baselines
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import read_jsonl, expected_majority
from alloc import option_table, envelope, acc_at

LAMS = np.concatenate([[0], np.geomspace(1e-7, 1e-1, 200), [np.inf]])
TOKEN = r"\\[A-Za-z]+|[A-Za-z]+|\d+|[^\sA-Za-z\d]"   # words, numbers, LaTeX commands, symbols
LEVELS = [1, 2, 3, 4, 5]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SERIES = {"uniform": "#2a78d6", "text": "#eb6834", "level": "#1baf7a"}   # validated categorical slots 1-3
LEVEL_RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"]   # ordinal blue ramp, steps 250-650


# ---------------------------------------------------------------- data
def load(split):
    gen = {r["id"]: r for r in read_jsonl(f"runs/{split}/gen.jsonl")}
    src = [r for r in read_jsonl(f"data/splits/{split}.jsonl") if r["id"] in gen]
    return [gen[r["id"]] for r in src], [r["problem"] for r in src]


# ---------------------------------------------------------------- RQ1 metrics (per sample)
def auroc(pred, y):
    from sklearn.metrics import roc_auc_score
    if y.sum() == 0 or (1 - y).sum() == 0:
        return float("nan")
    return float(roc_auc_score(np.r_[np.ones(len(y)), np.zeros(len(y))], np.r_[pred, pred],
                               sample_weight=np.r_[y, 1 - y]))


def auroc_within(pred, y, lv):
    return float(np.nanmean([auroc(pred[lv == L], y[lv == L]) for L in LEVELS if (lv == L).sum() >= 5]))


def brier(pred, y):
    return float(np.mean(y * (1 - pred) ** 2 + (1 - y) * pred ** 2))


def ece(pred, y, bins=10):
    idx = np.clip((pred * bins).astype(int), 0, bins - 1)
    return float(sum((idx == b).mean() * abs(pred[idx == b].mean() - y[idx == b].mean())
                     for b in range(bins) if (idx == b).any()))


def fit_soft_logreg(X, y, C):
    """Logistic regression on soft labels: each problem is a positive (weight y) and a negative (1 - y)."""
    from sklearn.linear_model import LogisticRegression
    from scipy.sparse import vstack, issparse
    Xd = vstack([X, X]).tocsr() if issparse(X) else np.r_[X, X]
    m = LogisticRegression(C=C, max_iter=5000)
    m.fit(Xd, np.r_[np.ones(len(y)), np.zeros(len(y))], sample_weight=np.r_[y, 1 - y] + 1e-6)
    return m


def soft_logloss(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def fit_cv(X, y, strat, grid=(0.03, 0.1, 0.3, 1, 3, 10)):
    """Choose C by 5-fold CV (soft log loss) on the training split, then refit on all of it."""
    from sklearn.model_selection import StratifiedKFold
    folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(np.zeros(len(y)), strat))
    loss = {C: float(np.mean([soft_logloss(fit_soft_logreg(X[tr], y[tr], C).predict_proba(X[te])[:, 1], y[te])
                              for tr, te in folds])) for C in grid}
    best = min(loss, key=loss.get)
    return fit_soft_logreg(X, y, best), best


def text_matrices(train_text, train_len, val_text, val_len):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from scipy.sparse import hstack, csr_matrix
    vec = TfidfVectorizer(token_pattern=TOKEN, ngram_range=(1, 2), min_df=3, sublinear_tf=True)
    Tt, Tv = vec.fit_transform(train_text), vec.transform(val_text)
    mu, sd = np.log(train_len).mean(), np.log(train_len).std()
    z = lambda x: csr_matrix(((np.log(x) - mu) / sd)[:, None])
    return hstack([Tt, z(train_len)]).tocsr(), hstack([Tv, z(val_len)]).tocsr(), len(vec.vocabulary_)


def crossfit_iso(pred, target, folds, increasing=True, bounds=(0, 1)):
    """Isotonic map pred -> target, fit on the other folds (cross-fitting on val)."""
    from sklearn.isotonic import IsotonicRegression
    out = np.zeros(len(target))
    for tr, te in folds:
        iso = IsotonicRegression(y_min=bounds[0], y_max=bounds[1], increasing=increasing, out_of_bounds="clip")
        out[te] = iso.fit(pred[tr], target[tr]).predict(pred[te])
    return out


# ---------------------------------------------------------------- RQ2 policies
def sweep(acc_est, cost_est, acc_true, cost_true, allowed=None):
    """True per-problem (cost, acc) of the option chosen at each lambda; arrays [len(LAMS), n]."""
    q = np.arange(len(acc_true))
    ok = np.ones(acc_est.shape[1], bool) if allowed is None else allowed
    C, A = [], []
    for lam in LAMS:
        if np.isinf(lam):
            ch = np.where(ok, cost_est, np.inf).argmin(1)
        else:
            ch = np.where(ok, acc_est - lam * cost_est, -np.inf).argmax(1)
        C.append(cost_true[q, ch]); A.append(acc_true[q, ch])
    return np.array(C), np.array(A)


def union(*pols):
    return np.concatenate([p[0] for p in pols]), np.concatenate([p[1] for p in pols])


def curve(pol, idx=None):
    C, A = pol
    if idx is not None:
        C, A = C[:, idx], A[:, idx]
    return envelope(list(zip(C.mean(1).tolist(), A.mean(1).tolist())))


def cost_for(cv, target):
    xs, ys = zip(*cv)
    return float("nan") if target > ys[-1] + 1e-12 else float(np.interp(target, ys, xs))


def half_table(rows, idx, opts):
    acc, cost = np.zeros((len(rows), len(opts))), np.zeros((len(rows), len(opts)))
    for qi, r in enumerate(rows):
        for j, (n, b) in enumerate(opts):
            s = [r["samples"][i]["by_budget"][str(b)] for i in idx]
            acc[qi, j] = expected_majority([x["key"] for x in s], [x["correct"] for x in s], n)
            cost[qi, j] = n * np.mean([x["cost"] for x in s])
    return acc, cost


# ---------------------------------------------------------------- formatting
def f3(x):
    return "–" if x is None or np.isnan(x) else f"{x:.3f}"


def table(header, rows):
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="probe_train")
    ap.add_argument("--val", default="val")
    ap.add_argument("--outdir", default="runs/baselines")
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    rng = np.random.default_rng(0)
    R, md = {}, []

    tr_rows, tr_text = load(a.train)
    va_rows, va_text = load(a.val)
    BUD = sorted(int(b) for b in va_rows[0]["samples"][0]["by_budget"])
    K = len(va_rows[0]["samples"])
    n = len(va_rows)
    lv_tr = np.array([r["level"] for r in tr_rows]); lv = np.array([r["level"] for r in va_rows])
    opts, acc, cost, p1 = option_table(va_rows, budgets=BUD)
    _, _, _, p1_tr = option_table(tr_rows, ns=[1], budgets=BUD)
    oi = {o: i for i, o in enumerate(opts)}
    from sklearn.model_selection import StratifiedKFold
    vfolds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(np.zeros(n), lv))
    boots = [rng.integers(0, n, n) for _ in range(a.boot)]
    R["setup"] = {"train": a.train, "val": a.val, "n_train": len(tr_rows), "n_val": n, "K": K, "budgets": BUD,
                  "options": opts}
    md += ["# Baseline results (validation split)", "",
           f"Train: `{a.train}` ({len(tr_rows)} problems). Evaluation: `{a.val}` ({n} problems). "
           f"K = {K} samples per problem. Budgets B = {BUD}. Options (N, B): N in 1..4 x {len(BUD)} budgets "
           f"= {len(opts)}.", ""]

    # ---- 1. descriptive
    think = np.array([[s["think_tokens"] for s in r["samples"]] for r in va_rows])
    natural = np.array([[s["natural_end"] for s in r["samples"]] for r in va_rows])
    hdr = ["Level", "n"] + [f"B={b}" for b in BUD] + [f"maj@4, B={BUD[-1]}", "mean thinking tokens",
                                                     f"finished thinking by {BUD[-1]}"]
    body = []
    R["accuracy"] = {}
    for L in LEVELS + ["all"]:
        m = np.ones(n, bool) if L == "all" else lv == L
        R["accuracy"][str(L)] = {"n": int(m.sum()), "pass1": p1[m].mean(0).tolist(),
                                 "maj4_top": float(acc[m, oi[(4, BUD[-1])]].mean()),
                                 "think_tokens": float(think[m].mean()), "natural_end": float(natural[m].mean())}
        body.append([L, m.sum()] + [f"{x:.3f}" for x in p1[m].mean(0)] +
                    [f"{acc[m, oi[(4, BUD[-1])]].mean():.3f}", f"{think[m].mean():.0f}", f"{natural[m].mean():.0%}"])
    md += ["## 1. Accuracy of one sample (pass@1) by budget and level", ""] + table(hdr, body) + [""]

    nobox = [float(np.mean([s["by_budget"][str(b)]["pred"] is None for r in va_rows for s in r["samples"]])) for b in BUD]
    forced = [float(np.mean([s["by_budget"][str(b)]["forced"] for r in va_rows for s in r["samples"]])) for b in BUD]
    R["format_failures"] = dict(zip(map(str, BUD), nobox)); R["forced_cut"] = dict(zip(map(str, BUD), forced))
    md += ["Format failures (no `\\boxed{}` answer) and forced cuts, per sample:", ""] + table(
        ["", *[f"B={b}" for b in BUD]],
        [["no boxed answer", *[f"{x:.1%}" for x in nobox]], ["thinking cut at B", *[f"{x:.0%}" for x in forced]]]) + [""]

    hdr = ["B \\ N"] + [f"N={k}" for k in range(1, K + 1)]
    md += ["Uniform options: accuracy (mean tokens per problem).", ""] + table(
        hdr, [[b] + [f"{acc[:, oi[(k, b)]].mean():.3f} ({cost[:, oi[(k, b)]].mean():.0f})" for k in range(1, K + 1)]
              for b in BUD]) + [""]
    R["uniform_options"] = {f"{k},{b}": [float(acc[:, oi[(k, b)]].mean()), float(cost[:, oi[(k, b)]].mean())]
                            for b in BUD for k in range(1, K + 1)}

    old = f"runs/{a.val}/gen_b3.jsonl"
    if os.path.exists(old):
        o_rows = {r["id"]: r for r in read_jsonl(old)}
        shared = [b for b in BUD if str(b) in o_rows[va_rows[0]["id"]]["samples"][0]["by_budget"]]
        _, _, _, p1_old = option_table([o_rows[r["id"]] for r in va_rows], ns=[1], budgets=shared)
        d = {str(b): float(p1[:, BUD.index(b)].mean() - p1_old[:, i].mean()) for i, b in enumerate(shared)}
        R["answer_stage_rerun_delta"] = d
        md += ["Re-running the answer stage on the same traces (new cuts added) changed pass@1 by " +
               ", ".join(f"{v:+.3f} at B={b}" for b, v in d.items()) + " (answer sampling noise).", ""]

    # ---- 2. RQ1 baselines
    len_tr = np.array([r["prompt_tokens"] for r in tr_rows], float)
    len_va = np.array([r["prompt_tokens"] for r in va_rows], float)
    Xt, Xv, vocab = text_matrices(tr_text, len_tr, va_text, len_va)
    zl = lambda x: ((np.log(x) - np.log(len_tr).mean()) / np.log(len_tr).std())[:, None]
    preds = {k: np.zeros((n, len(BUD))) for k in ["Constant (train base rate)", "Prompt length",
                                                  "MATH level (metadata, reference)", "Text-only probe"]}
    chosen_C = {}
    for bi, b in enumerate(BUD):
        y = p1_tr[:, bi]
        preds["Constant (train base rate)"][:, bi] = y.mean()
        preds["Prompt length"][:, bi] = fit_soft_logreg(zl(len_tr), y, 1.0).predict_proba(zl(len_va))[:, 1]
        preds["MATH level (metadata, reference)"][:, bi] = [y[lv_tr == L].mean() for L in lv]
        m, C = fit_cv(Xt, y, lv_tr)
        preds["Text-only probe"][:, bi] = m.predict_proba(Xv)[:, 1]
        chosen_C[b] = C
    R["text_probe"] = {"vocab": vocab, "C": chosen_C}
    R["rq1"] = {}
    for name, P in preds.items():
        R["rq1"][name] = {}
        for bi, b in enumerate(BUD):
            pr, y = P[:, bi], p1[:, bi]
            cal = crossfit_iso(pr, y, vfolds)
            bs = [auroc(pr[i], y[i]) for i in boots] if name != "Constant (train base rate)" else [0.5]
            R["rq1"][name][str(b)] = {"auroc": auroc(pr, y), "auroc_ci": np.nanpercentile(bs, [2.5, 97.5]).tolist(),
                                      "auroc_within_level": auroc_within(pr, y, lv),
                                      "brier": brier(pr, y), "ece": ece(pr, y),
                                      "brier_recal": brier(cal, y), "ece_recal": ece(cal, y)}
    ref_b = 1024 if 1024 in BUD else BUD[len(BUD) // 2]
    md += ["## 2. RQ1 baselines: predict one sample's success before generation", "",
           f"Fit on `{a.train}`, scored on `{a.val}`, per sample. Text-only probe: TF-IDF (1-2 grams of words, "
           f"numbers, LaTeX commands and symbols; {vocab:,} terms) + log prompt length, logistic regression, "
           f"C chosen by 5-fold CV on train. 'Recal.' = isotonic recalibration cross-fitted on val (5 folds).", "",
           f"Main table at B = {ref_b}:", ""]
    body = []
    for name in preds:
        r = R["rq1"][name][str(ref_b)]
        ci = r["auroc_ci"]
        body.append([name, f"{r['auroc']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]" if name.startswith(("Prompt", "MATH", "Text"))
                     else f"{r['auroc']:.3f}", f3(r["auroc_within_level"]), f"{r['brier']:.3f}", f"{r['ece']:.3f}",
                     f"{r['brier_recal']:.3f}", f"{r['ece_recal']:.3f}"])
    md += table(["Predictor", "AUROC [95% CI]", "AUROC within level", "Brier", "ECE", "Brier (recal.)", "ECE (recal.)"],
                body) + ["", "AUROC at every budget:", ""]
    md += table(["Predictor", *[f"B={b}" for b in BUD]],
                [[name, *[f"{R['rq1'][name][str(b)]['auroc']:.3f}" for b in BUD]] for name in preds]) + [""]

    # ---- 3. RQ2 baselines
    uni = (cost.T, acc.T)
    n1 = np.array([o[0] == 1 for o in opts])
    uni_n1 = (cost[:, n1].T, acc[:, n1].T)

    def estimates(pred_p1):
        ae, ce = np.zeros_like(acc), np.zeros_like(cost)
        for j, (k, b) in enumerate(opts):
            bi = BUD.index(b)
            ae[:, j] = crossfit_iso(pred_p1[:, bi], acc[:, j], vfolds)
            ce[:, j] = crossfit_iso(pred_p1[:, bi], cost[:, j], vfolds, increasing="auto", bounds=(None, None))
        return ae, ce

    text_pol = sweep(*estimates(preds["Text-only probe"]), acc, cost)
    la, lc = np.zeros_like(acc), np.zeros_like(cost)
    for tr, te in vfolds:
        for L in LEVELS:
            mt, me = tr[lv[tr] == L], te[lv[te] == L]
            la[me], lc[me] = acc[mt].mean(0), cost[mt].mean(0)
    level_pol = sweep(la, lc, acc, cost)
    oracle_in = sweep(acc, cost, acc, cost)

    opts2 = [(k, b) for b in BUD for k in (1, 2)]
    halves = {h: half_table(va_rows, h, opts2) for h in [(0, 1), (2, 3), (0, 2), (1, 3), (0, 3), (1, 2)]}
    dirs = [((0, 1), (2, 3)), ((2, 3), (0, 1)), ((0, 2), (1, 3)), ((1, 3), (0, 2)), ((0, 3), (1, 2)), ((1, 2), (0, 3))]

    def split_half(allowed=None, m=1.0):
        """Choose on one half, score on the other. The selection estimate is shrunk toward the option's
        mean over problems ((2a + m mu) / (2 + m)); without it, ties (e.g. 0/2 correct at every budget)
        always pick the cheapest option and cap the oracle well below uniform at high budgets."""
        S = []
        for s, e in dirs:
            ea, ec = halves[s]
            S.append(sweep((2 * ea + m * ea.mean(0)) / (2 + m), ec, *halves[e], allowed))
        return np.mean([x[0] for x in S], 0), np.mean([x[1] for x in S], 0)

    oracle_in_n = union(*[sweep(acc, cost, acc, cost, np.array([o[1] == b for o in opts])) for b in BUD])
    oracle_in_b = sweep(acc, cost, acc, cost, n1)
    sh_joint = split_half()
    sh_bonly = split_half(np.array([o[0] == 1 for o in opts2]))
    # With K = 4 there is no honest N-only oracle: on a 2-sample half, N = 2 has the same expected
    # majority-vote accuracy as N = 1 (a 1-1 split is a tie), so N-only never leaves uniform.
    pols = {"Best uniform (N, B)": uni, "Uniform, N = 1": uni_n1, "Text-only allocator": text_pol,
            "Level allocator (reference)": level_pol, "Oracle, in-sample (joint)": oracle_in,
            "Oracle, in-sample (N-only)": oracle_in_n, "Oracle, in-sample (B-only, N = 1)": oracle_in_b,
            "Oracle, split-half (joint)": sh_joint, "Oracle, split-half (B-only, N = 1)": sh_bonly}
    curves = {k: curve(p) for k, p in pols.items()}
    tcost = [float(cost[:, oi[(1, b)]].mean()) for b in BUD]
    R["curves"] = curves
    R["matched"] = {}
    ucv = curves["Best uniform (N, B)"]
    shcv = curves["Oracle, split-half (joint)"]
    for name, pol in pols.items():
        pt = [acc_at(curves[name], c) for c in tcost]
        diffs = np.array([[acc_at(curve(pol, i), c) - acc_at(curve(uni, i), c) for c in tcost] for i in boots])
        with np.errstate(all="ignore"):
            ci = np.nanpercentile(diffs, [2.5, 97.5], axis=0)
        gap = [(p - acc_at(ucv, c)) / (acc_at(shcv, c) - acc_at(ucv, c)) if acc_at(shcv, c) - acc_at(ucv, c) > 0.01
               else float("nan") for p, c in zip(pt, tcost)]
        R["matched"][name] = {"acc": pt, "diff_vs_uniform": [p - acc_at(ucv, c) for p, c in zip(pt, tcost)],
                              "diff_ci": ci.T.tolist(), "oracle_gap_closed": gap}
    md += ["## 3. RQ2 baselines: accuracy at equal mean tokens per problem", "",
           "Each allocator picks one (N, B) per problem by argmax est_acc - lambda * est_cost and is scored on "
           "the measured accuracy; lambda is swept, and the curve is the upper concave hull. Text-only and level "
           "estimates map the predictor to acc(N, B) and cost(N, B) with isotonic regression cross-fitted on val. "
           "Split-half oracle: choose on 2 samples, score on the other 2 (3 pairings x 2 directions, N <= 2; "
           "selection estimates shrunk toward each option's mean with one pseudo-sample). "
           "Columns: the mean token cost of uniform (N = 1, B).", ""]
    hdr = ["Policy", *[f"{c:.0f} tok (B={b})" for c, b in zip(tcost, BUD)]]
    md += table(hdr, [[k, *[f3(x) for x in v["acc"]]] for k, v in R["matched"].items()])
    md += ["", "Difference from best uniform, with paired bootstrap 95% CI over questions:", ""]
    body = []
    for k, v in R["matched"].items():
        if k == "Best uniform (N, B)":
            continue
        body.append([k, *[("–" if np.isnan(d) else f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
                          for d, (lo, hi) in zip(v["diff_vs_uniform"], v["diff_ci"])]])
    md += table(hdr, body)
    md += ["", "Fraction of the split-half oracle gap closed ((policy - uniform) / (split-half oracle - uniform)):", ""]
    md += table(hdr, [[k, *[("–" if np.isnan(g) else f"{g:.0%}") for g in v["oracle_gap_closed"]]]
                      for k, v in R["matched"].items() if not k.startswith(("Best", "Uniform", "Oracle"))])
    tg = [b for b in BUD if b >= 512]
    md += ["", "Mean tokens per problem needed to reach the accuracy of uniform (N = 1, B) "
           "(share of uniform's tokens; '–' = never reaches it):", ""]
    body = []
    R["cost_to_match"] = {}
    for k, cv in curves.items():
        vals = [cost_for(cv, acc[:, oi[(1, b)]].mean()) for b in tg]
        R["cost_to_match"][k] = vals
        body.append([k, *[("–" if np.isnan(v) else f"{v:.0f} ({v / cost[:, oi[(1, b)]].mean():.0%})")
                          for v, b in zip(vals, tg)]])
    md += table(["Policy", *[f"acc {acc[:, oi[(1, b)]].mean():.3f} (B={b}, {cost[:, oi[(1, b)]].mean():.0f} tok)"
                             for b in tg]], body) + [""]

    # ---- figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt, matplotlib.ticker as mt
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "legend.frameon": False})
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for L, col in zip(LEVELS, LEVEL_RAMP):
        y = p1[lv == L].mean(0)
        ax.plot(BUD, y, "o-", color=col, lw=2, ms=5, label=f"Level {L}")
        ax.annotate(f"L{L}", (BUD[-1], y[-1]), xytext=(6, 0), textcoords="offset points", va="center", color=INK2, fontsize=9)
    ax.plot(BUD, p1.mean(0), "s--", color=INK, lw=1.5, ms=5, label="All levels")
    ax.annotate("All", (BUD[-1], p1.mean(0)[-1]), xytext=(6, 0), textcoords="offset points", va="center", color=INK, fontsize=9)
    ax.set_xscale("log", base=2); ax.set_xticks(BUD, [str(b) for b in BUD])
    ax.xaxis.set_minor_locator(mt.NullLocator())
    ax.set_ylim(0, 1); ax.set_xlabel("Thinking budget B (tokens)"); ax.set_ylabel("Accuracy of one sample (pass@1)")
    ax.set_title(f"Accuracy vs. thinking budget, by MATH level (val, n={n})", color=INK, fontsize=11, loc="left")
    ax.legend(fontsize=8, loc="lower right", ncol=2)
    fig.tight_layout(); fig.savefig(os.path.join(a.outdir, "fig_accuracy_by_budget.png"), dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.scatter(cost.mean(0), acc.mean(0), s=22, color="#b9b8b2", zorder=1, label="Uniform options (N, B)")
    style = {"Best uniform (N, B)": dict(color=SERIES["uniform"], lw=2.2, ls="-", marker="o", ms=4),
             "Text-only allocator": dict(color=SERIES["text"], lw=2, ls="-", marker="", ms=0),
             "Level allocator (reference)": dict(color=SERIES["level"], lw=2, ls="-", marker="", ms=0),
             "Oracle, split-half (joint)": dict(color=INK2, lw=1.6, ls="--", marker="", ms=0),
             "Oracle, in-sample (joint)": dict(color=INK2, lw=1.4, ls=":", marker="", ms=0)}
    for k, st in style.items():
        xs, ys = zip(*curves[k])
        ax.plot(xs, ys, label=k, zorder=3 if "Oracle" not in k else 2, **st)
    ax.set_xscale("log"); ax.xaxis.set_minor_locator(mt.NullLocator())
    tk = [t for t in [250, 500, 1000, 2000, 4000, 8000] if t <= cost.mean(0).max() * 1.2]
    ax.set_xticks(tk, [f"{t:,}" for t in tk])
    ax.set_xlabel("Mean tokens per problem (log scale)"); ax.set_ylabel("Accuracy (majority vote)")
    ax.set_title(f"Cost-accuracy curves of the baselines (val, n={n})", color=INK, fontsize=11, loc="left")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(os.path.join(a.outdir, "fig_cost_accuracy.png"), dpi=200); plt.close(fig)
    md += ["![accuracy by budget](fig_accuracy_by_budget.png)", "", "![cost-accuracy](fig_cost_accuracy.png)", ""]

    open(os.path.join(a.outdir, "report.md"), "w", encoding="utf-8").write("\n".join(md))
    json.dump(R, open(os.path.join(a.outdir, "report.json"), "w"), indent=1, default=float)
    print("\n".join(md))


if __name__ == "__main__":
    main()
