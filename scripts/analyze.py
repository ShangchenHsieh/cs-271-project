"""Smoke-test / pilot analysis.

Reads generate.py output (+ meta) and extract_hidden.py output and writes <outdir>/report.md,
report.json and figures. Sections:
  1. Throughput and the projected time for the full label run.
  2. Accuracy by budget and level (single sample and majority of 4); thinking lengths.
  3. RQ1 preview: cross-validated probe AUROC / ECE per layer and budget, vs. a level baseline.
  4. RQ2 preview: cost-accuracy curves for uniform, oracle (joint / N-only / B-only),
     level-based and probe-based allocation; accuracy gain at matched cost.
  5. Optional: does the hidden state encode MATH level (no generation needed)?

Run:  python scripts/analyze.py --gen runs/pilot/gen.jsonl --hidden runs/pilot/hidden.npz --outdir runs/pilot
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import BUDGETS, NS, read_jsonl
from alloc import option_table, frontier, envelope, acc_at

FULL_RUN = {"probe_train": 1000, "val": 250, "test_math500": 500, "test_gsm8k": 300}


def load_hidden(paths, ids):
    feats = {}
    for p in paths:
        z = np.load(p)
        for i, h in zip(z["ids"], z["hidden"]):
            feats[str(i)] = h.astype(np.float32)
        layers = list(z["layers"])
    return np.stack([feats[i] for i in ids]), layers


def ece(p, y, w, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    tot, e = w.sum(), 0.0
    for b in range(bins):
        m = idx == b
        if w[m].sum() > 0:
            e += w[m].sum() / tot * abs(np.average(p[m], weights=w[m]) - np.average(y[m], weights=w[m]))
    return e


def soft_auroc_ece(pred, p1):
    """Sample-level AUROC/ECE: each problem contributes K samples with success rate p1."""
    from sklearn.metrics import roc_auc_score
    y = np.r_[np.ones(len(p1)), np.zeros(len(p1))]
    w = np.r_[p1, 1 - p1]
    pp = np.r_[pred, pred]
    if w[y == 1].sum() == 0 or w[y == 0].sum() == 0:
        return float("nan"), float("nan")
    return float(roc_auc_score(y, pp, sample_weight=w)), float(ece(pp, y, w))


def fit_probe(X, p1):
    """Logistic regression on soft labels (each problem = positive with weight p, negative with 1-p)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    Xd = np.r_[X, X]
    y = np.r_[np.ones(len(X)), np.zeros(len(X))]
    w = np.r_[p1, 1 - p1] + 1e-6
    k = min(64, len(X) - 1)
    m = make_pipeline(StandardScaler(), PCA(k, random_state=0), LogisticRegression(C=0.05, max_iter=2000))
    m.fit(Xd, y, logisticregression__sample_weight=w)
    return m


def cv_folds(levels, k=5, seed=0):
    from sklearn.model_selection import StratifiedKFold
    return list(StratifiedKFold(k, shuffle=True, random_state=seed).split(np.zeros(len(levels)), levels))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", nargs="+", required=True)
    ap.add_argument("--hidden", nargs="*", default=[])
    ap.add_argument("--level-hidden", default=None, help="hidden.npz for a split with levels but no labels")
    ap.add_argument("--level-split", default=None, help="split jsonl matching --level-hidden")
    ap.add_argument("--probe-layer", type=int, default=14)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--budgets", type=int, nargs="*", default=None, help="restrict to these budgets (default: all in data)")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    R = {}
    md = []

    rows = [r for g in a.gen for r in read_jsonl(g)]
    global BUDGETS
    BUDGETS = sorted(a.budgets or [int(b) for b in rows[0]["samples"][0]["by_budget"]])
    ids = [r["id"] for r in rows]
    lv = np.array([r["level"] for r in rows])
    n = len(rows)
    opts, acc, cost, p1 = option_table(rows, budgets=BUDGETS)
    K = len(rows[0]["samples"])

    # ---- 1. throughput
    chunks = [c for g in a.gen if os.path.exists(g + ".meta.json") for c in json.load(open(g + ".meta.json"))["chunks"]]
    fresh = [c for c in chunks if not c.get("cached_traces")]   # chunks that generated their own traces
    think_tps = sum(c["think_tokens"] for c in fresh) / sum(c["think_seconds"] for c in fresh)
    think_pp = np.mean([sum(s["think_tokens"] for s in r["samples"]) for r in rows])  # thinking tokens / problem
    ans_pp_s = sum(c["answer_seconds"] for c in chunks) / sum(c["problems"] for c in chunks)
    ans_pp_tok = sum(c["answer_tokens"] for c in chunks) / sum(c["problems"] for c in chunks)
    per_prob_s = think_pp / think_tps + ans_pp_s
    secs = per_prob_s * n
    gen_tok = (think_pp + ans_pp_tok) * n
    full_n = sum(FULL_RUN.values())
    R["throughput"] = {"problems": n, "seconds": secs, "generated_tokens": gen_tok, "tok_per_s": gen_tok / secs,
                       "think_tok_per_s": think_tps,
                       "answer_tok_per_s": ans_pp_tok / ans_pp_s,
                       "tokens_per_problem": gen_tok / n, "seconds_per_problem": per_prob_s,
                       "full_run_problems": full_n, "full_run_tokens_M": gen_tok / n * full_n / 1e6,
                       "full_run_hours": per_prob_s * full_n / 3600}
    t = R["throughput"]
    md += ["# Smoke test report", "", f"{n} problems x K={K} samples x budgets {BUDGETS}.", "",
           "## 1. Throughput (RTX 3070, vLLM, Qwen3-1.7B bf16)", "",
           f"- Generated {gen_tok:,} tokens in {secs / 60:.1f} min: **{t['tok_per_s']:.0f} tok/s** overall "
           f"(thinking stage {t['think_tok_per_s']:.0f} tok/s, answer stage {t['answer_tok_per_s']:.0f} tok/s).",
           f"- {t['tokens_per_problem']:,.0f} generated tokens and {per_prob_s:.1f} s per problem.",
           f"- Projected full label run ({full_n:,} problems = {FULL_RUN}): **{t['full_run_tokens_M']:.1f}M tokens, "
           f"{t['full_run_hours']:.1f} h** (assumes the pilot's level mix; MATH-500 is harder, GSM8K easier).", ""]

    # ---- 2. accuracy by budget and level
    oi = {o: i for i, o in enumerate(opts)}
    think = np.array([[s["think_tokens"] for s in r["samples"]] for r in rows])
    natural = np.array([[s["natural_end"] for s in r["samples"]] for r in rows])
    md += ["## 2. Accuracy by budget and level", "",
           "Single-sample accuracy (pass@1) / majority vote of 4 (maj@4).", "",
           "| Level | n | " + " | ".join(f"B={b}" for b in BUDGETS) + f" | mean think tokens | finished thinking by {max(BUDGETS)} |",
           "|---" * (len(BUDGETS) + 4) + "|"]
    R["accuracy"] = {}
    for L in list(range(1, 6)) + ["all"]:
        m = np.ones(n, bool) if L == "all" else lv == L
        if m.sum() == 0:
            continue
        cells = []
        for bi, b in enumerate(BUDGETS):
            a1, a4 = p1[m, bi].mean(), acc[m, oi[(4, b)]].mean()
            R["accuracy"][f"{L}/{b}"] = {"pass1": a1, "maj4": a4}
            cells.append(f"{a1:.2f} / {a4:.2f}")
        md.append(f"| {L} | {m.sum()} | " + " | ".join(cells) +
                  f" | {think[m].mean():.0f} | {natural[m].mean():.0%} |")
    fb = [np.mean([s["by_budget"][str(b)]["pred"] is None for r in rows for s in r["samples"]]) for b in BUDGETS]
    md += ["", f"- Fraction of samples with no \\boxed answer: " + ", ".join(f"B={b}: {x:.1%}" for b, x in zip(BUDGETS, fb)),
           f"- Problems never solved at any budget: {(p1.max(1) == 0).mean():.0%}; solved by all 4 samples at B=256: "
           f"{(p1[:, 0] == 1).mean():.0%}.", ""]

    # mean cost per option
    md += ["Mean tokens per problem for each option (N x per-sample cost):", "",
           "| B \\ N | " + " | ".join(map(str, NS)) + " |", "|---" * (len(NS) + 1) + "|"]
    for b in BUDGETS:
        md.append(f"| {b} | " + " | ".join(f"{cost[:, oi[(nn, b)]].mean():.0f}" for nn in NS) + " |")
    md.append("")

    # ---- 3. probe (RQ1 preview)
    probe_preds = {}
    folds = cv_folds(lv, k=5)
    if a.hidden:
        X_all, layers = load_hidden(a.hidden, ids)
        md += ["## 3. RQ1 preview: pre-generation probe (5-fold CV)", "",
               f"Logistic probe on the last prompt token's hidden state (standardize, PCA-64, L2). n={n}, so "
               "these numbers are noisy. Level baseline = mean success of the other folds' problems at the same level.", "",
               "| Feature | " + " | ".join(f"AUROC B={b}" for b in BUDGETS) + " | " +
               " | ".join(f"ECE B={b}" for b in BUDGETS) + " |", "|---" * (2 * len(BUDGETS) + 1) + "|"]
        R["probe"] = {}
        # level baseline (cross-fitted)
        lvl_pred = np.zeros_like(p1)
        for tr, te in folds:
            for L in range(1, 6):
                mt, me = tr[lv[tr] == L], te[lv[te] == L]
                if len(me):
                    lvl_pred[me] = p1[mt].mean(0) if len(mt) else p1[tr].mean(0)
        res = [soft_auroc_ece(lvl_pred[:, bi], p1[:, bi]) for bi in range(len(BUDGETS))]
        R["probe"]["level_baseline"] = res
        md.append("| MATH level (oracle metadata) | " + " | ".join(f"{x[0]:.3f}" for x in res) + " | " +
                  " | ".join(f"{x[1]:.3f}" for x in res) + " |")
        plen = np.array([r["prompt_tokens"] for r in rows], float)
        res = [soft_auroc_ece(-plen / plen.max() + 1, p1[:, bi])[0] for bi in range(len(BUDGETS))]
        md.append("| prompt length (shorter = easier) | " + " | ".join(f"{x:.3f}" for x in res) + " | - | - | - |")
        for li, layer in enumerate(layers):
            X = X_all[:, li]
            pred = np.zeros_like(p1)
            for tr, te in folds:
                for bi in range(len(BUDGETS)):
                    pred[te, bi] = fit_probe(X[tr], p1[tr, bi]).predict_proba(X[te])[:, 1]
            res = [soft_auroc_ece(pred[:, bi], p1[:, bi]) for bi in range(len(BUDGETS))]
            R["probe"][f"layer{layer}"] = res
            md.append(f"| hidden layer {layer} | " + " | ".join(f"{x[0]:.3f}" for x in res) + " | " +
                      " | ".join(f"{x[1]:.3f}" for x in res) + " |")
            probe_preds[layer] = pred
        md.append("")

    # ---- 4. allocation (RQ2 preview)
    from sklearn.isotonic import IsotonicRegression

    def estimates_from(pred_p1):
        """Cross-fitted (acc, cost) estimates from out-of-fold predicted single-sample success per budget:
        isotonic map predicted p1(B) -> measured acc(N, B), fitted on the training folds' OOF predictions
        (so it also recalibrates the probe), and mean cost per option."""
        ae, ce = np.zeros_like(acc), np.zeros_like(cost)
        for tr, te in folds:
            for j, (nn, b) in enumerate(opts):
                bi = BUDGETS.index(b)
                iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(pred_p1[tr, bi], acc[tr, j])
                ae[te, j] = iso.predict(pred_p1[te, bi])
                ce[te, j] = cost[tr, j].mean()
        return ae, ce

    lvl_acc, lvl_cost = np.zeros_like(acc), np.zeros_like(cost)
    for tr, te in folds:
        for L in range(1, 6):
            mt, me = tr[lv[tr] == L], te[lv[te] == L]
            if len(me):
                lvl_acc[me], lvl_cost[me] = acc[mt].mean(0), cost[mt].mean(0)
    allB = np.array([True] * len(opts))
    only_n = {b: np.array([o[1] == b for o in opts]) for b in BUDGETS}
    only_b = {nn: np.array([o[0] == nn for o in opts]) for nn in NS}

    def union(curves):
        return envelope([p for c in curves for p in c])

    curves = {
        "uniform": envelope([(cost[:, j].mean(), acc[:, j].mean()) for j in range(len(opts))]),
        "oracle joint (N,B)": frontier(acc, cost, acc, cost, allB),
        "oracle N-only": union([frontier(acc, cost, acc, cost, m) for m in only_n.values()]),
        "oracle B-only": union([frontier(acc, cost, acc, cost, m) for m in only_b.values()]),
        "level-based joint": frontier(lvl_acc, lvl_cost, acc, cost, allB),
    }
    for layer, pred in probe_preds.items():
        pa, pc = estimates_from(pred)
        curves[f"probe joint (layer {layer})"] = frontier(pa, pc, acc, cost, allB)
        if layer == a.probe_layer:
            curves[f"probe N-only (layer {layer})"] = union([frontier(pa, pc, acc, cost, m) for m in only_n.values()])
            curves[f"probe B-only (layer {layer})"] = union([frontier(pa, pc, acc, cost, m) for m in only_b.values()])
    R["curves"] = curves

    uni = curves["uniform"]
    bm = max(BUDGETS)
    ref = [(1, 256), (1, 1024), (1, 2048), (2, bm), (4, bm)] + ([(1, bm)] if bm > 2048 else [])
    md += ["## 4. RQ2 preview: accuracy at matched average cost", "",
           "Each allocator picks one (N, B) per problem with argmax est_acc - lam * est_cost and is scored on the "
           "measured accuracy. Oracle = true per-problem values (in-sample upper bound; optimistic with K=4). "
           "Level-based and probe-based estimates are cross-fitted (5-fold).", "",
           "| Policy | " + " | ".join(f"@ cost of uniform {o} ({cost[:, oi[o]].mean():.0f} tok)" for o in ref) + " |",
           "|---" * (len(ref) + 1) + "|"]
    R["matched"] = {}
    for name, cv in curves.items():
        vals = [acc_at(cv, cost[:, oi[o]].mean()) for o in ref]
        R["matched"][name] = vals
        md.append(f"| {name} | " + " | ".join("-" if np.isnan(v) else f"{v:.3f}" for v in vals) + " |")
    # tokens needed to match uniform's accuracy (cost saving at equal accuracy)
    def cost_for(cv, target):
        xs, ys = zip(*cv)
        if target > ys[-1] + 1e-12:
            return float("nan")
        return float(np.interp(target, ys, xs))   # curve is increasing in both axes
    tg = [(1, 1024), (1, 2048), (4, 2048)] + ([(1, bm), (4, bm)] if bm > 2048 else [])
    md += ["", "Mean tokens per problem needed to match a uniform option's accuracy (lower is better; "
           "'-' = never reaches it):", "",
           "| Policy | " + " | ".join(f"acc of uniform {o} = {acc[:, oi[o]].mean():.3f} ({cost[:, oi[o]].mean():.0f} tok)" for o in tg) + " |",
           "|---" * (len(tg) + 1) + "|"]
    R["cost_to_match"] = {}
    for name, cv in curves.items():
        vals = [cost_for(cv, acc[:, oi[o]].mean()) for o in tg]
        R["cost_to_match"][name] = vals
        md.append(f"| {name} | " + " | ".join("-" if np.isnan(v) else f"{v:.0f} ({v / cost[:, oi[o]].mean():.0%})"
                                             for v, o in zip(vals, tg)) + " |")
    md.append("")

    # ---- 5. level from hidden (no generation needed)
    if a.level_hidden and a.level_split:
        from sklearn.linear_model import RidgeCV
        from sklearn.model_selection import cross_val_predict
        from scipy.stats import spearmanr
        srows = read_jsonl(a.level_split)
        Xl, layers = load_hidden([a.level_hidden], [r["id"] for r in srows])
        yl = np.array([r["level"] for r in srows], float)
        md += ["## 5. Does the pre-generation hidden state encode MATH level?", "",
               f"Ridge regression, 5-fold CV, n={len(srows)} (balanced 200 per level).", "",
               "| Layer | Spearman(pred, level) | exact level acc (rounded) | within 1 level |", "|---|---|---|---|"]
        R["level_probe"] = {}
        for li, layer in enumerate(layers):
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler
            m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.geomspace(1, 1e5, 11)))
            pr = cross_val_predict(m, Xl[:, li], yl, cv=5)
            rho = spearmanr(pr, yl).statistic
            ex = (np.clip(np.round(pr), 1, 5) == yl).mean()
            w1 = (np.abs(np.clip(np.round(pr), 1, 5) - yl) <= 1).mean()
            R["level_probe"][f"layer{layer}"] = {"spearman": rho, "exact": ex, "within1": w1}
            md.append(f"| {layer} | {rho:.3f} | {ex:.2f} | {w1:.2f} |")
        md += ["", "Chance: exact 0.20, within-1 0.52.", ""]

    # ---- figures
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt, matplotlib.ticker
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
        for L in range(1, 6):
            m = lv == L
            if m.any():
                ax[0].plot(BUDGETS, p1[m].mean(0), "o-", label=f"Level {L}")
        ax[0].plot(BUDGETS, p1.mean(0), "k--", label="all")
        ax[0].set_xscale("log", base=2); ax[0].set_xticks(BUDGETS, BUDGETS)
        ax[0].set_xlabel("thinking budget B (tokens)"); ax[0].set_ylabel("pass@1"); ax[0].set_ylim(0, 1)
        ax[0].legend(fontsize=8); ax[0].set_title("Accuracy vs budget by level")
        for name, cv in curves.items():
            xs, ys = zip(*cv)
            ax[1].plot(xs, ys, ".-" if "oracle" not in name else ":", label=name)
        for j, o in enumerate(opts):
            ax[1].scatter(cost[:, j].mean(), acc[:, j].mean(), c="gray", s=10)
        ax[1].set_xlabel("mean tokens per problem"); ax[1].set_ylabel("accuracy"); ax[1].set_xscale("log")
        ax[1].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        tk = [t for t in [250, 500, 1000, 2000, 4000, 8000, 16000] if t <= cost.max() * 1.5]
        ax[1].set_xticks(tk, [str(t) for t in tk])
        ax[1].legend(fontsize=7); ax[1].set_title("Cost-accuracy (gray = uniform options)")
        fig.tight_layout(); fig.savefig(os.path.join(a.outdir, "smoke.png"), dpi=130)
        md += ["![smoke](smoke.png)", ""]
    except Exception as e:
        md += [f"(figure skipped: {e})"]

    open(os.path.join(a.outdir, "report.md"), "w", encoding="utf-8").write("\n".join(md))
    json.dump(R, open(os.path.join(a.outdir, "report.json"), "w"), indent=1, default=float)
    print("\n".join(md))


if __name__ == "__main__":
    main()
