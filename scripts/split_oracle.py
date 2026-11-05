"""Split-half oracle: is the oracle's headroom real per-problem structure or K=4 sampling luck?
Choose each problem's option (N in {1,2}, any B) from samples {0,1}, score it on samples {2,3}
(and the reverse), so selection and evaluation use independent samples. The gap between the
in-sample oracle and this honest oracle is the part that comes from noise.
Run:  python scripts/split_oracle.py runs/val100_b4096/gen.jsonl
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import read_jsonl, expected_majority
from alloc import frontier, envelope, acc_at

rows = read_jsonl(sys.argv[1])
budgets = sorted(int(b) for b in rows[0]["samples"][0]["by_budget"])
opts = [(n, b) for b in budgets for n in (1, 2)]


def table(idx):
    acc = np.zeros((len(rows), len(opts))); cost = np.zeros_like(acc)
    for q, r in enumerate(rows):
        for j, (n, b) in enumerate(opts):
            s = [r["samples"][i]["by_budget"][str(b)] for i in idx]
            acc[q, j] = expected_majority([x["key"] for x in s], [x["correct"] for x in s], n)
            cost[q, j] = n * np.mean([x["cost"] for x in s])
    return acc, cost

A, B = table([0, 1]), table([2, 3])
full = table([0, 1, 2, 3])
uni = envelope([(full[1][:, j].mean(), full[0][:, j].mean()) for j in range(len(opts))])
insample = frontier(full[0], full[1], full[0], full[1])
lams = np.concatenate([[0], np.geomspace(1e-7, 1e-1, 200), [np.inf]])
pts = []
for lam in lams:  # choose on one half, evaluate on the other, average both directions
    cs, as_ = [], []
    for (ea, ec), (ta, tc) in [(A, B), (B, A)]:
        ch = ec.argmin(1) if np.isinf(lam) else (ea - lam * ec).argmax(1)
        q = np.arange(len(rows))
        cs.append(tc[q, ch].mean()); as_.append(ta[q, ch].mean())
    pts.append((np.mean(cs), np.mean(as_)))
honest = envelope(pts)
print(f"{len(rows)} problems, budgets {budgets}, options N in {{1,2}}")
print(f"{'target (uniform N=1)':>24} | {'uniform tok':>11} | {'in-sample oracle':>16} | {'split-half oracle':>17}")
for b in budgets[1:]:
    j = opts.index((1, b)); target = full[0][:, j].mean()
    def cost_for(cv):
        xs, ys = zip(*cv)
        return float("nan") if target > ys[-1] else float(np.interp(target, ys, xs))
    u = full[1][:, j].mean()
    print(f"{'B=%d acc %.3f' % (b, target):>24} | {u:11.0f} | {cost_for(insample):9.0f} ({cost_for(insample)/u:4.0%}) | {cost_for(honest):10.0f} ({cost_for(honest)/u:4.0%})")
print(f"\n{'at cost of uniform':>24} | {'uniform acc':>11} | {'in-sample oracle':>16} | {'split-half oracle':>17}")
for b in budgets:
    j = opts.index((1, b)); u = full[1][:, j].mean()
    print(f"{'(1,%d) = %d tok' % (b, u):>24} | {acc_at(uni, u):11.3f} | {acc_at(insample, u):16.3f} | {acc_at(honest, u):17.3f}")
print(f"max accuracy: uniform {uni[-1][1]:.3f}, in-sample {insample[-1][1]:.3f}, split-half {honest[-1][1]:.3f} at {honest[-1][0]:.0f} tok")
