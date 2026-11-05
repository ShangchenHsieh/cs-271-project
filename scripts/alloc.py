"""Option tables and (N, B) allocation.

An option is a pair (N, B). For each problem q and option o we have
  acc[q, o]  = expected majority-vote correctness of N samples at budget B
               (mean over all size-N subsets of the K labelled samples)
  cost[q, o] = N x mean generated tokens per sample at budget B (thinking used + answer)
An allocator gets *estimates* of acc and cost, chooses one option per problem by a
Lagrangian rule (argmax acc_est - lam * cost_est), and is scored on the *true* values.
Sweeping lam traces a cost-accuracy curve. A constant estimate gives uniform allocation.
"""
import numpy as np
from common import BUDGETS, NS, expected_majority


def options(ns=NS, budgets=BUDGETS):
    return [(n, b) for b in budgets for n in ns]


def option_table(gen_rows, ns=NS, budgets=BUDGETS):
    opts = options(ns, budgets)
    acc = np.zeros((len(gen_rows), len(opts)))
    cost = np.zeros_like(acc)
    p1 = np.zeros((len(gen_rows), len(budgets)))          # single-sample success rate per budget
    for qi, r in enumerate(gen_rows):
        for bi, b in enumerate(budgets):
            s = [x["by_budget"][str(b)] for x in r["samples"]]
            p1[qi, bi] = np.mean([x["correct"] for x in s])
        for oi, (n, b) in enumerate(opts):
            s = [x["by_budget"][str(b)] for x in r["samples"]]
            acc[qi, oi] = expected_majority([x["key"] for x in s], [x["correct"] for x in s], n)
            cost[qi, oi] = n * np.mean([x["cost"] for x in s])
    return opts, acc, cost, p1


def choose(acc_est, cost_est, lam, allowed=None):
    score = acc_est - lam * cost_est
    if allowed is not None:
        score = np.where(allowed[None, :], score, -np.inf)
    return score.argmax(1)


def frontier(acc_est, cost_est, acc_true, cost_true, allowed=None, lams=None):
    """(mean true cost, mean true acc) for a sweep of lam, reduced to its Pareto envelope."""
    if lams is None:
        lams = np.concatenate([[0], np.geomspace(1e-7, 1e-1, 200), [np.inf]])
    pts = set()
    q = np.arange(len(acc_true))
    for lam in lams:
        if np.isinf(lam):  # cheapest option per problem
            c = np.where(allowed[None, :], cost_est, np.inf) if allowed is not None else cost_est
            ch = c.argmin(1)
        else:
            ch = choose(acc_est, cost_est, lam, allowed)
        pts.add((float(cost_true[q, ch].mean()), float(acc_true[q, ch].mean())))
    return envelope(sorted(pts))


def envelope(pts):
    """Upper concave hull of (cost, acc) points. Mixing two allocations at random gives any
    point on the segment between them, so the hull is the fair achievable curve."""
    pts = sorted(set(pts))
    hull = []
    for p in pts:
        while len(hull) >= 2 and _cross(hull[-2], hull[-1], p) >= 0:
            hull.pop()
        hull.append(p)
    # keep only the increasing part (more cost must buy more accuracy)
    best, out = -1, []
    for c, a in hull:
        if a > best:
            out.append((c, a)); best = a
    return out


def _cross(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def acc_at(curve, c):
    """Accuracy of a curve at average cost c (linear interpolation; NaN outside its range)."""
    xs, ys = zip(*curve)
    if c < xs[0] - 1e-9:
        return float("nan")
    return float(np.interp(c, xs, ys))
