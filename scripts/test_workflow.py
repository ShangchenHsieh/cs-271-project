"""CPU-only tests for the workflow logic (no GPU, no model download).
Run:  python scripts/test_workflow.py   (Windows .venv-win or WSL ~/ttc-venv)
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import (is_correct, last_boxed, answer_prompt_ids, majority_acc, expected_majority,
                    THINK_CLOSE, EARLY_STOP)
from alloc import option_table, frontier, envelope, acc_at, options

FAILS = []


def check(name, cond):
    print(("ok   " if cond else "FAIL ") + name)
    if not cond:
        FAILS.append(name)


def test_grader():
    cases = [("\\frac{1}{2}", "so \\boxed{\\dfrac{1}{2}}", True),
             ("\\frac{1}{2}", "\\boxed{0.5}", True),
             ("3", "\\boxed{3.0}", True),
             ("10", "\\boxed{\\text{10}}", True),
             ("(1,2)", "\\boxed{(1, 2)}", True),
             ("\\sqrt{2}", "\\boxed{\\sqrt 2}", True),
             ("5", "\\boxed{6}", False),
             ("5", "the answer is 5", False),               # no box -> wrong
             ("90^\\circ", "\\boxed{90}", True),
             ("x^2+1", "\\boxed{1+x^2}", True),
             ("18", "\\boxed{18 \\text{ inches}}", True),     # lenient by design (units stripped)
             ("987,\\!436", "\\boxed{987436}", True),          # thousands separator
             ("(1,234)", "\\boxed{(1,234)}", True),            # tuple, not a separator
             ("1,234", "\\boxed{1234}", True),
             ("(10,3)", "\\boxed{(-10, 3)}", False),
             ("\\frac{2}{9}", "**Final Answer**\n\\boxed{\\frac{2}{9}}", True)]  # boxed-mode prefix
    for gold, text, want in cases:
        got, _ = is_correct(gold, text)
        check(f"grade {gold!r} vs {text!r} -> {want}", got == want)
    check("last_boxed nested", last_boxed("\\boxed{a} then \\boxed{\\frac{1}{x}}") == "\\frac{1}{x}")
    check("last_boxed no braces", last_boxed("\\boxed 7.") == "7")


class FakeTok:
    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]


def test_budget_cut():
    tok, END = FakeTok(), -1
    prompt = [1, 2]
    natural = [10, 11, 12, END]           # ends naturally after 3 thinking tokens
    ids, used, forced = answer_prompt_ids(tok, prompt, natural, 2, END)
    check("cut natural trace at B=2", used == 2 and forced and ids == prompt + [10, 11] + tok.encode(EARLY_STOP))
    ids, used, forced = answer_prompt_ids(tok, prompt, natural, 3, END)
    check("natural end exactly at B keeps natural close", used == 3 and not forced and ids == prompt + [10, 11, 12] + tok.encode(THINK_CLOSE))
    ids, used, forced = answer_prompt_ids(tok, prompt, natural, 100, END)
    check("B above natural length -> natural close", used == 3 and not forced)
    long = list(range(100, 110))           # hit the max length, no </think>
    ids, used, forced = answer_prompt_ids(tok, prompt, long, 100, END)
    check("unfinished trace is always forced", used == 10 and forced)


def test_majority():
    check("clear majority right", majority_acc(["a", "a", "b"], [True, True, False]) == 1.0)
    check("clear majority wrong", majority_acc(["a", "b", "b"], [True, False, False]) == 0.0)
    check("tie -> 0.5", majority_acc(["a", "b"], [True, False]) == 0.5)
    check("abstain ignored", majority_acc([None, None, "a"], [False, False, True]) == 1.0)
    check("all abstain -> 0", majority_acc([None, None], [False, False]) == 0.0)
    keys, corr = ["a", "a", "b", "c"], [True, True, False, False]
    check("N=1 equals mean correctness", abs(expected_majority(keys, corr, 1) - 0.5) < 1e-12)
    # N=2: pairs (6): aa ->1, ab,ac (x2 each) -> 0.5, bc -> 0  => (1 + 4*0.5 + 0)/6 = 0.5
    check("N=2 expectation", abs(expected_majority(keys, corr, 2) - 0.5) < 1e-12)
    check("N=4 majority a", expected_majority(keys, corr, 4) == 1.0)


def fake_row(correct_by_b, cost_by_b):
    samples = []
    for k in range(4):
        samples.append({"by_budget": {str(b): {"correct": correct_by_b[b][k], "key": "g" if correct_by_b[b][k] else f"w{k}",
                                               "cost": cost_by_b[b]} for b in correct_by_b}})
    return {"samples": samples}


def test_alloc():
    B = [256, 1024, 2048]
    easy = fake_row({b: [True] * 4 for b in B}, {256: 200, 1024: 300, 2048: 300})
    hard = fake_row({256: [False] * 4, 1024: [True, False, False, False], 2048: [True, True, True, False]},
                    {256: 300, 1024: 1100, 2048: 2100})
    rows = [easy, hard]
    opts, acc, cost, p1 = option_table(rows, budgets=B)   # the fake rows have only these 3 cuts
    check("12 options", len(opts) == 12 and opts[0] == (1, 256))
    check("p1 easy/hard", np.allclose(p1[0], 1) and np.allclose(p1[1], [0, .25, .75]))
    o = opts.index((1, 2048))
    check("cost scales with N", np.isclose(cost[1, opts.index((4, 2048))], 4 * cost[1, o]))
    # Oracle: easy gets (1,256) at 200 tokens; hard gets (1,2048). Uniform (1,2048) costs (300+2100)/2.
    orc = frontier(acc, cost, acc, cost)
    uni = envelope([(cost[:, j].mean(), acc[:, j].mean()) for j in range(len(opts))])
    c = cost[:, o].mean()
    check("oracle >= uniform at uniform's cost", acc_at(orc, c) >= acc_at(uni, c) - 1e-12)
    check("oracle strictly better here", acc_at(orc, c) > acc_at(uni, c))
    const = np.tile(acc.mean(0), (2, 1)), np.tile(cost.mean(0), (2, 1))
    cf = frontier(*const, acc, cost)
    check("constant estimate reproduces uniform curve", all(abs(acc_at(cf, x) - acc_at(uni, x)) < 1e-9 for x, _ in uni))
    check("envelope is increasing", all(b[1] > a[1] and b[0] > a[0] for a, b in zip(orc, orc[1:])))


if __name__ == "__main__":
    test_grader(); test_budget_cut(); test_majority(); test_alloc()
    print(f"\n{len(FAILS)} failed" if FAILS else "\nall passed")
    sys.exit(1 if FAILS else 0)
