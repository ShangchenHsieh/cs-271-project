"""Re-grade a generate.py output in place with the current grader (no GPU).
Uses the stored pred: correct = is_correct(gold, "\\boxed{pred}"); key = answer_key(pred).
Run (WSL, where math-verify works):  python scripts/regrade.py runs/pilot/gen.jsonl
"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from common import read_jsonl, write_jsonl, is_correct, answer_key

for path in sys.argv[1:]:
    rows, changed = read_jsonl(path), 0
    for r in rows:
        for s in r["samples"]:
            for v in s["by_budget"].values():
                ok = bool(is_correct(r["answer"], "\\boxed{" + v["pred"] + "}")[0]) if v["pred"] is not None else False
                changed += ok != v["correct"]
                v["correct"], v["key"] = ok, answer_key(v["pred"])
    write_jsonl(path, rows)
    print(f"{path}: {changed} labels changed")
