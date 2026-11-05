"""Download MATH, MATH-500, and GSM8K; clean them; write fixed project splits.

Output (data/splits/):
  probe_train.jsonl  1,000 MATH train problems (200 per level)
  val.jsonl          250 MATH test problems not in MATH-500 (50 per level)
  pilot.jsonl        50 problems = first 10 per level of val.jsonl
  test_math500.jsonl all 500 MATH-500 problems
  test_gsm8k.jsonl   300 random GSM8K test problems
  summary.json       counts per split and level

Each line: {"id", "source", "problem", "answer", "level", "subject"}.
Uses only the Python standard library plus pyarrow.
"""
import argparse, json, os, random, re, urllib.request, collections
import pyarrow.parquet as pq

SUBJECTS = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra",
            "number_theory", "prealgebra", "precalculus"]
MATH_URL = "https://huggingface.co/api/datasets/EleutherAI/hendrycks_math/parquet/{s}/{sp}/0.parquet"
MATH500_URL = "https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/main/test.jsonl"
GSM_URL = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/{sp}.jsonl"
SEED = 271
N_TRAIN_PER_LEVEL, N_VAL_PER_LEVEL, N_PILOT_PER_LEVEL, N_GSM = 200, 50, 10, 300


def fetch(url, path):
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        urllib.request.urlretrieve(url, path)
    return path


def norm_ws(s):
    return re.sub(r"\s+", " ", s).strip()


def last_boxed(sol):
    """Content of the last \\boxed{...} (brace matched). Also accepts '\\boxed 2'."""
    i = sol.rfind("\\boxed")
    if i < 0:
        return None
    rest = sol[i + len("\\boxed"):]
    if not rest.startswith("{"):
        m = re.match(r"\s+([^\s$]+)", rest)
        return m.group(1).rstrip(".") if m else None
    depth = 0
    for k, ch in enumerate(rest):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return rest[1:k]
    return None


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    a = ap.parse_args()
    raw, out = os.path.join(a.out, "raw"), os.path.join(a.out, "splits")
    os.makedirs(out, exist_ok=True)

    # MATH (train + test)
    math = {"train": [], "test": []}
    for s in SUBJECTS:
        for sp in ("train", "test"):
            p = fetch(MATH_URL.format(s=s, sp=sp), os.path.join(raw, "math", f"{s}_{sp}.parquet"))
            for i, r in enumerate(pq.read_table(p).to_pylist()):
                math[sp].append({"id": f"math-{sp}-{s}-{i}", "source": "MATH", "problem": r["problem"],
                                 "solution": r["solution"], "level_str": r["level"], "subject": r["type"]})
    m500 = [json.loads(l) for l in open(fetch(MATH500_URL, os.path.join(raw, "math500.jsonl")), encoding="utf-8")]
    m500_set = {norm_ws(r["problem"]) for r in m500}
    test_set = {norm_ws(r["problem"]) for r in math["test"]}

    report = collections.Counter()

    def clean(rows, banned):
        seen, kept = set(), []
        for r in rows:
            key = norm_ws(r["problem"])
            if not re.fullmatch(r"Level [1-5]", r["level_str"]):
                report["dropped_no_level"] += 1; continue
            ans = last_boxed(r["solution"])
            if ans is None:
                report["dropped_no_answer"] += 1; continue
            if key in banned:
                report["dropped_leak"] += 1; continue
            if key in seen:
                report["dropped_duplicate"] += 1; continue
            seen.add(key)
            kept.append({"id": r["id"], "source": "MATH", "problem": r["problem"], "answer": ans,
                         "level": int(r["level_str"][-1]), "subject": r["subject"]})
        return kept

    train = clean(math["train"], banned=test_set)
    val_pool = clean([r for r in math["test"] if norm_ws(r["problem"]) not in m500_set], banned=set())
    assert all(norm_ws(r["problem"]) in test_set for r in m500), "MATH-500 not inside MATH test"

    rng = random.Random(SEED)

    def stratified(rows, n):
        picked = []
        for lv in range(1, 6):
            c = sorted([r for r in rows if r["level"] == lv], key=lambda r: r["id"])
            picked += rng.sample(c, n)
        return picked

    probe_train = stratified(train, N_TRAIN_PER_LEVEL)
    val = stratified(val_pool, N_VAL_PER_LEVEL)
    pilot = [r for lv in range(1, 6) for r in [x for x in val if x["level"] == lv][:N_PILOT_PER_LEVEL]]
    test_m500 = [{"id": "math500-" + r["unique_id"], "source": "MATH-500", "problem": r["problem"],
                  "answer": r["answer"], "level": int(r["level"]), "subject": r["subject"]} for r in m500]
    gsm = [json.loads(l) for l in open(fetch(GSM_URL.format(sp="test"), os.path.join(raw, "gsm8k_test.jsonl")), encoding="utf-8")]
    gsm_rows = [{"id": f"gsm8k-test-{i}", "source": "GSM8K", "problem": g["question"],
                 "answer": g["answer"].split("####")[-1].strip().replace(",", ""), "level": None,
                 "subject": "grade-school"} for i, g in enumerate(gsm)]
    test_gsm = rng.sample(gsm_rows, N_GSM)

    splits = {"probe_train": probe_train, "val": val, "pilot": pilot,
              "test_math500": test_m500, "test_gsm8k": test_gsm}
    summary = {"cleaning": dict(report), "math_train_clean": len(train), "val_pool": len(val_pool)}
    for name, rows in splits.items():
        write_jsonl(os.path.join(out, f"{name}.jsonl"), rows)
        summary[name] = {"n": len(rows), "by_level": dict(sorted(collections.Counter(
            str(r["level"]) for r in rows).items()))}
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
