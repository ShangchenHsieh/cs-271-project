"""Label generation with budget forcing (vLLM).

Stage 1: K thinking traces per problem, each up to max(BUDGETS) tokens, stopped at </think>.
         Traces (token ids) are cached in <out>.traces.jsonl, so stage 2 can be re-run
         (e.g. another answer mode) without regenerating them.
Stage 2: for each trace and each budget B, cut the trace at B (or keep the natural end
         if it ended before B), close the thinking block and generate only the answer.
         Budgets at or above the natural length share one answer (no extra generation).
         --answer-mode boxed (default): prefill "**Final Answer**\\n\\boxed{" and allow 48 tokens.
         --answer-mode full: let the model write its usual solution (up to ANSWER_MAX tokens).

Output JSONL, one row per problem:
  {id, level, subject, answer, prompt_tokens,
   samples: [{think_tokens, natural_end, think_text?,
              by_budget: {B: {pred, correct, key, used_think, forced, answer_tokens, answer_finished, cost}}}]}
plus <out>.meta.json with timing and token counts per chunk.

Run in WSL:  python scripts/generate.py --split data/splits/pilot.jsonl --out runs/pilot/gen.jsonl
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(__file__))
from common import (MODEL, BUDGETS, K, ANSWER_MAX, ANSWER_MAX_BOXED, ANSWER_PREFIX, MAX_MODEL_LEN, SAMPLING,
                    SEED, read_jsonl, prompt_ids, answer_prompt_ids, is_correct, answer_key)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--k", type=int, default=K)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--answer-mode", choices=["boxed", "full"], default="boxed")
    ap.add_argument("--traces", default=None, help="trace cache (default <out>.traces.jsonl)")
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--max-num-seqs", type=int, default=32)
    ap.add_argument("--save-text", action="store_true", help="store thinking and answer text (debugging)")
    ap.add_argument("--budgets", type=int, nargs="+", default=BUDGETS)
    ap.add_argument("--max-model-len", type=int, default=MAX_MODEL_LEN)
    ap.add_argument("--chunk", type=int, default=100, help="problems per chunk (checkpointing)")
    a = ap.parse_args()

    from vllm import LLM, SamplingParams
    budgets = sorted(a.budgets)
    rows = read_jsonl(a.split)[: a.limit]
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    done = {r["id"] for r in read_jsonl(a.out)} if os.path.exists(a.out) else set()
    todo = [r for r in rows if r["id"] not in done]
    tr_path = a.traces or a.out + ".traces.jsonl"
    cache = {r["id"]: r for r in read_jsonl(tr_path)} if os.path.exists(tr_path) else {}
    print(f"{len(rows)} problems, {len(done)} already done, {len(todo)} to run, "
          f"{sum(r['id'] in cache for r in todo)} with cached traces", flush=True)

    t0 = time.time()
    llm = LLM(model=a.model, dtype="bfloat16", max_model_len=a.max_model_len, seed=SEED,
              gpu_memory_utilization=a.gpu_mem, max_num_seqs=a.max_num_seqs, enable_prefix_caching=True)
    tok = llm.get_tokenizer()
    think_end = tok.convert_tokens_to_ids("</think>")
    load_s = time.time() - t0
    sp_think = SamplingParams(n=a.k, max_tokens=max(budgets), stop_token_ids=[think_end], **SAMPLING)
    if a.answer_mode == "boxed":
        prefix_text, prefix_ids = ANSWER_PREFIX, tok.encode(ANSWER_PREFIX, add_special_tokens=False)
        sp_ans = SamplingParams(n=1, max_tokens=ANSWER_MAX_BOXED, stop=["\n"], **SAMPLING)
    else:
        prefix_text, prefix_ids = "", []
        sp_ans = SamplingParams(n=1, max_tokens=ANSWER_MAX, **SAMPLING)

    meta_path = a.out + ".meta.json"
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {
        "model": a.model, "k": a.k, "budgets": budgets, "answer_mode": a.answer_mode, "chunks": []}
    meta["load_seconds"] = load_s

    for c0 in range(0, len(todo), a.chunk):
        chunk = todo[c0: c0 + a.chunk]
        prompts = [prompt_ids(tok, r["problem"]) for r in chunk]

        # Stage 1: thinking traces (cached).
        need = [i for i, r in enumerate(chunk) if r["id"] not in cache]
        ts = time.time()
        n_new_think = 0
        if need:
            th_out = llm.generate([{"prompt_token_ids": prompts[i]} for i in need], sp_think)
            with open(tr_path, "a", encoding="utf-8") as f:
                for i, o in zip(need, th_out):
                    ids_list = []
                    for s in o.outputs:
                        ids = list(s.token_ids)
                        n_new_think += len(ids)
                        if s.finish_reason == "stop" and s.stop_reason == think_end and think_end not in ids:
                            ids.append(think_end)  # make the natural end explicit
                        ids_list.append(ids)
                    rec = {"id": chunk[i]["id"], "think_ids": ids_list}
                    cache[rec["id"]] = rec
                    f.write(json.dumps(rec) + "\n")
        t_think = time.time() - ts

        # Stage 2: unique (problem, sample, cut) answer requests.
        reqs, index = [], {}
        for pi, (r, p) in enumerate(zip(chunk, prompts)):
            for si, ids in enumerate(cache[r["id"]]["think_ids"]):
                for B in budgets:
                    ap_ids, used, forced = answer_prompt_ids(tok, p, ids, B, think_end)
                    key = (pi, si, used, forced)
                    if key not in index:
                        index[key] = len(reqs)
                        reqs.append(ap_ids + prefix_ids)
        ts = time.time()
        ans_out = llm.generate([{"prompt_token_ids": q} for q in reqs], sp_ans)
        t_ans = time.time() - ts

        out_rows = []
        for pi, (r, p) in enumerate(zip(chunk, prompts)):
            samples = []
            for si, ids in enumerate(cache[r["id"]]["think_ids"]):
                natural = think_end in ids
                by_b = {}
                for B in budgets:
                    _, used, forced = answer_prompt_ids(tok, p, ids, B, think_end)
                    o = ans_out[index[(pi, si, used, forced)]].outputs[0]
                    text = prefix_text + o.text
                    ok, pred = is_correct(r["answer"], text)
                    by_b[str(B)] = {"pred": pred, "correct": bool(ok), "key": answer_key(pred),
                                    "used_think": used, "forced": forced, "answer_tokens": len(o.token_ids),
                                    "answer_finished": o.finish_reason == "stop", "cost": used + len(o.token_ids)}
                    if a.save_text:
                        by_b[str(B)]["answer_text"] = text
                s = {"think_tokens": ids.index(think_end) if natural else len(ids), "natural_end": natural,
                     "by_budget": by_b}
                if a.save_text:
                    s["think_text"] = tok.decode(ids)
                samples.append(s)
            out_rows.append({"id": r["id"], "level": r["level"], "subject": r["subject"], "answer": r["answer"],
                             "prompt_tokens": len(p), "samples": samples})
        n_ans_tok = sum(len(o.outputs[0].token_ids) for o in ans_out)
        with open(a.out, "a", encoding="utf-8") as f:
            for row in out_rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        meta["chunks"].append({"problems": len(chunk), "think_seconds": t_think, "answer_seconds": t_ans,
                               "think_tokens": n_new_think, "answer_tokens": n_ans_tok,
                               "answer_requests": len(reqs), "prompt_tokens": sum(map(len, prompts)),
                               "cached_traces": len(chunk) - len(need)})
        json.dump(meta, open(meta_path, "w"), indent=2)
        print(f"[chunk {c0 // a.chunk}] {len(chunk)} problems | think {n_new_think} tok in {t_think:.0f}s "
              f"({n_new_think / max(t_think, 1e-9):.0f} tok/s, {len(chunk) - len(need)} cached) | "
              f"answer {n_ans_tok} tok in {t_ans:.0f}s", flush=True)


if __name__ == "__main__":
    main()
