"""Load the model in vLLM and measure decode throughput.
Run in WSL:  ~/ttc-venv/bin/python scripts/check_env.py [--model Qwen/Qwen3-0.6B]
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(__file__))
from common import MODEL, MAX_MODEL_LEN, SAMPLING, SEED, read_jsonl, prompt_ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--n", type=int, default=32, help="number of sequences")
    ap.add_argument("--tokens", type=int, default=1024, help="tokens per sequence")
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--max-num-seqs", type=int, default=16)
    a = ap.parse_args()

    import torch, vllm, transformers
    from vllm import LLM, SamplingParams
    print(json.dumps({"torch": torch.__version__, "cuda": torch.version.cuda, "vllm": vllm.__version__,
                      "transformers": transformers.__version__, "gpu": torch.cuda.get_device_name(0)}))
    t0 = time.time()
    llm = LLM(model=a.model, dtype="bfloat16", max_model_len=MAX_MODEL_LEN, seed=SEED,
              gpu_memory_utilization=a.gpu_mem, max_num_seqs=a.max_num_seqs)
    print(f"load {time.time() - t0:.1f}s")
    tok = llm.get_tokenizer()
    here = os.path.dirname(os.path.abspath(__file__))
    probs = read_jsonl(os.path.join(here, "..", "data", "splits", "pilot.jsonl"))
    prompts = [{"prompt_token_ids": prompt_ids(tok, probs[i % len(probs)]["problem"])} for i in range(a.n)]
    sp = SamplingParams(max_tokens=a.tokens, ignore_eos=True, **SAMPLING)
    llm.generate(prompts[:2], SamplingParams(max_tokens=16))  # warm-up
    t0 = time.time()
    out = llm.generate(prompts, sp)
    dt = time.time() - t0
    n_tok = sum(len(o.outputs[0].token_ids) for o in out)
    print(json.dumps({"model": a.model, "sequences": a.n, "tokens": n_tok, "seconds": round(dt, 1),
                      "tok_per_s": round(n_tok / dt), "max_num_seqs": a.max_num_seqs}))


if __name__ == "__main__":
    main()
