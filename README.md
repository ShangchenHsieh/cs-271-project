# CS 271: difficulty-aware test-time compute (workflow)

Qwen3-1.7B on an RTX 3070 (8 GB) via vLLM in WSL2. See `HANDOFF.md` for the plan and `runs/SMOKE_TEST.md` for the smoke-test results.

## Environment
| Where | What | Used for |
|---|---|---|
| WSL2 Ubuntu 26.04, `/root/ttc-venv` (Python 3.12) | vllm 0.33.0, torch 2.14 (cu130), transformers 5.20.2, math-verify; full list in `requirements-lock.txt` | generation, hidden states, grading, tests |
| Windows, `.venv-win` (Python 3.12) | pyarrow, numpy, scikit-learn, matplotlib, math-verify | data prep, analysis (math-verify's timeout does not work here, so grade in WSL) |

One-time setup (already done on this machine):
```bash
wsl --update
wsl --install -d Ubuntu --no-launch
ubuntu.exe install --root
wsl -d Ubuntu -u root -- bash /mnt/c/Users/seank/Downloads/cs271-ttc-project/scripts/setup_wsl.sh
```
`scripts/wsl.sh` runs any command in the WSL venv from the project root. Example:
```bash
wsl -d Ubuntu -u root -- bash /mnt/c/Users/seank/Downloads/cs271-ttc-project/scripts/wsl.sh python scripts/test_workflow.py
```

## Pipeline
| Step | Script | Output |
|---|---|---|
| 1. Data | `prepare_data.py` | `data/splits/*.jsonl` (1,000 train / 250 val / 50 pilot / 500 MATH-500 / 300 GSM8K) |
| 2. Labels | `generate.py` | `runs/<split>/gen.jsonl` (+ `.meta.json`, `.traces.jsonl` cache). K=4 traces of up to 2,048 thinking tokens; cut at B ∈ {256, 512, 768, 1024, 1536, 2048}; short boxed answer |
| 3. Probe input | `extract_hidden.py` | `runs/<split>/hidden.npz`: last prompt token, layers 7/14/21/28, float16 |
| 4. Analysis | `analyze.py` (uses `alloc.py`) | `report.md`, `report.json`, `smoke.png`: accuracy by B and level, probe AUROC/ECE (CV), cost-accuracy curves for uniform / oracle / level / probe allocators |
| 5. Baselines | `baselines.py` (uses `alloc.py`) | `runs/baselines/`: control group on val. Text-only, prompt-length and level predictors fit on probe_train (AUROC, within-level AUROC, Brier, ECE); best-uniform, text-only, level and oracle (in-sample and split-half) allocation curves with paired bootstrap CIs |
| Helpers | `check_env.py` (throughput), `regrade.py` (re-grade without the GPU), `split_oracle.py` (oracle headroom that is not just sampling luck), `test_workflow.py` (37 CPU tests), `run_split.sh` (steps 2-3 for one split; reuses an existing `hidden.npz`), `smoke.sh` (the smoke test) |

Label run (resumable; about 1.5 h for probe_train on the 3070):
```bash
wsl -d Ubuntu -u root -- bash /mnt/c/Users/seank/Downloads/cs271-ttc-project/scripts/wsl.sh bash scripts/run_split.sh probe_train
```
Then `test_math500` once all choices are fixed on val. `val` is done (re-cut at the six budgets from its cached traces on Nov 15; the old 3-budget labels are in `runs/val/gen_b3.jsonl`). GSM8K (RQ3) is out of scope for now and left as future work.

Baselines (Windows analysis venv, after probe_train and val labels exist):
```bash
.venv-win/Scripts/python.exe scripts/baselines.py --outdir runs/baselines
```

## Design notes
- **Budget forcing.** Stage 1 samples a thinking trace of up to 2,048 tokens, stopping at `</think>`. A trace that ends before B keeps its natural end. Otherwise it is cut at B, and Qwen's early-exit sentence is appended, followed by `</think>`.
- **Answer stage (`--answer-mode boxed`, default).** The answer is prefilled with `**Final Answer**\n\boxed{`, and at most 48 more tokens are generated. In `full` mode, Qwen3 writes a fresh ~450-token solution after `</think>`. That solution re-derives the answer, so B no longer bounds the compute. In the pilot, 44% of full-mode answers also hit the 512-token cap before `\boxed`.
- **Cost.** Cost = thinking tokens used + answer tokens. An option (N, B) costs N × that. Majority vote clusters answers by normalized string; ties count as an expected 0.5.
- **Allocators.** All allocators use the same rule: pick argmax est_acc − λ·est_cost per problem, then sweep λ. A constant estimate gives uniform allocation; true values give the oracle. Level and probe estimates are cross-fitted. Curves are concave hulls, since randomly mixing two allocations is allowed.
- **Split-half oracle.** Choose on 2 samples, score on the other 2 (all 3 pairings, both directions). `baselines.py` shrinks the selection estimate toward each option's mean with one pseudo-sample. Without that, a problem with 0/2 correct at every budget ties across options and gets the cheapest one, which caps the oracle below uniform at high budgets. `split_oracle.py` (the Nov 4 smoke test) has that flaw, so its high-budget numbers are too low.
