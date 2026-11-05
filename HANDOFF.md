# CS 271 project: handoff note (Nov 4, 2026)

## Project
- Topic: difficulty-aware allocation of test-time compute for small LMs.
- A probe reads the pre-generation hidden state. It selects the sample count N and the thinking budget B for each math question.
- Phase 1 doc (proposal, literature review, data): https://docs.google.com/document/d/1xrD13GrzqZHn15GmSg74FfPGr4VXyMIeXSqJ6m4o19o/edit?tab=t.0
- Deadlines: Phase 1 due Sun Nov 8. Final submission Dec 15. Work ends Dec 8 (1 week reserved for studying).

## Decisions so far
- Compute: RTX 3070 (8 GB VRAM, 64 GB RAM), Windows 11, run through WSL2 (Ubuntu) + vLLM.
  - Fallback: Colab Pro or RunPod, if the pilot does not run by Nov 10.
  - Bedrock / Azure AI Foundry: not usable. They do not expose hidden states or allow budget forcing.
  - Mac (M4, 16 GB): not for generation. Benchmark: Qwen3-0.6B 480-610 tok/s, 1.7B about 300 tok/s; out of memory at batch 32 x 2,048 tokens.
- Model: Qwen/Qwen3-1.7B in bf16 (fallback Qwen3-0.6B). Use the same weights for generation and hidden states.
- Reduced scope (see scripts/common.py):
  - 1,000 MATH train problems (200 per level), 250 validation, all 500 of MATH-500, and 300 GSM8K test problems (stretch goal, RQ3).
  - K = 4 samples per problem. Budgets B = 256, 1,024, 2,048 thinking tokens.
  - Budget forcing: cut one 2,048-token thinking trace at each B, append "</think>", and generate only the answer.
- Estimated workload: about 20M generated tokens, about 3-6 h on the 3070 (not measured yet).

## Status
- Done:
  - scripts/prepare_data.py: tested. The counts match the doc: 7,496 clean MATH train problems; 4,500 in the validation pool.
  - scripts/common.py: settings, prompt builder and grader (math-verify plus a string fallback).
  - The grader passes 10 of 11 test cases. The 11th: "18 inches" is graded equal to "18", because unit text is stripped. This is lenient by design.
- Not done:
  - WSL2 setup: run `wsl --install -d Ubuntu-24.04`. Keep the NVIDIA driver on the Windows side only. Use Python 3.12 with uv. Install vllm, transformers, pyarrow and math-verify. Record the versions with `uv pip freeze`.
  - scripts/check_env.py: load the model in vLLM (max_model_len 4096, gpu_memory_utilization 0.85, max_num_seqs 16) and measure tokens/s.
  - scripts/pilot.py: run the 50-problem pilot (data/splits/pilot.jsonl). Report accuracy per budget and per level, tokens/s and the estimated hours for the full run.
  - scripts/extract_hidden.py: use transformers in bf16 and save the last prompt token's hidden state at layers 7, 14, 21 and 28.
  - Update the Google Doc (Table 1 and Section 4.4) to show the reduced scope, Qwen3-1.7B and the 3070.

## Update (Nov 4, evening): environment, workflow, and smoke test done
- WSL2 (Ubuntu 26.04, WSL 3.0.3) + `/root/ttc-venv` (vllm 0.33.0, torch 2.14 cu130). Setup: `scripts/setup_wsl.sh`. Versions: `requirements-lock.txt`.
- Scripts done and tested: check_env, generate (budget forcing, trace cache), extract_hidden, analyze, alloc, regrade, split_oracle, test_workflow (37 pass). See README.md.
- Measured: 1,040-1,240 tok/s (B<=2048), 714 tok/s (B<=4096). Full run about 4 h (B<=2048) or about 9 h (B<=4096).
- Labelled: pilot (50), val (250, B<=2048), val100 (100, B<=4096); hidden states for val, val100, probe_train.
- Key decisions pending (see runs/SMOKE_TEST.md): boxed answer stage (adopted), budget grid up to 4096 with finer cuts, RQ2 framed at low/mid budgets.
- The Google Doc still needs Table 1 / Section 4.4 updated (reduced scope, K=4, boxed answer stage).

## Schedule
| Dates | Work |
|---|---|
| Nov 4-8 | Submit Phase 1, set up WSL2, run the pilot |
| Nov 9-15 | Label generation and hidden states (overnight run on the 3070) |
| Nov 16-22 | Probe (RQ1), allocator and baselines (RQ2) |
| Nov 23-29 | GSM8K (RQ3) if time allows; Thanksgiving buffer |
| Nov 30-Dec 8 | Report and figures |
