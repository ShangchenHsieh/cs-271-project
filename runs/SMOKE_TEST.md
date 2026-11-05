# Smoke test: feasibility and meaningfulness (Nov 4, 2026)

Setup: Qwen3-1.7B, bf16, vLLM 0.33 in WSL2 on the RTX 3070. K = 4 samples per problem. Boxed answer stage (see finding 1).
Full reports: [val/report.md](val/report.md) (250 problems, B ≤ 2048) and [val100_b4096/report.md](val100_b4096/report.md) (100 problems, B ≤ 4096).

## Verdict
- **Feasible: yes.** Every stage runs end to end on the 3070: data, generation with budget forcing, hidden states, probe, allocator, report. 37 unit tests pass.
  - With the planned grid (B ≤ 2048), the full label run (2,050 problems) is **15M tokens, about 4 h** (1,040–1,240 tok/s).
  - With B ≤ 4096 it is about **22M tokens, about 9 h** (714 tok/s; the KV cache limits concurrency at longer contexts).
- **Meaningful: yes, with a real risk.** The prerequisites hold: accuracy responds to the budget differently by difficulty, the probe has signal, and there is honest headroom. But in this smoke test, no realistic allocator beat uniform yet, neither level-based nor probe-based (trained on only 80–200 problems). The project is worth doing if the design changes below are made. Even so, "the probe does not beat the model's own early stopping" is a possible, and reportable, outcome.

## Findings

**1. The answer stage must be forced short. Without this, B does not control compute.** After `</think>`, Qwen3 writes a fresh ~430-token solution, so a B=256 cut still re-solves the problem. Comparison on the same 50 pilot traces:

| B | pass@1 boxed / full answer | no `\boxed` (full answer) | tokens per sample boxed / full |
|---|---|---|---|
| 256 | 0.25 / 0.49 | 46.5% | 261 / 684 |
| 1024 | 0.68 / 0.58 | 41.0% | 1024 / 1446 |
| 2048 | 0.82 / 0.52 | 47.5% | 1849 / 2282 |

The fix is to prefill `**Final Answer**\n\boxed{` and allow at most 48 more tokens. This is now the default. It also cut answer-stage time from 270 s to 35 s per 50 problems.

**2. The budget response depends strongly on difficulty.** Results on val100, pass@1:

| Level | B=256 | 1024 | 2048 | 4096 | finished thinking by 4096 |
|---|---|---|---|---|---|
| 1 | 0.62 | 0.86 | 0.93 | 0.94 | 81% |
| 2 | 0.36 | 0.85 | 0.90 | 0.90 | 84% |
| 3 | 0.10 | 0.71 | 0.79 | 0.91 | 75% |
| 4 | 0.09 | 0.44 | 0.69 | 0.78 | 41% |
| 5 | 0.12 | 0.50 | 0.69 | 0.81 | 52% |

Levels 1–2 saturate by 1024–2048, while Levels 3–5 are still improving at 4096. The model overthinks: Level 1 problems average 2,435 thinking tokens, even though 1,024 is almost enough.

**3. The N axis is weak.** Majority of 4 adds only 0.01–0.03 over pass@1 at the same B. For the same tokens, more B is far better than more N: uniform (1, 4096) reaches 0.868 with 2,748 tokens, while (4, 2048) reaches 0.810 with 7,390 tokens. Expect joint ≈ B-only in RQ2. That is a valid finding, but it weakens the "joint" story.

**4. The probe has signal (RQ1).** Results on val (n=250, 5-fold CV), AUROC for predicting one sample's success:

| Feature | B=256 | B=1024 | B=2048 |
|---|---|---|---|
| MATH level (metadata, not available at test time) | 0.72 | 0.74 | 0.68 |
| prompt length | 0.69 | 0.75 | 0.76 |
| hidden state, layer 21 | 0.71 | 0.84 | 0.81 |
| hidden state, layer 28 | 0.75 | 0.85 | 0.81 |

AUROC rose from n=100 to n=250 (layer 21, B=1024: 0.78 → 0.84), so training on 1,000 problems should help. ECE is 0.07–0.14, so the raw probe needs recalibration (isotonic regression is already in the allocator). The MATH level is also decodable from the hidden state (n=1,000: Spearman 0.51, within ±1 level 73% vs 52% chance).

**5. There is honest headroom, but only at low and mid budgets.** The in-sample oracle is optimistic with K=4, so `scripts/split_oracle.py` chooses each problem's option on 2 samples and scores it on the other 2:

| Mean tokens per problem | uniform | in-sample oracle | split-half oracle |
|---|---|---|---|
| ~1,025 (val) | 0.646 | 0.796 | **0.737** |
| ~1,025 (val100) | 0.672 | 0.806 | **0.737** |
| ~2,750 (val100) | 0.868 | 0.887 | 0.790 |

So per-problem allocation is worth about **+7 to +9 points** at ~1k tokens/problem. At high budgets, uniform B=4096 plus the model's natural early stopping is already near-optimal.

**6. Realistic allocators do not capture this yet (RQ2).** At ~1,025 tokens/problem:

| Allocator | val | val100 |
|---|---|---|
| uniform | 0.646 | 0.672 |
| level-based (cross-fit) | 0.645 | 0.663 |
| probe-based (cross-fit) | 0.635–0.644 | 0.633–0.667 |

Even exact MATH-level knowledge gives no gain. The probe ranks problems well (finding 4), but its per-option accuracy estimates are not sharp enough to justify cutting budgets.

## Recommended changes before the full run
1. **Keep the boxed answer stage** (finding 1). This is a methodological contribution in its own right; describe it in the report.
2. **Use a finer, taller budget grid: B ∈ {256, 512, 768, 1024, 1536, 2048, 3072, 4096}.** Extra cut points come almost free: they reuse the same traces, and the answer stage is about 5 tokens with a cached prefix. Going up to 4096 gives hard problems somewhere to use the saved tokens. Cost: about 9 h instead of about 4 h. Closing Chrome and other GPU apps frees about 1.1 GB of KV cache and speeds this up.
3. **Frame RQ2 around low and mid average budgets** (≤ ~1,500 tokens/problem), where the headroom is. Treat N as a secondary axis, or drop N=3.
4. **Train the probe on all 1,000 problems** (the smoke test had 80–200). Consider direct targets: the minimum sufficient budget, or the natural thinking length (both are already in the traces).
5. Optional: K=8 on the 1,000 training problems gives less noisy labels and a more reliable oracle. It doubles that split's cost.

## Reproduce
```bash
wsl -d Ubuntu -u root -- bash /mnt/c/Users/seank/Downloads/cs271-ttc-project/scripts/wsl.sh bash scripts/smoke.sh
```
```bash
.venv-win/Scripts/python.exe scripts/analyze.py --gen runs/val/gen.jsonl --hidden runs/val/hidden.npz --level-hidden runs/probe_train/hidden.npz --level-split data/splits/probe_train.jsonl --outdir runs/val
```
```bash
.venv-win/Scripts/python.exe scripts/split_oracle.py runs/val/gen.jsonl
```
