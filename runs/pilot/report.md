# Smoke test report

50 problems x K=4 samples x budgets [256, 1024, 2048].

## 1. Throughput (RTX 3070, vLLM, Qwen3-1.7B bf16)

- Generated 371,730.0 tokens in 5.8 min: **1068 tok/s** overall (thinking stage 1177 tok/s, answer stage 90 tok/s).
- 7,435 generated tokens and 7.0 s per problem.
- Projected full label run (2,050 problems = {'probe_train': 1000, 'val': 250, 'test_math500': 500, 'test_gsm8k': 300}): **15.2M tokens, 4.0 h** (assumes the pilot's level mix; MATH-500 is harder, GSM8K easier).

## 2. Accuracy by budget and level

Single-sample accuracy (pass@1) / majority vote of 4 (maj@4).

| Level | n | B=256 | B=1024 | B=2048 | mean think tokens | finished thinking by 2048 |
|---|---|---|---|---|---|---|
| 1 | 10 | 0.57 / 0.55 | 0.82 / 0.80 | 0.88 / 0.90 | 1735 | 55% |
| 2 | 10 | 0.25 / 0.20 | 0.93 / 1.00 | 0.95 / 0.90 | 1647 | 65% |
| 3 | 10 | 0.12 / 0.10 | 0.57 / 0.60 | 0.85 / 0.90 | 1839 | 40% |
| 4 | 10 | 0.12 / 0.10 | 0.55 / 0.65 | 0.72 / 0.80 | 1975 | 22% |
| 5 | 10 | 0.15 / 0.10 | 0.53 / 0.60 | 0.70 / 0.75 | 2017 | 8% |
| all | 50 | 0.24 / 0.21 | 0.68 / 0.73 | 0.82 / 0.85 | 1843 | 38% |

- Fraction of samples with no \boxed answer: B=256: 0.0%, B=1024: 0.0%, B=2048: 0.0%
- Problems never solved at any budget: 8%; solved by all 4 samples at B=256: 16%.

Mean tokens per problem for each option (N x per-sample cost):

| B \ N | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| 256 | 261 | 521 | 782 | 1043 |
| 1024 | 1024 | 2048 | 3072 | 4096 |
| 2048 | 1849 | 3697 | 5546 | 7394 |

## 4. RQ2 preview: accuracy at matched average cost

Each allocator picks one (N, B) per problem with argmax est_acc - lam * est_cost and is scored on the measured accuracy. Oracle = true per-problem values (in-sample upper bound; optimistic with K=4). Level-based and probe-based estimates are cross-fitted (5-fold).

| Policy | @ cost of uniform (1, 256) (261 tok) | @ cost of uniform (1, 1024) (1024 tok) | @ cost of uniform (1, 2048) (1849 tok) | @ cost of uniform (2, 2048) (3697 tok) | @ cost of uniform (4, 2048) (7394 tok) |
|---|---|---|---|---|---|
| uniform | 0.245 | 0.680 | 0.820 | 0.833 | 0.850 |
| oracle joint (N,B) | 0.245 | 0.820 | 0.880 | 0.880 | 0.880 |
| oracle N-only | 0.245 | 0.680 | 0.820 | 0.865 | 0.865 |
| oracle B-only | 0.245 | 0.819 | 0.845 | 0.869 | 0.870 |
| level-based joint | 0.245 | 0.666 | 0.807 | 0.819 | 0.832 |

Uniform's best point: acc 0.850 at 7394 tok/problem.
- uniform: reaches it at 7394 tok (100% of uniform's cost)
- oracle joint (N,B): reaches it at 1217 tok (16% of uniform's cost)
- oracle N-only: reaches it at 2250 tok (30% of uniform's cost)
- oracle B-only: reaches it at 3806 tok (51% of uniform's cost)

![smoke](smoke.png)
