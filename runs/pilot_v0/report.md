# Smoke test report

50 problems x K=4 samples x budgets [256, 1024, 2048].

## 1. Throughput (RTX 3070, vLLM, Qwen3-1.7B bf16)

- Generated 624,631.0 tokens in 9.8 min: **1060 tok/s** overall (thinking stage 1152 tok/s, answer stage 950 tok/s).
- 12,493 generated tokens and 11.8 s per problem.
- Projected full label run (2,050 problems = {'probe_train': 1000, 'val': 250, 'test_math500': 500, 'test_gsm8k': 300}): **25.6M tokens, 6.7 h** (assumes the pilot's level mix; MATH-500 is harder, GSM8K easier).

## 2. Accuracy by budget and level

Single-sample accuracy (pass@1) / majority vote of 4 (maj@4).

| Level | n | B=256 | B=1024 | B=2048 | mean think tokens | finished thinking by 2048 |
|---|---|---|---|---|---|---|
| 1 | 10 | 0.88 / 0.90 | 0.85 / 0.90 | 0.75 / 0.90 | 1735 | 55% |
| 2 | 10 | 0.72 / 0.80 | 0.78 / 0.90 | 0.72 / 0.80 | 1647 | 65% |
| 3 | 10 | 0.47 / 0.50 | 0.53 / 0.60 | 0.57 / 0.70 | 1839 | 40% |
| 4 | 10 | 0.10 / 0.15 | 0.23 / 0.30 | 0.17 / 0.20 | 1975 | 22% |
| 5 | 10 | 0.33 / 0.50 | 0.45 / 0.50 | 0.50 / 0.70 | 2017 | 8% |
| all | 50 | 0.50 / 0.57 | 0.56 / 0.64 | 0.55 / 0.66 | 1843 | 38% |

- Fraction of samples with no \boxed answer: B=256: 46.0%, B=1024: 42.0%, B=2048: 44.5%
- Problems never solved at any budget: 30%; solved by all 4 samples at B=256: 38%.

Mean tokens per problem for each option (N x per-sample cost):

| B \ N | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| 256 | 687 | 1374 | 2061 | 2749 |
| 1024 | 1444 | 2888 | 4333 | 5777 |
| 2048 | 2279 | 4558 | 6838 | 9117 |

## 4. RQ2 preview: accuracy at matched average cost

Each allocator picks one (N, B) per problem with argmax est_acc - lam * est_cost and is scored on the measured accuracy. Oracle = true per-problem values (in-sample upper bound; optimistic with K=4). Level-based and probe-based estimates are cross-fitted (5-fold).

| Policy | @ cost of uniform (1, 256) (687 tok) | @ cost of uniform (1, 1024) (1444 tok) | @ cost of uniform (1, 2048) (2279 tok) | @ cost of uniform (2, 2048) (4558 tok) | @ cost of uniform (4, 2048) (9117 tok) |
|---|---|---|---|---|---|
| uniform | 0.500 | 0.565 | 0.592 | 0.632 | 0.660 |
| oracle joint (N,B) | 0.500 | 0.686 | 0.700 | 0.700 | 0.700 |
| oracle N-only | 0.500 | 0.606 | 0.645 | 0.660 | 0.660 |
| oracle B-only | 0.500 | 0.640 | 0.674 | 0.700 | 0.700 |
| level-based joint | 0.500 | 0.539 | 0.562 | 0.592 | 0.593 |

Uniform's best point: acc 0.660 at 9117 tok/problem.
- uniform: reaches it at 9117 tok (100% of uniform's cost)
- oracle joint (N,B): reaches it at 1223 tok (13% of uniform's cost)
- oracle N-only: reaches it at 3426 tok (38% of uniform's cost)
- oracle B-only: reaches it at 1859 tok (20% of uniform's cost)

![smoke](smoke.png)
