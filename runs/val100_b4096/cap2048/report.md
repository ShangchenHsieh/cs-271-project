# Smoke test report

100 problems x K=4 samples x budgets [256, 1024, 2048].

## 1. Throughput (RTX 3070, vLLM, Qwen3-1.7B bf16)

- Generated 1,103,966.0 tokens in 27.4 min: **671 tok/s** overall (thinking stage 714 tok/s, answer stage 64 tok/s).
- 11,040 generated tokens and 16.5 s per problem.
- Projected full label run (2,050 problems = {'probe_train': 1000, 'val': 250, 'test_math500': 500, 'test_gsm8k': 300}): **22.6M tokens, 9.4 h** (assumes the pilot's level mix; MATH-500 is harder, GSM8K easier).

## 2. Accuracy by budget and level

Single-sample accuracy (pass@1) / majority vote of 4 (maj@4).

| Level | n | B=256 | B=1024 | B=2048 | mean think tokens | finished thinking by 2048 |
|---|---|---|---|---|---|---|
| 1 | 20 | 0.62 / 0.65 | 0.86 / 0.85 | 0.93 / 0.93 | 2435 | 81% |
| 2 | 20 | 0.36 / 0.35 | 0.85 / 0.85 | 0.90 / 0.90 | 2161 | 84% |
| 3 | 20 | 0.10 / 0.06 | 0.71 / 0.72 | 0.79 / 0.80 | 2559 | 75% |
| 4 | 20 | 0.09 / 0.10 | 0.44 / 0.51 | 0.69 / 0.76 | 3350 | 41% |
| 5 | 20 | 0.12 / 0.12 | 0.50 / 0.56 | 0.69 / 0.66 | 3207 | 52% |
| all | 100 | 0.26 / 0.26 | 0.67 / 0.70 | 0.80 / 0.81 | 2742 | 67% |

- Fraction of samples with no \boxed answer: B=256: 0.0%, B=1024: 0.2%, B=2048: 0.0%
- Problems never solved at any budget: 8%; solved by all 4 samples at B=256: 16%.

Mean tokens per problem for each option (N x per-sample cost):

| B \ N | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| 256 | 260 | 520 | 781 | 1041 |
| 1024 | 1027 | 2053 | 3080 | 4107 |
| 2048 | 1847 | 3695 | 5542 | 7390 |

## 4. RQ2 preview: accuracy at matched average cost

Each allocator picks one (N, B) per problem with argmax est_acc - lam * est_cost and is scored on the measured accuracy. Oracle = true per-problem values (in-sample upper bound; optimistic with K=4). Level-based and probe-based estimates are cross-fitted (5-fold).

| Policy | @ cost of uniform (1, 256) (260 tok) | @ cost of uniform (1, 1024) (1027 tok) | @ cost of uniform (1, 2048) (1847 tok) | @ cost of uniform (2, 2048) (3695 tok) | @ cost of uniform (4, 2048) (7390 tok) |
|---|---|---|---|---|---|
| uniform | 0.260 | 0.672 | 0.797 | 0.804 | 0.810 |
| oracle joint (N,B) | 0.260 | 0.806 | 0.840 | 0.840 | 0.840 |
| oracle N-only | 0.260 | 0.672 | 0.797 | 0.823 | 0.823 |
| oracle B-only | 0.260 | 0.801 | 0.817 | 0.825 | 0.825 |
| level-based joint | 0.260 | 0.663 | 0.797 | 0.818 | 0.818 |

Mean tokens per problem needed to match a uniform option's accuracy (lower is better; '-' = never reaches it):

| Policy | acc of uniform (1, 1024) = 0.672 (1027 tok) | acc of uniform (1, 2048) = 0.797 (1847 tok) | acc of uniform (4, 2048) = 0.810 (7390 tok) |
|---|---|---|---|
| uniform | 1027 (100%) | 1847 (100%) | 5542 (75%) |
| oracle joint (N,B) | 660 (64%) | 982 (53%) | 1059 (14%) |
| oracle N-only | 1027 (100%) | 1847 (100%) | 2014 (27%) |
| oracle B-only | 660 (64%) | 1002 (54%) | 1091 (15%) |
| level-based joint | 1056 (103%) | 1847 (100%) | 2984 (40%) |

![smoke](smoke.png)
