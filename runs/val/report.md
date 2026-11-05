# Smoke test report

250 problems x K=4 samples x budgets [256, 1024, 2048].

## 1. Throughput (RTX 3070, vLLM, Qwen3-1.7B bf16)

- Generated 1,848,742.0 tokens in 29.6 min: **1039 tok/s** overall (thinking stage 1148 tok/s, answer stage 80 tok/s).
- 7,395 generated tokens and 7.1 s per problem.
- Projected full label run (2,050 problems = {'probe_train': 1000, 'val': 250, 'test_math500': 500, 'test_gsm8k': 300}): **15.2M tokens, 4.1 h** (assumes the pilot's level mix; MATH-500 is harder, GSM8K easier).

## 2. Accuracy by budget and level

Single-sample accuracy (pass@1) / majority vote of 4 (maj@4).

| Level | n | B=256 | B=1024 | B=2048 | mean think tokens | finished thinking by 2048 |
|---|---|---|---|---|---|---|
| 1 | 50 | 0.56 / 0.55 | 0.91 / 0.93 | 0.94 / 0.96 | 1652 | 60% |
| 2 | 50 | 0.38 / 0.36 | 0.86 / 0.88 | 0.91 / 0.93 | 1695 | 55% |
| 3 | 50 | 0.14 / 0.12 | 0.68 / 0.72 | 0.83 / 0.84 | 1822 | 35% |
| 4 | 50 | 0.10 / 0.08 | 0.48 / 0.51 | 0.69 / 0.71 | 1970 | 16% |
| 5 | 50 | 0.10 / 0.10 | 0.30 / 0.31 | 0.58 / 0.59 | 2032 | 6% |
| all | 250 | 0.25 / 0.24 | 0.65 / 0.67 | 0.79 / 0.81 | 1834 | 34% |

- Fraction of samples with no \boxed answer: B=256: 0.0%, B=1024: 0.0%, B=2048: 0.0%
- Problems never solved at any budget: 11%; solved by all 4 samples at B=256: 18%.

Mean tokens per problem for each option (N x per-sample cost):

| B \ N | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| 256 | 261 | 521 | 782 | 1043 |
| 1024 | 1021 | 2042 | 3064 | 4085 |
| 2048 | 1839 | 3679 | 5518 | 7357 |

## 3. RQ1 preview: pre-generation probe (5-fold CV)

Logistic probe on the last prompt token's hidden state (standardize, PCA-64, L2). n=250, so these numbers are noisy. Level baseline = mean success of the other folds' problems at the same level.

| Feature | AUROC B=256 | AUROC B=1024 | AUROC B=2048 | ECE B=256 | ECE B=1024 | ECE B=2048 |
|---|---|---|---|---|---|---|
| MATH level (oracle metadata) | 0.722 | 0.744 | 0.677 | 0.032 | 0.110 | 0.027 |
| prompt length (shorter = easier) | 0.693 | 0.748 | 0.755 | - | - | - |
| hidden layer 7 | 0.650 | 0.764 | 0.742 | 0.131 | 0.112 | 0.106 |
| hidden layer 14 | 0.686 | 0.836 | 0.803 | 0.139 | 0.102 | 0.111 |
| hidden layer 21 | 0.709 | 0.843 | 0.809 | 0.137 | 0.087 | 0.072 |
| hidden layer 28 | 0.754 | 0.845 | 0.806 | 0.118 | 0.077 | 0.085 |

## 4. RQ2 preview: accuracy at matched average cost

Each allocator picks one (N, B) per problem with argmax est_acc - lam * est_cost and is scored on the measured accuracy. Oracle = true per-problem values (in-sample upper bound; optimistic with K=4). Level-based and probe-based estimates are cross-fitted (5-fold).

| Policy | @ cost of uniform (1, 256) (261 tok) | @ cost of uniform (1, 1024) (1021 tok) | @ cost of uniform (1, 2048) (1839 tok) | @ cost of uniform (2, 2048) (3679 tok) | @ cost of uniform (4, 2048) (7357 tok) |
|---|---|---|---|---|---|
| uniform | 0.252 | 0.646 | 0.791 | 0.798 | 0.807 |
| oracle joint (N,B) | 0.252 | 0.798 | 0.833 | 0.833 | 0.833 |
| oracle N-only | 0.252 | 0.646 | 0.791 | 0.820 | 0.820 |
| oracle B-only | 0.252 | 0.796 | 0.812 | 0.821 | 0.821 |
| level-based joint | 0.252 | 0.645 | 0.791 | 0.795 | 0.802 |
| probe joint (layer 7) | 0.252 | 0.635 | 0.782 | 0.789 | 0.795 |
| probe joint (layer 14) | 0.252 | 0.639 | 0.770 | 0.778 | 0.782 |
| probe N-only (layer 14) | 0.252 | 0.646 | 0.791 | 0.796 | 0.801 |
| probe B-only (layer 14) | 0.252 | 0.639 | 0.779 | 0.786 | 0.791 |
| probe joint (layer 21) | 0.252 | 0.637 | 0.774 | 0.781 | 0.784 |
| probe joint (layer 28) | 0.252 | 0.644 | 0.768 | 0.777 | 0.779 |

Mean tokens per problem needed to match a uniform option's accuracy (lower is better; '-' = never reaches it):

| Policy | acc of uniform (1, 1024) = 0.646 (1021 tok) | acc of uniform (1, 2048) = 0.791 (1839 tok) | acc of uniform (4, 2048) = 0.807 (7357 tok) |
|---|---|---|---|
| uniform | 1021 (100%) | 1839 (100%) | 7357 (100%) |
| oracle joint (N,B) | 636 (62%) | 990 (54%) | 1086 (15%) |
| oracle N-only | 1021 (100%) | 1839 (100%) | 2053 (28%) |
| oracle B-only | 636 (62%) | 1000 (54%) | 1227 (17%) |
| level-based joint | 1026 (100%) | 1839 (100%) | - |
| probe joint (layer 7) | 1051 (103%) | 4185 (228%) | - |
| probe joint (layer 14) | 1043 (102%) | - | - |
| probe N-only (layer 14) | 1021 (100%) | 1839 (100%) | - |
| probe B-only (layer 14) | 1043 (102%) | 4952 (269%) | - |
| probe joint (layer 21) | 1051 (103%) | - | - |
| probe joint (layer 28) | 1028 (101%) | - | - |

## 5. Does the pre-generation hidden state encode MATH level?

Ridge regression, 5-fold CV, n=1000 (balanced 200 per level).

| Layer | Spearman(pred, level) | exact level acc (rounded) | within 1 level |
|---|---|---|---|
| 7 | 0.237 | 0.21 | 0.61 |
| 14 | 0.468 | 0.23 | 0.72 |
| 21 | 0.506 | 0.23 | 0.73 |
| 28 | 0.489 | 0.23 | 0.73 |

Chance: exact 0.20, within-1 0.52.

![smoke](smoke.png)
