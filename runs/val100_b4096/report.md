# Smoke test report

100 problems x K=4 samples x budgets [256, 1024, 2048, 4096].

## 1. Throughput (RTX 3070, vLLM, Qwen3-1.7B bf16)

- Generated 1,103,966.0 tokens in 27.4 min: **671 tok/s** overall (thinking stage 714 tok/s, answer stage 64 tok/s).
- 11,040 generated tokens and 16.5 s per problem.
- Projected full label run (2,050 problems = {'probe_train': 1000, 'val': 250, 'test_math500': 500, 'test_gsm8k': 300}): **22.6M tokens, 9.4 h** (assumes the pilot's level mix; MATH-500 is harder, GSM8K easier).

## 2. Accuracy by budget and level

Single-sample accuracy (pass@1) / majority vote of 4 (maj@4).

| Level | n | B=256 | B=1024 | B=2048 | B=4096 | mean think tokens | finished thinking by 4096 |
|---|---|---|---|---|---|---|---|
| 1 | 20 | 0.62 / 0.65 | 0.86 / 0.85 | 0.93 / 0.93 | 0.94 / 0.95 | 2435 | 81% |
| 2 | 20 | 0.36 / 0.35 | 0.85 / 0.85 | 0.90 / 0.90 | 0.90 / 0.90 | 2161 | 84% |
| 3 | 20 | 0.10 / 0.06 | 0.71 / 0.72 | 0.79 / 0.80 | 0.91 / 0.95 | 2559 | 75% |
| 4 | 20 | 0.09 / 0.10 | 0.44 / 0.51 | 0.69 / 0.76 | 0.78 / 0.86 | 3350 | 41% |
| 5 | 20 | 0.12 / 0.12 | 0.50 / 0.56 | 0.69 / 0.66 | 0.81 / 0.85 | 3207 | 52% |
| all | 100 | 0.26 / 0.26 | 0.67 / 0.70 | 0.80 / 0.81 | 0.87 / 0.90 | 2742 | 67% |

- Fraction of samples with no \boxed answer: B=256: 0.0%, B=1024: 0.2%, B=2048: 0.0%, B=4096: 0.0%
- Problems never solved at any budget: 4%; solved by all 4 samples at B=256: 16%.

Mean tokens per problem for each option (N x per-sample cost):

| B \ N | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| 256 | 260 | 520 | 781 | 1041 |
| 1024 | 1027 | 2053 | 3080 | 4107 |
| 2048 | 1847 | 3695 | 5542 | 7390 |
| 4096 | 2748 | 5495 | 8243 | 10990 |

## 3. RQ1 preview: pre-generation probe (5-fold CV)

Logistic probe on the last prompt token's hidden state (standardize, PCA-64, L2). n=100, so these numbers are noisy. Level baseline = mean success of the other folds' problems at the same level.

| Feature | AUROC B=256 | AUROC B=1024 | AUROC B=2048 | AUROC B=4096 | ECE B=256 | ECE B=1024 | ECE B=2048 | ECE B=4096 |
|---|---|---|---|---|---|---|---|---|
| MATH level (oracle metadata) | 0.701 | 0.646 | 0.602 | 0.517 | 0.155 | 0.090 | 0.050 | 0.052 |
| prompt length (shorter = easier) | 0.661 | 0.644 | 0.659 | 0.600 | - | - | - |
| hidden layer 7 | 0.703 | 0.702 | 0.674 | 0.546 | 0.125 | 0.148 | 0.102 | 0.095 |
| hidden layer 14 | 0.694 | 0.764 | 0.699 | 0.712 | 0.142 | 0.116 | 0.088 | 0.071 |
| hidden layer 21 | 0.738 | 0.776 | 0.786 | 0.699 | 0.113 | 0.134 | 0.107 | 0.081 |
| hidden layer 28 | 0.748 | 0.743 | 0.736 | 0.651 | 0.139 | 0.133 | 0.109 | 0.089 |

## 4. RQ2 preview: accuracy at matched average cost

Each allocator picks one (N, B) per problem with argmax est_acc - lam * est_cost and is scored on the measured accuracy. Oracle = true per-problem values (in-sample upper bound; optimistic with K=4). Level-based and probe-based estimates are cross-fitted (5-fold).

| Policy | @ cost of uniform (1, 256) (260 tok) | @ cost of uniform (1, 1024) (1027 tok) | @ cost of uniform (1, 2048) (1847 tok) | @ cost of uniform (2, 4096) (5495 tok) | @ cost of uniform (4, 4096) (10990 tok) | @ cost of uniform (1, 4096) (2748 tok) |
|---|---|---|---|---|---|---|
| uniform | 0.260 | 0.672 | 0.797 | 0.879 | 0.902 | 0.868 |
| oracle joint (N,B) | 0.260 | 0.811 | 0.911 | 0.932 | 0.932 | 0.932 |
| oracle N-only | 0.260 | 0.672 | 0.797 | 0.910 | 0.910 | 0.868 |
| oracle B-only | 0.260 | 0.806 | 0.891 | 0.927 | 0.927 | 0.901 |
| level-based joint | 0.260 | 0.663 | 0.793 | 0.877 | 0.891 | 0.866 |
| probe joint (layer 7) | 0.260 | 0.667 | 0.798 | 0.848 | 0.868 | 0.829 |
| probe joint (layer 14) | 0.260 | 0.659 | 0.776 | 0.851 | 0.861 | 0.837 |
| probe N-only (layer 14) | 0.260 | 0.672 | 0.797 | 0.880 | 0.892 | 0.868 |
| probe B-only (layer 14) | 0.260 | 0.659 | 0.778 | 0.851 | 0.865 | 0.841 |
| probe joint (layer 21) | 0.260 | 0.633 | 0.769 | 0.855 | 0.862 | 0.815 |
| probe joint (layer 28) | 0.260 | 0.649 | 0.750 | 0.792 | 0.799 | 0.786 |

Mean tokens per problem needed to match a uniform option's accuracy (lower is better; '-' = never reaches it):

| Policy | acc of uniform (1, 1024) = 0.672 (1027 tok) | acc of uniform (1, 2048) = 0.797 (1847 tok) | acc of uniform (4, 2048) = 0.810 (7390 tok) | acc of uniform (1, 4096) = 0.868 (2748 tok) | acc of uniform (4, 4096) = 0.902 (10990 tok) |
|---|---|---|---|---|---|
| uniform | 1027 (100%) | 1847 (100%) | 2008 (27%) | 2748 (100%) | 10990 (100%) |
| oracle joint (N,B) | 660 (64%) | 973 (53%) | 1021 (14%) | 1320 (48%) | 1673 (15%) |
| oracle N-only | 1027 (100%) | 1847 (100%) | 2002 (27%) | 2744 (100%) | 3582 (33%) |
| oracle B-only | 660 (64%) | 992 (54%) | 1040 (14%) | 1357 (49%) | 2906 (26%) |
| level-based joint | 1056 (103%) | 1895 (103%) | 2025 (27%) | 3176 (116%) | - |
| probe joint (layer 7) | 1047 (102%) | 1841 (100%) | 2004 (27%) | 8606 (313%) | - |
| probe joint (layer 14) | 1066 (104%) | 2026 (110%) | 2131 (29%) | - | - |
| probe N-only (layer 14) | 1027 (100%) | 1847 (100%) | 2008 (27%) | 2748 (100%) | - |
| probe B-only (layer 14) | 1065 (104%) | 2005 (109%) | 2109 (29%) | - | - |
| probe joint (layer 21) | 1189 (116%) | 2262 (122%) | 2563 (35%) | - | - |
| probe joint (layer 28) | 1143 (111%) | 7779 (421%) | - | - | - |

![smoke](smoke.png)
