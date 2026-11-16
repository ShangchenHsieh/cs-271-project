# Baseline results (validation split)

Train: `probe_train` (1000 problems). Evaluation: `val` (250 problems). K = 4 samples per problem. Budgets B = [256, 512, 768, 1024, 1536, 2048]. Options (N, B): N in 1..4 x 6 budgets = 24.

## 1. Accuracy of one sample (pass@1) by budget and level

| Level | n | B=256 | B=512 | B=768 | B=1024 | B=1536 | B=2048 | maj@4, B=2048 | mean thinking tokens | finished thinking by 2048 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 50 | 0.565 | 0.790 | 0.875 | 0.920 | 0.950 | 0.945 | 0.970 | 1652 | 60% |
| 2 | 50 | 0.380 | 0.710 | 0.775 | 0.855 | 0.895 | 0.900 | 0.900 | 1695 | 55% |
| 3 | 50 | 0.155 | 0.405 | 0.600 | 0.690 | 0.795 | 0.835 | 0.850 | 1822 | 35% |
| 4 | 50 | 0.130 | 0.255 | 0.360 | 0.475 | 0.635 | 0.700 | 0.730 | 1970 | 16% |
| 5 | 50 | 0.100 | 0.160 | 0.240 | 0.320 | 0.475 | 0.600 | 0.635 | 2032 | 6% |
| all | 250 | 0.266 | 0.464 | 0.570 | 0.652 | 0.750 | 0.796 | 0.817 | 1834 | 34% |

Format failures (no `\boxed{}` answer) and forced cuts, per sample:

|  | B=256 | B=512 | B=768 | B=1024 | B=1536 | B=2048 |
|---|---|---|---|---|---|---|
| no boxed answer | 0.0% | 0.1% | 0.0% | 0.1% | 0.1% | 0.0% |
| thinking cut at B | 100% | 100% | 99% | 94% | 79% | 66% |

Uniform options: accuracy (mean tokens per problem).

| B \ N | N=1 | N=2 | N=3 | N=4 |
|---|---|---|---|---|
| 256 | 0.266 (261) | 0.266 (521) | 0.261 (782) | 0.252 (1043) |
| 512 | 0.464 (517) | 0.465 (1034) | 0.481 (1551) | 0.483 (2068) |
| 768 | 0.570 (772) | 0.570 (1544) | 0.575 (2316) | 0.580 (3088) |
| 1024 | 0.652 (1021) | 0.653 (2043) | 0.666 (3064) | 0.672 (4085) |
| 1536 | 0.750 (1470) | 0.751 (2941) | 0.767 (4411) | 0.770 (5882) |
| 2048 | 0.796 (1839) | 0.796 (3679) | 0.810 (5518) | 0.817 (7357) |

Re-running the answer stage on the same traces (new cuts added) changed pass@1 by +0.014 at B=256, +0.006 at B=1024, +0.005 at B=2048 (answer sampling noise).

## 2. RQ1 baselines: predict one sample's success before generation

Fit on `probe_train`, scored on `val`, per sample. Text-only probe: TF-IDF (1-2 grams of words, numbers, LaTeX commands and symbols; 3,646 terms) + log prompt length, logistic regression, C chosen by 5-fold CV on train. 'Recal.' = isotonic recalibration cross-fitted on val (5 folds).

Main table at B = 1024:

| Predictor | AUROC [95% CI] | AUROC within level | Brier | ECE | Brier (recal.) | ECE (recal.) |
|---|---|---|---|---|---|---|
| Constant (train base rate) | 0.500 | 0.500 | 0.227 | 0.015 | 0.229 | 0.000 |
| Prompt length | 0.732 [0.670, 0.783] | 0.681 | 0.196 | 0.086 | 0.194 | 0.068 |
| MATH level (metadata, reference) | 0.779 [0.729, 0.824] | 0.500 | 0.178 | 0.040 | 0.185 | 0.112 |
| Text-only probe | 0.782 [0.726, 0.833] | 0.722 | 0.181 | 0.057 | 0.188 | 0.075 |

AUROC at every budget:

| Predictor | B=256 | B=512 | B=768 | B=1024 | B=1536 | B=2048 |
|---|---|---|---|---|---|---|
| Constant (train base rate) | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 |
| Prompt length | 0.679 | 0.733 | 0.748 | 0.732 | 0.749 | 0.750 |
| MATH level (metadata, reference) | 0.742 | 0.776 | 0.775 | 0.779 | 0.758 | 0.719 |
| Text-only probe | 0.719 | 0.795 | 0.795 | 0.782 | 0.783 | 0.770 |

## 3. RQ2 baselines: accuracy at equal mean tokens per problem

Each allocator picks one (N, B) per problem by argmax est_acc - lambda * est_cost and is scored on the measured accuracy; lambda is swept, and the curve is the upper concave hull. Text-only and level estimates map the predictor to acc(N, B) and cost(N, B) with isotonic regression cross-fitted on val. Split-half oracle: choose on 2 samples, score on the other 2 (3 pairings x 2 directions, N <= 2; selection estimates shrunk toward each option's mean with one pseudo-sample). Columns: the mean token cost of uniform (N = 1, B).

| Policy | 261 tok (B=256) | 517 tok (B=512) | 772 tok (B=768) | 1021 tok (B=1024) | 1470 tok (B=1536) | 1839 tok (B=2048) |
|---|---|---|---|---|---|---|
| Best uniform (N, B) | 0.266 | 0.464 | 0.570 | 0.652 | 0.750 | 0.796 |
| Uniform, N = 1 | 0.266 | 0.464 | 0.570 | 0.652 | 0.750 | 0.796 |
| Text-only allocator | 0.266 | 0.477 | 0.561 | 0.633 | 0.734 | 0.766 |
| Level allocator (reference) | 0.266 | 0.484 | 0.570 | 0.642 | 0.766 | 0.796 |
| Oracle, in-sample (joint) | 0.266 | 0.675 | 0.801 | 0.835 | 0.846 | 0.846 |
| Oracle, in-sample (N-only) | 0.266 | 0.464 | 0.570 | 0.652 | 0.750 | 0.796 |
| Oracle, in-sample (B-only, N = 1) | 0.266 | 0.675 | 0.798 | 0.817 | 0.817 | 0.817 |
| Oracle, split-half (joint) | 0.266 | 0.600 | 0.699 | 0.722 | 0.762 | 0.791 |
| Oracle, split-half (B-only, N = 1) | 0.266 | 0.600 | 0.698 | 0.722 | 0.762 | 0.791 |

Difference from best uniform, with paired bootstrap 95% CI over questions:

| Policy | 261 tok (B=256) | 517 tok (B=512) | 772 tok (B=768) | 1021 tok (B=1024) | 1470 tok (B=1536) | 1839 tok (B=2048) |
|---|---|---|---|---|---|---|
| Uniform, N = 1 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [-0.000, +0.000] |
| Text-only allocator | +0.000 [+0.000, +0.001] | +0.013 [-0.015, +0.042] | -0.009 [-0.034, +0.022] | -0.019 [-0.044, +0.013] | -0.016 [-0.035, +0.009] | -0.030 [-0.050, -0.011] |
| Level allocator (reference) | +0.000 [+0.000, +0.000] | +0.020 [-0.002, +0.048] | -0.000 [-0.023, +0.025] | -0.010 [-0.027, +0.015] | +0.016 [-0.001, +0.033] | +0.000 [-0.004, +0.008] |
| Oracle, in-sample (joint) | +0.000 [+0.000, +0.002] | +0.211 [+0.188, +0.236] | +0.231 [+0.204, +0.257] | +0.183 [+0.153, +0.215] | +0.096 [+0.072, +0.124] | +0.050 [+0.035, +0.069] |
| Oracle, in-sample (N-only) | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.001] | +0.000 [+0.000, +0.004] |
| Oracle, in-sample (B-only, N = 1) | +0.000 [+0.000, +0.002] | +0.211 [+0.188, +0.236] | +0.228 [+0.201, +0.255] | +0.165 [+0.133, +0.200] | +0.067 [+0.049, +0.088] | +0.021 [+0.012, +0.033] |
| Oracle, split-half (joint) | +0.000 [+0.000, +0.001] | +0.136 [+0.112, +0.163] | +0.129 [+0.097, +0.161] | +0.070 [+0.043, +0.104] | +0.012 [-0.001, +0.030] | -0.005 [-0.010, +0.002] |
| Oracle, split-half (B-only, N = 1) | +0.000 [+0.000, +0.001] | +0.136 [+0.112, +0.164] | +0.128 [+0.096, +0.160] | +0.070 [+0.043, +0.103] | +0.012 [-0.001, +0.030] | -0.005 [-0.010, +0.002] |

Fraction of the split-half oracle gap closed ((policy - uniform) / (split-half oracle - uniform)):

| Policy | 261 tok (B=256) | 517 tok (B=512) | 772 tok (B=768) | 1021 tok (B=1024) | 1470 tok (B=1536) | 1839 tok (B=2048) |
|---|---|---|---|---|---|---|
| Text-only allocator | – | 9% | -7% | -26% | -134% | – |
| Level allocator (reference) | – | 15% | -0% | -14% | 137% | – |

Mean tokens per problem needed to reach the accuracy of uniform (N = 1, B) (share of uniform's tokens; '–' = never reaches it):

| Policy | acc 0.464 (B=512, 517 tok) | acc 0.570 (B=768, 772 tok) | acc 0.652 (B=1024, 1021 tok) | acc 0.750 (B=1536, 1470 tok) | acc 0.796 (B=2048, 1839 tok) |
|---|---|---|---|---|---|
| Best uniform (N, B) | 517 (100%) | 772 (100%) | 1021 (100%) | 1470 (100%) | 1839 (100%) |
| Uniform, N = 1 | 517 (100%) | 772 (100%) | 1021 (100%) | 1470 (100%) | 1839 (100%) |
| Text-only allocator | 486 (94%) | 801 (104%) | 1092 (107%) | 1559 (106%) | – |
| Level allocator (reference) | 463 (90%) | 772 (100%) | 1055 (103%) | 1401 (95%) | 1733 (94%) |
| Oracle, in-sample (joint) | 330 (64%) | 401 (52%) | 487 (48%) | 642 (44%) | 755 (41%) |
| Oracle, in-sample (N-only) | 517 (100%) | 772 (100%) | 1021 (100%) | 1470 (100%) | 1839 (100%) |
| Oracle, in-sample (B-only, N = 1) | 330 (64%) | 401 (52%) | 487 (48%) | 641 (44%) | 764 (42%) |
| Oracle, split-half (joint) | 357 (69%) | 470 (61%) | 609 (60%) | 1335 (91%) | – |
| Oracle, split-half (B-only, N = 1) | 357 (69%) | 470 (61%) | 609 (60%) | 1339 (91%) | – |

![accuracy by budget](fig_accuracy_by_budget.png)

![cost-accuracy](fig_cost_accuracy.png)
