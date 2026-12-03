# Results (100 repeats unless noted)

## Descriptive statistics

**otc**

| | normal | fraud |
|---|---|---|
| users | 4604 | 814 |
| k = 1 | 44.0% | 26.3% |
| median k (k ≥ 2) | 3.0 | 5.0 |
| never rated anyone (k_out = 0) | 15.7% | 40.2% |
| k_out = 1 (k ≥ 2) | 8.4% | 17.7% |
| median s/k | 2.0 | 1.125 |
| C = 0 (k ≥ 2) | 33.3% | 19.8% |
| CYP = 0 (has a triangle) | 9.1% | 35.1% |
| WSP == SP | 100.0% | 100.0% |

**alpha**

| | normal | fraud |
|---|---|---|
| users | 3124 | 278 |
| k = 1 | 40.6% | 25.9% |
| median k (k ≥ 2) | 3.0 | 4.0 |
| never rated anyone (k_out = 0) | 11.9% | 39.2% |
| k_out = 1 (k ≥ 2) | 7.8% | 9.7% |
| median s/k | 2.0 | 1.234 |
| C = 0 (k ≥ 2) | 34.1% | 23.3% |
| CYP = 0 (has a triangle) | 7.3% | 20.9% |
| WSP == SP | 100.0% | 100.0% |

## E1 Paper replication

| dataset | setting | users (fraud) | ROC AUC | PR AUC | P@10% |
|---|---|---|---|---|---|
| otc | 12 features | 5418 (814) | 0.866 ± 0.012 | 0.576 ± 0.031 | 0.65 |
| otc | 9 features (no triangles) | 5418 (814) | 0.856 ± 0.012 | 0.511 ± 0.034 | 0.62 |
| otc | 10 features, k>=2 users | 3179 (600) | 0.874 ± 0.015 | 0.674 ± 0.032 | 0.75 |
| otc | 7 features, k>=2 users | 3179 (600) | 0.861 ± 0.015 | 0.598 ± 0.034 | 0.67 |
| alpha | 12 features | 3402 (278) | 0.859 ± 0.019 | 0.409 ± 0.046 | 0.39 |
| alpha | 9 features (no triangles) | 3402 (278) | 0.852 ± 0.021 | 0.381 ± 0.046 | 0.38 |
| alpha | 10 features, k>=2 users | 2061 (206) | 0.860 ± 0.023 | 0.478 ± 0.061 | 0.49 |
| alpha | 7 features, k>=2 users | 2061 (206) | 0.852 ± 0.024 | 0.442 ± 0.053 | 0.46 |

## E2 Label threshold

| dataset | setting | users (fraud) | ROC AUC | PR AUC | P@10% |
|---|---|---|---|---|---|
| otc | min 2 ratings | 2991 (588) | 0.874 ± 0.014 | 0.682 ± 0.029 | 0.75 |
| otc | min 3 ratings | 1980 (438) | 0.875 ± 0.015 | 0.728 ± 0.029 | 0.84 |
| otc | min 5 ratings | 1109 (261) | 0.897 ± 0.018 | 0.772 ± 0.043 | 0.89 |
| alpha | min 2 ratings | 1937 (201) | 0.860 ± 0.023 | 0.473 ± 0.053 | 0.49 |
| alpha | min 3 ratings | 1293 (154) | 0.859 ± 0.023 | 0.502 ± 0.065 | 0.51 |
| alpha | min 5 ratings | 719 (85) | 0.881 ± 0.027 | 0.596 ± 0.086 | 0.61 |

## E3 Baselines

| dataset | setting | users (fraud) | ROC AUC | PR AUC | P@10% |
|---|---|---|---|---|---|
| otc | RF on raw degrees (k, k_in, k_out) | 5418 (814) | 0.838 ± 0.011 | 0.451 ± 0.030 | 0.58 |
| otc | logistic regression, 12 features | 5418 (814) | 0.855 ± 0.012 | 0.493 ± 0.025 | 0.63 |
| otc | hist gradient boosting, 12 features | 5418 (814) | 0.855 ± 0.013 | 0.558 ± 0.032 | 0.61 |
| otc | RF, 12 features (paper) | 5418 (814) | 0.866 ± 0.012 | 0.576 ± 0.031 | 0.65 |
| alpha | RF on raw degrees (k, k_in, k_out) | 3402 (278) | 0.824 ± 0.019 | 0.286 ± 0.035 | 0.31 |
| alpha | logistic regression, 12 features | 3402 (278) | 0.857 ± 0.018 | 0.354 ± 0.040 | 0.40 |
| alpha | hist gradient boosting, 12 features | 3402 (278) | 0.841 ± 0.023 | 0.365 ± 0.044 | 0.37 |
| alpha | RF, 12 features (paper) | 3402 (278) | 0.859 ± 0.019 | 0.409 ± 0.046 | 0.39 |

## E5 Extra features, random split

| dataset | setting | users (fraud) | ROC AUC | PR AUC | P@10% |
|---|---|---|---|---|---|
| otc | 12 features | 5418 (814) | 0.866 ± 0.012 | 0.576 ± 0.031 | 0.65 |
| otc | 12 + 6 extra features | 5418 (814) | 0.912 ± 0.011 | 0.746 ± 0.027 | 0.81 |
| alpha | 12 features | 3402 (278) | 0.859 ± 0.019 | 0.409 ± 0.046 | 0.39 |
| alpha | 12 + 6 extra features | 3402 (278) | 0.887 ± 0.016 | 0.558 ± 0.045 | 0.45 |

## E4 Temporal split (past graph, future label)

| dataset | cutoff | setting | users (fraud) | ROC AUC | PR AUC | P@10% |
|---|---|---|---|---|---|---|
| otc | 2013-04-13 | 12 features | 706 (162) | 0.687 ± 0.039 | 0.450 ± 0.055 | 0.53 |
| otc | 2013-04-13 | 12 + 6 extra features | 706 (162) | 0.704 ± 0.038 | 0.477 ± 0.053 | 0.54 |
| otc | 2013-04-13 | 6 extra features only | 706 (162) | 0.633 ± 0.040 | 0.410 ± 0.057 | 0.48 |
| alpha | 2012-12-10 | 12 features | 475 (119) | 0.595 ± 0.049 | 0.330 ± 0.050 | 0.31 |
| alpha | 2012-12-10 | 12 + 6 extra features | 475 (119) | 0.651 ± 0.056 | 0.407 ± 0.063 | 0.44 |
| alpha | 2012-12-10 | 6 extra features only | 475 (119) | 0.619 ± 0.054 | 0.390 ± 0.061 | 0.44 |

## E6 Transfer

| train -> test | ROC AUC | PR AUC | in-domain ROC AUC |
|---|---|---|---|
| otc -> alpha | 0.874 | 0.435 | 0.859 |
| alpha -> otc | 0.861 | 0.527 | 0.866 |

## Permutation importance (ROC AUC drop)

- **otc, 12 features:** `s_per_k` 0.125, `clustering` 0.015, `tri_congregation` 0.014, `wsp` 0.010, `sp` 0.008, `cycle_prob` 0.004
- **otc, temporal, 18 features:** `s_per_k` 0.053, `tri_congregation` 0.021, `clustering` 0.013, `active_days` 0.013, `cycle_prob` 0.011, `nbr_deg_mean` 0.005
- **alpha, 12 features:** `s_per_k` 0.050, `sp` 0.013, `wsp` 0.011, `tri_congregation` 0.004, `clustering` 0.004, `cycle_prob` 0.003
- **alpha, temporal, 18 features:** `age_days` 0.020, `cycle_prob` 0.014, `nbr_deg_mean` 0.013, `active_days` 0.013, `tri_congregation` 0.013, `clustering` 0.004
