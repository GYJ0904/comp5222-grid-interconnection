# Data-center interconnection results

All metrics are in $/MWh. Centering subtracts each scenario's average change across existing buses. Scenario means weight each feasible scenario equally. Pair means weight each endpoint pair equally. The bootstrap resamples endpoint pairs from held-out predictions. Positive improvements favor the candidate.

The Split-Load comparison uses the subset with both counterfactuals feasible. On this subset the target path effect is the difference between the dual-connection and Split-Load labels. Subtracting exact Split-Load from both the predicted and observed dual change gives the same residual as dual-price prediction error on this subset. Zero path effect therefore has the same error as Split-Load. Exact Split-Load values are used here as a separate comparator and to define the evaluation target.

## ieee14

Held-out dual-feasible scenarios **12,808** across **91** endpoint pairs.

Scenarios with both counterfactuals feasible **12,654** across **91** endpoint pairs.

#### Feasibility across all simulated scenarios

| Outcome | Count | Share |
|---|---:|---:|
| Attempted | 21,840 | 100.0% |
| Dual feasible | 12,808 | 58.6% |
| Split-Load feasible | 15,910 | 72.8% |
| Both feasible | 12,654 | 57.9% |

The experiment sampled **91** of **91** electrically eligible endpoint pairs.

#### All dual-feasible scenarios

| Model | Scenario MAE | Pair-average MAE | Scenario centered MAE | Pair-average centered MAE |
|---|---:|---:|---:|---:|
| Zero price change | 11.5793 | 12.9984 | 5.0122 | 5.9715 |
| Flat MLP | 6.7095 | 8.7075 | 3.8637 | 5.0722 |
| GINE | 6.1653 | 8.1300 | 4.6451 | 5.8183 |
| GraphGPS | 4.9888 | 6.7763 | 3.0109 | 4.0570 |
| GraphGPS with incorrect edges | 5.5696 | 7.7459 | 3.3113 | 4.5690 |

#### Scenarios with both counterfactuals feasible

| Model | Scenario MAE | Pair-average MAE | Scenario centered MAE | Pair-average centered MAE |
|---|---:|---:|---:|---:|
| Split-Load | 4.2111 | 6.9891 | 2.4190 | 3.8870 |
| Flat MLP | 6.6278 | 8.6454 | 3.8085 | 5.0192 |
| GINE | 6.0883 | 8.0629 | 4.5861 | 5.7617 |
| GraphGPS | 4.9266 | 6.7238 | 2.9632 | 4.0091 |
| GraphGPS with incorrect edges | 5.4858 | 7.6781 | 3.2568 | 4.5145 |

#### Paired differences in pair-average MAE

| Candidate | Reference | Endpoint pairs | MAE improvement [95% CI] | Centered MAE improvement [95% CI] |
|---|---|---:|---:|---:|
| GINE | Flat MLP | 91 | 0.5774 [-0.3727, 1.7574] | -0.7461 [-1.2603, -0.0979] |
| GraphGPS | Flat MLP | 91 | 1.9311 [0.6172, 3.5357] | 1.0152 [0.3459, 1.8535] |
| GraphGPS | GINE | 91 | 1.3537 [0.2106, 2.5507] | 1.7613 [1.1852, 2.3527] |
| GraphGPS | GraphGPS with incorrect edges | 91 | 0.9696 [-0.0439, 2.2441] | 0.5120 [-0.0023, 1.1486] |
| GINE | Split-Load | 91 | -1.0739 [-1.9339, -0.1778] | -1.8747 [-2.3822, -1.3807] |
| GraphGPS | Split-Load | 91 | 0.2653 [-1.2073, 1.9140] | -0.1221 [-0.9782, 0.7670] |

#### pglib_opf_case14_ieee__api (12,808 dual-feasible scenarios)

| Model | Scenario MAE | Pair-average MAE | Scenario centered MAE | Pair-average centered MAE |
|---|---:|---:|---:|---:|
| Zero price change | 11.5793 | 12.9984 | 5.0122 | 5.9715 |
| Flat MLP | 6.7095 | 8.7075 | 3.8637 | 5.0722 |
| GINE | 6.1653 | 8.1300 | 4.6451 | 5.8183 |
| GraphGPS | 4.9888 | 6.7763 | 3.0109 | 4.0570 |
| GraphGPS with incorrect edges | 5.5696 | 7.7459 | 3.3113 | 4.5690 |

## ieee118

Held-out dual-feasible scenarios **76,135** across **360** endpoint pairs.

Scenarios with both counterfactuals feasible **75,550** across **360** endpoint pairs.

#### Feasibility across all simulated scenarios

| Outcome | Count | Share |
|---|---:|---:|
| Attempted | 103,680 | 100.0% |
| Dual feasible | 76,135 | 73.4% |
| Split-Load feasible | 76,516 | 73.8% |
| Both feasible | 75,550 | 72.9% |

| Operating profile | Attempted | Dual feasible | Both feasible |
|---|---:|---:|---:|
| pglib_opf_case118_ieee | 51,840 | 51,840 (100.0%) | 51,840 (100.0%) |
| pglib_opf_case118_ieee__api | 51,840 | 24,295 (46.9%) | 23,710 (45.7%) |

The experiment sampled **360** of **5,620** electrically eligible endpoint pairs.

#### All dual-feasible scenarios

| Model | Scenario MAE | Pair-average MAE | Scenario centered MAE | Pair-average centered MAE |
|---|---:|---:|---:|---:|
| Zero price change | 6.2463 | 6.5206 | 7.2798 | 7.5973 |
| Flat MLP | 6.6802 | 6.9497 | 7.5681 | 7.8808 |
| GINE | 6.4405 | 6.7083 | 7.3822 | 7.6915 |
| GraphGPS | 6.0767 | 6.3456 | 6.8164 | 7.1278 |
| GraphGPS with incorrect edges | 6.1561 | 6.4209 | 6.9548 | 7.2607 |

#### Scenarios with both counterfactuals feasible

| Model | Scenario MAE | Pair-average MAE | Scenario centered MAE | Pair-average centered MAE |
|---|---:|---:|---:|---:|
| Split-Load | 6.2973 | 6.5713 | 7.3748 | 7.6931 |
| Flat MLP | 6.5083 | 6.7701 | 7.3655 | 7.6695 |
| GINE | 6.2714 | 6.5330 | 7.1827 | 7.4855 |
| GraphGPS | 5.9307 | 6.1886 | 6.6493 | 6.9474 |
| GraphGPS with incorrect edges | 6.0035 | 6.2599 | 6.7780 | 7.0742 |

#### Paired differences in pair-average MAE

| Candidate | Reference | Endpoint pairs | MAE improvement [95% CI] | Centered MAE improvement [95% CI] |
|---|---|---:|---:|---:|
| GINE | Flat MLP | 360 | 0.2414 [0.1355, 0.3487] | 0.1893 [0.0564, 0.3217] |
| GraphGPS | Flat MLP | 360 | 0.6042 [0.4505, 0.7579] | 0.7530 [0.5577, 0.9528] |
| GraphGPS | GINE | 360 | 0.3627 [0.2067, 0.5189] | 0.5637 [0.3591, 0.7691] |
| GraphGPS | GraphGPS with incorrect edges | 360 | 0.0754 [-0.0619, 0.2175] | 0.1329 [-0.0494, 0.3177] |
| GINE | Split-Load | 360 | 0.0384 [-0.1657, 0.2474] | 0.2077 [-0.0309, 0.4603] |
| GraphGPS | Split-Load | 360 | 0.3827 [0.0926, 0.6784] | 0.7457 [0.3913, 1.1089] |

#### pglib_opf_case118_ieee (51,840 dual-feasible scenarios)

| Model | Scenario MAE | Pair-average MAE | Scenario centered MAE | Pair-average centered MAE |
|---|---:|---:|---:|---:|
| Zero price change | 0.9454 | 0.9454 | 0.8565 | 0.8565 |
| Flat MLP | 1.4861 | 1.4861 | 1.3682 | 1.3682 |
| GINE | 1.1243 | 1.1243 | 0.9656 | 0.9656 |
| GraphGPS | 1.1764 | 1.1764 | 0.9606 | 0.9606 |
| GraphGPS with incorrect edges | 1.1491 | 1.1491 | 0.9597 | 0.9597 |

#### pglib_opf_case118_ieee__api (24,295 dual-feasible scenarios)

| Model | Scenario MAE | Pair-average MAE | Scenario centered MAE | Pair-average centered MAE |
|---|---:|---:|---:|---:|
| Zero price change | 17.5573 | 22.9745 | 20.9857 | 27.2671 |
| Flat MLP | 17.7632 | 23.1187 | 20.7972 | 27.0131 |
| GINE | 17.7843 | 23.1254 | 21.0737 | 27.2576 |
| GraphGPS | 16.5327 | 21.8800 | 19.3115 | 25.5183 |
| GraphGPS with incorrect edges | 16.8399 | 22.1339 | 19.7471 | 25.8786 |
