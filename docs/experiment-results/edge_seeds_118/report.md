# IEEE 118-bus edge message ablations

The three GraphGPS variants use the original five held-out folds and the same flow features. All variants receive actual new-line parameters at their true endpoints. Fixed rewiring uses seed 13 across all training seeds. No New-Edge Messages keeps original-line messages and global attention while omitting messages in both directions on the two new lines.

MAE is in $/MWh. Pair-average MAE weights each endpoint pair equally. A positive gain means correct wiring has lower MAE than the control. The 95% intervals resample endpoint pairs. For the mean across seeds, the bootstrap resamples each pair's mean over the three seeds.

## High-load API profile

23,710 paired-feasible held-out scenarios across 360 endpoint pairs.

| Training seed | Correct wiring MAE | Fixed rewiring MAE | No New-Edge Messages MAE | Gain vs. fixed rewiring [95% CI] | Gain vs. No New-Edge Messages [95% CI] |
|---|---:|---:|---:|---:|---:|
| 13 | 20.949 | 21.175 | 20.826 | +0.226 [-0.127, +0.572] | -0.123 [-0.483, +0.226] |
| 42 | 20.965 | 21.034 | 21.141 | +0.068 [-0.251, +0.397] | +0.175 [-0.187, +0.552] |
| 2026 | 20.880 | 20.894 | 20.930 | +0.015 [-0.302, +0.329] | +0.050 [-0.237, +0.335] |
| Mean across seeds | 20.931 | 21.034 | 20.966 | +0.103 [-0.098, +0.323] | +0.034 [-0.158, +0.238] |

| Training seed | Correct wiring scenario MAE | Fixed rewiring scenario MAE | No New-Edge Messages scenario MAE |
|---|---:|---:|---:|
| 13 | 15.688 | 15.919 | 15.576 |
| 42 | 15.716 | 15.755 | 15.838 |
| 2026 | 15.614 | 15.581 | 15.637 |
| Mean across seeds | 15.673 | 15.752 | 15.684 |

## Typical profile

51,840 paired-feasible held-out scenarios across 360 endpoint pairs.

| Training seed | Correct wiring MAE | Fixed rewiring MAE | No New-Edge Messages MAE | Gain vs. fixed rewiring [95% CI] | Gain vs. No New-Edge Messages [95% CI] |
|---|---:|---:|---:|---:|---:|
| 13 | 0.963 | 0.974 | 1.001 | +0.012 [+0.002, +0.022] | +0.038 [+0.025, +0.051] |
| 42 | 1.049 | 1.002 | 1.008 | -0.047 [-0.065, -0.029] | -0.042 [-0.062, -0.021] |
| 2026 | 1.053 | 1.019 | 1.015 | -0.034 [-0.052, -0.016] | -0.038 [-0.054, -0.021] |
| Mean across seeds | 1.022 | 0.999 | 1.008 | -0.023 [-0.032, -0.014] | -0.014 [-0.026, -0.002] |

| Training seed | Correct wiring scenario MAE | Fixed rewiring scenario MAE | No New-Edge Messages scenario MAE |
|---|---:|---:|---:|
| 13 | 0.963 | 0.974 | 1.001 |
| 42 | 1.049 | 1.002 | 1.008 |
| 2026 | 1.053 | 1.019 | 1.015 |
| Mean across seeds | 1.022 | 0.999 | 1.008 |
