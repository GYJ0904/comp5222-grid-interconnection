# IEEE 118-bus global attention ablation

GINE and GraphGPS use the same five held-out folds, path-effect labels, flow features, correct wiring, and new-line parameters at their true endpoints. GINE keeps local message passing and disables global attention.

MAE is in $/MWh. Endpoint pairs receive equal weight. The gain is GINE MAE minus GraphGPS MAE, so a positive value favors global attention. The 95% intervals resample endpoint pairs. The across-seed interval resamples pairs after averaging errors over seeds.

## High-load API profile

23,710 paired-feasible held-out scenarios across 360 endpoint pairs.

| Training seed | GINE MAE | GraphGPS MAE | Gain from global attention [95% CI] |
|---|---:|---:|---:|
| 13 | 22.926 | 20.949 | +1.976 [+1.485, +2.477] |
| 42 | 22.423 | 20.965 | +1.458 [+1.075, +1.835] |
| 2026 | 22.837 | 20.880 | +1.957 [+1.375, +2.534] |
| Mean across seeds | 22.728 | 20.931 | +1.797 [+1.394, +2.211] |

## pglib_opf_case118_ieee

51,840 paired-feasible held-out scenarios across 360 endpoint pairs.

| Training seed | GINE MAE | GraphGPS MAE | Gain from global attention [95% CI] |
|---|---:|---:|---:|
| 13 | 1.048 | 0.963 | +0.086 [+0.069, +0.106] |
| 42 | 1.064 | 1.049 | +0.014 [-0.011, +0.041] |
| 2026 | 1.002 | 1.053 | -0.051 [-0.065, -0.037] |
| Mean across seeds | 1.038 | 1.022 | +0.016 [+0.001, +0.033] |
