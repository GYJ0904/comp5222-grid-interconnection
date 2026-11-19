# IEEE 118-bus additional path effects

At each original bus, the prediction target is the nodal price under dual connection minus the nodal price under Split-Load. Both OPFs use the same background, total added load, and connection endpoints. A positive effect means the added transmission path raises the price relative to Split-Load. All values are in $/MWh.

Both OPFs were feasible in **75,550 of 103,680** attempted scenarios (**72.9%**). Each reported prediction comes from the fold that held out the entire endpoint pair.

Pair-average metrics give equal weight to each endpoint pair. Centered MAE removes the mean effect across existing buses within each scenario before computing the error. Confidence intervals resample endpoint pairs and positive improvements favor the candidate.

## All operating profiles

**75,550** held-out scenarios across **360** endpoint pairs.

#### Prediction errors

| Model | Scenario MAE | Pair-average MAE | Scenario centered MAE | Pair-average centered MAE |
|---|---:|---:|---:|---:|
| Zero path effect | 6.2973 | 6.5713 | 7.3748 | 7.6931 |
| Flat MLP | 6.7629 | 7.0349 | 7.6946 | 8.0118 |
| GraphGPS | 6.0819 | 6.3469 | 6.9102 | 7.2179 |
| GraphGPS with incorrect new edges | 6.3299 | 6.6002 | 7.0983 | 7.4130 |

#### Paired differences in pair-average MAE

| Candidate | Reference | Endpoint pairs | MAE improvement [95% CI] | Centered MAE improvement [95% CI] |
|---|---|---:|---:|---:|
| Flat MLP | Zero path effect | 360 | -0.4635 [-0.5640, -0.3583] | -0.3187 [-0.4376, -0.1960] |
| GraphGPS | Zero path effect | 360 | 0.2244 [0.0194, 0.4220] | 0.4753 [0.2160, 0.7343] |
| GraphGPS | Flat MLP | 360 | 0.6879 [0.5044, 0.8711] | 0.7940 [0.5530, 1.0380] |
| GraphGPS | GraphGPS with incorrect new edges | 360 | 0.2533 [0.1128, 0.3977] | 0.1952 [0.0092, 0.3775] |

## pglib_opf_case118_ieee

**51,840** held-out scenarios across **360** endpoint pairs.

#### Prediction errors

| Model | Scenario MAE | Pair-average MAE | Scenario centered MAE | Pair-average centered MAE |
|---|---:|---:|---:|---:|
| Zero path effect | 0.8879 | 0.8879 | 0.8226 | 0.8226 |
| Flat MLP | 1.3254 | 1.3254 | 1.1911 | 1.1911 |
| GraphGPS | 1.0775 | 1.0775 | 0.9348 | 0.9348 |
| GraphGPS with incorrect new edges | 1.1631 | 1.1631 | 0.9467 | 0.9467 |

#### Paired differences in pair-average MAE

| Candidate | Reference | Endpoint pairs | MAE improvement [95% CI] | Centered MAE improvement [95% CI] |
|---|---|---:|---:|---:|
| Flat MLP | Zero path effect | 360 | -0.4375 [-0.4795, -0.3968] | -0.3685 [-0.4135, -0.3261] |
| GraphGPS | Zero path effect | 360 | -0.1896 [-0.2101, -0.1711] | -0.1122 [-0.1308, -0.0955] |
| GraphGPS | Flat MLP | 360 | 0.2479 [0.2147, 0.2790] | 0.2563 [0.2246, 0.2886] |
| GraphGPS | GraphGPS with incorrect new edges | 360 | 0.0856 [0.0705, 0.1013] | 0.0119 [0.0007, 0.0227] |

## pglib_opf_case118_ieee__api

**23,710** held-out scenarios across **360** endpoint pairs.

#### Prediction errors

| Model | Scenario MAE | Pair-average MAE | Scenario centered MAE | Pair-average centered MAE |
|---|---:|---:|---:|---:|
| Zero path effect | 18.1244 | 23.5847 | 21.7006 | 28.0444 |
| Flat MLP | 18.6515 | 24.0788 | 21.9141 | 28.2333 |
| GraphGPS | 17.0235 | 22.3750 | 19.9750 | 26.1847 |
| GraphGPS with incorrect new edges | 17.6266 | 23.0384 | 20.5484 | 26.8380 |

#### Paired differences in pair-average MAE

| Candidate | Reference | Endpoint pairs | MAE improvement [95% CI] | Centered MAE improvement [95% CI] |
|---|---|---:|---:|---:|
| Flat MLP | Zero path effect | 360 | -0.4940 [-0.7906, -0.1781] | -0.1889 [-0.5375, 0.1874] |
| GraphGPS | Zero path effect | 360 | 1.2098 [0.5486, 1.8688] | 1.8597 [1.0146, 2.6972] |
| GraphGPS | Flat MLP | 360 | 1.7038 [1.0967, 2.2999] | 2.0486 [1.2576, 2.8338] |
| GraphGPS | GraphGPS with incorrect new edges | 360 | 0.6635 [0.1945, 1.1244] | 0.6533 [0.0306, 1.2573] |
