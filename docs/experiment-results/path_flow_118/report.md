# IEEE 118-bus flow-informed path-effect prediction

All models predict the same nodal price difference between Dual and Split-Load. The reference is the saved GraphGPS from the original five folds. The three flow-informed models use identical preconnection flow features. The rewired ablation changes the endpoints used for message passing.

In the high-load API profile, flow-informed GraphGPS lowered MAE for **234 of 360** held-out endpoint pairs (**65.0%**). MAE rose for 126 pairs and tied for 0. The mean MAE improvement was **+1.3400 $/MWh**.

Scenario means give each row equal weight. Pair-average metrics give each endpoint pair equal weight. Centered MAE removes the scenario-level mean across buses before measuring error. Confidence intervals use a paired bootstrap over endpoint pairs.

## All operating profiles

**75,550** held-out scenarios across **360** endpoint pairs.

#### Prediction errors ($/MWh)

| Model | Scenario MAE | Pair-average MAE | Scenario centered MAE | Pair-average centered MAE |
|---|---:|---:|---:|---:|
| Original GraphGPS | 6.0819 | 6.3469 | 6.9102 | 7.2179 |
| Flow-informed GraphGPS | 5.6341 | 5.8920 | 6.4019 | 6.6994 |
| Flow-informed Flat MLP | 6.1566 | 6.4143 | 6.9172 | 7.2148 |
| Flow-informed GraphGPS with rewired edges | 5.8123 | 6.0717 | 6.5711 | 6.8705 |

#### Paired differences in pair-average MAE

| Candidate | Reference | Endpoint pairs | MAE improvement [95% CI] | Centered MAE improvement [95% CI] |
|---|---|---:|---:|---:|
| Flow-informed GraphGPS | Original GraphGPS | 360 | 0.4549 [0.3038, 0.6094] | 0.5185 [0.3157, 0.7252] |
| Flow-informed GraphGPS | Flow-informed Flat MLP | 360 | 0.5223 [0.3720, 0.6591] | 0.5154 [0.3183, 0.6908] |
| Flow-informed GraphGPS | Flow-informed GraphGPS with rewired edges | 360 | 0.1797 [0.0628, 0.2999] | 0.1711 [0.0129, 0.3329] |

## pglib_opf_case118_ieee

**51,840** held-out scenarios across **360** endpoint pairs.

#### Prediction errors ($/MWh)

| Model | Scenario MAE | Pair-average MAE | Scenario centered MAE | Pair-average centered MAE |
|---|---:|---:|---:|---:|
| Original GraphGPS | 1.0775 | 1.0775 | 0.9348 | 0.9348 |
| Flow-informed GraphGPS | 0.9941 | 0.9941 | 0.8712 | 0.8712 |
| Flow-informed Flat MLP | 1.4199 | 1.4199 | 1.2959 | 1.2959 |
| Flow-informed GraphGPS with rewired edges | 1.0465 | 1.0465 | 0.8658 | 0.8658 |

#### Paired differences in pair-average MAE

| Candidate | Reference | Endpoint pairs | MAE improvement [95% CI] | Centered MAE improvement [95% CI] |
|---|---|---:|---:|---:|
| Flow-informed GraphGPS | Original GraphGPS | 360 | 0.0834 [0.0591, 0.1087] | 0.0636 [0.0396, 0.0896] |
| Flow-informed GraphGPS | Flow-informed Flat MLP | 360 | 0.4258 [0.3800, 0.4746] | 0.4248 [0.3760, 0.4763] |
| Flow-informed GraphGPS | Flow-informed GraphGPS with rewired edges | 360 | 0.0524 [0.0382, 0.0663] | -0.0054 [-0.0178, 0.0077] |

## pglib_opf_case118_ieee__api

**23,710** held-out scenarios across **360** endpoint pairs.

#### Prediction errors ($/MWh)

| Model | Scenario MAE | Pair-average MAE | Scenario centered MAE | Pair-average centered MAE |
|---|---:|---:|---:|---:|
| Original GraphGPS | 17.0235 | 22.3750 | 19.9750 | 26.1847 |
| Flow-informed GraphGPS | 15.7791 | 21.0350 | 18.4943 | 24.5754 |
| Flow-informed Flat MLP | 16.5130 | 21.7327 | 19.2076 | 25.2513 |
| Flow-informed GraphGPS with rewired edges | 16.2322 | 21.4978 | 19.0451 | 25.1398 |

#### Paired differences in pair-average MAE

| Candidate | Reference | Endpoint pairs | MAE improvement [95% CI] | Centered MAE improvement [95% CI] |
|---|---|---:|---:|---:|
| Flow-informed GraphGPS | Original GraphGPS | 360 | 1.3400 [0.8488, 1.8644] | 1.6093 [0.9572, 2.2901] |
| Flow-informed GraphGPS | Flow-informed Flat MLP | 360 | 0.6977 [0.2109, 1.1314] | 0.6759 [0.0300, 1.2529] |
| Flow-informed GraphGPS | Flow-informed GraphGPS with rewired edges | 360 | 0.4628 [0.0825, 0.8420] | 0.5644 [0.0528, 1.0813] |
