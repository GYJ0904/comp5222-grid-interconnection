# GraphGPS shared-query control on IEEE 118-bus

The target is the Dual minus Split-Load nodal price difference in USD/MWh. Both GraphGPS models use three GINE layers, 131,460 parameters, the same preconnection inputs, the same frozen endpoint-pair folds, seeds 13, 42 and 2026, and the same HPC4 GPU model.

The shared-query model takes the mean of the input node representations in each layer. It uses that mean as one query against the individual node keys and values and broadcasts the resulting attention output to every node. The local branch and per-node residual, normalization and prediction operations use the original architecture. GINE uses local propagation.

## Test results

| Cohort | Model | Endpoint-pair MAE | Scenario median MAE | Scenario P95 MAE |
|---|---|---:|---:|---:|
| Normal | GINE, 3 layers | 1.046 | 0.500 | 2.687 |
| Normal | GraphGPS, shared query | 0.999 | 0.475 | 2.696 |
| Normal | GraphGPS, node-specific queries | 0.993 | 0.450 | 2.686 |
| High load | GINE, 3 layers | 22.997 | 7.747 | 43.415 |
| High load | GraphGPS, shared query | 21.049 | 7.986 | 33.429 |
| High load | GraphGPS, node-specific queries | 20.967 | 7.784 | 32.886 |
| High load excluding 11 extreme scenarios | GINE, 3 layers | 15.514 | 7.741 | 43.297 |
| High load excluding 11 extreme scenarios | GraphGPS, shared query | 13.575 | 7.984 | 33.297 |
| High load excluding 11 extreme scenarios | GraphGPS, node-specific queries | 13.487 | 7.777 | 32.810 |

MAE weights the 360 endpoint pairs equally. The median and P95 weight scenarios equally after averaging each scenario's error across seeds. The sensitivity cohort excludes 11 high-load scenarios whose true mean absolute price difference exceeds 500 USD/MWh.

| Cohort | MAE reduction from node-specific queries | Paired 95% interval |
|---|---:|---:|
| Normal | +0.005 | [-0.002, +0.013] |
| High load | +0.082 | [-0.126, +0.281] |
| High load excluding 11 extreme scenarios | +0.088 | [-0.121, +0.287] |

Positive values favor node-specific queries. The paired bootstrap resamples endpoint pairs.

Shared-query HPC4 job `2343858` used code commit `d4c38f2486bffbbefd38243529bc03af096ba05e`. The node-specific and GINE runs came from matched HPC4 job `2343611`.

## Interpretation

In the high-load cohort, shared-query attention recovers 1.949 of the 2.030 USD/MWh MAE reduction over three-layer GINE, about 96% by point estimate. Its scenario P95 falls from 43.415 to 33.429. Node-specific queries reduce the P95 further to 32.886.

The estimated high-load MAE benefit from node-specific queries is 0.082 USD/MWh, with a paired 95% interval of [-0.126, +0.281]. The direction differs across training seeds. The estimate after excluding the 11 extreme scenarios is 0.088 USD/MWh, with an interval of [-0.121, +0.287]. The experiment supports the value of a shared global attention summary in the sampled high-load settings. The additional value of independently querying each node remains uncertain.

The shared query can still weight the individual buses dynamically. This experiment compares recipient-specific attention with a shared attention output. It leaves the physical source of the improvement open.
