# IEEE 118-bus model comparison

The target is the nodal price difference between Dual and Split-Load for the 118 original buses. Errors are in USD/MWh. The five held-out folds are grouped by endpoint pair. Learned models use three training seeds (13, 42 and 2026) and the same preconnection inputs.

| Method | Parameters | Normal MAE | High-load MAE | High-load median | High-load P95 |
|---|---:|---:|---:|---:|---:|
| Zero change | 0 | 0.888 | 23.585 | 7.339 | 51.800 |
| Flat MLP | 440,310 | 1.366 | 21.694 | 8.265 | 35.334 |
| GINE, 3 layers | 81,156 | 1.046 | 22.997 | 7.747 | 43.415 |
| GINE, 5 layers | 131,462 | 1.038 | 22.699 | 7.896 | 42.256 |
| GINE, 8 layers | 206,921 | 1.063 | 22.725 | 7.760 | 41.958 |
| Local ResGated | 133,621 | 1.034 | 22.251 | 7.991 | 38.584 |
| ResGated + global mean | 133,621 | 1.072 | 21.968 | 7.251 | 41.938 |
| GDT, task-adapted | 131,209 | 1.017 | 21.795 | 7.308 | 38.750 |
| Hom-MPNN, 5 layers (adapted) | 132,301 | 1.163 | 21.895 | 8.092 | 36.170 |
| GraphGPS, 3 layers | 131,460 | 0.993 | 20.967 | 7.784 | 32.886 |

The two MAE columns weight endpoint pairs equally. The median and P95 weight test scenarios equally and use each scenario's average error across seeds.

## Paired high-load comparisons

| Reference | Candidate | MAE reduction | 95% interval |
|---|---|---:|---:|
| Flat MLP | GraphGPS, 3 layers | +0.726 | [+0.350, +1.094] |
| GINE, 3 layers | GraphGPS, 3 layers | +2.030 | [+1.521, +2.515] |
| GINE, 5 layers | GraphGPS, 3 layers | +1.732 | [+1.230, +2.214] |
| GINE, 8 layers | GraphGPS, 3 layers | +1.758 | [+1.275, +2.223] |
| Hom-MPNN, 5 layers (adapted) | GraphGPS, 3 layers | +0.928 | [+0.580, +1.238] |
| GINE, 5 layers | Hom-MPNN, 5 layers (adapted) | +0.804 | [+0.498, +1.121] |
| Local ResGated | ResGated + global mean | +0.283 | [-0.041, +0.611] |
| ResGated + global mean | GraphGPS, 3 layers | +1.001 | [+0.506, +1.479] |
| GDT, task-adapted | GraphGPS, 3 layers | +0.828 | [+0.459, +1.201] |
| ResGated + global mean | GDT, task-adapted | +0.173 | [-0.123, +0.464] |

Positive values favor the candidate. The paired bootstrap resamples the 360 endpoint groups after averaging errors across seeds.

## Sensitivity to the 11 largest high-load scenarios

The primary comparison uses all 23,710 paired-feasible high-load scenarios. This sensitivity check excludes the 11 scenarios with a mean absolute true price difference above 500 USD/MWh. The threshold is an exploratory definition of the tail.

| Method | High-load MAE on full set | High-load MAE with tail excluded |
|---|---:|---:|
| Zero change | 23.585 | 16.100 |
| Flat MLP | 21.694 | 14.216 |
| GINE, 3 layers | 22.997 | 15.514 |
| GINE, 5 layers | 22.699 | 15.216 |
| GINE, 8 layers | 22.725 | 15.243 |
| Local ResGated | 22.251 | 14.767 |
| ResGated + global mean | 21.968 | 14.488 |
| GDT, task-adapted | 21.795 | 14.314 |
| Hom-MPNN, 5 layers (adapted) | 21.895 | 14.415 |
| GraphGPS, 3 layers | 20.967 | 13.487 |

## Training and model variants

- Both ResGated models use three layers, identical width and parameter count. The pooled model broadcasts a graph mean following each local gated update.
- GDT uses three node-token attention blocks with a learned bias from directed line descriptors and shortest-path distance on the edited graph. Parallel line bias terms are summed.
- Hom-MPNN uses five local layers, a width of 60, and updates directed line embeddings before aggregating at buses. The existing encoders and regression head are shared with the grid experiment and all 118 original buses are scored.
- The test scenarios and their price labels match exactly across runs.

The matched Flat MLP flattens the same node and line feature arrays. It uses the same training file, data, folds, seeds and training settings as the three-layer GraphGPS control. Flat MLP has 440,310 trainable parameters and GraphGPS has 131,460.

The main table uses runs from the matched training environment. The three-layer fits used the same training file, frozen folds, input files, PyTorch version, precision and GPU model as the five- and eight-layer fits.

| Three-layer method | Archived teammate high-load MAE | Matched high-load MAE |
|---|---:|---:|
| GINE, 3 layers | 22.728 | 22.997 |
| GraphGPS, 3 layers | 20.931 | 20.967 |

## Earlier five-fold comparison with Flat MLP

Both rows use preconnection flow features and one training run per fold. The results come from the earlier experiment configuration.

| Method | Parameters | Normal MAE | High-load MAE |
|---|---:|---:|---:|
| Flow-informed Flat MLP | 440,310 | 1.420 | 21.733 |
| Flow-informed GraphGPS | 131,460 | 0.994 | 21.035 |

[Hom-MPNN, Rajaei et al.](https://arxiv.org/html/2510.20591v2#S3.SS3) · [ResGated power-flow benchmark](https://arxiv.org/html/2610.38985v1) · [GDT at NeurIPS 2025](https://papers.nips.cc/paper_files/paper/2025/hash/f79df6cbc6e5f708440004fad7ef64cc-Abstract-Conference.html)
