# Error on the buses most affected by the interconnection

This exploratory follow-up uses the saved five-fold V2 predictions from three seeds. For each scenario, select the five or ten original buses with the largest absolute DC-OPF price difference between Dual and Split-Load. Every model is evaluated on the same buses. Rank cutoffs with exact ties split the available places equally. Compute the mean absolute error of the signed price differences in USD/MWh, then average scenarios within each endpoint pair and weight the 360 pairs equally.

| Model | Normal Top-5 MAE | Normal Top-10 MAE | High-load Top-5 MAE | High-load Top-10 MAE |
|---|---:|---:|---:|---:|
| Zero change | 3.43 | 2.96 | 172.68 | 132.86 |
| GraphGPS | 2.08 | 1.83 | 128.84 | 100.12 |
| GraphGPS + endpoint PE | 2.14 | 1.88 | 127.33 | 98.79 |
| GraphGPS + RWSE | 2.08 | 1.84 | 128.28 | 99.76 |
| GraphGPS + endpoint PE + RWSE | 2.17 | 1.91 | 128.07 | 99.27 |
| Flat MLP | 2.50 | 2.17 | 142.29 | 109.74 |
| GINE, 5 layers | 2.25 | 2.01 | 140.77 | 109.41 |
| ResGated + global mean | 1.90 | 1.67 | 136.57 | 106.14 |
| GDT | 1.98 | 1.73 | 153.14 | 118.05 |
| Hom-MPNN | 2.33 | 2.08 | 136.10 | 106.01 |

The high-load cohort includes all 23,710 paired-feasible scenarios. For the five most affected buses, endpoint-PE GraphGPS reduces MAE by 14.96 USD/MWh relative to Flat MLP (paired 95% interval 11.45 to 18.55). The reduction relative to the original GraphGPS is 1.51 USD/MWh (−0.47 to 3.42). In the existing sensitivity check excluding eleven extreme scenarios, the reduction relative to Flat MLP is 14.94 USD/MWh. Under normal load the lowest Top-5 MAE is 1.90 USD/MWh with ResGated + global mean.

[Whole-grid MAE](v2-118-bus.md) · [Top-k shortlist overlap](v2-118-bus-topk.md) · [Per-seed results, paired intervals and sensitivity analysis](v2-118-bus-top-error.json)

HPC4 scoring job `2349757`.
