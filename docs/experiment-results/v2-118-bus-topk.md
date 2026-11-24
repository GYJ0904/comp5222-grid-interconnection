# IEEE 118-bus V2 Top-5 and Top-10

For each held-out scenario, rank the 118 original buses by absolute Dual minus Split-Load price difference. The scores below are the mean number of buses appearing in both the true and predicted Top-k lists. Higher is better. At each list's cutoff, exactly tied buses share the remaining slots equally. The reported overlap averages over independent uniform tie-breaking in the two lists. An all-zero model therefore gives the random shortlist expectation of k²/118.

Scores average scenarios within each endpoint pair, give the 360 pairs equal weight, and average the scores from seeds 13, 42, and 2026. Predictions are scored separately for each seed. The detailed JSON contains 95% paired bootstrap intervals for differences in overlap relative to GraphGPS, resampling endpoint pairs.

| Configuration | Normal Top-5 | Normal Top-10 | High-load Top-5 | High-load Top-10 |
|---|---:|---:|---:|---:|
| Zero change (all nodes tied) | 0.212 | 0.847 | 0.212 | 0.847 |
| GraphGPS | 1.507 | 3.467 | 2.587 | 5.701 |
| GraphGPS + endpoint PE + RWSE | 1.608 | 3.776 | 2.763 | 5.996 |
| GraphGPS + endpoint PE only | 1.610 | 3.826 | 2.761 | 6.008 |
| GraphGPS + RWSE only | 1.599 | 3.610 | 2.589 | 5.702 |
| Flat MLP | 0.967 | 2.568 | 2.773 | 5.903 |
| GINE, 5 layers | 1.341 | 3.148 | 1.950 | 4.594 |
| ResGated + global mean | 1.550 | 3.587 | 2.295 | 5.104 |
| GDT | 1.539 | 3.800 | 1.522 | 3.709 |
| Hom-MPNN | 1.473 | 3.411 | 2.210 | 4.957 |

The full high-load set includes all 23,710 feasible scenarios. The detailed JSON also contains the sensitivity scores excluding the same 11 scenarios as the V2 MAE report.

Training jobs 2344779, 2349423, 2349593.
