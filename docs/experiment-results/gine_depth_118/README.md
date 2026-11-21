# IEEE 118-bus GINE depth experiment

The models predict the nodal price difference between Dual and Split-Load at the 118 original buses. Values below are in USD/MWh. Each of the 360 endpoint pairs receives equal weight, after averaging errors over training seeds 13, 42 and 2026.

| Model | Parameters | Normal MAE | High-load MAE | Training system |
|---|---:|---:|---:|---|
| GINE, 3 layers | 81,156 | 1.038052 | 22.728376 | Teammate archive |
| GINE, 5 layers | 131,462 | 1.038083 | 22.699221 | HPC4 |
| GINE, 8 layers | 206,921 | 1.063408 | 22.725436 | HPC4 |
| GraphGPS, 3 layers | 131,460 | 1.021742 | 20.931384 | Teammate archive |

Five-layer GINE matches the GraphGPS parameter budget within two parameters. Eight-layer GINE tests additional depth and capacity. On the high-load profile, GraphGPS reduces MAE relative to five-layer GINE by 1.767836. The archived 95% paired interval is [1.302, 2.228]. The interval resamples endpoint pairs after averaging errors across training seeds and is conditional on the sampled operating backgrounds.

## Data verification

The HPC4 data were reconstructed from the teammate's generation procedure. The two `data.npz` files have different file hashes. Full array hashes match for topology, line parameters, node inputs, operating backgrounds, endpoint pairs, added demand, Dual labels and Split-Load labels. Three solver-status arrays differ. The complete flow-feature array matches exactly.

The archived audit aligned all five train, validation and test group lists and all 75,550 retained scenarios. There are 51,840 normal and 23,710 high-load scenarios. The 8,914,900 distinct held-out node labels match exactly. The 2026-11-21 local verification additionally checks identities and labels for all 60 model-fold outputs from four models, three seeds and five folds. All checks pass. Since the five test folds cover every eligible scenario, the common eligible rows and common group lists also imply common training and validation row membership.

`manifest.json` fingerprints the teammate arrays. `paired_report.json` records the comparison with the reconstructed HPC4 arrays. `verification.json` records the fresh alignment, checksums of all prediction files, fold training metadata and recalculated metrics. `gine-depth-comparison.json` contains the original depth comparison and paired uncertainty estimates.

## Training provenance

- Base project commit is `002ed54bb5c24af9e115a8b9920fef530a1f41a1`.
- Commit `8b5fef8640b168e7941c00c8aecddf8a9d496207` records the configurable-depth training code. This commit was created after the experiment. Its training-file hash exactly matches the retrieved HPC4 file.
- Training-file SHA-256 is `c10c44dedeb1f2adb5feb5a1d18937f5b82e114daf673f0fb56b51347b5a7c01`.
- Five-layer job `2340011` ran on 2026-11-20. Eight-layer job `2340012` ran on the same date. Each completed 15 fits.
- The logged GPU was NVIDIA GeForce RTX 4090 D. The logged framework was PyTorch 2.3.0+cu121 with CUDA 12.1.
- Both runs used hidden width 64, batch size 128, a 40-epoch limit, validation early stopping with patience 10, AdamW at 0.001, weight decay 0.0001 and SmoothL1 loss. Precision was automatic, with bfloat16 recorded in every fold.
- Both used the path-effect target, real new-line inputs and the frozen five endpoint folds. The effective training seed is the requested seed plus 9973 times the zero-based fold index.

## Scope of the evidence

The archived comparison supports an accuracy comparison on the same data. The GraphGPS and three-layer GINE predictions come from a different training environment. A common-environment rerun of these two models would strengthen the final comparison and enable consistent runtime measurements. Keep these archived results with their original provenance.

The evaluation covers unseen endpoint pairs within the sampled operating backgrounds on this fixed grid. Claims about new operating backgrounds or different grids require additional splits. All retained cases, including the extreme high-load labels, contribute to the main result. The original report also includes a sensitivity calculation excluding the complete bus-12/35 endpoint pair. That calculation differs from excluding only the 11 most extreme scenarios.

## Recompute the metrics

`scenario_errors.npz` contains scenario IDs, endpoint groups, background IDs, profiles, zero-prediction MAE, and per-scenario errors for all four models. Each model array has shape `(3, 2, 75550)`. Axis 0 follows seeds 13, 42, 2026. Axis 1 contains MAE and spatially centered MAE. Arrays store float64 errors. These errors support paired comparisons, medians, P95 and tail sensitivity calculations. Node-level case visualization uses the raw predictions retained in the local results directory and on HPC4.

To regenerate this archive using the raw depth outputs and teammate archive, run from the repository root.

```sh
python scripts/archive_gine_depth.py \
  --depth-results results/hpc4-gine-depth-20261120 \
  --teammate-results /path/to/COMP5222_results_and_GINE_inputs/results \
  --out docs/experiment-results/gine_depth_118
```

The generator checks every model's row identities, labels, input flag, seed and frozen groups before computing errors. It also verifies the teammate input arrays against the original audit manifest.

## Repeat training with the teammate's files

Set `GRID_TEAM_RESULTS` to the extracted archive's `results` directory. For each depth in 5 and 8, repeat the command below for seeds 13, 42 and 2026. The example trains five layers with seed 13. The `--layers` argument controls graph depth. The `--epochs` argument controls the training limit.

```sh
python datacenter_interconnection/models.py \
  --data "$GRID_TEAM_RESULTS/base/ieee118/data.npz" \
  --flow-features "$GRID_TEAM_RESULTS/path_flow/flow_features.npz" \
  --reference-folds "$GRID_TEAM_RESULTS/path_flow/predictions" \
  --out results/gine_depth_repeat/layers_5/seed_13 \
  --target path --device cuda:0 --models gine --retain-new-line-inputs \
  --layers 5 --hidden 64 --folds 5 --epochs 40 --patience 10 \
  --batch-size 128 --threads 4 --learning-rate 0.001 \
  --precision auto --seed 13 --rewire-seed 13
```

For the common-environment control, use `--models gine gps --layers 3`, a new output directory and each of the same three seeds. This gives 30 fits in total. Select checkpoints by validation error and evaluate the frozen test folds after training.
