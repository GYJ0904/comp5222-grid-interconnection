# COMP5222 Experiment Design — IEEE 118-Bus Interconnection

2026-11-21 · [中文版](experiment-design-v1.zh.md)

## 1. Prediction task and data splits

Given the preconnection grid state, the planned data center demand, two candidate connection buses, and the proposed line parameters, predict the signed difference in locational marginal price (LMP) at each of the 118 original buses, in USD/MWh.

**Target = LMP under Dual − LMP under Split-Load**

Dual adds a data center bus and two lines. Split-Load keeps the original grid and allocates the same added demand to the two endpoints in proportion to the proposed lines' DC susceptances. Solve DC optimal power flow (DC-OPF) under both configurations for the same operating background, endpoint pair, line design, and added demand. The postconnection solves determine feasibility and supply the target prices. Under the linear DC flow equations, eliminating the new bus gives the same endpoint demand allocation plus an equivalent path between the endpoints. Split-Load therefore provides a reference with the same added demand on the original topology. [Flow calculation](../datacenter_interconnection/flow_features.py)

| Item | Protocol |
|---|---|
| Data and features | Use the paired `results/base/ieee118/data.npz` and `results/path_flow/flow_features.npz` files from `COMP5222_results_and_GINE_inputs`. |
| Eligible cases | Both solves succeed and all 118 target values are finite. This yields 75,550 scenarios. |
| Operating profiles | Train jointly on the normal and Active Power Increase (API) profiles of the same 118-bus grid. Score them separately on 51,840 normal and 23,710 high-load scenarios. |
| Grouping | Keep all backgrounds, line designs, and load levels for an unordered endpoint pair in the same split. There are 360 groups. |
| Frozen five-fold split | Use `results/path_flow/predictions/fold_0.json` through `fold_4.json`. Each fold has 245 training, 43 validation, and 72 test pairs. Each pair is held out once, and all training seeds use the same folds. |
| Evaluation scope | Unseen endpoint pairs in sampled operating backgrounds on this grid. Generalization to new backgrounds or grids requires dedicated holdouts. |

Use the data and feature files together. The `data_sha256` stored in the feature file must match the data file. Reuse the saved fold definitions. [Frozen array and split manifest](experiment-results/gine_depth_118/manifest.json)

## 2. Shared model inputs

- Bus inputs include the preconnection bus state, load, and LMP, with indicators for the new bus and the two actual endpoints. Line inputs include the existing line parameters and preconnection flows, as well as the proposed new line parameters.
- Each existing line gets three preconnection estimates derived from the candidate design. These are the flow difference between Dual and Split-Load, and the thermal headroom under each configuration. The corresponding fields for the two new lines are zero.
- The graph models encode 119 buses and predict at the 118 original buses. `--retain-new-line-inputs` gives the actual endpoints their respective new line descriptors. GDT also uses shortest-path distances on the candidate graph.
- Flat MLP flattens the bus and line arrays in a fixed order and predicts all 118 values through fully connected layers. The A/B indicators correspond to the two new line rows. The MLP receives the same candidate design information through these arrays. [Training and model inputs](../datacenter_interconnection/models.py)

## 3. Model comparison

**RQ1. Under a common input and training protocol, which configuration predicts price differences most accurately for unseen endpoint pairs?**

Each learned configuration uses five folds and three training seeds, for 15 fits. The two MAE columns weight endpoint pairs equally. The high-load median and 95th percentile (P95) summarize the distribution of scenario errors. Lower values are better. All errors are in USD/MWh.

| Method | Configuration or purpose | Parameters | Normal MAE | High-load MAE | High-load median | High-load P95 |
|---|---|---:|---:|---:|---:|---:|
| Zero | Predicts zero price difference | 0 | 0.888 | 23.585 | 7.339 | 51.800 |
| Flat MLP | Flattens the shared bus and line features, hidden layers of width 128 | 440,310 | 1.366 | 21.694 | 8.265 | 35.334 |
| GINE, 3 layers | Width 64, matches the GraphGPS local depth | 81,156 | 1.046 | 22.997 | 7.747 | 43.415 |
| GINE, 5 layers | Width 64, matches the GraphGPS parameter count within two parameters | 131,462 | 1.038 | 22.699 | 7.896 | 42.256 |
| GINE, 8 layers | Width 64, tests greater local depth and capacity | 206,921 | 1.063 | 22.725 | 7.760 | 41.958 |
| Local ResGated | 3 layers, width 68, gated message passing along lines | 133,621 | 1.034 | 22.251 | 7.991 | 38.584 |
| ResGated + global mean | Same local model, broadcasts the graph mean at each layer | 133,621 | 1.072 | 21.968 | 7.251 | 41.938 |
| GDT (adapted) | 3 layers, width 64, attention biased by line features and graph distance | 131,209 | 1.017 | 21.795 | 7.308 | 38.750 |
| Hom-MPNN (adapted) | 5 layers, width 60, updates line embeddings before aggregating at buses | 132,301 | 1.163 | 21.895 | 8.092 | 36.170 |
| GraphGPS | 3 layers, width 64, with parallel GINE and four-head global attention in each layer | 131,460 | 0.993 | 20.967 | 7.784 | 32.886 |

GraphGPS has the lowest high-load pair-weighted MAE and scenario P95. Zero has the lowest normal-profile MAE, and ResGated + global mean has the lowest high-load scenario median. Compared with Flat MLP, GraphGPS reduces high-load pair-weighted MAE by 0.726 USD/MWh, with a 95% paired interval of [0.350, 1.094]. [Full model comparison](experiment-results/118-bus-model-comparison.md) · [Per-seed scores and paired intervals](experiment-results/118-bus-model-comparison.json)

The core comparison uses Zero to measure the cost of ignoring the price difference and Flat MLP to test the value of the GraphGPS architecture given the same physical inputs. GINE-3 controls for local depth and GINE-5 for parameter count. GINE-8, ResGated, GDT and Hom-MPNN broaden the comparison at the stated training budget. The adapted GDT uses distance and line features from the candidate graph to bias attention. The adapted Hom-MPNN updates lines and buses using the shared inputs and predicts the same 118 price differences. [Model implementations](../datacenter_interconnection/models.py)

## 4. Ablations

**RQ2. Which model inputs and propagation mechanisms contribute to predictive accuracy?**

| Comparison | Controlled setup | Available evidence |
|---|---|---|
| Local depth and global attention | Compare GraphGPS with GINE at 3, 5, and 8 layers. All use width 64. The 3-layer control matches local depth. The 5-layer control matches parameter count. | On high load, GraphGPS reduces MAE by 2.030 [1.521, 2.515] versus GINE-3 and by 1.732 [1.230, 2.214] versus GINE-5. Brackets show 95% paired intervals. [Model comparison](experiment-results/118-bus-model-comparison.md) |
| Global mean in ResGated | Keep local layers, width, and parameter count fixed. After each local update, the enhanced variant broadcasts the mean of the 119 bus representations. | High-load MAE decreases by 0.283 [−0.041, 0.611]. This interval crosses zero. Comparing this variant to GraphGPS changes both the local operator and the global aggregation mechanism. [Model comparison](experiment-results/118-bus-model-comparison.md) |
| Local messages on the two new lines | Compare correct endpoints, fixed rewiring to other buses (rewiring seed 13), and disabling messages in both directions on the two new lines. Keep actual endpoint inputs, new line descriptors, flow features, existing line messages, global attention, and physical labels fixed. | In the archived three-seed ablation, correct wiring gives a high-load MAE of 20.931. It improves on rewiring by 0.103 [−0.098, 0.323] and on disabling by 0.034 [−0.158, 0.238]. Both intervals cross zero. The extra predictive value of local messages on the two new lines remains uncertain. [New line message ablation](experiment-results/edge_seeds_118/report.md) |
| Estimated flow features | Compare the early GraphGPS runs with and without the three estimated flow features. Both retain the existing lines' preconnection flows. | At seed 13, high-load MAE decreases from 22.375 to 21.035. [Early flow feature comparison](experiment-results/path_flow_118/report.md) |

The completed runs support the model comparison in Section 3. Further training depends on the claim the team wants to test.

| Additional claim | Experiment needed to assess it |
|---|---|
| Estimated flow features consistently improve GraphGPS | First priority if presenting the feature design as a main contribution. Omit only the three estimates from the main configuration. Keep preconnection flows and compare against the saved full model on five folds and three seeds (15 additional fits). |
| Attention improves on a simple global mean for GINE | If this is a report claim, replace the attention branch with a mean broadcast at the same fusion point. Keep local depth, encoders, normalization, residuals, feed-forward blocks and readout fixed. Report the parameter change and compare across 15 fits. |
| The attention-versus-mean result extends to another local operator | A further extension would compare attention and mean at the same fusion point within three-layer ResGated. |

## 5. Training and evaluation

| Item | Protocol |
|---|---|
| Target and seeds | Use `--target path` and base seeds 13, 42, and 2026. The effective seed for a fold is the base seed plus 9973 times the zero-based fold index. |
| Optimization | AdamW with learning rate 0.001 and weight decay 0.0001. Use Smooth L1 loss with beta 1 on standardized targets and clip the gradient norm at 5. |
| Training budget | Batch size 128, at most 40 epochs, and early stopping after 10 epochs without validation improvement. The main runs used bfloat16. `--precision auto` selects precision by device capability. Record the actual precision for each run. |
| Normalization and checkpoint selection | Fit normalization on the training fold only. Choose the checkpoint with lowest validation MAE in original units, averaging buses and scenarios across both operating profiles. |
| Test outputs | Export predictions in original units from the selected checkpoint. Save fold groups, input hashes, code revision, model settings, seeds, actual epochs, best epoch, logs, and software and device versions. |

**Primary metric.** Average absolute error across the 118 buses within each scenario. Average over eligible scenarios within each endpoint pair, then give all 360 pairs equal weight. Report a score for each seed and the mean of those scores, separately by operating profile. Validation gives each scenario equal weight. Test reporting gives each pair equal weight because feasible scenario counts vary with the pair, especially under high load.

**Paired intervals and supplementary metrics.** Align outputs by fold, scenario, bus, and training seed. Define improvement as reference MAE minus candidate MAE. Average the paired differences over the three seeds and bootstrap the 360 endpoint groups 10,000 times with seed 1234 for a 95% interval. These intervals are conditional on the observed backgrounds and seeds. The intervals for multiple model comparisons are exploratory and use no multiplicity adjustment. The archived early and new line ablations use their original bootstrap settings (2,000 resamples and seed 13). Also report scenario-weighted MAE, median, P95, and spatially centered MAE. Compute the scenario quantiles on the per-scenario errors averaged across seeds. For centered MAE, subtract each prediction and target vector's own within-scenario mean before scoring. [Main comparison scoring](../build-comparison.py) · [Bootstrap implementation](../datacenter_interconnection/evaluation/report.py)

**Checks before aggregation.** For every model and seed, verify train, validation, and test groups, scenario IDs, target labels, prediction shapes and finite values, effective seeds, and parameter counts. The five test folds must contain 75,550 distinct scenarios, once each. Members can use their own training environments. Record software versions and actual precision. A reference rerun on the same setup helps when an environment change could explain an observed accuracy gap. Use the same device, batch size, and precision for timing comparisons, and state whether feature computation is included.

## 6. Extreme prices and training sensitivity

**RQ3. How much do extreme scenarios affect the reported high-load errors and the paired gain over Flat MLP?**

| Experiment | Protocol |
|---|---|
| Test sensitivity | Use all eligible scenarios for the primary table. For the sensitivity check, rescore the same predictions after excluding the 11 high-load cases whose mean absolute target across the 118 buses exceeds 500 USD/MWh. The threshold was chosen after inspection. GraphGPS MAE decreases from 20.967 to 13.487, and Zero MAE from 23.585 to 16.100. The paired gain over Flat MLP is 0.726 USD/MWh on all 23,710 high-load cases and 0.729 on the remaining 23,699. The tail strongly affects the absolute error, with little change in this model gap. [Full and restricted results](experiment-results/118-bus-model-comparison.md#sensitivity-to-the-11-largest-high-load-scenarios) |
| Optional training and validation filtering | Grace's implementation can filter by the maximum absolute target across the 118 buses and switch Smooth L1 to L1. At 10,000 USD/MWh, the frozen dataset contains three cases above this cutoff (scenario IDs 3327, 12921, and 50524). All three are among the 11 high-load cases identified in the test sensitivity check. Record the threshold, seeds, and fold outputs actually used. [Training branch](https://github.com/GYJ0904/comp5222-grid-interconnection/tree/4708d095667a46425cfb667a8adeda8884abef07) |

To separate the filtering and loss effects, compare three settings on the same architecture, folds, and seeds. Evaluate each on the full frozen test set.

1. All eligible training and validation cases with Smooth L1.
2. Filtered training and validation cases with Smooth L1.
3. The same filtering with L1.

The first comparison estimates the effect of filtering and the second estimates the effect of changing the loss. If only settings 1 and 3 are available, report their combined effect. When a solver audit establishes a label error, record the scenario ID and evidence, apply the same evaluation correction across methods, and retrain folds whose training or validation data change.

## 7. Deliverables

| Experiment | Status | Deliverable |
|---|---|---|
| Main comparison | Complete for Zero and nine learned configurations | Comparison table, per-seed results, parameter counts, and paired intervals |
| GINE depth and ResGated mean | Complete in the main comparison | Paired results with the depth and parameter controls identified |
| New line message ablation | Archived for three seeds | Separate table for correct wiring, fixed rewiring, and disabled new line messages |
| Test sensitivity | Complete using saved predictions | Full-set and restricted high-load metrics with the threshold stated |
| Training filter and loss | Optional training study | If included, verify Grace’s actual settings and fold outputs, then score on the full test set. |
| Further flow and aggregation ablations | Optional designs in Section 4 | Run the comparisons needed for the claims selected for the report |

Keep predictions, scenario IDs, target labels, and training metadata for each fold. Keep checkpoints when later inference is needed. Present the main comparison, archived ablations, and filtering experiments with their respective matched controls. Existing test results informed later variants, so report those follow-ups and threshold analyses as exploratory. Use training and validation for subsequent tuning. An independent confirmation would use evaluation data set aside from method selection.

## 8. Running the experiments

Install the repository's `requirements.txt` and use a PyTorch build appropriate for the device. Under the repository root, copy these seven files from the team's existing input bundle, preserving the directory structure.

```text
results/
  base/ieee118/data.npz
  path_flow/flow_features.npz
  path_flow/predictions/fold_0.json
  path_flow/predictions/fold_1.json
  path_flow/predictions/fold_2.json
  path_flow/predictions/fold_3.json
  path_flow/predictions/fold_4.json
```

Run from the repository root. This example trains GraphGPS across all five folds for base seed 13. Use a separate output directory for each configuration and seed.

```sh
python datacenter_interconnection/models.py \
  --data results/base/ieee118/data.npz \
  --flow-features results/path_flow/flow_features.npz \
  --reference-folds results/path_flow/predictions \
  --out results/team_comparison/gps/seed_13 \
  --target path --models gps --retain-new-line-inputs \
  --layers 3 --hidden 64 --folds 5 --seed 13 --rewire-seed 13 \
  --epochs 40 --patience 10 --batch-size 128 --learning-rate 0.001 \
  --threads 4 --precision auto --device cuda:0
```

| Configuration | Model arguments |
|---|---|
| Flat MLP | `--models mlp --hidden 64` |
| GINE | `--models gine --hidden 64` with `--layers 3`, `--layers 5`, or `--layers 8` |
| Local ResGated | `--models resgated --layers 3 --hidden 68` |
| ResGated + global mean | `--models resgated_mean --layers 3 --hidden 68` |
| GDT | `--models gdt --layers 3 --hidden 64` |
| Hom-MPNN | `--models hom_mpnn --layers 5 --hidden 60` |
| GraphGPS | `--models gps --layers 3 --hidden 64` |
| New line message ablation | `--models gps rewired_gps no_new_edge_messages --layers 3 --hidden 64`, with `--retain-new-line-inputs` and fixed `--rewire-seed 13` |

The command uses POSIX shell line continuations. In PowerShell, place the command on a single line. Use `--device cpu` for a basic functionality check. The shared input files support the implemented configurations. The two proposed global aggregation variants in Section 4 require implementation before training.
