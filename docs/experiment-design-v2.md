# COMP5222 Experiment Design v2 — IEEE 118-Bus Interconnection

V2 covers 15 learned configurations (225 fits), including GraphGPS with no explicit encoding, endpoint positional encoding (PE) alone, random-walk structural encoding (RWSE) alone, and both encodings. All configurations use the same 75,550 paired-feasible test scenarios. [Completed comparison](experiment-results/v2-118-bus.md) · [Per-seed results and paired intervals](experiment-results/v2-118-bus.json)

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

Evaluate each learned configuration on the same five folds and three training seeds (15 fits per configuration), using the shared inputs and training protocol in Sections 2 and 5. Report normal- and high-load performance separately. The primary outcome is pair-average MAE in USD/MWh; lower is better. Zero is a reference and requires no training.

| Method | Configuration or purpose |
|---|---|
| Zero | Predict zero price difference at every bus. |
| Flat MLP | Flattens shared bus and line features in a fixed order; `--hidden 64` produces two hidden layers of width 128 (440,310 trainable parameters in the reported runs). |
| GINE, 3 layers | Width 64; matches GraphGPS local depth. |
| GINE, 5 layers | Width 64; approximately matches GraphGPS parameter count. |
| GINE, 8 layers | Width 64; tests greater local depth and capacity. |
| Local ResGated | 3 layers, width 68; gated message passing along lines. |
| ResGated + global mean | Same local model, with a graph-mean broadcast after each local update. |
| GDT | 3 layers, width 64; attention biased by line features and graph distance. |
| Hom-MPNN | 5 layers, width 60; updates line embeddings before aggregation at buses. |
| **GraphGPS** | V2 reference model with estimated flow features. Each of its three layers combines parallel GINE and four-head global attention at width 64. The reference model uses no explicit positional or structural encoding. |

Zero measures the cost of predicting no price difference. Flat MLP tests a non-graph model with the same available physical inputs; GINE-3 controls local depth and GINE-5 approximately controls parameter count. The other graph models broaden the comparison. Record actual parameter counts and verify the models have equivalent access to the candidate design and physical features; identical inputs do not imply identical representations or training capacity.

For Flat MLP, `--hidden 64` is the correct setting for the reported configuration: the implementation doubles this argument, giving two hidden layers of width 128. All 15 reported runs recorded 440,310 trainable parameters. Record the actual architecture and parameter count for the new runs as well.

## 4. Ablations

**RQ2. Which model inputs and propagation mechanisms contribute to predictive accuracy?**

Use the same dataset, folds, seeds, training protocol and evaluation rows as the main comparison. Reuse matching main-comparison predictions where applicable. Compare each variant with its matched control, and report per-profile MAE and paired intervals. The GINE comparisons change architecture and sometimes depth and capacity; they are not a perfectly isolated attention ablation.

| Comparison | Controlled setup | Question and interpretation |
|---|---|---|
| Local depth and global attention | Compare GraphGPS with GINE at 3, 5 and 8 layers, all width 64. GINE-3 matches GraphGPS local depth; GINE-5 approximately matches its parameter count. | How does GraphGPS compare with local-only models at different depths and capacities? This comparison alone cannot attribute a difference exclusively to attention. |
| Global mean in ResGated | Compare local ResGated with ResGated + global mean, holding the local model and other settings fixed; verify and report parameter counts. | Does a global mean broadcast help this ResGated model? It does not isolate the contribution of attention in GraphGPS. |
| Local messages on the two new lines | Compare correct endpoints, fixed rewiring to other buses (rewiring seed 13), and disabled messages in both directions on the two new lines. Keep actual endpoint inputs, new-line descriptors, flow features, existing-line messages, global attention and labels fixed. | Do those new-line messages provide extra predictive value given the other available information? A small difference does not show that topology or other graph information is irrelevant. |
| Estimated flow features | Compare GraphGPS with and without the three estimated flow features across the same five folds and three seeds. Keep preconnection flows and all other settings unchanged. | Do the estimated flow features improve the proposed model under the final training protocol? |
| Joint PE and RWSE (follow-up) | Add five node inputs to the reference GraphGPS (+320 parameters). Each original bus gets its hop distance to each endpoint on the preconnection grid. The new bus gets distance 1 to both. On the candidate Dual graph, each bus also gets its probability of returning to itself after 2, 4 and 8 steps of an unweighted random walk. | Compare both encodings together against the reference on the same folds and seeds. |
| Single-encoding controls | Retrain with one set of inputs masked to zero at a time. Both controls retain the joint model's input dimensions and 131,780 parameters. | Compare each encoding alone against the reference and the joint model on the same folds and seeds. |

### How the results are measured

- **Error:** For each scenario, calculate the mean absolute error (MAE) across the 118 buses. Lower MAE means predictions are closer to the simulated price effects.
- **Fair comparison:** Score every model on the same test scenarios, including extreme cases. Average scenario errors within each endpoint pair, then give each pair equal weight. Report normal and high load separately.
- **High-load diagnostics.** P95 is the 95th percentile across scenarios after averaging each scenario’s MAE over the three seeds. A separate sensitivity check reuses the same predictions and omits the 11 high-load scenarios whose mean absolute target across buses exceeds 500 USD/MWh. The primary score includes all 11.
- **Zero baseline:** Compare each model with predicting no price effect (δ = 0). Improvement over zero is `1 − model MAE / zero MAE`; a positive value means the model has lower error.
- **Consistency:** Use the same five endpoint-pair folds and three seeds for each learned model. Report results per seed and their average, with paired bootstrap confidence intervals over endpoint pairs for model differences.
- **Scope:** The test cases have unseen endpoint pairs on the same grid; operating backgrounds can also occur in training. Results include only cases where both simulations are feasible and targets are finite. The intervals are conditional on the observed backgrounds and seeds.

## 5. Experiment setup and training

| Item | Protocol |
|---|---|
| Target and seeds | Use `--target path` and base seeds 13, 42 and 2026. The effective seed for a fold is the base seed plus 9973 times the zero-based fold index. |
| Training and validation filter | Exclude scenarios with max absolute target across the 118 buses above 10,000 USD/MWh from training and validation only (`--train-label-cap 10000`). Record the dropped IDs and counts per fold. Do not remove any test rows from primary evaluation. |
| Normalization | Fit normalization on the retained training rows only for each fold; use the same fitted transformation for validation and test inference. |
| Optimization | AdamW with learning rate 0.001 and weight decay 0.0001. Use L1 loss on standardized targets (`--loss l1`) and clip the gradient norm at 5. |
| Training budget | Batch size 128, at most 40 epochs, and early stopping after 10 epochs without validation improvement. Use the same precision and hardware where feasible; record actual precision, hardware and software versions. |
| Checkpoint selection | Choose the checkpoint with lowest validation MAE in original units, averaging buses and retained validation scenarios across both profiles. Report per-profile validation MAE as well. Validation filtering means checkpoint selection is based on the retained, not the full, validation distribution. |
| Test outputs | Export predictions in original units. Save fold groups, scenario IDs, targets, input hashes, code revision, model settings, seeds, actual and best epochs, logs and software and device versions. |

The filter and loss are experimental training choices. Extreme simulated values are not automatically solver errors: audit the extreme scenarios before making claims about their validity. A threshold on the **difference** in LMPs is not itself a cap on individual market prices. The threshold and loss were chosen after examining earlier results, so report subsequent results on the same folds as exploratory rather than independent confirmation. Make further choices using training/validation data, and use a fresh, untouched evaluation set or nested selection for independent confirmation if feasible.


## 6. Deliverables

| Experiment | Deliverable |
|---|---|
| Main comparison | Per-profile comparison table for all methods under the shared training protocol; per-seed scores, parameter counts and paired intervals. |
| RQ2 ablations | Matched per-profile comparisons for GINE depth, ResGated global mean, new-line messages, estimated flow features and the comparisons of endpoint PE and RWSE alone and together. |
| Reproducibility | Fold definitions, scenario IDs, target labels, predictions, training metadata and exact commands; retain checkpoints if later inference is needed. Check that IDs and labels match across models, split groups do not overlap within folds, and predictions are finite. |

Existing results using another training configuration can be retained as historical or exploratory context, but should not be mixed into a matched final comparison. Clearly indicate which experiments have actually been completed and which remain planned.

## 7. Running the experiments

Install the repository's `requirements.txt` and use a PyTorch build appropriate for the device. Use a version of the training code that supports `--train-label-cap` and `--loss`. Under the repository root, copy these seven files from the team's existing input bundle, preserving the directory structure.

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
  --train-label-cap 10000 --loss l1 \
  --threads 4 --precision auto --device cuda:0
```

| Configuration | Model arguments |
|---|---|
| Flat MLP | `--models mlp --hidden 64` (two hidden layers of width 128) |
| GINE | `--models gine --hidden 64` with `--layers 3`, `--layers 5`, or `--layers 8` |
| Local ResGated | `--models resgated --layers 3 --hidden 68` |
| ResGated + global mean | `--models resgated_mean --layers 3 --hidden 68` |
| GDT | `--models gdt --layers 3 --hidden 64` |
| Hom-MPNN | `--models hom_mpnn --layers 5 --hidden 60` |
| GraphGPS | `--models gps --layers 3 --hidden 64` |
| GraphGPS + endpoint PE + RWSE | Add `--endpoint-pe-rwse` to the GraphGPS command and use a separate `--out` directory. |
| GraphGPS with one encoding | Start from the joint command and add `--mask-graph-encoding rwse` for endpoint PE only or `--mask-graph-encoding endpoint-pe` for RWSE only. Give each configuration and seed its own `--out` directory. |
| New line message ablation | `--models gps rewired_gps no_new_edge_messages --layers 3 --hidden 64`, with `--retain-new-line-inputs` and fixed `--rewire-seed 13` |

The command uses POSIX shell line continuations. In PowerShell, place the command on a single line. Use `--device cpu` for a basic functionality check. The shared input files support the listed configurations. Apply the same filter and loss flags to every learned configuration. For the flow-feature ablation, keep the same `--flow-features` file and add `--mask-estimated-flow`. This sets the three estimated input channels to zero after normalization and preserves preconnection flows and model size. Verify all flags and model variants against the actual training branch before launching.

