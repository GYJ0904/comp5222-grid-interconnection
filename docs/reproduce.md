# Reproduce the experiments

Use Python 3.11 or later. For the full sequence, use a CUDA-enabled PyTorch installation and run each stage from the repository root. Give each run its own output folder.

```sh
python -m venv .venv
```

Activate the environment before installing dependencies, or use the environment's Python executable in each command.

```sh
python -m pip install -r requirements.txt
```

## 1. Generate DC-OPF labels and fit the original models

```sh
python datacenter_interconnection/workflows/run_main.py --out results/base --device cuda:0 --training-slots 1
```

Outputs include `results/base/ieee118/data.npz`, its feasibility audit, and the five fold definitions under `results/base/ieee118/predictions/`.

## 2. Predict the path effect, then add flow features

```sh
python datacenter_interconnection/workflows/run_delta.py --source results/base/ieee118 --out results/path_delta
python datacenter_interconnection/workflows/run_delta.py --source results/base/ieee118 --flow-reference results/path_delta/predictions --out results/path_flow
```

The first run predicts Dual minus Split-Load. The second generates preconnection flow features and compares the learned models on the saved folds. These two workflows start all five folds on the GPU. Their reports and plots are saved in the respective `summary/` folders.

## 3. Run the multi-seed controls

```sh
python datacenter_interconnection/workflows/run_edge_seeds.py --source results/base/ieee118 --flow-run results/path_flow --out results/edge_seeds --training-slots 1
```

The script trains each configuration with seeds 13, 42, and 2026. It saves scores and paired improvements in `results/edge_seeds/summary/`.

## 4. Compare GINE and GraphGPS

```sh
python datacenter_interconnection/workflows/run_edge_seeds.py --source results/base/ieee118 --flow-run results/path_flow --graphgps-run results/edge_seeds --out results/gine_attention --training-slots 1
```

This trains GINE on the same five folds for seeds 13, 42, and 2026 and compares its held-out predictions with the archived GraphGPS predictions. The report and per-seed API metrics are saved in `results/gine_attention/summary/`.

The [Windows launchers](../scripts/windows/) use the same default directory layout. They use the active environment's `python` command or the executable specified in `PYTHON_EXE`.

## 5. Compare model depth and graph baselines

Use the frozen folds, preconnection flow features, 40-epoch cap, validation early stopping, and seeds 13, 42 and 2026. The [GINE depth experiment](experiment-results/gine_depth_118/README.md) gives the training command. For three-layer GINE and GraphGPS use `--models gine gps --layers 3 --hidden 64`. For the two ResGated models use `--models resgated resgated_mean --layers 3 --hidden 68`. Use `--models gdt --layers 3 --hidden 64` for GDT and `--models hom_mpnn --layers 5 --hidden 60` for Hom-MPNN. Give each model family its own output directory for every seed.

`hpc4/collect-baselines.py` checks the five fold identities and aggregates the HPC4 predictions. `build-comparison.py` compares the resulting packet with the teammate archive and renders the Markdown and JSON reports. With completed same-environment three-layer controls, pass their output folder as `--depth-controls` to the collector and pass `--matched-three-layer` to the report builder. Use `--help` on each script for the directory arguments.
