# Reproduce the experiments

Use Python 3.10 or later. For the full sequence, use a CUDA-enabled PyTorch installation and run each stage from the repository root. Give each run its own output folder.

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

Use the frozen folds, preconnection flow features, 40-epoch cap, validation early stopping, and seeds 13, 42 and 2026. The [GINE depth experiment](experiment-results/gine_depth_118/README.md) gives the training command. For three-layer GINE and GraphGPS use `--models gine gps --layers 3 --hidden 64`. For the two ResGated models use `--models resgated resgated_mean --layers 3 --hidden 68`. Use `--models gdt --layers 3 --hidden 64` for GDT and `--models hom_mpnn --layers 5 --hidden 60` for Hom-MPNN. For Flat MLP use `--models mlp --hidden 64` with the same input files, frozen folds and training settings as the three-layer controls. Job `2343720` used the same training file as `2343611`, archived at `8b5fef8:datacenter_interconnection/models.py`. Give each model family its own output directory for every seed.

`hpc4/collect-baselines.py` checks the five fold identities and aggregates the HPC4 predictions. `build-comparison.py` compares the resulting packet with the teammate archive and renders the Markdown and JSON reports. With completed same-environment three-layer controls, pass their output folder as `--depth-controls` to the collector and pass `--matched-three-layer` to the report builder. Pass the Flat MLP output root to the collector with `--flat-mlp`. Use `--help` on each script for the directory arguments.

## 6. Reproduce the IEEE 118-bus V2 protocol

Use the standalone Python command in the [V2 experiment design](experiment-design-v2.md#7-running-the-experiments). For the published results, use the archived `data.npz` and `flow_features.npz` identified by `file_hashes` in the [V2 JSON report](experiment-results/v2-118-bus.json). The two archives are stored separately from the source repository. Use [the checked-in V2 folds](../configs/v2/folds/) as `--reference-folds`. The team's earlier input bundle contains equivalent evaluation rows, but its archive hashes differ.

The 12 original configurations use the trainer at commit `c5d818a`. The joint PE/RWSE run uses the trainer at `47a89a7`, and the single-encoding controls use `f0b17a9`. Train each configuration on the five fixed folds with seeds 13, 42 and 2026, using `--loss l1 --train-label-cap 10000`. For the estimated-flow ablation, keep the feature file and add `--mask-estimated-flow`. The input check verifies that exactly the three estimated channels are masked.

For the original HPC4 layout, prepare an absolute `DATA_DIR` containing `data.npz`, `flow_features.npz` and the five checked-in fold files under `folds/`. Set `SLURM_ACCOUNT` to your allocation. The archived launchers use the original GPU type and Python environment. The Python command linked above can run on other systems.

```sh
project_dir=$PWD
run_dir=$(mktemp -d "/scratch/$USER/grid-v2.XXXXXXXX")
cp -R datacenter_interconnection hpc4 build-comparison.py "$run_dir/"
git show c5d818a:datacenter_interconnection/models.py > "$run_dir/datacenter_interconnection/models.py"
git rev-parse c5d818a > "$run_dir/base-commit.txt"
mkdir "$run_dir/logs"
train_id=$(sbatch --parsable --account="$SLURM_ACCOUNT" --partition=gpu-rtx4090d \
  --array=0-2 --gres=gpu:1 --cpus-per-task=4 --mem=16G --time=03:00:00 \
  --output="$run_dir/logs/train-%A_%a.log" \
  "$project_dir/hpc4/train-v2.sbatch" "$run_dir" "$DATA_DIR")
printf '%s\n' "${train_id%%;*}" > "$run_dir/train-job.txt"
sbatch --account="$SLURM_ACCOUNT" --partition=amd --dependency="afterok:${train_id%%;*}" \
  --cpus-per-task=1 --mem=6G --time=00:20:00 --output="$run_dir/logs/report-%j.log" \
  "$project_dir/hpc4/report-v2.sbatch" "$run_dir" "$DATA_DIR"
```

The report checks filter records, model settings and held-out row hashes before computing the scores. The primary metrics include all 75,550 test scenarios. A secondary high-load analysis rescores the same predictions after excluding the 11 previously identified extreme scenarios. The completed comparison includes [the summary](experiment-results/v2-118-bus.md) and [per-fold metadata and scores](experiment-results/v2-118-bus.json).

## 7. Reproduce the V2 follow-ups

| Analysis | Source and inputs |
|---|---|
| Joint and single PE/RWSE | Use the options in the [V2 experiment design](experiment-design-v2.md#7-running-the-experiments). The [joint scorer](../hpc4/report-pe-se.py) and [single-encoding scorer](../hpc4/report-encoding-controls.py) validate the archived training configuration and all held-out rows. |
| Estimated flow and rewiring | Train `rewired_gps` with `--mask-estimated-flow` under the original V2 protocol. The [scorer](../hpc4/report-flow-rewiring.py) takes the new run, original V2 run and data directory. Pass the published V2 JSON via `--archive`. [Results](experiment-results/v2-118-bus.md#does-estimated-flow-reduce-the-penalty-from-rewiring) |
| Affected-bus metrics | Use [Top-k overlap](../hpc4/report-v2-topk.py) and [Top-k bus MAE](../hpc4/report-v2-top-error.py) with the original V2 and joint-encoding run directories and the published V2 JSON via `--archive`. Pass the single-encoding run with `--controls`. Use `--help` for paths and output options. |
| Inference latency | Use the [benchmark source](../scripts/latency/) with the archived inputs, the PE-only seed-13 checkpoint and its fold-0 prediction file. [Single-core and eight-core results](experiment-results/v2-118-bus-latency.md) |

Whole-grid reports and fold hashes are included in Git. Recomputing metrics from trained runs uses the corresponding per-fold predictions, and rerunning the timing benchmark also uses the saved checkpoint. Archive those payloads separately if retaining the original runs.
