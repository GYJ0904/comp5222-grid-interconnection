# COMP5222 · Grid Interconnection

Predict the additional nodal electricity-price effect of connecting a data center to two existing buses. The target is the DC-OPF price under dual connection minus the price when the same load is split between those buses on the original grid.

The repository includes the experiment drivers, DC-OPF label generator, preconnection flow features, model variants, reporting and plotting code, and the bundled IEEE 14-bus and 118-bus PGLib test cases.

## Getting started

Use Python 3.11 or later. The full experiment sequence uses CUDA for GPU training.

```sh
python -m venv .venv
```

Activate the environment before running the commands below, or use the environment's Python executable directly.

```sh
python -m pip install -r requirements.txt
```

```sh
python datacenter_interconnection/run_main.py --out results/base --device cuda:0 --training-slots 1
python datacenter_interconnection/run_delta.py --source results/base/ieee118 --out results/path_delta
python datacenter_interconnection/run_delta.py --source results/base/ieee118 --flow-reference results/path_delta/predictions --out results/path_flow
python datacenter_interconnection/run_edge_seeds.py --source results/base/ieee118 --flow-run results/path_flow --out results/edge_seeds --training-slots 1
python datacenter_interconnection/run_edge_seeds.py --source results/base/ieee118 --flow-run results/path_flow --graphgps-run results/edge_seeds --out results/gine_attention --training-slots 1
```

The first command generates the data and trains the original price-change models. The following stages reuse those scenario data and saved folds. Run summaries and model outputs are written under `results/`. The Windows launchers in `datacenter_interconnection/` follow the original staged directory layout. Set `PYTHON_EXE` to the environment's Python executable if needed.

The bundled cases come from [PGLib-OPF v23.07](https://github.com/power-grid-lib/pglib-opf/tree/v23.07). Their license is included alongside the case files.
