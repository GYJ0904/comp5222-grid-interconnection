# COMP5222 · Grid Interconnection

**Question.** How does adding a new transmission path for a data center change prices across the power grid?

We compare two DC optimal power flow (DC-OPF) scenarios with identical demand and endpoints. **Dual connection** adds the data center as a new bus with two lines. **Split-Load** puts the same demand at the two existing buses, weighted by the inverse tap-adjusted reactance of the proposed lines. The nodal target is the price in Dual minus the price in Split-Load, in USD/MWh. The model predicts this difference for endpoint pairs held out during training.

## Read in this order

1. [Experiment guide](docs/experiments.md) explains the target, inputs, splits, and main results.
2. [Code map](docs/code-map.md) points to the implementation behind each part of the experiment.
3. [Reproduction guide](docs/reproduce.md) lists setup, commands, and outputs in order.

## Repository layout

| Path | Contents |
|---|---|
| [`datacenter_interconnection/`](datacenter_interconnection/) | Label generation, flow features, and model training |
| [`datacenter_interconnection/workflows/`](datacenter_interconnection/workflows/) | Experiment entry points |
| [`datacenter_interconnection/evaluation/`](datacenter_interconnection/evaluation/) | Metrics, paired comparisons, and plots |
| [`datacenter_interconnection/cases/`](datacenter_interconnection/cases/) | IEEE 14-bus and 118-bus PGLib cases and license |
| [`configs/v2/folds/`](configs/v2/folds/) | Frozen endpoint-pair splits for the 118-bus V2 experiments |
| [`hpc4/`](hpc4/) | Archived training launchers and experiment scoring scripts |
| [`scripts/latency/`](scripts/latency/) | GraphGPS and DC-OPF timing benchmark |
| [`scripts/windows/`](scripts/windows/) | Windows launchers for the same workflows |

The case files come from [PGLib-OPF v23.07](https://github.com/power-grid-lib/pglib-opf/tree/v23.07).

The [GINE depth experiment](docs/experiment-results/gine_depth_118/README.md) records the 5-layer and 8-layer results, input verification, and reproduction commands.

The V2 results cover whole-grid errors, affected-bus ranking and errors, and inference time. [Whole-grid MAE](docs/experiment-results/v2-118-bus.md) · [Top-k overlap](docs/experiment-results/v2-118-bus-topk.md) · [Top-k bus errors](docs/experiment-results/v2-118-bus-top-error.md) · [Timing benchmark](docs/experiment-results/v2-118-bus-latency.md)

The [earlier 118-bus model comparison](docs/experiment-results/118-bus-model-comparison.md) records the baseline results under the original training protocol.

The [GraphGPS shared-query control](docs/experiment-results/shared-query-118.md) compares per-node queries with a single learned global summary.
