# Code map

Follow one scenario from label generation to evaluation.

| Stage | Source | What to look for |
|---|---|---|
| Labels | [`data.py`](../datacenter_interconnection/data.py) | `Dispatch` implements DC-OPF. `evaluate_pair` applies Dual and Split-Load to the same baseline. |
| Physics inputs | [`flow_features.py`](../datacenter_interconnection/flow_features.py) | `profile_features` estimates the flow difference and thermal headroom on the existing lines, using a common generation-participation rule. |
| Model | [`models.py`](../datacenter_interconnection/models.py) | `Dataset` builds model inputs and targets. `GraphModel` defines where local messages travel and how they combine with attention. `run_fold` trains and evaluates a held-out pair fold. |
| Experiment orchestration | [`workflows/`](../datacenter_interconnection/workflows/) | `run_main.py` generates cases and runs the baseline. `run_delta.py` trains on the path-effect target, with an option to add flow features. `run_edge_seeds.py` runs matched multi-seed comparisons. |
| Tables and figures | [`evaluation/`](../datacenter_interconnection/evaluation/) | `report_flow.py` produces the edge-pair improvement figure. `report_edge_seeds.py` compares correct, rewired, and disabled new-edge messages. `plot_delta.py` plots the nodal truth and prediction maps. `report_hop_distance.py` bins the true effect and each model's error by hop distance from the endpoints. `report.py` contains the shared metrics helpers. |

For a course presentation, start with `evaluate_pair`, read `profile_features`, then compare the three message configurations in `GraphModel`.
