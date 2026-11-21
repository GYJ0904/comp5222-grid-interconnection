# Experiment guide

## What is being predicted?

Each scenario specifies a background operating point, two candidate attachment buses, the proposed line parameters, and the added load. Dual adds a new bus and two connections. Split-Load keeps the original graph and allocates the same load to the two endpoints in proportion to each proposed line's DC susceptance, `1 / (x × tap)`.

The target is the vector of nodal prices in Dual minus those in Split-Load. The models predict prices for the existing buses. Evaluation of that target uses scenarios with feasible DC-OPF solutions under both connections.

## What information is available at prediction time?

The model sees the original graph and operating state, candidate endpoints, line parameters, and demand. Flow-informed variants add the estimated difference between Dual and Split-Load flows and each alternative's thermal headroom. These estimates use a common generation-participation rule and the preconnection state. The solved nodal prices under Dual and Split-Load enter the target only.

## How are comparisons controlled?

Five folds hold out entire unordered endpoint pairs. Every background, demand, and line-design variant for one pair stays together. The three-seed GraphGPS experiment compares correct wiring, fixed rewiring, and No New-Edge Messages. All three retain the same flow features and true endpoint descriptors. No New-Edge Messages keeps local messages on the pre-existing grid and retains global attention. The matched GINE comparison uses correct wiring and the same inputs, with global attention disabled.

## Results to read first

The high-load IEEE 118-bus evaluation includes 23,710 paired-feasible held-out scenarios and 360 endpoint pairs. The values below are MAE differences in USD/MWh, weighted equally by endpoint pair.

| Comparison | Result |
|---|---|
| Flow features added to GraphGPS | MAE fell by 1.34, with a 95% interval of [0.85, 1.86]. 234 of 360 pairs improved. |
| Flow-informed GraphGPS versus Flat MLP with the same features | MAE was 0.70 lower, with a 95% interval of [0.21, 1.13]. |
| Three-seed matched ablation | Average MAE was 20.931 with correct wiring, 21.034 with fixed rewiring, and 20.966 with new-edge messages disabled. Both improvement intervals against the graph controls crossed zero. |
| Three-seed global attention ablation | Average MAE fell from 22.728 with GINE to 20.931 with GraphGPS. The reduction was 1.797, with a 95% interval of [1.394, 2.211]. GraphGPS improved 257 of 360 pairs and had lower MAE at all three seeds. |

Preconnection flow features and global attention both improved high-load prediction. In the matched multi-seed ablation, the additional benefit of new-edge message passing remains uncertain. In the typical operating profile, adding global attention reduced average MAE by 0.016, with gains varying by seed.

## Diagnostic: error versus hop distance

To test whether price effects travel across the grid, each existing bus is binned by its hop distance to the nearer endpoint of its scenario's pair on the pre-connection grid. Each bin averages the absolute true path effect and each model's absolute error over scenarios and buses, with 95% intervals from a paired bootstrap over endpoint pairs. The GINE-minus-GraphGPS gain per bin shows where local message passing loses ground to global attention.

Run it after the archived runs exist:

```sh
python datacenter_interconnection/evaluation/report_hop_distance.py \
  --reference results/path_flow/predictions --data results/base/ieee118/data.npz \
  --runs results/edge_seeds --runs results/gine_attention \
  --audit results/base/ieee118/data.audit.json --out results/hop_distance --gains
```

It reads the multi-seed GraphGPS ablations from `results/edge_seeds`, the multi-seed GINE run from `results/gine_attention`, and the Flat MLP from the reference folds. The output folder receives `report.md`, `hop_distance.csv`, and one figure per operating profile.

## Archived experiment reports

- [Original IEEE 14-bus and 118-bus price-change experiments](experiment-results/main/report.md)
- [Direct prediction of the IEEE 118-bus path effect](experiment-results/path_delta_118/report.md)
- [Flow-informed GraphGPS and matched input controls](experiment-results/path_flow_118/report.md)
- [Three-seed new-edge message ablations](experiment-results/edge_seeds_118/report.md)
- [Three-seed GINE versus GraphGPS](experiment-results/gine_attention_118/report.md)
