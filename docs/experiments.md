# Experiment guide

## What is being predicted?

Each scenario specifies a background operating point, two candidate attachment buses, the proposed line parameters, and the added load. Dual adds a new bus and two connections. Split-Load keeps the original graph and allocates the same load to the two endpoints in proportion to each proposed line's DC susceptance, `1 / (x × tap)`.

The target is the vector of nodal prices in Dual minus those in Split-Load. The models predict prices for the existing buses. Evaluation of that target uses scenarios with feasible DC-OPF solutions under both connections.

## What information is available at prediction time?

The model sees the original graph and operating state, candidate endpoints, line parameters, and demand. Flow-informed variants add the estimated difference between Dual and Split-Load flows and each alternative's thermal headroom. These estimates use a common generation-participation rule and the preconnection state. The solved nodal prices under Dual and Split-Load enter the target only.

## How are comparisons controlled?

Five folds hold out entire unordered endpoint pairs. Every background, demand, and line-design variant for one pair stays together. The three-seed GraphGPS experiment compares correct wiring, fixed rewiring, and No New-Edge Messages. All three retain the same flow features and true endpoint descriptors. No New-Edge Messages keeps local messages on the pre-existing grid and retains global attention.

## Results to read first

The high-load IEEE 118-bus evaluation includes 23,710 paired-feasible held-out scenarios and 360 endpoint pairs. The values below are MAE differences in USD/MWh, weighted equally by endpoint pair.

| Comparison | Result |
|---|---|
| Flow features added to GraphGPS | MAE fell by 1.34, with a 95% interval of [0.85, 1.86]. 234 of 360 pairs improved. |
| Flow-informed GraphGPS versus Flat MLP with the same features | MAE was 0.70 lower, with a 95% interval of [0.21, 1.13]. |
| Three-seed matched ablation | Average MAE was 20.931 with correct wiring, 21.034 with fixed rewiring, and 20.966 with new-edge messages disabled. Both improvement intervals against the graph controls crossed zero. |

The improvement from preconnection flow features is the main result. In the matched multi-seed ablation, the additional benefit of new-edge message passing remains uncertain.
