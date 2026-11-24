# Time to predict the 118 nodal price differences

## Batch comparison in the presentation

On the same 72 held-out proposals, GPU GraphGPS took a median of **3.25 ms** per batch, including online flow feature computation. Paired DC-OPF took **96.78 ms** with eight CPU workers and reusable candidate matrices. The ratio of the medians was **29.7×**. Both methods returned prices to the host. Medians use seven repetitions after warm-up. [Raw scores from job 2349881](v2-118-bus-latency-parallel.json)

## Single-core reference

For one new connection, the trained endpoint-PE GraphGPS returned the 118 signed Dual minus Split-Load prices to the host in a median of 2.36 ms on an RTX 4090 D. The paired, single-thread CPU DC-OPF workflow took 9.24 ms including the candidate matrix assembly, or 7.60 ms with that matrix already prepared.

| Warm method | One proposal, median (ms) | One proposal, mean (ms) | One proposal, P95 (ms) | All 72 proposals, median total (ms) |
|---|---:|---:|---:|---:|
| GraphGPS, GPU, online features | 2.36 | 2.36 | 2.39 | 3.19 |
| GraphGPS, GPU, normalized inputs already on device | 1.77 | 1.79 | 1.82 | 1.94 |
| GraphGPS, one CPU thread, online features | 2.42 | 2.42 | 2.49 | 87.36 |
| Paired DC-OPF, existing candidate matrices | 7.60 | 7.60 | 7.67 | 546.45 |
| Paired DC-OPF, build each new candidate matrix | 9.24 | 9.23 | 9.33 | 663.86 |

## Workload and interpretation

The screening exercise fixes high-load background 1 and a 30 MW data center. It uses one feasible design from each of the 72 held-out endpoint pairs of fold 0, selected with a fixed random seed independently of prices. The PE-only checkpoint is from training seed 13. Single-query measurements cover three passes over the 72 proposals in shuffled order. The batch measurement is the median of five complete passes, with both implementations warmed up and method order shuffled.

Both paths start with a known background and a fixed original grid. The online model computes candidate-specific flow changes, line margins and endpoint encodings, builds and normalizes the input, transfers it, runs inference and returns CPU-accessible prices. Base-grid transfer factors, all-pairs hop distances, background quantities and model parameters are reusable. The solver uses the project’s SciPy/HiGHS dual-simplex solver on one CPU thread, solves both designs and returns the price difference. It evaluates the 72 proposals sequentially, whereas the GPU model batches them. Training, program startup and observing or obtaining the operating background are outside the measured windows. Both methods ran on the same HPC4 node with an Intel Xeon Gold 6448Y and RTX 4090 D. GPU used BF16 autocast, CPU GraphGPS used FP32.

Against the cached-matrix solver, median speedups are 3.22× for a single query and 171.52× for the 72-proposal GPU batch. The batch comparison is specific to this serial solver implementation and hardware. In the full high-load V2 test the endpoint-PE model has a whole-grid MAE of 18.816 USD/MWh. The solver supplies the reference prices for this simulation.

## Output verification

Both the online graph inputs and deterministic CPU FP32 outputs matched the archived-input path on the checked rows. On the 128-row GPU check, re-running the original BF16 inference twice gave a mean absolute difference of 0.0211 USD/MWh. Reconstructed online inference versus the original inference gave 0.0211 USD/MWh. Both exact-solver paths reproduced the held-out price labels within 0.000016 USD/MWh.

HPC4 benchmark job `2349817`. [Raw timing samples and environment](v2-118-bus-latency.json) · [Benchmark source and instructions](../../scripts/latency/) · [Full V2 accuracy results](v2-118-bus.md).
