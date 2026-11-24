# Reproduce the V2 GraphGPS endpoint-PE timing benchmark

Place the repository's archived data.py, flow_features.py and the two 118-bus PGLib .m files under project/datacenter_interconnection/ and its cases/ directory. Use the models.py from encoding commit f0b17a984c5aeef282f9e194ea15c795123ead46 at project/datacenter_interconnection/models.py. Put benchmark.py and the three adapters in the directory containing project/. Run the script with the V2 data directory and the seed-13 PE-only checkpoint/prediction directory as its two arguments. These contain data.npz and flow_features.npz, and fold_0.json, fold_0.npz and fold_0_gps.pt respectively. Set SLURM_JOB_ID to a run identifier outside Slurm. The included Slurm script gives the recorded CPU-thread and library settings on HPC4.

The script validates the weighted model, candidate features, solver inputs and reference prices before collecting timings. It reports all repeated runs and their summaries in latency.json. It uses a loaded model and known background state and measures complete signed nodal price-difference outputs on the host.

## Eight-core benchmark

Copy the [archived single-core report](../../docs/experiment-results/v2-118-bus-latency.json) next to `parallel.py` as `previous.json`. The file identifies the 72 proposals and the exact checkpoint. Run the benchmark on Linux with a CUDA GPU and at least eight allocated physical CPU cores.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 SLURM_JOB_ID=local \
  python parallel.py "$DATA_DIR" "$PE_ONLY_SEED_13_DIR"
```

The script writes `parallel.json` next to `parallel.py`. The [reported run](../../docs/experiment-results/v2-118-bus-latency-parallel.json) compares GraphGPS in one GPU batch with paired DC-OPF spread across eight CPU workers.
