#!/bin/bash
set -euo pipefail

root=$1
depth_run=$2
baseline_run=$3
cd "$root"
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python="/scratch/$USER/comp5222-stepfinder/python310-stepfinder/bin/python"
"$python" hpc4/collect-baselines.py --depth-run "$depth_run" --baseline-run "$baseline_run" \
    --hom-run "$root" --output "$root/benchmark-errors.npz"
