#!/bin/bash
set -euo pipefail

report_root=$1
depth_run=$2
baseline_run=$3
hom_run=$4
controls=$5
training_job=$6
cd "$report_root"
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python="/scratch/$USER/comp5222-stepfinder/python310-stepfinder/bin/python"

"$python" hpc4/collect-baselines.py \
  --depth-run "$depth_run" --baseline-run "$baseline_run" --hom-run "$hom_run" \
  --depth-controls "$controls" --output "$report_root/benchmark-errors.npz"
"$python" build-comparison.py \
  --team-packet "$report_root/team-errors.npz" --packet "$report_root/benchmark-errors.npz" \
  --matched-three-layer --out "$report_root/summary" \
  --hpc4-jobs 2340011 2340012 2343342 2343343 2343390 "$training_job"
