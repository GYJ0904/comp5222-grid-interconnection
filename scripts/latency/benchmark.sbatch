#!/bin/bash
set -euo pipefail
umask 077
cd "$1"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export PYTHONPATH="/scratch/$USER/comp5222-grid-depth.69kr4y/vendor:$PWD"
python="/scratch/$USER/comp5222-stepfinder/python310-stepfinder/bin/python"
nvidia-smi --query-gpu=name,driver_version --format=csv
"$python" benchmark.py "/scratch/$USER/comp5222-grid-depth.69kr4y/data" "/scratch/$USER/comp5222-grid-encoding-controls.HVxssDc3/predictions/gps_pe_only/seed_13"
