#!/bin/bash
set -euo pipefail
run=$1
data=$2
cd "$run"
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
python="/scratch/$USER/comp5222-stepfinder/python310-stepfinder/bin/python"
"$python" hpc4/report-v2.py "$run" "$data" "${@:3}"
