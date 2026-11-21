#!/bin/bash
set -euo pipefail

run=$1
depth_run=$2
cd "$run"
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$run"
python="/scratch/$USER/comp5222-stepfinder/python310-stepfinder/bin/python"
seeds=(13 42 2026)
seed=${seeds[SLURM_ARRAY_TASK_ID]}
data="$depth_run/data"

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"$python" -c 'import torch; print("torch", torch.__version__, "CUDA", torch.version.cuda); assert torch.cuda.is_bf16_supported()'
"$python" hpc4/check-baselines.py "$data" 64 gps gps_shared_query --layers 3
"$python" datacenter_interconnection/models.py \
  --data "$data/data.npz" --flow-features "$data/flow_features.npz" \
  --reference-folds "$data/folds" --out "$run/predictions/seed_$seed" \
  --device cuda:0 --target path --models gps_shared_query --retain-new-line-inputs \
  --folds 5 --epochs 40 --patience 10 --batch-size 128 --hidden 64 --layers 3 \
  --threads "$SLURM_CPUS_PER_TASK" --learning-rate 0.001 --precision auto \
  --seed "$seed" --rewire-seed 13
