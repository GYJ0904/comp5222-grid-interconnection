#!/bin/bash
set -euo pipefail
umask 077
run=$1
base=$2
data=$3
cd "$base"
export PYTHONPATH="$base" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python="/scratch/$USER/comp5222-stepfinder/python310-stepfinder/bin/python"
seeds=(13 42 2026)
seed=${seeds[SLURM_ARRAY_TASK_ID]}
nvidia-smi --query-gpu=name,driver_version --format=csv
"$python" -c 'import torch; assert torch.__version__ == "2.3.0+cu121" and torch.version.cuda == "12.1"; assert torch.cuda.is_bf16_supported() and "4090 D" in torch.cuda.get_device_name(0)'
"$python" hpc4/check-v2.py "$data"
"$python" datacenter_interconnection/models.py \
  --data "$data/data.npz" --flow-features "$data/flow_features.npz" \
  --reference-folds "$data/folds" --out "$run/predictions/rewired_gps_no_flow/seed_$seed" \
  --device cuda:0 --target path --models rewired_gps --retain-new-line-inputs --mask-estimated-flow \
  --folds 5 --epochs 40 --patience 10 --batch-size 128 --hidden 64 --layers 3 \
  --threads "$SLURM_CPUS_PER_TASK" --learning-rate 0.001 --precision auto \
  --seed "$seed" --rewire-seed 13 --train-label-cap 10000 --loss l1
