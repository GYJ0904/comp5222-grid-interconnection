#!/bin/bash
set -euo pipefail

output=$1
depth_run=$2
cd "$depth_run"
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1

seeds=(13 42 2026)
seed=${seeds[SLURM_ARRAY_TASK_ID]}
python="/scratch/$USER/comp5222-stepfinder/python310-stepfinder/bin/python"
trainer=datacenter_interconnection/models.py
printf '%s  %s\n' c10c44dedeb1f2adb5feb5a1d18937f5b82e114daf673f0fb56b51347b5a7c01 "$trainer" | sha256sum -c -
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"$python" -c 'import torch; print("torch", torch.__version__, "CUDA", torch.version.cuda); assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()'
"$python" "$trainer" \
  --data "$depth_run/data/data.npz" --flow-features "$depth_run/data/flow_features.npz" \
  --reference-folds "$depth_run/data/folds" --out "$output/seed_$seed" \
  --device cuda:0 --target path --models gine gps --retain-new-line-inputs \
  --folds 5 --epochs 40 --patience 10 --batch-size 128 --hidden 64 --layers 3 \
  --threads "$SLURM_CPUS_PER_TASK" --learning-rate 0.001 --precision auto \
  --seed "$seed" --rewire-seed 13
