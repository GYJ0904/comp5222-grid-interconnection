#!/bin/bash
set -euo pipefail
run=$1
data=$2
cd "$run"
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1

seeds=(13 42 2026)
task=${SLURM_ARRAY_TASK_ID:?}
label=gps_pe_se
encoding=(--endpoint-pe-rwse)
if [[ ${3:-joint} == controls ]]; then
  labels=(gps_pe_only gps_rwse_only)
  masks=(rwse endpoint-pe)
  variant=$((task / ${#seeds[@]}))
  label=${labels[variant]}
  encoding+=(--mask-graph-encoding "${masks[variant]}")
  task=$((task % ${#seeds[@]}))
fi
seed=${seeds[task]}
python="/scratch/$USER/comp5222-stepfinder/python310-stepfinder/bin/python"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"$python" -c 'import torch; assert torch.__version__ == "2.3.0+cu121" and torch.version.cuda == "12.1"; assert torch.cuda.is_bf16_supported() and "4090 D" in torch.cuda.get_device_name(0)'

"$python" datacenter_interconnection/models.py \
  --data "$data/data.npz" --flow-features "$data/flow_features.npz" \
  --reference-folds "$data/folds" --out "$run/predictions/$label/seed_$seed" \
  --device cuda:0 --target path --models gps --retain-new-line-inputs "${encoding[@]}" \
  --folds 5 --epochs 40 --patience 10 --batch-size 128 --hidden 64 --layers 3 \
  --threads "$SLURM_CPUS_PER_TASK" --learning-rate 0.001 --precision auto \
  --seed "$seed" --rewire-seed 13 --train-label-cap 10000 --loss l1
