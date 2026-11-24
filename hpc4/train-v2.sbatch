#!/bin/bash
set -euo pipefail

run=$1
data=$2
cd "$run"
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$run"
python="/scratch/$USER/comp5222-stepfinder/python310-stepfinder/bin/python"
seeds=(13 42 2026)
seed=${seeds[SLURM_ARRAY_TASK_ID]}
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"$python" -c 'import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_bf16_supported() and "4090 D" in torch.cuda.get_device_name(0)'
"$python" hpc4/check-v2.py "$data"

train() {
    local configuration=$1 model=$2 layers=$3 width=$4
    shift 4
    printf 'CONFIG_START %s seed=%s at=%s\n' "$configuration" "$seed" "$(date -Is)"
    "$python" datacenter_interconnection/models.py \
      --data "$data/data.npz" --flow-features "$data/flow_features.npz" \
      --reference-folds "$data/folds" --out "$run/predictions/$configuration/seed_$seed" \
      --device cuda:0 --target path --models "$model" --retain-new-line-inputs \
      --folds 5 --epochs 40 --patience 10 --batch-size 128 --hidden "$width" --layers "$layers" \
      --threads "$SLURM_CPUS_PER_TASK" --learning-rate 0.001 --precision auto \
      --seed "$seed" --rewire-seed 13 --train-label-cap 10000 --loss l1 "$@"
    printf 'CONFIG_DONE %s seed=%s at=%s\n' "$configuration" "$seed" "$(date -Is)"
}

train gps gps 3 64
train gps_no_flow gps 3 64 --mask-estimated-flow
train mlp mlp 3 64
train rewired_gps rewired_gps 3 64
train no_new_edge_messages no_new_edge_messages 3 64
train gine3 gine 3 64
train gine5 gine 5 64
train gine8 gine 8 64
train resgated resgated 3 68
train resgated_mean resgated_mean 3 68
train gdt gdt 3 64
train hom_mpnn hom_mpnn 5 60
