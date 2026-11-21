#!/bin/bash
set -euo pipefail

root=$1
data=$2
cd "$root"
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$root"
python="/scratch/$USER/comp5222-stepfinder/python310-stepfinder/bin/python"
seeds=(13 42 2026)
seed=${seeds[$SLURM_ARRAY_TASK_ID]}

git rev-parse HEAD
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"$python" hpc4/check-baselines.py "$data" 60 hom_mpnn --layers 5
"$python" datacenter_interconnection/models.py \
    --data "$data/data.npz" --flow-features "$data/flow_features.npz" \
    --reference-folds "$data/folds" --out "$root/hom_mpnn/seed_$seed" \
    --device cuda:0 --target path --models hom_mpnn --retain-new-line-inputs \
    --folds 5 --epochs 40 --batch-size 128 --hidden 60 --layers 5 \
    --threads "$SLURM_CPUS_PER_TASK" --seed "$seed" --rewire-seed 13
