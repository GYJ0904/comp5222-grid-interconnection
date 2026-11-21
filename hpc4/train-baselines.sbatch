#!/bin/bash
set -euo pipefail
root=$1
source_run=$2
family=$3
cd "$root"
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$root"
python="/scratch/$USER/comp5222-stepfinder/python310-stepfinder/bin/python"
case "$family" in
    resgated) models=(resgated_mean resgated); hidden=68 ;;
    gdt) models=(gdt); hidden=64 ;;
    *) exit 2 ;;
esac
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"$python" hpc4/check-baselines.py "$source_run/data" "$hidden" "${models[@]}"
for seed in 13 42 2026; do
    "$python" datacenter_interconnection/models.py \
      --data "$source_run/data/data.npz" --flow-features "$source_run/data/flow_features.npz" \
      --reference-folds "$source_run/data/folds" --out "$root/$family/seed_$seed" \
      --device cuda:0 --target path --models "${models[@]}" --retain-new-line-inputs \
      --folds 5 --epochs 40 --batch-size 128 --hidden "$hidden" --layers 3 \
      --threads "$SLURM_CPUS_PER_TASK" --seed "$seed" --rewire-seed 13
done
