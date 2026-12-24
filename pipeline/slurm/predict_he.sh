#!/bin/bash
# Step 1: regions on every H&E slide. One task = one row of he.csv, finished slides only take seconds.
#   sbatch --array=0-<slides - 1>%8 pipeline/slurm/predict_he.sh
#SBATCH --job-name=predict_he
#SBATCH --partition=gpu-single
#SBATCH --gres=gpu:1,gpumem_per_gpu:40GB
#SBATCH --cpus-per-task=8
#SBATCH --mem=64gb
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%A_%a.out
source pipeline/slurm/common.sh
activate "$HE_ENV"
SLIDE=$(field "$SHEETS/he.csv" slide)
HE=$(field "$SHEETS/he.csv" he)
echo "$SLIDE on $(hostname), $(nvidia-smi --query-gpu=name --format=csv,noheader)"
if [ -f "$PREDICTIONS/${SLIDE}_summary.json" ] && [ $# -eq 0 ]; then echo "already done"; exit 0; fi
python pipeline/predict_he.py "$HE" --out "$PREDICTIONS" --device cuda --readers 6 "$@"
