#!/bin/bash
# Step 2: registration H&E -> mIF with run_valis.py. One task = one row of pairs.csv, finished runs are loaded, not repeated.
#   sbatch --array=0-<pairs - 1>%8 pipeline/slurm/valis.sh
#SBATCH --job-name=valis
#SBATCH --partition=gpu-single
#SBATCH --gres=gpu:1,gpumem_per_gpu:40GB
#SBATCH --cpus-per-task=8
#SBATCH --mem=64gb
#SBATCH --time=10:00:00
#SBATCH --output=logs/%x_%A_%a.out
source pipeline/slurm/common.sh
activate "$VALIS_ENV"
# --no-export: the warped H&E (about 2 GB per sample) is not needed, only the saved transform
python "$RUN_VALIS" --sample-sheet "$SHEETS/pairs.csv" --out-dir "$REGISTRATION" --require-gpu --no-export \
    --variants base,nr4k,microrigid,microrigid_nr4k --array-index "$SLURM_ARRAY_TASK_ID" --n-tasks "$(rows "$SHEETS/pairs.csv")" "$@"
