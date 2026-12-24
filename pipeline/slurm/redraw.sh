#!/bin/bash
# Only if TUMOUR_CUT or the drawing in common/cell_mask.py changed: draws all finished slides again, no GPU.
#   sbatch pipeline/slurm/redraw.sh
#SBATCH --job-name=redraw
#SBATCH --partition=cpu-single
#SBATCH --cpus-per-task=4
#SBATCH --mem=64gb
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
source pipeline/slurm/common.sh
activate "$HE_ENV"
FAILED=0
for SLURM_ARRAY_TASK_ID in $(seq 0 $(($(rows "$SHEETS/he.csv") - 1))); do
    SLIDE=$(field "$SHEETS/he.csv" slide)
    [ -f "$PREDICTIONS/${SLIDE}_summary.json" ] || { echo "$SLIDE: not predicted yet"; continue; }
    python pipeline/predict_he.py "$(field "$SHEETS/he.csv" he)" --out "$PREDICTIONS" --device cpu || { echo "FAILED $SLIDE"; FAILED=1; }
done
exit $FAILED
