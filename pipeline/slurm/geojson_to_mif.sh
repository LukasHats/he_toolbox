#!/bin/bash
# Step 3: regions from H&E pixels to mIF pixels, needs steps 1 and 2 of the sample. One task = one row of pairs.csv.
#   sbatch --array=0-<pairs - 1> pipeline/slurm/geojson_to_mif.sh
#SBATCH --job-name=geojson_to_mif
#SBATCH --partition=cpu-single
#SBATCH --cpus-per-task=2
#SBATCH --mem=32gb
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%A_%a.out
source pipeline/slurm/common.sh
activate "$VALIS_ENV"
SAMPLE=$(field "$SHEETS/pairs.csv" sample)
SLIDE=$(basename "$(field "$SHEETS/pairs.csv" he)")
python pipeline/geojson_to_mif.py "$PREDICTIONS/${SLIDE%.*}.geojson" --registration "$REGISTRATION/$SAMPLE" --out "$ON_MIF"
