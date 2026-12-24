# Read by the job scripts: paths, conda, and the row of the sheet that belongs to this array task (task i = row i).
set -euo pipefail
[ -f pipeline/predict_he.py ] || { echo "submit from the he_toolbox folder"; exit 1; }
[ -f config/cluster.sh ] || { echo "config/cluster.sh is missing, see config/cluster.example.sh"; exit 1; }
source config/cluster.sh
export HF_HUB_OFFLINE=1  # the weights are already there, a job never waits for the internet

activate() { set +u; module load "$CONDA_MODULE"; eval "$(conda shell.bash hook)"; conda activate "$1"; set -u; }

rows() { python -c 'import csv, sys; print(len(list(csv.DictReader(open(sys.argv[1])))))' "$1"; }

field() {  # field <sheet> <column>: value in the row of this task
    python -c 'import csv, sys; print(list(csv.DictReader(open(sys.argv[1])))[int(sys.argv[3])][sys.argv[2]])' "$1" "$2" "$SLURM_ARRAY_TASK_ID"
}
