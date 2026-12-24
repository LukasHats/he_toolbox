# Paths of the cluster runs, read by pipeline/slurm/*.sh. Copy to config/cluster.sh (git-ignored) and fill in.
MAIN=/mnt/sds-hd/<share>/.../main_cohort                 # storage with the images

SHEETS=$PWD/outputs/cohort/sheets                         # written by pipeline/make_sheets.py
PREDICTIONS=$MAIN/annotations/HE_prediction/he_toolbox    # regions in H&E pixels
REGISTRATION=$MAIN/annotations/registration/valis/results # results of run_valis.py --variants, finished samples are kept
ON_MIF=$MAIN/annotations/he_toolbox_on_mif                # regions in mIF pixels, <imageid>.geojson

RUN_VALIS=<TSPC_NSCLC_ICB>/src/registration/run_valis.py
CONDA_MODULE=devel/miniforge
HE_ENV=he_classification
VALIS_ENV=valis
export HF_HOME=$HOME/.cache/huggingface                   # where check_setup.py --download put the weights
