# All H&E slides on the cluster

Three SLURM arrays, one after the other. One task = one slide, so slides run in parallel and a failed slide does not stop the others.

| | Script | Runs on | Input | Output |
|---|---|---|---|---|
| 1 | `predict_he.sh` | GPU | `he.csv`, every H&E | regions in H&E pixels |
| 2 | `valis_variants.sh` of the TSPC project (on the cluster, not in this repo) | GPU | `pairs.csv`, every H&E with an mIF | saved registration (registrar pickle) and `best_run.json` |
| 3 | `geojson_to_mif.sh` | CPU | results of 1 and 2 | `<imageid>.geojson` in mIF pixels, for `transfer_geojson_adata` |

**Order (decided 2026-12-24):** start with 1. VALIS (2) is worked on separately first, until it works on most samples; 3 follows after that.

## First day

On the login node, in the he_toolbox folder:

```bash
git clone https://github.com/LukasHats/he_toolbox.git && cd he_toolbox && mkdir -p logs    # without logs/ every job fails silently
cp config/cluster.example.sh config/cluster.sh                                             # fill in the paths
git -C <TSPC_NSCLC_ICB> pull                                                               # run_valis.py with --variants

module load devel/miniforge && conda activate he_classification
source config/cluster.sh
python pipeline/check_setup.py              # packages and weights; versions tested so far: pipeline/requirements.txt
hf auth login                               # read token, only for CytoFormer
python pipeline/check_setup.py --download   # about 5 GB
python pipeline/make_sheets.py --he-dir $MAIN/he_images/pre_staining_HE/40X --mif-dir $MAIN/nextflow_output/backsub \
    --cohort <lung_cohort_sample_sheet.csv> [<ln_cohort_sample_sheet.csv>] --out $SHEETS
```

Look at `problems.csv` before going on: pairs that are not certain are listed there and not used. Slides without an mIF are still predicted.

**One slide first.** Row *i* of a sheet (counted from 0) is task *i*. Take biopsy A, which was done on the Mac:

```bash
sbatch --array=<row in he.csv> pipeline/slurm/predict_he.sh
sbatch --array=<row in pairs.csv> pipeline/slurm/geojson_to_mif.sh      # when it is predicted and registered
```

`<slide>_summary.json` should show nearly the same as on the Mac: 33,181 nuclei, carcinoma 2.07 mm², healthy epithelium 0.35, alveolar 0.82, necrosis 0.15, stroma 3.15. It also has the minutes per step. **The speed on a GPU is not known yet:** set `--time` in `predict_he.sh` from this run and the nuclei of the largest slide (Mac: 9 nuclei/s).

**Then all:**

```bash
sbatch --array=0-<slides - 1>%8 pipeline/slurm/predict_he.sh            # %8: at most 8 at the same time
python pipeline/status.py --sheets $SHEETS --predictions $PREDICTIONS --registration $REGISTRATION --on-mif $ON_MIF
sbatch --array=0-<pairs - 1> pipeline/slurm/geojson_to_mif.sh
```

**VALIS**, from the folder of `valis_variants.sh` (its logs are written there):

```bash
sbatch --array=0-<pairs - 1>%8 valis_variants.sh $SHEETS/pairs.csv --no-export
```

- `--array` always starts at 0, without gaps. `--array=5` for a single row stops with an error. For single samples use a sheet with only these rows; `status.py` writes one for the missing pairs (`pairs_todo.csv`).
- `--no-export` leaves out the warped H&E image (about 2 GB per sample). Step 3 only needs the saved transform.

## Good to know

- **Something failed or ran out of time:** `status.py` prints the `sbatch` line for the missing ones. Finished slides are skipped, a finished IGNITE map is reused, finished registrations are loaded.
- **Other cut-off or drawing settings:** change `common/cell_mask.py`, then `sbatch pipeline/slurm/redraw.sh`, then step 3 again. No GPU, about 15 s per small slide.
- **Failed registrations:** `run_valis.py` rejects a registration with a median error above 30 µm. Step 3 stops for these samples, `status.py` lists them with the reason. They need a look by eye.
- **Nothing is overwritten on the storage** except the results of these scripts. `valis_variants.sh` writes into the existing results folder and keeps finished runs; `--overwrite` would delete them, so do not add it without a reason.
- **Offline:** the jobs only use downloaded weights (`HF_HUB_OFFLINE=1`).
- Submit from a normal login shell, not through `ssh host sbatch`: the job inherits the environment.

## As a subworkflow of tanevskilab/tspc

Each step is one command per sample with files in and files out, so each can become one Nextflow module. The job scripts and `status.py` are then not needed.

| Module | Command | Input | Output |
|---|---|---|---|
| PREDICT_HE (`process_gpu`) | `predict_he.py <he> --out .` | H&E, weights | `*.geojson`, `*_summary.json` |
| VALIS_REGISTER (`process_gpu`) | `run_valis.py --sample --comet --he --out-dir . --variants ...` | H&E, mIF | the sample folder |
| GEOJSON_TO_MIF | `geojson_to_mif.py <geojson> --registration <sample folder> --out .` | results of both | `<imageid>.geojson` |

Still open for that: a container for each of the two environments, and an H&E column in the pipeline's sample sheet.
