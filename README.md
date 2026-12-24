# he_toolbox

Sandbox for H&E tissue and cell classification, starting with NSCLC.

- The key question is tumour vs non-neoplastic epithelium; the usual tissue classes (stroma, necrosis, ...) are predicted alongside.
- Approaches are tried one at a time and compared later.
- End goal: an automatic pipeline that classifies our H&E slides and transfers the labels to the registered mIF.

Goal, priority list, status and decisions: [PLAN.md](PLAN.md).

## Layout

```
approaches/
  01_text_prompt_zero_shot/   one folder per approach:
                              notebook + README (method, how to run, outputs, results log)
  02_ignite_segmentation/     same idea, as scripts
common/
  results.py                  results package that every approach writes: overviews, statistics, QuPath files
  cells.py                    sampling and scoring for the cell-level approaches
  cell_mask.py                tumour / healthy areas drawn from classified nuclei
  compare.py                  all approaches on the same nuclei: tumour vs healthy epithelium
pipeline/
  predict_he.py               one H&E slide in, one GeoJSON out (see its README)
  geojson_to_mif.py           moves the regions to the mIF with the saved VALIS registration
  slurm/                      all slides on the cluster as job arrays, with a guide for the first day
config/
  local.example.yaml          template: copy to config/local.yaml (git-ignored) and set your slide path / ROIs
  cluster.example.sh          template for the paths of the cluster runs: copy to config/cluster.sh (git-ignored)
data/                         git-ignored: downloaded model weights
outputs/                      git-ignored: <approach>/results/report.html is the page to open first
PLAN.md                       goal, priority list, status, decisions
```

## Approaches

| # | Folder | Approach | Status |
|---|---|---|---|
| 1 | [approaches/01_text_prompt_zero_shot](approaches/01_text_prompt_zero_shot) | Text-prompt zero-shot tissue map (KEEP, CONCH) | done on 42 slides: best for tumour vs healthy epithelium, poor on stroma |
| 2 | [approaches/02_ignite_segmentation](approaches/02_ignite_segmentation) | nnU-Net trained on the IGNITE dataset: NSCLC semantic segmentation (pixel level) | done on 42 slides: best for stroma and outlines, calls a third of healthy epithelium tumour |
| 3 | [approaches/03_spider_thorax](approaches/03_spider_thorax) | SPIDER-thorax lung tissue classifier | skipped for now: the released classifier calls almost everything pleura on our slides |
| 4 | [approaches/04_nulite](approaches/04_nulite) | NuLite cell classes (+ original CellViT on the cluster) | done on annotated areas: good nucleus outlines, but calls 69% of healthy epithelial nuclei cancer |
| 5 | [approaches/05_cytoformer](approaches/05_cytoformer) | CytoFormer lung head, on the NuLite nuclei | done on annotated nuclei: with a lower cut-off as good as CONCH on tumour vs healthy epithelium, per cell, and clean in stroma |
| 6 | – | ClassPose healthy vs malignant epithelial | skipped: the only version with these two classes was trained on colorectal tissue |
| 7 | [approaches/07_histoplus](approaches/07_histoplus) | HistoPLUS cell classes | done on annotated areas: calls 52% of healthy epithelial nuclei cancer |
| 8 | [common/cell_mask.py](common/cell_mask.py), [pipeline](pipeline) | Smoothing: tumour / healthy areas from the CytoFormer nuclei, on top of IGNITE | in the pipeline draft: 87% of tumour and 95% of healthy epithelial nuclei inside the right region on 31 slides |
| 9 | [approaches/09_tile_clustering](approaches/09_tile_clustering) | Clustering of tile embeddings, no labels | done on 42 slides: separates the tissue types, but worse than text prompts for tumour and healthy epithelium |
| 10–11 | – | small classifiers on embeddings | dropped: enough tissue models |
| 12–13 | see [PLAN.md](PLAN.md) | MLP baseline, mIF pipeline | planned |

## Using the QuPath files on the mIF

`outputs/<approach>/results/<slide>_predictions.geojson` holds one annotation per region. `name` and class are the TSPC annotation names, so `transfer_geojson_adata` in TSPC_NSCLC_ICB reads the files as they are: panCK+ cells inside a `healthy_*` region become `panCK+_healthy`, and `carcinoma`, `necrosis`, `stroma`, ... become the compartment. Files from before 2026-12-24 say `tumor` instead of `carcinoma`.

- **Coordinates are H&E pixels (level 0).** For mIF cells, first warp the regions to the mIF, or the cells to the H&E, with the VALIS registration (step 3 in [pipeline/README.md](pipeline/README.md)).
- **File name:** the TSPC code expects `<imageid>.geojson`.
- **In QuPath:** drag the file onto the slide. Press F to fill the regions.

## Setup

- **Environment:** conda env `he_classification` with lazyslide 0.14, lazyslide-models 0.2, wsidata 0.12, anndata 0.12.19, pandas 2.3 and torch (MPS or CUDA).
- **Gated models** (CONCH, SPIDER, HistoPLUS, Virchow2, CytoFormer): run `hf auth login` with an account that has access.
- **Local paths:** `cp config/local.example.yaml config/local.yaml`, then set `slide_path`.
- **Before committing a notebook:** clear its outputs, since they show slide names and tissue images.
