# Approach 7: HistoPLUS

Finds every nucleus and gives it one of 14 classes, with separate classes for `Cancer cell` and `Epithelial` (= not cancer). Trained on six cancer types, including lung adenocarcinoma and lung squamous cell carcinoma.

## Method

- **Model:** the released 40x version (0.25 µm/px) as packaged in lazyslide.
- **Where:** the same random 112 µm tiles inside the annotations as NuLite (approach 4), up to 30 per annotated class and slide.
- **Image size:** 476 px (119 µm), close to the 448 px used in training. The authors run it on 784 px, which is worse on our slides (5 slides, 2026-12-23):

  | Image size | Healthy epithelial nuclei called cancer | Tumour nuclei found | AUROC |
  |---|---|---|---|
  | **476 px** | 51% | 98% | 0.88 |
  | 518 px | 58% | 98% | 0.86 |
  | 784 px | 81% | 100% | 0.73 |

- **Score:** as in approach 4: only nuclei called `Cancer cell` or `Epithelial` count.

## Run

1. Request access to [Owkin-Bioptimus/histoplus](https://huggingface.co/Owkin-Bioptimus/histoplus) and run `hf auth login`. The weights (0.3 GB) are downloaded on first use.
2. `python approaches/07_histoplus/run_histoplus.py` (`--only slide_a` for one slide, `--report-only` to redo the tables)

## Outputs

`outputs/07_histoplus/`: `summary.csv`, `performance.csv`, `cells/<slide>.csv` and `geojson/<slide>_cells.geojson` (nucleus outlines for QuPath; detections, press D if they are not shown).

Licence: CC BY-NC-ND 4.0, non-commercial research only.

## Results log

### 42 slides, annotated areas only (2026-12-23)

Share called `Cancer cell` among the nuclei called `Cancer cell` or `Epithelial`, averaged over slides:

| Annotated as | Slides | Called cancer |
|---|---|---|
| tumour | 42 | 98% |
| healthy epithelium | 31 | **52%** |

- **Not usable for tumour vs healthy epithelium.** A stricter cut-off does not rescue it: 19% of healthy epithelium called tumour, but only 68% of tumour found (cut-off from the other slides, same nuclei as in the comparison of approach 5). AUROC 0.78, CytoFormer 0.98.
- Fits the paper, which reports a very low score for epithelial cells in lung.
- **Second opinion on the nuclei:** NuLite finds 85–88% of the HistoPLUS nuclei, except in necrosis (66%); details in `PLAN.md`, #7.
