# Approach 4: NuLite

Finds every nucleus and gives it one of five classes: Neoplastic, Epithelial (= not cancer), Inflammatory, Connective, Dead. Trained on PanNuke (19 organs, including lung).

## Method

- **Model:** NuLite-H as packaged in lazyslide, at its training resolution of 0.25 µm/px.
- **Where:** random 112 µm tiles inside the annotations, up to 30 per annotated class and slide (`--per-class`). Whole slides would take most of a day on the Mac.
- **Score:** only cells called Neoplastic or Epithelial count, because annotated areas also contain lymphocytes and fibroblasts. Good = high share of Neoplastic in annotated tumour, low share in healthy epithelium.

## Run

`python approaches/04_nulite/run_nulite.py` (`--only slide_a` for one slide, `--report-only` to redo the tables)

## Outputs

`outputs/04_nulite/`:

| File | Content |
|---|---|
| `summary.csv` | mean over slides per annotated class |
| `performance.csv` | the same per slide |
| `cells/<slide>.csv` | every nucleus: position (level-0 pixels), class, probabilities, annotation |
| `geojson/<slide>_cells.geojson` | nucleus outlines for QuPath. These are detections: press D if they are not shown |

## Results log

### 42 slides, annotated areas only (2026-12-23)

Share called Neoplastic among the nuclei that NuLite calls Neoplastic or Epithelial, averaged over slides:

| Annotated as | Slides | Called cancer |
|---|---|---|
| tumour | 42 | 96% |
| healthy epithelium | 31 | **69%** (0–40% on 7 slides, above 80% on 14) |

- **Not usable for tumour vs healthy epithelium.** Clearly ciliated nuclei are called Neoplastic. The nucleus outlines themselves fit well.
- **A stricter cut-off does not rescue it:** with a cut-off of 0.999 on the Neoplastic probability, 56% of healthy epithelium is still called cancer and tumour drops to 88%. AUROC per nucleus 0.74 (0.5 = chance).
- Still useful for finding nuclei: CytoFormer (approach 5) classifies the same ones.
