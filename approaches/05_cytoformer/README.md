# Approach 5: CytoFormer (lung head)

Gives a nucleus one of 8 lung cell types: tumor, Epithelium, Lymphocyte, Macrophage, Plasma_cell, Stroma, Endothelium, Chondrocyte. It was trained on Xenium sections, where the cell type comes from gene expression instead of manual annotation.

## Method

- **Input:** a 56 µm square around the nucleus.
- **Nuclei:** the ones found by NuLite (approach 4, run that first). The model is large (ViT-giant), so up to 60 random nuclei per annotated class and slide are used (`--per-class`).
- **Our version:** `run_cytoformer.py` rebuilds the published network for lung only and loads the released weights.
- **Score:** as in approach 4. NuLite is scored on the same nuclei for a fair comparison.

## Run

1. Request access to [zhihuanglab/CytoFormer](https://huggingface.co/zhihuanglab/CytoFormer) and run `hf auth login`. The weights (2.7 GB) are downloaded on first use.
2. `python approaches/05_cytoformer/run_cytoformer.py` (`--only slide_a` for one slide, `--report-only` to redo the tables)

## Outputs

`outputs/05_cytoformer/`: `summary.csv`, `performance.csv`, `cells/<slide>.csv`, `geojson/<slide>_cells.geojson` (nucleus outlines for QuPath with the lower cut-off below; detections, press D if they are not shown), and `nulite_same_nuclei/` with the same tables for NuLite.

Licence of the weights: Penn Academic Software License, non-commercial research only.

## Which input settings are best?

Tested on 2026-12-24 on 3,464 annotated epithelial nuclei of 42 slides. Every setting got its own cut-off, chosen on the other slides. Right = called epithelial and on the right side of the cut-off, mean over slides.

| Input | Tumour right | Healthy epithelium right |
|---|---|---|
| **As released: raw colours, 56 µm around the nucleus** | 76% | 93% |
| The same image rotated by 90° | 74% | 91% |
| 48 µm around the nucleus | 77% | 88% |
| 64 µm around the nucleus | 72% | 93% |
| Glass made white | 74% | 92% |
| Stain 20% stronger | 75% | 92% |
| Macenko | 69% | 86% |
| Reinhard | 73% | 88% |
| Vahadane | 51% | 78% |
| Average of all | 76% | 92% |

- **Nothing is better than the released setting**, so it stays. The two fields of view only trade tumour against healthy epithelium.
- The nuclei were partly selected with the first row, which favours it by about 2 points: rotating should not change anything, but costs 2 points here.
- The numbers are lower than in the table below because nuclei that only NuLite takes for epithelial count as wrong if CytoFormer calls them something else.
- The stain was matched to IGNITE's training images, not to CytoFormer's.

## Results log

### 42 slides, up to 60 nuclei per annotated class and slide (2026-12-23)

Epithelial nuclei in the annotated areas, averaged over slides (`python common/compare.py`; 95% interval over slides in brackets):

| | Tumour nuclei called tumour (42 slides) | Healthy epithelial nuclei called tumour (31 slides) |
|---|---|---|
| CytoFormer as released | 35% (28–41) | 0% (0–1) |
| **CytoFormer with a lower cut-off** | **92%** (88–95) | **7%** (4–11) |
| CONCH, class of the tile (approach 1) | 93% (90–95) | 6% (3–11) |
| IGNITE, class at the nucleus (approach 2) | 88% (83–92) | 40% (30–51) |
| NuLite (approach 4) | 79% (74–84) | 51% (42–60) |
| NuLite with its own best cut-off | 82% (77–87) | 49% (40–58) |
| HistoPLUS (approach 7) | 79% (75–83) | 43% (35–50) |
| HistoPLUS with its own best cut-off | 68% (62–73) | 19% (14–26) |

- **As released it is far too careful:** most tumour nuclei are called `Epithelium`. The probabilities separate very well though (AUROC 0.98; HistoPLUS 0.78, NuLite 0.73).
- **Rule to use:** an epithelial nucleus is tumour if `p_tumor / (p_tumor + p_Epithelium)` is above **0.0012**. In the table every slide got a cut-off chosen on the other slides only (one slide = one patient).
- **Stroma stays clean:** with this rule 3% of the nuclei in annotated stroma are called tumour (CONCH tiles: 36%). Alveolar tissue 1%, necrosis 32%.
- **Weak slides:** two slides with less than half of the tumour nuclei found, one with half of the healthy nuclei called tumour (a single tiny gland).
- **Limits:** 3,487 epithelial nuclei in total. About 9 nuclei per second on the Mac, so whole slides belong on the cluster.
- The NuLite numbers differ from approach 4 because the nuclei are chosen differently: here, nuclei that NuLite or CytoFormer takes for epithelial.
