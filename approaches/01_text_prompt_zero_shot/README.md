# Approach 1: text-prompt zero-shot tissue map

**Questions:**

1. Can pathology vision-language models label lung tissue from text descriptions alone, without any training? This covers the easy classes (stroma, necrosis, blood, ...) as well as tumour vs normal.
2. Asked directly, can they tell malignant from benign epithelium? This is the malignant vs benign test in notebook section 8.

## Whole slides and prompt benchmark (start here)

The model (KEEP or CONCH) labels every 112 µm tile of a slide with the class whose text fits best. The words used per class are a *vocabulary*; all of them are in `vocabularies.py`.

**Used now: CONCH with the words found by search** (`DEFAULT_MODEL`, `DEFAULT`). On 42 annotated slides (42 patients), share of area that is right:

| Words for tumour + healthy + necrosis | Tumour | Healthy epithelium | Alveolar | Necrosis | Stroma called tumour |
|---|---|---|---|---|---|
| CONCH, unseen patients | 92% | 91% | 98% | 73% | 30% |
| KEEP, unseen patients | 93% | 93% | 98% | 68% | 47% |

The stroma difference is clear; KEEP's 2 points on healthy epithelium are just beyond chance, the rest is not. Stroma itself is not usable from either model: most of it is called healthy or tumour.

```
python approaches/01_text_prompt_zero_shot/whole_slide.py                  # all slides in config/local.yaml
python approaches/01_text_prompt_zero_shot/benchmark_prompts.py            # compare all vocabularies on the annotations
python approaches/01_text_prompt_zero_shot/search_prompts.py               # search for better words automatically
python approaches/01_text_prompt_zero_shot/whole_slide.py --results-only --model keep --vocabulary "found by search, KEEP"
```

- The image features of a slide are computed once per model (about 10 tiles/s). After that a new vocabulary takes seconds.
- **Score of a vocabulary** = mean of two numbers: annotated tumour called `tumor`, and annotated healthy tissue (epithelium, alveolar) called any healthy class. Every slide counts the same, however large its annotations are. Necrosis and stroma are shown next to it but do not count.
- `search_prompts.py` tries word combinations and scores them on patients that were left out of the search. Compare only its "new patient" rows with the hand-written vocabularies.
- `benchmark_prompts.py` uses KEEP. `search_prompts.py` compares KEEP and CONCH on the same random sample of annotated tiles (100 per class and slide).
- `DEFAULT_MODEL` and `DEFAULT` in `vocabularies.py` are the model and vocabulary used for the results and the QuPath files.

| Output | Content |
|---|---|
| `outputs/01_text_prompt_zero_shot/results/` | results package of the default vocabulary; open `report.html` first |
| `outputs/01_text_prompt_zero_shot/prompt_benchmark/` | `benchmark.png` (all vocabularies), `best_per_slide.png`, `search.png`, the tables as CSV, and `found_vocabularies.json` |

The class names are the TSPC annotation names (`tumor`, `healthy_epithelial`, `healthy_alveolar`, ...). The rest of this README describes the first test on ROIs only, which still uses `normal_epithelium` and `normal_alveolar`.

## Method

1. Tile the tissue: 224 px at 0.5 µm/px (112 µm per tile, default) or at 0.25 µm/px (56 µm per tile; `tile_mpp` in the config).
2. Embed every tile with a vision-language model (KEEP, CONCH).
3. Build one text embedding per class: the mean over several phrasings × templates ("an H&E image of {}." ...).
4. Score each tile: cosine similarity × 100, then softmax over classes. Highest score = predicted class.

This follows the [LazySlide zero-shot tutorial](https://lazyslide.readthedocs.io/en/latest/tutorials/zero-shot-learning.html).

Three prompt sets, editable in the notebook:

| Set | Classes |
|---|---|
| `lung_specific` | tumor, normal_alveolar, normal_epithelium, stroma, lymphoid, necrosis, blood, mucus, adipose, cartilage |
| `generic` | tumor, healthy, epithelium, stroma, immune, necrosis, blood |
| `epithelium` | malignant_epithelium, benign_epithelium, stroma, immune, necrosis, blood |

### Malignant vs benign test (section 8)

**Two-step binary question:**

1. **Epithelial tiles:** tiles that the same model's `lung_specific` map calls `tumor`, `normal_epithelium` or `normal_alveolar`.
2. **Malignancy score** per tile, for four fixed word pairs (each kept separate): scaled similarity to the malignant text minus similarity to the benign text. Score > 0 means P(malignant) > 0.5.

| Word pair | Malignant text | Benign text |
|---|---|---|
| `malignant_vs_benign_epithelium` | malignant epithelium | benign epithelium |
| `carcinoma_vs_normal_lung_epithelium` | lung carcinoma | normal lung epithelium |
| `tumor_vs_healthy` | tumor | healthy tissue |
| `nuclear_description` | carcinoma cells with large pleomorphic hyperchromatic nuclei | bland epithelial cells with small regular nuclei |

**Evaluation** uses ROIs drawn in QuPath, named via `ROI_TRUTH` in the notebook (case-insensitive):

| ROI name | Ground truth |
|---|---|
| `tumor_core`, `tumor` | malignant |
| `normal_alveolar`, `normal_epithelium`, `bronchus` | benign |
| anything else, e.g. `stroma`, `necrosis`, `interface` | shown only (and in the tissue-map check) |

Rough ROIs are fine for benign regions. A vessel inside a `normal_alveolar` ROI is still "not tumour". Tumour ROIs should be tight: stroma inside them counts as malignant.

- **AUROC** of each score on epithelial tiles in malignant vs benign ROIs. It is threshold-free; 0.5 = chance.
- **Baseline:** the plain tissue map, `lung_specific: tumor vs normal`. A word pair is only useful if it beats it.
- **Per ROI:** fraction of epithelial tiles called malignant, including unlabelled ROIs such as the interface.

ROI size matters at tile level. A 112 µm tile covers 0.0125 mm², and a tile is only kept if it lies at least 70% inside an ROI, so small or thin ROIs (biopsies, bronchial epithelium) give few or no tiles. The 56 µm scale gives 4–10× more tiles there.

## How to run

1. Set `slide_path` in `config/local.yaml` (see `config/local.example.yaml`).
   - For the test, also set `rois_geojson`: a QuPath GeoJSON export of the annotations, named as above.
   - `tile_only_rois: true` tiles only inside the ROIs (fast).
   - `tile_only_rois: false` tiles the whole slide and uses the ROIs only for evaluation.
2. For CONCH: `hf auth login` in the `he_classification` environment, with an account that has access to `MahmoodLab/conch`.
3. Open `01_text_prompt_zero_shot.ipynb` with the `he_classification` kernel and run all cells.

`PROMPT_SETS`, `BINARY_PAIRS` and `ROI_TRUTH` are set in the notebook; `models` and `tile_mpp` in the config. Other open text-image models in lazyslide are `plip` and `quiltnet-b16`.

**Several slides:** list them under `slides:` in the config (slide + ROI GeoJSON each), then run from the repository root

```
python approaches/01_text_prompt_zero_shot/run_slides.py --mpp 0.5 0.25
```

This runs the notebook headless once per slide and tile scale, then pools the CSVs over slides into `outputs/01_text_prompt_zero_shot/summary/`:

| File | Content |
|---|---|
| `auroc_malignant_vs_benign.csv` | AUROC per slide and pooled. Tile level (epithelial tiles / all ROI tiles / tumour vs all other ROIs incl. stroma and necrosis), plus one sample per ROI polygon (mean score) |
| `roi_tissue_classes.csv` | `lung_specific` class fractions per ROI name; `correct` = fraction with the expected class (e.g. stroma ROI → `stroma`) |
| `prompt_sets_called_tumour.csv` | tiles called tumour per prompt set, slide and ROI type (no cut-off) |
| `cutoff_leave_one_slide_out.csv` | fraction of each ROI type called tumour when the cut-off is set on the other slides |
| `roi_fraction_called_malignant.csv` | fraction of epithelial tiles with score > 0, per ROI name and word pair |

**Pictures:** `python approaches/01_text_prompt_zero_shot/plot_overlays.py --mpp 0.5` draws the predictions on the H&E, one picture per slide (`summary/overlays/`). All plots of a run are in the executed notebook of that slide; the notebook in this folder stays empty because outputs show slide names and tissue.

`--jobs` sets how many notebooks run at the same time (default 2). If a run fails, the script prints the error and writes no summary. `--summary-only` re-pools existing outputs.

## Outputs

Written to `outputs/01_text_prompt_zero_shot/<slide>/<tile_px>px_<mpp>mpp/` (git-ignored):

| File | Content |
|---|---|
| `zs_<model>_<set>_tiles.geojson` | tiles coloured by predicted class; drag into QuPath on the slide |
| `zs_<model>_<set>_tiles.csv` | tile_id, tile centre (level-0 px), ROI name and id, predicted class, max probability, all class probabilities |
| `mb_<model>_<pair>_tiles.geojson` | malignant / benign (epithelial tiles) or non_epithelial |
| `mb_<model>_tiles.csv` | tile_id, centre, ROI name and id, epithelial flag, malignancy score and P(malignant) per word pair |
| `wsi.zarr` | tiles, features and scores; reruns skip finished steps. With ROI-only tiling it is rebuilt automatically when the ROI file changes (`roi_version.txt`) |
| `run_config.yaml`, `01_text_prompt_zero_shot.executed.ipynb` | only from `run_slides.py`: the config of that run and the notebook with all plots |

## Runtime (M3 Pro, MPS)

- KEEP: ~9 tiles/s, so the whole resection slide (20,541 tiles) takes ~38 min per model.
- ROIs take seconds to minutes.

## Caveats

- Probabilities are very peaked because of the ×100 scale. Use them for ranking and maps, not as calibrated confidence.
- The 0.5 cut-off of the binary test is not calibrated. AUROC is the fairer comparison.
- Results depend strongly on the wording of the prompts.
- Tile level only (112 or 56 µm): interfaces are blurred, and "malignant vs benign" is really a cell-level question.
- In lung almost every tile counts as epithelial in step 1, because alveolar tissue contains pneumocytes. Step 1 is also not a reliable epithelium filter: on the first biopsy KEEP called every stroma tile `tumor`, so all of them passed.
- A high AUROC does not mean the default map (highest probability wins) is usable: KEEP ranks tumour correctly but calls most stroma `tumor`. It needs a cut-off learned on annotated slides, or the `epithelium` prompts.
- lazyslide's categorical tile plot (`zs.pl.tiles(color=<class column>)`) mixes up colours (lazyslide 0.14). The notebook draws its maps with geopandas instead.

## Results log

| Date | Slide / area | Model | Test | Observation |
|---|---|---|---|---|
| 2026-12-19 | resection, two test boxes (1.4 × 0.7 mm each) at the upper-left tumour/lung edge | KEEP | `lung_specific` | Lower box 92% normal_alveolar. Upper box 46% normal_alveolar, 36% tumor, 17% normal_epithelium. The upper box has a bronchovascular bundle with pigment: check whether the "tumor" tiles there are real. |
| 2026-12-19 | same | KEEP | `generic` | 42% "immune", 22% "blood" in mostly alveolar lung: the short generic words don't work here. |
| 2026-12-19 | same | KEEP | `epithelium` | Every tile "benign_epithelium". It looked like a collapse to one class, but these boxes had no labelled tumour; on the real ROIs this set works best (see below). |
| 2026-12-19 | code test with 3 test boxes: `tumor_core` (solid carcinoma, centre of the left tumour mass), `normal_alveolar` (lower box), `interface` (upper box). Not your ROIs | KEEP | malignant vs benign | **AUROC 1.0 for every word pair and the baseline:** tumour core vs normal alveoli is the easy contrast. **Calls at the 0.5 cut-off** in normal_alveolar: 6% malignant for `carcinoma_vs_normal_lung_epithelium` and `tumor_vs_healthy`, 37% for `malignant_vs_benign_epithelium`, 77% for `nuclear_description`. |

### CONCH on all 42 whole slides (2026-12-23)

Share of the annotated tissue per predicted class, mean over slides (words were picked on the same slides):

| Annotated | Slides | tumor | healthy_epithelial | healthy_alveolar | stroma | necrosis |
|---|---|---|---|---|---|---|
| tumour | 42 | **92%** | 3% | 1% | 0% | 4% |
| healthy epithelium | 31 | 6% | **91%** | 1% | 0% | 2% |
| healthy alveolar | 14 | 2% | 3% | **94%** | 0% | 2% |
| necrosis | 17 | 12% | 3% | 0% | 2% | **82%** |
| stroma | 40 | 33% | 32% | 10% | **7%** | 17% |

- **Tissue detection corrected:** 12 slides have nearly white glass (brightness 250 instead of 200) and are paler. The fixed limit dropped much of their tissue. Tissue is now "at least 5% darker than this slide's glass". The shares above moved by 1 point at most.
- **Words kept:** a new search on the corrected data finds other words with nearly the same score (0.943, words in use 0.936).
- **KEEP or CONCH:** on unseen patients KEEP is 2 points better on healthy epithelium (95% interval 0 to 4), CONCH calls 17 points less stroma tumour (11 to 23). The other classes are equal within chance.

### ROIs on all 4 slides (2026-12-22)

**Best result: the `epithelium` prompt set, no cut-off needed.** Share of tiles called tumour / malignant (highest probability wins):

| Prompt set | Model, tile size | `tumor_core` | `stroma` | `normal_alveolar` | `normal_epithelium` (1 slide) |
|---|---|---|---|---|---|
| `epithelium` | KEEP, 112 µm | 0.98 | 0.13 | 0.00 | 0 of 3 tiles |
| `epithelium` | CONCH, 112 µm | 0.99 | 0.08 | 0.02 | 1 of 3 tiles |
| `epithelium` | KEEP, 56 µm | 0.94 | 0.02 | 0.07 | 4 of 33 tiles |
| `epithelium` | CONCH, 56 µm | 0.96 | 0.01 | 0.02 | 10 of 33 tiles |
| `generic` | KEEP, 112 µm | 0.97 | 0.51 | 0.00 | 0 of 3 tiles |
| `generic` | CONCH, 112 µm | 0.18 | 0.13 | 0.00 | 0 of 3 tiles |
| `lung_specific` | KEEP, 112 µm | 1.00 | 0.79 | 0.12 | 0 of 3 tiles |
| `lung_specific` | CONCH, 112 µm | 0.61 | 0.52 | 0.53 | 0 of 3 tiles |

It is a tumour yes/no answer, not a tissue map: most stroma is called `benign_epithelium` (65-83% at 112 µm).

One resection and three biopsies (biopsy 1-3 = order of `slides:` in the local config). 752 tiles at 112 µm, 3271 at 56 µm; 35 of 40 ROIs are large enough for a 112 µm tile.

**Default tissue map (`lung_specific`, highest probability wins): fraction of tiles called `tumor`**

| ROI | KEEP 112 µm | CONCH 112 µm | KEEP 56 µm | CONCH 56 µm |
|---|---|---|---|---|
| `tumor_core` | 1.00 | 0.61 | 1.00 | 0.35 |
| `stroma` | **0.79** | 0.52 | 0.63 | 0.09 |
| `normal_alveolar` | 0.12 | 0.53 | 0.16 | 0.25 |
| `normal_epithelium` (1 slide; 3 / 33 tiles) | 0.00 | 0.00 | 0.21 | 0.00 |

**AUROC tumour vs all other ROIs, incl. stroma (tissue map score, range over slides):** KEEP 0.97-1.00 at both scales; CONCH 0.74-1.00 (112 µm) and 0.47-0.99 (56 µm), worst on the resection.

**KEEP, `tumor_vs_healthy`, 112 µm, cut-off set on the other three slides: fraction called tumour**

| Slide left out | `tumor_core` | `stroma` | `normal_alveolar` | `normal_epithelium` |
|---|---|---|---|---|
| resection | 1.00 | - | 0.00 | - |
| biopsy 1 | 1.00 | 0.16 | 0.00 | - |
| biopsy 2 | 0.90 | 0.17 | 0.00 | - |
| biopsy 3 | 0.75 (4 tiles) | 0.00 | - | 0.00 (3 tiles) |

Reading:

- The wording matters more than the model. With the `epithelium` set KEEP and CONCH are about equal; with the lung-specific and generic sets CONCH is much worse.
- The KEEP `lung_specific` map over-calls tumour in stroma. A learned cut-off mostly fixes this, but the `epithelium` set does as well without one.
- 56 µm tiles do not help KEEP; they lose tumour recall on biopsies 1 and 2 (0.74 and 0.71).
- The best prompt set and `tumor_vs_healthy` were picked after seeing all scores, so these numbers are slightly optimistic.
- Not answered: tumour vs bronchial or reactive epithelium (one slide, 3 tiles at 112 µm) and interfaces.
