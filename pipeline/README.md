# H&E → tissue labels on the mIF

| Step | What | Where | Status |
|---|---|---|---|
| 1 | Register the H&E to the mIF with VALIS; saves the transform and the part of the H&E that the mIF covers | `run_valis.py` in TSPC_NSCLC_ICB | exists |
| 2 | **Predict tissue classes on the original H&E → GeoJSON** | [predict_he.py](predict_he.py) | **this folder** |
| 3 | **Move the GeoJSON outlines to mIF pixels** | [geojson_to_mif.py](geojson_to_mif.py) | **this folder** |
| 4 | Label the mIF cells from the outlines | `transfer_geojson_adata` in TSPC_NSCLC_ICB | exists |

The prediction runs on the original H&E, not on the warped image: only the outlines are moved, so the models see untouched pixels. **All slides at once, on the cluster:** [slurm/README.md](slurm/README.md). Step 2 only needs step 1 for the covered area (`--crop`); without it the whole slide is predicted. The registration only writes that file when the H&E is much larger than the mIF.

## Step 2: prediction

```bash
conda activate he_classification
python pipeline/predict_he.py slide.ndpi --out predictions --crop <registration>/<sample>/he_crop/<slide>_autocrop.json
```

1. **IGNITE** segments the tissue (stroma, necrosis, alveolar tissue, muscle, ...).
2. **NuLite** finds the nuclei. Only their positions are used.
3. **CytoFormer** scores every nucleus: tumour, healthy epithelium or other.
4. Epithelium is what either the nuclei or IGNITE outline as epithelium, because each finds parts that the other misses. The nuclei decide tumour or healthy, averaged over the neighbourhood, so single mislabelled nuclei are outvoted; an area is only healthy if a narrower average does not clearly say tumour. The finished epithelium grows by 10 µm, so that it still fits on the next section. All other classes come from IGNITE, with two adjustments: more weight for alveolar tissue, and necrosis that is probably blood clot becomes `blood`. IGNITE's necrosis and blood are never overwritten by the nuclei.

**Output**
- `<slide>.geojson`: one annotation per region, in level-0 pixels of the whole H&E slide (also with `--crop`), with the TSPC class names. Opens in QuPath.
- `<slide>_nuclei.csv`: position and probabilities of every scored nucleus.
- `<slide>_ignite.npz`: IGNITE's label map.
- `<slide>_summary.json`: settings, mm² per class, minutes per step.

The nuclei and the IGNITE map are the slow part. If they are there, a second run only draws the regions again (12 s, no GPU, same result). A new cut-off can so be applied to finished slides.

**`--fast`** (**not the default**) uses only IGNITE's outline and scores one nucleus per 30 µm inside it. A small biopsy took 29 min on the Mac, biopsies of similar size take about 70 min with the default.

## How good is it?

Every nucleus was scored in 71 spots of 0.4–0.8 mm on annotated areas (2026-12-24). A nucleus is right if it lies inside a region with the right name, the way the mIF transfer reads the regions. Tumour and healthy epithelium: epithelial nuclei, mean over 31 slides. Alveolar and necrosis: area, 8 slides each.

| | Tumour | Healthy epithelium | Healthy called tumour | Alveolar | Necrosis |
|---|---|---|---|---|---|
| **Default** | 87% | 95% | 4% | 82% | 85% |
| **Default, section shifted by 20 µm** | 86% | 93% | 4% | | |
| `--fast` | 86% | 83% | 4% | 89% | 85% |
| IGNITE alone | 91% | 39% | 42% | 79% | 84% |
| Version of 2026-12-23 | 85% | 93% | 4% | 75% | 84% |
| Version of 2026-12-23, shifted by 20 µm | 80% | 84% | 3% | | |

- **Weak:** the errors sit on few slides. On 3 of 31 slides less than half of the tumour nuclei are right, because CytoFormer takes the tumour cells for macrophages (2 slides) or healthy epithelium (1 slide). No setting that we tested repairs this.
- **Necrosis:** one of the 8 slides is missed completely (called stroma and keratin).
- The cut-off and the settings were chosen on the same slides.

### Whole biopsies

| | Tissue | Nuclei | Time on the Mac | Tumour | Healthy epithelium | Alveolar | Necrosis |
|---|---|---|---|---|---|---|---|
| Biopsy A | 7.5 mm² | 33,000 | 71 min | 96% | not annotated | 67% | 88% |
| Biopsy B | 9.6 mm² | 28,000 | 72 min | 90% (before: 82%) | 85% (before: 66%) | 97% (before: 93%) | not annotated |
| Biopsy C | 18.3 mm² | 122,000 | 4 h | 80% (IGNITE alone: 72%) | 99% (IGNITE alone: 21%) | not annotated | 70% |

Times with other jobs running. Results: share of the annotated area with the right name; "before" is the version of 2026-12-23. No healthy tissue was called tumour. All files open in QuPath.

- **Necrosis or clot:** on biopsy B most of the "necrosis" was blood clot, with red blood cells visible at high magnification. The new rule moves it to `blood` (necrosis 1.1 → 0.4 mm²). Some fibrin is still called necrosis.
- **Biopsy C, tumour called healthy:** 8% of the annotated tumour area, nearly all in one of nine outlines (44% of it healthy). A lower cut-off corrects it: 26% at 0.0006, 0% at 0.0002, with healthy epithelium still at 99% on this slide. Over all test slides the lower cut-offs do cost healthy epithelium, so this belongs to the open decision on the cut-off.
- **Known errors:** single pieces of tumour are called healthy epithelium where many inflammatory or dying cells lie between the tumour cells, and loose cells next to the tissue are often called necrosis.

### Check against the real panCK stain

Biopsy A has a registered mIF of the neighbouring section. The predicted regions were moved onto it with the existing VALIS transform. The panCK limit separates clearly positive tissue from the rest.

| Predicted region | Clearly panCK+ |
|---|---|
| Tumour | 82% |
| Healthy epithelium | 49% |
| Alveolar | 22% |
| Stroma | 15% |
| Blood | 7% |

| Epithelium broader by | panCK+ area inside the epithelium regions | panCK− area inside |
|---|---|---|
| 0 µm | 56% | 5% |
| **10 µm** | **69%** | **11%** |
| 20 µm | 75% | 18% |
| 40 µm | 82% | 33% |

Alveolar walls are panCK+ too and contain another 8% of the panCK+ area. The rest lies in regions called stroma or necrosis: the two sections differ, and the shift between them is not the same everywhere. This is why the neighbour vote in step 3 is recommended. One sample only, and it cannot tell whether panCK+ cells are tumour or healthy.

## Which mask settings are best?

Tested in the same spots, change against the version of 2026-12-23 in points (tumour / healthy epithelium), regions shifted by 10 µm:

| Setting | Change | Decision |
|---|---|---|
| **Epithelium 10 µm broader** (6, 10, 14, 20, 30 tested) | +3.2 / +3.4, at 20 µm shift +6.6 / +8.8 | **used** |
| Gaps up to 40 µm between epithelium closed | +1.9 / +1.1 | no, broader regions do more |
| Outline from 40% instead of 50% epithelial nuclei | +0.9 / +1.3, almost nothing on top of broader regions | no |
| IGNITE epithelium with 2 or 4 times its probability | +1.4 / +0.4, +2.6 / +0.7, more stroma inside | no |
| Tumour / healthy averaged over 15 to 90 µm instead of 40 µm | within the noise | no |
| **Healthy only if the average over 20 µm does not clearly say tumour** | +0.5 / 0 | **used** |
| Only nuclei of the same piece vote | within the noise | no |
| Limit for the vote of a single nucleus | only one tiny gland changes | no |
| **IGNITE's blood not overwritten by the nuclei** | 0 / 0, removes "healthy epithelium" inside blood clots | **used** |
| **IGNITE's epithelium ignored where over 30% of the nuclei are cartilage cells** | 0 / 0, removes cartilage called tumour | **used** |

**Price of the broader regions:** 10% instead of 1% of the nuclei in annotated stroma lie inside an epithelium region (22% instead of 8% after a 10 µm shift). That does not matter for panCK+ cells, but it does if immune cells are compared between tumour and stroma. `BROADER_UM` in [cell_mask.py](../common/cell_mask.py) sets the width.

The settings of IGNITE (stain normalisation, zoom, class weights) and CytoFormer are compared in their own READMEs.

## The dangerous error: tumour called healthy

Tumour cells inside a healthy region become `panCK+_healthy`. Tumour that is called stroma or macrophages does less harm, because the panCK stain still shows it. With the current settings 7.8% of the tumour nuclei lie in a healthy region (mean of 31 slides), about 90% of it on 5 slides.

| Setting | Tumour in a healthy region | Healthy epithelium found | Healthy called tumour |
|---|---|---|---|
| Average over 40 µm only (before 2026-12-24) | 8.3% | 94.9% | 3.9% |
| **Now: healthy only if the average over 20 µm does not clearly say tumour** | **7.8%** | **94.9%** | **3.9%** |
| Now, with cut-off 0.0006 instead of 0.0012 | 5.9% | 93.6% | 5.1% |
| Now, with cut-off 0.0004 | 5.3% | 93.0% | 5.8% |
| Now, with cut-off 0.0002 | 3.0% | 90.8% | 7.9% |
| Average over 15 or 20 µm alone | 9.5%, 9.4% | 97.3%, 97.9% | – |

- **Why the second average:** a small tumour nest directly below healthy epithelium was called healthy, because the many healthy nuclei next to it, with very certain scores, outvoted it. The rule (`label_epithelium` in [cell_mask.py](../common/cell_mask.py)) can only turn healthy into tumour. It helps on few slides, changes almost nothing on whole biopsies (0.004 mm² or less), and was chosen on the slides it is tested on (change −0.5 points, 95% interval −1.1 to −0.0).
- **A finer average alone is not better:** it makes this error a little more frequent.
- **A lower cut-off costs healthy epithelium on few slides, but there a lot:** with 0.0002 three slides lose 28 to 46 points.

## Important: the tumour cut-off

CytoFormer as released misses about two thirds of the tumour nuclei on our slides, because it nearly always prefers `Epithelium`. We therefore call epithelium tumour as soon as `p_tumor / (p_tumor + p_Epithelium)` is above **0.0012** (`TUMOUR_CUT` in [cell_mask.py](../common/cell_mask.py)):

| | Tumour nuclei found | Healthy nuclei called tumour |
|---|---|---|
| As released | 35% | 0% |
| With the cut-off | 92% | 7% |

- **TSPC slides:** nothing to do, it is used automatically and printed at the start of every run. Half or double the value changes the result by only about 2 points.
- **Keep one value for the whole cohort.** Tuned per slide, patients can no longer be compared.
- **Another cohort, scanner or stain: check it first.** Annotate some tumour and healthy epithelium on several slides, run approaches 4 and 5 on them, and choose the value like `best_cut` in [compare.py](../common/compare.py) does.

## What you need

| | Access | Size | Licence |
|---|---|---|---|
| CytoFormer | **Hugging Face token**, and access granted on the [model page](https://huggingface.co/zhihuanglab/CytoFormer) | 2.5 GB | Penn Academic Software License, non-commercial research |
| NuLite | open, downloaded automatically | 0.2 GB | Apache 2.0 / CC BY-NC-SA 4.0 |
| IGNITE | open, [Zenodo 15674785](https://zenodo.org/records/15674785): download `models.zip`, then `unzip models.zip 'models/he/*' -d data/ignite` | 2.1 GB | none stated for the weights; dataset CC BY-NC-SA 4.0 |
| VALIS | open | – | – |

- **Token:** run `hf auth login` once with a *read* token, or set `HF_TOKEN`. Never write it into a file of this repo.
- **Cluster:** compute nodes are often offline. Run the script once on a small crop where there is internet, or copy `~/.cache/huggingface/hub`, then set `HF_HUB_OFFLINE=1`. No token is needed after that.
- **Environment:** Python 3.11 with torch, torchvision, timm, lazyslide-models, openslide-python, opencv, scipy, shapely, pandas, matplotlib, pyyaml, huggingface_hub. VALIS stays in its own environment, the two only share files.
- **GPU:** needed for whole slides. CytoFormer is the slow part: ~9 nuclei/s on an M3 Pro.

## Step 3: moving the outlines

```bash
conda activate valis
python pipeline/geojson_to_mif.py predictions/<slide>.geojson --registration <valis results>/<sample> --out on_mif
```

Uses the registrar pickle that VALIS saved; `best_run.json` names the right one. For a registration made in another way: `--registrar <file>.pickle --sample <imageid>`, and `--crop` if only a part of the H&E was registered.

1. Cut the regions to the part of the H&E that was registered.
2. Add a point every 20 µm on long edges, so that they bend with the non-rigid transform. Without them most edges are fine (0.1 µm), but one was 15 µm off.
3. H&E pixels → crop pixels (also undoes the mirroring) → mIF pixels, all points in one VALIS call.
4. Repair outlines that cross themselves, otherwise QuPath refuses the whole file. Save as `<imageid>.geojson`.

It stops if the sample has no usable registration, has fewer than 20 matches, or was registered with another H&E.

**Tested on biopsy A:** 458 of 459 regions moved in 12 s, 4 repaired, QuPath opens the file. In `transfer_geojson_adata` all artificial cancer cells in healthy regions become `panCK+_healthy`, none in carcinoma or necrosis. Cropped and mirrored registrations were only tested with a made-up transform.

**Recommended after the transfer, not built:** a panCK+ cell outside every epithelium region takes the majority label of the panCK+ cells within 30–60 µm that have one. The panCK stain shows where the epithelium is, so the regions only have to say which kind. In a simulation this keeps healthy epithelium at 95% and tumour at 87% even with a 40 µm shift, instead of 82% and 82% with the regions alone.

### `carcinoma` is not the hand-drawn `tumor`

In TSPC the hand-drawn `tumor` and `adjacent_healthy` are **regions of interest**: they say which part of the section is analysed, with everything in it. Our `carcinoma` is a **tissue class**: only the tumour nests. So `carcinoma` must not be renamed to `tumor` or added to lists that contain `tumor`. Tested with the unchanged TSPC code:

| GeoJSON for the transfer | What happens |
|---|---|
| Hand-drawn only (now) | as before |
| Predicted only | No cell is in `tumor` or `adjacent_healthy`. `xgboost_apply.py` still predicts all cells, but scales the markers on all cells of the image instead of these two regions, so phenotypes can shift (it prints a warning). Steps that select `tumor` (`subset_to_tumor_compartment`, `patient_report.py`, `power_analysis.py`, `pheno_qc.py`) find no cells |
| Both in one file | The regions of interest stay as they are. Cancer cells in predicted healthy epithelium or alveolar tissue become `panCK+_healthy`, necrosis is cut out. `carcinoma` and `stroma` are not visible, because `tumor` wins |

- **Healthy regions never get a compartment**, their cells are only relabelled.
- **Cartilage counts as healthy too:** `spatial_annotation.py` relabels cancer cells in `cartilage` by default. In our test spots no tumour nucleus lies in a cartilage region.
- **No equivalent for `adjacent_healthy`:** the predicted classes cannot tell stroma next to the tumour from stroma in a large healthy piece of tissue. Without hand-drawn regions such pieces are part of the analysis. Not necessarily wrong, but different from now.

**To use the predicted regions instead of the hand-drawn ones (idea of 2026-12-24, not built):**

- **xgboost: exclude instead of include.** The reference for the marker scaling becomes every cell that is not in `necrosis`, `artifact`, `blood`, `mucus`, `adipose`, `cartilage`, `fibrin` or `appendix`. Cells without a compartment have to stay in, because all cells in healthy regions are among them. `xgboost_apply.py` and `marker_xgb_apply.py` need this, `pheno_qc.py` the same for its selection. Check it on samples with hand-drawn regions: the cell types should hardly change.
- **Artifacts stay hand-drawn.** They are damage on the mIF, which the H&E does not show. Copy the `artifact` regions of the old file into the predicted one: `artifact` wins over all other compartments, no code change needed (tested with made-up regions). New samples still need somebody to draw them.

## Plan

1. From 2027-01-04: step 2 on all H&E slides on the cluster, see [slurm/README.md](slurm/README.md).
2. Separately: VALIS, until it works on most samples. Then step 3.
3. Check the labels against the hand-drawn compartments and the panCK+ cells, and decide how the two fit together.
4. Subworkflow of tanevskilab/tspc.

Files to port: `predict_he.py`, from `common/` `cells.py`, `cell_mask.py`, `results.py`, and from `approaches/` `ignite_model.py`, `run_ignite.py` (+ `stain.py`), `run_nulite.py`, `run_cytoformer.py`. Most of `results.py` and `cells.py` is reporting and scoring that the pipeline does not need.
