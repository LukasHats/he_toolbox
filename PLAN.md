# he_toolbox: plan and priorities

## Goal

Tissue and cell classification on H&E, starting with NSCLC.

- The hardest question is carcinoma cells vs non-neoplastic epithelium.
- The "easy" classes (stroma, necrosis, lymphoid, alveolar, ...) are predicted alongside it.

**End goal:** an automatic pipeline for our H&E slides next to the mIF.

1. H&E → tissue map (+ cell classes where useful).
2. Register the H&E to the mIF with VALIS (TSPC `run_valis.py`).
3. Transfer the labels onto the mIF cells. This replaces the hand-drawn QuPath polygons that currently set compartments and relabel panCK+ cells as `panCK+_healthy`.
   - The transfer step mostly exists already: TSPC `he_embedding_to_mif.py` warps mIF cell centroids into H&E pixels and joins them to H&E tiles.
   - Swapping the embedding for class probabilities gives each mIF cell a predicted compartment.

**Working mode:**

- Approaches are added **one at a time**, in the order of the priority list below.
- Each approach has its own folder `approaches/NN_name/` with a notebook and a README (method, how to run, outputs, results log).
- Every approach writes the same results package (`common/results.py`) to `outputs/<approach>/results/`:
  - overview of the whole tissue, H&E next to the prediction
  - area per class
  - performance on the ROIs
  - a QuPath GeoJSON per slide: annotations with the TSPC names, readable by the TSPC function that labels the mIF cells
- The result is looked at before moving on. Decisions are logged in this file.
- A proper multi-patient benchmark comes later, on the cluster.

Status (2026-12-24):

- ROIs drawn on all 4 local slides (40 ROIs, see section 3).
- #1 done on these ROIs (KEEP + CONCH, 112 and 56 µm tiles). Best: the malignant/benign `epithelium` prompts without any cut-off (112 µm: 98–99% of tumour tiles found, 8–13% of stroma and 0–2% of alveolar tiles called tumour, KEEP and CONCH alike). The lung-specific prompts over-call tumour in stroma. Details: approach README.
- #2 IGNITE runs on the Mac and agrees with the authors' published predictions. A pixel-level model instead of one label per tile.
- #1 (CONCH) and #2 are done on 42 whole slides: the 4 local ones and 38 annotated TSPC slides (section 3). Healthy epithelium called tumour: CONCH 6%, IGNITE 32%. IGNITE is far better on stroma (2% called tumour, CONCH 33%) and has real outlines. Tables: approach READMEs.
- KEEP vocabularies are compared on the annotations of all these slides (`benchmark_prompts.py`); the same for CONCH (`search_prompts.py`). Both models are equal on tumour, healthy tissue and necrosis; CONCH calls less stroma tumour (32% vs 48%), so CONCH is used for the QuPath files. KEEP and IGNITE are not combined (decided 2026-12-22).
- #4 and #5 are done on the annotated areas. All approaches on the same nuclei: `common/compare.py`, table in the README of approach 5. CytoFormer with a lower cut-off equals CONCH on tumour vs healthy epithelium, works per cell and calls only 3% of nuclei in stroma tumour.
- **Settings of the pipeline tested again (2026-12-24):** 8 inputs for IGNITE (Macenko, Vahadane, Reinhard, zoom, rotation, ...) and 8 for CytoFormer: nothing beats the released settings. Used from now on: epithelium 10 µm broader, more weight for alveolar tissue, a rule that turns probable blood clot from necrosis into blood, IGNITE's blood protected like its necrosis, and a rule against cartilage called tumour. Tables: READMEs of approaches 2 and 5 and of [pipeline/](pipeline/README.md).
- **Whole biopsies with the final settings (2026-12-24):** 90–96% of the annotated tumour right, no annotated healthy tissue called tumour. On the biopsy with a registered mIF, 82% of the predicted tumour area is clearly panCK+ in the neighbouring section, stroma 15%, blood 7%.
- **Reviewed by the user (2026-12-24):** whole biopsies, examples and the regions on the mIF are good, nothing to change there. The tumour label is now called `carcinoma` in all output files.
- **Rule for every further change (2026-12-24):** the dangerous error is calling something healthy that is not. Other classes matter less, except necrosis. No changes for single failures that could cost overall performance.
- **Next: all H&E slides on the cluster from 2027-01-04** (login closed until then). Scripts and a guide for the first day are ready: [pipeline/slurm/README.md](pipeline/slurm/README.md).
- A throwaway smoke test of #4 (NuLite) ran outside the repo under lazyslide 0.13; see #4.

---

## 1. Priority list

| # | Approach | Level | Runs on | Blocker | Status |
|---|---|---|---|---|---|
| 1 | Text-prompt zero-shot: KEEP + CONCH (PLIP / QuiltNet possible) | region | Mac | – | done on 42 slides (2026-12-23), CONCH in use |
| 2 | nnU-Net trained on IGNITE (public NSCLC dataset): semantic segmentation, 16 classes incl. `Tumor epithelium`, `Bronchial epithelium`, `Reactive epithelium`, `Alveolar tissue` | region (pixel) | Mac | – | done on 42 slides (2026-12-23): good outlines and stroma, but 32% of healthy epithelium called tumour |
| 3 | SPIDER-thorax: supervised lung tissue classifier (14 classes) | region (tile) | Mac | – (rebuilt from standard classes, no separate env) | skipped for now (2026-12-23): released classifier calls almost everything `Pleura` on our slides |
| 4 | NuLite (PanNuke classes: `Neoplastic` vs `Epithelial`, ...); original CellViT (same classes) as cluster comparison | cell | Mac (CellViT: cluster GPU) | – | done on annotated areas (2026-12-23): 69% of healthy epithelial nuclei called cancer, not usable for this |
| 5 | CytoFormer lung head (`tumor` vs `Epithelium`) on the NuLite nuclei | cell | Mac (ROIs) | – (own loader written) | done on annotated nuclei (2026-12-23): 92% of tumour, 6% of healthy epithelium called tumour with an adapted cut-off |
| 6 | ClassPose `consep` (`Healthy` vs `Malignant epithelial`), also `conic` | cell | – | – | skipped (2026-12-23): only `consep` has these two classes, and it was trained on colorectal tissue |
| 7 | HistoPLUS (`Cancer cell` vs `Epithelial`, 14 classes) | cell | Mac | – | done on annotated areas (2026-12-23): 52% of healthy epithelial nuclei called cancer, not usable for this |
| 8 | Neighbourhood smoothing of cell calls, and combining cell class × region class | post-proc. | Mac | outputs of 4–7 | done as tumour / healthy areas (2026-12-23): CytoFormer nuclei averaged and combined with IGNITE, used in the pipeline draft, tested on 31 slides |
| 9 | Unsupervised clustering of tile embeddings | region | Mac | – | done on 42 slides (2026-12-23): separates the tissue types, but ~10 points worse than text prompts for tumour and healthy epithelium |
| 10 | PrismNet-style probe (PCA + logistic regression) on a few local annotations | region | Mac | – | dropped (2026-12-23): enough tissue models |
| 11 | Dense token probe (~7 µm map, no nucleus detection) | sub-tile | Mac | – | dropped (2026-12-23) with #10 |
| 12 | Existing Virchow2 + MLP (TSPC) applied / retrained | region | cluster | checkpoint is on the cluster | – |
| 13 | Pipeline prototype: predictions → VALIS → mIF cells, on the registered local biopsy | pipeline | cluster | mIF cell table is on the cluster | H&E prediction and moving the regions to the mIF work on the Mac ([pipeline/](pipeline/)); job arrays for all slides written, not yet run on the cluster |

**Phase 2 (cluster, after the holidays):**

- **first:** predict all H&E slides; VALIS is worked on separately until it works on most samples, then the regions are moved with the saved registrar ([guide](pipeline/slurm/README.md)); the points below only where that run shows a weakness
- then: a subworkflow of tanevskilab/tspc, so that a new mIF + H&E pair runs through automatically (planned in its own project)
- benchmark (split, ground truth, metrics)
- fine-tune IGNITE's network on our annotations, after the local benchmark (decided 2026-12-23, see #2)
- nucleus detector comparison (NuLite, CellViT, HistoPLUS, HoVer-NeXt, CellViT++)
- cell-level FM features + probe
- cell labels from the registered mIF

**Later or skipped:**

- PathoSAM + QuPath object classifier
- encoder fine-tuning
- WSSS4LUAD external check
- SRMA (skip)

### Why this order

- **1–3 first:** they need no labels, cover the easy classes, and give a region map, which is what the mIF transfer needs.
  - #1 and #3 give one label per tile. Thin structures such as bronchial epithelium are narrower than a 112 µm tile, so tiles cannot label them cleanly. The same limit applies to #12 (Virchow2 + MLP).
  - #2 labels every pixel and is trained on NSCLC with separate benign-epithelium classes, so it comes before SPIDER (decided 2026-12-22). SPIDER stays directly behind it.
- **4–7 next:** zero-shot cell-level answers to the epithelial question. They are cheap to try, but most were trained largely outside lung, so the open question is whether they call all lung epithelium "cancer".
  - NuLite and CytoFormer come first and run as a pair: NuLite finds the nuclei and gives the PanNuke baseline, then CytoFormer classifies the same nuclei.
  - Reason for the order (decided 2026-12-22): CytoFormer was recommended by the colleague and again on Reddit. Its lung head has `tumor` vs `Epithelium`.
- **8:** single-nucleus calls are noisy. Neighbourhood smoothing and the region context are expected to help (colleague's point).
- **9–11:** the supervised route with a handful of annotations. Likely the strongest locally, but it needs drawing in QuPath.
- **12–13:** need cluster data.

---

## 2. Classes

### Region level

These follow the existing TSPC QuPath annotation names, so old annotations map one to one.

| Class | Contents | TSPC names |
|---|---|---|
| `tumor`, written as `carcinoma` | carcinoma | `carcinoma` (not the hand-drawn region of interest `tumor`) |
| `healthy_epithelial` | bronchial/bronchiolar epithelium, glands | `healthy_epithelial` |
| `healthy_alveolar` | alveolar parenchyma | `healthy_alveolar` |
| `stroma` | fibrous and tumour-associated stroma | `stroma` |
| `lymphatic_stroma` | lymphoid aggregates, lymph node | `lymphatic_stroma` |
| `necrosis` | necrosis | `necrosis` |
| `mucus` / `adipose_tissue` | – | `mucus`, `adipose(_tissue)` |
| `other` | cartilage, fibrin, blood, rest | `cartilage`, `fibrin`, `other` |
| `artifact` | folds, pen, blur, crush | `artifact` |

### Cell level

`tumor_epi`, `normal_epi`, `immune`, `stromal`, `endothelial`, `other`.
Each model's native classes are mapped onto these in its notebook.

### Hard cases

- lepidic adenocarcinoma vs reactive type II pneumocytes
- squamous carcinoma vs squamous metaplasia or basal cells
- tumour cells in alveolar walls; interfaces
- biopsies and lymph-node metastases

---

## 3. Phase 1 setup (local Mac: M3 Pro, 36 GB, MPS)

- **Environment:** existing conda env `he_classification`.
  - Contents: lazyslide 0.14.0, lazyslide-models 0.2.0, wsidata 0.12, torch 2.10 with MPS, `conch` package, anndata 0.12.19, pandas 2.3.3.
  - Upgraded in place 2026-12-19:
    - lazyslide 0.13 → 0.14 (fixes, incl. BGR→RGB input to segmentation models)
    - anndata 0.12.0 → 0.12.19, which brought pandas 3.0 → 2.3.3 (anndata cannot write pandas 3 Arrow strings, so saving the store failed)
  - Changes needed later, each only when we reach that approach:
    - `transformers<5` for #3 (SPIDER's remote code imports `transformers.onnx`)
    - `cellpose` for #6
- **Slide:** a local 40× resection. It has a large tumour mass plus alveolar lung at the edges, and visible tumour/normal interfaces.
  - The other local slides are biopsies.
  - The local biopsy with matching mIF and VALIS results is kept for #13.
- **ROIs:** drawn in QuPath on all 4 slides (2026-12-22), so every approach is compared on the same places. They are for checking, not for training.

  | ROI name | ROIs | Area | Slides |
  |---|---|---|---|
  | `tumor_core` | 17 | 1.65 mm² | 4 |
  | `normal_alveolar` (rough, includes vessels) | 9 | 8.12 mm² | 3 |
  | `normal_epithelium` (bronchial) | 4 | 0.14 mm² | **1** |
  | `stroma` | 9 | 1.07 mm² | 3 |
  | `necrosis` | 1 | 0.02 mm² | 1 |

  - Gaps: normal epithelium on only one slide; no lymphoid, no reactive epithelium, no tumour/normal interface.
  - `normal_epithelium` ROIs include some empty glass, so leave background out when scoring segmentations.
  - To fill the gap we use the TSPC training annotations instead of drawing more (below).
- **TSPC annotations** (copied from SDS 2026-12-22): hand-drawn polygons on 65 slides, originally made to train the Virchow2 + MLP model (#12).
  - Healthy epithelium: 260 polygons, 28 mm², on 38 slides.
  - 38 of these slides are used locally: 25 chosen for healthy epithelium, 10 more patients for epithelium and necrosis, 3 for alveolar tissue. The others are large and stay on SDS.
  - #12 was trained on these annotations, so it cannot be scored on them without holding slides out. KEEP and IGNITE never saw them.
- **Local paths** (slide, ROI GeoJSON, output root) live in `config/local.yaml` (git-ignored; template `config/local.example.yaml`). This keeps sample names out of git.
- **Outputs per notebook** in `outputs/<approach>/<slide>/` (git-ignored):
  - a QuPath GeoJSON for viewing
  - a table with `x, y, class, p_<class>`
  - the lazyslide store `wsi.zarr` for reruns

### Hugging Face access

The user's account has access to:

- CONCH, CONCH v1.5, TITAN
- Prism, Prism2, Prism2-survival
- Virchow2, H-optimus-1
- HistoPLUS, SPIDER-thorax, CytoFormer

That covers everything needed for #1–#12. Not available: UNI2 and MUSK (optional, not needed).

Login on this Mac works, and all of these repos were checked as accessible for it (2026-12-22, except Prism2 / Prism2-survival: not checked).

| Needed for | Repo | Account access | Works on this Mac |
|---|---|---|---|
| #1 | `MahmoodLab/conch` | yes | yes |
| #3 | `histai/SPIDER-thorax-model` | yes | yes (+ `transformers<5`) |
| #5 | `zhihuanglab/CytoFormer` | yes | yes |
| #7 | `Owkin-Bioptimus/histoplus` | yes | yes |
| #9–12 | `paige-ai/Virchow2` | yes | yes |
| #1, #4, #6 | `Astaxanthin/KEEP`, `vinid/plip`, `wisdomik/QuiltNet-B-16`, `RendeiroLab/LazySlide-models` (NuLite), `classpose/classpose` | open | yes |
| #9 fallback | `bioptimus/H-optimus-1` | yes | cached |

### lazyslide notes (0.13 smoke test, 0.14 notebook tests)

- **Text prompts:** `tl.text_embedding(prompts, model=...)` → `tl.feature_extraction(wsi, model, tile_key=...)` → `tl.text_image_similarity(...)`. Scores land in table `<model>_<tile_key>_text_similarity`, or in `key_added`.
  - The CONCH wrapper uses the contrastive projection, so its prompt scores are valid.
  - Average the class embedding over phrasings × templates, and pass `scoring_func` = cosine × 100 before the softmax (as in the lazyslide tutorial). Without the ×100 all classes get nearly equal probabilities.
  - Score table rows follow the tile order (`obs.tile_id` = shapes `tile_id`).
- **Plotting:** `pl.tiles(color=<class column>)` mixes up category colours, and `tissue_id=None` zooms to the first tissue piece only. Draw class and probability maps with geopandas instead. QuPath export colours are correct.
- **Store:** `open_wsi(slide, store=<outputs>/wsi.zarr)` keeps the store out of the data folders; `wsi.write()` saves; reopening loads tiles, features and scores.
- **ROI-only tiling:** `pp.tile_tissues(wsi, px, mpp=..., tissue_key="rois")`, where the ROI shapes need a `tissue_id` column.
- **Cells:** `seg.cells(wsi, model="nulite" | "histoplus" | "classpose", tile_key=...)`.
  - The ClassPose variant is passed as a direct keyword (`variant="consep"`), not via `model_kwargs`; the docstring is wrong.
  - `extract_features=True` returns per-cell token features.
- **Dense tokens:** `tl.feature_extraction(..., dense=True)` gives per-token features (for #11).
- **Export:** `io.export_annotations(wsi, key, classes=..., file=...)` writes QuPath GeoJSON.

---

## 4. Approach notes

### #1: Text-prompt zero-shot (region)

- Score tiles (224 px at 0.5 µm/px) against one or more prompts per class, with softmax over classes.
- Try 2–3 prompt sets:
  - specific ("lung adenocarcinoma", "normal alveolar lung tissue", "bronchial epithelium", "necrosis", "fibrous stroma", "lymphocytes", "blood")
  - generic ("tumor", "healthy tissue", "epithelium", ...)
  - several synonyms per class
- Compare KEEP with CONCH.
- Expectation: good for the easy classes, weak and prompt-sensitive for tumour vs reactive/normal epithelium.
- Notebook, method, outputs and results log: `approaches/01_text_prompt_zero_shot/`.
- First test (2026-12-19, KEEP, two small boxes at the upper-left tumour/lung edge):
  - `lung_specific` looks plausible (mostly normal_alveolar, some tumor / normal_epithelium).
  - `generic` calls alveolar lung "immune" / "blood".
  - `epithelium` called everything "benign_epithelium" (no labelled tumour in these boxes; it turned out best on the real ROIs).
- **Malignant vs benign test** (added 2026-12-19, notebook section 8):
  - Asked as a two-step binary question: epithelial tiles from the `lung_specific` map, then four fixed word pairs (malignant/benign epithelium, carcinoma/normal lung epithelium, tumor/healthy, nuclear description).
  - Scored as AUROC on epithelial tiles in labelled QuPath ROIs (`tumor_core` vs `normal_alveolar` / `normal_epithelium` / `bronchus`), against the plain tissue map as baseline. Unlabelled ROIs (e.g. `interface`) are shown per ROI.
  - Code test on 3 test boxes: AUROC 1.0 for every score, including the baseline (the easy contrast). The cut-off calls differ a lot between word pairs.
  - The real test runs on the ROIs of all 4 slides (section 3), via `run_slides.py`. Results log: approach README.
- The same ROIs and AUROC can be reused for the later approaches (#2–#11) as a small per-slide comparison.

### #2: nnU-Net trained on IGNITE (region, pixel level)

- IGNITE is a public NSCLC dataset (Radboud, Nijmegen; Spronck et al. 2025). Its authors also released the segmentation model trained on it; #2 uses that model as it is.
- The dataset itself could later serve for fine-tuning, or as a test set with bronchial and reactive epithelium from several patients for all approaches.
- **Classes (16):** Tumor epithelium, Reactive epithelium, Bronchial epithelium, Alveolar tissue, Stroma, Inflammation, Necrotic tissue, Macrophages, Erythrocytes, Mucus/Plasma/Fluids, Fatty tissue, Cartilage/Bone, Muscle, Liver, Keratinization, Background.
- **Training data:** H&E at 0.5 µm/px; 408 regions, 166 mm², 82 patients (47 adenocarcinoma, 30 squamous; 53 resections, 29 biopsies; lung plus metastases). 48 patients train, 34 test.
- **Model:** nnU-Net v1 (pathology fork), ensemble of 5 folds, 512 px patches. The published code expects CUDA, so the network is rebuilt in plain PyTorch, which also runs on MPS (approach README).
- **Published test predictions, scored by us per pixel (2026-12-22, 139 regions):**

  | True class | Recall | F1 | Called tumour | Main confusion |
  |---|---|---|---|---|
  | Tumor epithelium | 0.90 | 0.88 | – | stroma 9% |
  | Bronchial epithelium (6 patients) | 0.59 | 0.73 | 7% | stroma 16% |
  | Reactive epithelium (14 patients) | 0.50 | 0.56 | 11% | stroma 29% |
  | Alveolar tissue | 0.43 | 0.57 | < 2% | stroma 48% |
  | Stroma | 0.89 | 0.78 | 7% | – |
  | Necrotic tissue | 0.67 | 0.78 | < 2% | stroma 27% |

  - Benign epithelium that is recognised as epithelium is called benign in 86% of pixels and tumour in 14%. Tumour is almost never called benign epithelium.
  - Main weakness: benign epithelium and alveoli are missed, mostly to stroma.
- **Risk:** our slides are Hamamatsu, IGNITE was scanned on 3DHistech and Aperio.
- **Licence:** data CC BY-NC-SA 4.0, code Apache-2.0; none stated separately for the weights.
- Test on the local ROIs: fraction of each ROI per predicted class, background left out. Key number: how much of `normal_epithelium` and `normal_alveolar` is called tumour.

**Fine-tuning on our annotations (cluster, after the local benchmark; decided 2026-12-23)**

- **Why:** the pixel-level borders are already good; the weak point is healthy epithelium. Of the benign epithelium it recognises as epithelium, the released model calls 49% tumour on our slides, against 14% on the authors' test images.
- **Data:** 42 patients, about 1,400 annotated areas: tumour 104 mm², stroma 93, necrosis 40, healthy alveolar 33, healthy epithelium 22 (31 slides).
- **Training:** start from the released weights with a small learning rate. Loss only inside the annotations, everything else is ignored. More weight on healthy epithelium, colour variation for the two scan types (glass brightness about 200 and 250).
- **Test:** five patient groups; every patient is scored by a network that never saw it. Compare with the released IGNITE on the same areas.
- **First step:** one of the five networks and one patient group. Full version only if that clearly beats the released model.
- **Before training:** check doubtful annotations (one healthy epithelium area on a TSPC slide may be carcinoma). Rough outlines are learned too.

### #3: SPIDER-thorax (region)

- HistAI's supervised lung tile classifier (CC BY-NC 4.0).
- Its 14 classes: Alveoli, Bronchial cartilage, Bronchial glands, Chronic inflammation + fibrosis, Detritus, Fibrosis, Hemorrhage, Lymph node, Pigment, Pleura, Tumor non-small cell, Tumor small cell, Tumor soft, Vessel.
- The closest thing to a ready-made lung tissue map. There is no explicit bronchial-epithelium class.
- **First tests (2026-12-23):** almost every tile is called `Pleura`, tumour included. The encoder's features do separate our classes, only the released classifier fails. Details in the approach's README.

### #4: NuLite (cell), with the original CellViT as comparison

- PanNuke classes: Neoplastic, Inflammatory, Connective, Dead, Epithelial (= non-cancer epithelium).
- NuLite is a lightweight model of the CellViT family (lazyslide files it under `cellvit_family`) and runs locally.
- **Original CellViT** (TIO-IKIM, trained on PanNuke, same classes):
  - Run on the cluster GPU on the same ROIs, to see whether the bigger model separates `Neoplastic` from `Epithelial` better.
  - CellViT++ (newer, FM encoders, custom classifiers) stays in Phase 2.
- Also provides the nuclei for #5 (CytoFormer).
- **Smoke test** (same area, lazyslide 0.13): 3,177 nuclei in 37 s on MPS → 1,600 Neoplastic, 1,064 Connective, 405 Inflammatory, 98 Epithelial, 10 Dead.
  - The area looks mostly like alveolar lung, so NuLite may over-call Neoplastic. Check in QuPath.
  - lazyslide 0.14 fixed a BGR/RGB channel swap in the input to segmentation models, so this result may be affected. Re-run under 0.14.

### #5: CytoFormer (cell)

- Nucleus-centred 56 µm patch → 1536-d embedding, with organ heads.
- Trained on Xenium-derived labels; lung is its second-largest set.
- Lung head classes: `tumor`, `Epithelium`, `Lymphocyte`, `Macrophage`, `Plasma_cell`, `Stroma`, `Endothelium`, `Chondrocyte`.
- Uses the NuLite nuclei from #4 (HistoPLUS nuclei from #7 later, as an alternative).
- It is a 2026 preprint; licence still to check.
- **Feedback so far** (both anecdotal; tissue and evaluation unknown):
  - recommended by the colleague
  - a Reddit user (2026-12-22): CytoFormer and CellViT "work reasonably well" for non-cancer epithelial cells, "not fantastic"
  - Open questions to them: which organ, how it was evaluated, which CellViT checkpoint.

### #6: ClassPose (cell)

- Cellpose-SAM with a semantic cell-type head.
- `consep` (0.25 µm/px, colorectal) has `Healthy epithelial` vs `Malignant epithelial`. `conic` (0.5 µm/px) has epithelial / immune / connective classes.
- **Skipped (2026-12-23).** Checked all six released versions: only `consep` separates healthy from malignant epithelium, and it is colorectal. `conic` is colorectal, `glysac` gastric, `nucls` breast, `puma` melanoma; `monusac` covers several organs but has one class for all epithelium.

### #7: HistoPLUS (cell)

- 14 classes including `Cancer cell`, `Epithelial`, immune subtypes, fibroblasts, endothelial cells.
- Training covers six cancer types including lung. The reported epithelial F1 is low (~0.42).
- **Nucleus finder check (2026-12-23):** NuLite finds 85–88% of the HistoPLUS nuclei in tumour, healthy epithelium, stroma and alveolar tissue (66% in necrosis) and more nuclei overall. This is agreement, not ground truth. Proper test later: registered mIF, share of panCK+ cells with an H&E nucleus nearby.

### #8: Smoothing and combination

- kNN / radius smoothing of cell class probabilities.
- Combine cell class with region class: e.g. epithelial cells inside a "tumor" region vs inside "alveoli".
- Report each cell model with and without.

**Broader epithelium mask for the mIF transfer (2026-12-23: option M1 below chosen for the pipeline draft, [pipeline/](pipeline/))**

- **Why:** single-cell masks do not survive the registration error (~4–9 µm). An area does: every panCK+ mIF cell gets the label of the area it lies in, or of the nearest one within ~15 µm.
- **Option 1:** outline from IGNITE (tumour, bronchial and reactive epithelium merged), label from CytoFormer: average of the nuclei around (~50–100 µm). About one nucleus per 25 µm is enough.
- **Option 2:** CytoFormer alone: epithelial nuclei widened by 12 µm and joined, same averaging. Rougher outline, some false islands in stroma.
- **Averaging, all 42 slides** (annotated nuclei, cut-off from the other slides): tumour found 92% for single nuclei, 97% for the average within 200 µm; healthy epithelium called tumour 6% in both. Only 11 of 540 IGNITE areas contain both annotated tumour and healthy epithelium.
- **Two example spots of 1.6 × 1.6 mm:** on one, healthy epithelium called tumour falls from 49% (IGNITE) to 0% (option 1); on the other, a slide that is hard for every model, from 100% to 50%.
- **Second test, every nucleus on 7 spots of 0.8 × 0.8 mm (2026-12-23, `common/cell_mask.py`).** Epithelial nuclei with the right label after a simulated 10 µm registration shift, tumour / healthy:

  | Mask | Tumour | Healthy epithelium |
  |---|---|---|
  | A: outline from the nuclei | 78% | 96% |
  | B1: IGNITE outline, local average | 77% | 96% |
  | B2: IGNITE outline, one label per area | 68% | 96% |
  | CONCH | 92% | 88% |
  | IGNITE alone | 85% | 45% |

  - A and B1 are equal within the uncertainty of 7 slides (± 4 points). B2 is out: where IGNITE joins tumour and healthy epithelium, one of them is lost completely.
  - A needs every nucleus, B1 only about one in eight. The shift itself costs nothing with broad areas.
  - Two slides explain most of the missed tumour.
- **Final test, 31 slides (2026-12-23), same measure, tumour / healthy:** nuclei outline 83 / 95%, IGNITE outline 86 / 88%, `--fast` 87 / 84%, **both outlines together 88 / 95%**, IGNITE alone 94 / 43%, CONCH 95 / 94%.
  - **Decided:** both outlines together, label from the nuclei. +5 points on tumour (2 to 8) and no loss on healthy epithelium compared with the nuclei outline. Tumour drawn in annotated stroma rises from 4% to 9%, which does not matter for panCK+ cells.
  - 31 slides are enough to choose between these versions, not to describe rare failures: 3 slides have less than half of the tumour nuclei right.
  - CONCH is as good or better for this one question, but too coarse for outlines and calls 29% of stroma tumour. Its maps of the 42 slides can serve as a check later.
- **Other tissue classes (2026-12-23):** CytoFormer has no class for necrosis or alveolar tissue.
  - **When IGNITE's class can be trusted** (share that is really this class, every annotated class weighted the same): alveolar 100%, bronchial epithelium 99%, necrosis 97%, muscle 100%. Not trustworthy: stroma 47% (the rest is missed epithelium, alveolar tissue and necrosis) and tumour 60% (28% is healthy epithelium).
  - **Option M1, CytoFormer epithelium on top of IGNITE:** tumour / healthy from the nuclei, everything else from IGNITE; IGNITE's necrosis wins over the nuclei, because CytoFormer calls half of the dead nuclei `Epithelium`.
  - **Option M2, CytoFormer only:** a small classifier (logistic regression on the average profile of the 8 probabilities, trained on our annotations) gives stroma, necrosis and alveolar tissue. 80% right on average inside pure annotated areas of unseen slides, but the first version drew false necrosis and alveolar tissue where epithelium meets stroma. Averaging epithelial and other nuclei separately repairs most of it.
  - On the 7 spots both keep stroma clean (96% and 92% right). 
  - **Necrosis and alveolar tissue, 8 slides each (M1 with both outlines):** necrosis 84% right (7 of 8 slides above 80%, one missed completely), alveolar 59% (most of the rest are vessels, blood and macrophages inside the annotation), neither called tumour. CytoFormer only is worse on necrosis (65%).
- **Whole small biopsy, default (2026-12-23):** 72 min on the Mac for 28,000 nuclei. Healthy epithelium 66% right (IGNITE alone 33%), none called tumour; tumour 82%. Open: IGNITE's necrosis also covers what looks like blood clot / fibrin, and part of one cartilage piece stays tumour.
- **Settings tested again (2026-12-24), stricter measure** (a nucleus has to lie inside the region, before up to 15 µm away was accepted): 87% / 95% with the new settings, 85% / 93% before; with the sections shifted by 20 µm 86% / 93% and 80% / 84%.
  - Why broader regions: the mIF is another section, and a panCK+ cell just outside a healthy region would stay a cancer cell.
  - Even better, but only possible on the mIF: panCK+ cells outside all regions take the majority label of the panCK+ cells within 30–60 µm (simulated: 95% of healthy epithelium right even with a 40 µm shift). Planned for step 3.
- **Time on the Mac:** ~5 min for such a spot. Biopsies are possible, resections need the cluster.

### #9: Clustering of tile embeddings

- k-means / Leiden on tile embeddings, coloured on the slide.
- Shows which classes the encoder separates without labels. It also helps decide what to annotate for #10.
- **Result (2026-12-23, [README](approaches/09_tile_clustering/README.md)):** KEEP with 20 clusters: tumour 82%, healthy epithelium 81%, alveolar 99%, necrosis 55%, stroma 54%. Stroma is far better than with words (14%), so the embeddings contain it and #10 should get it. Cartilage is a clear cluster without annotations.

### #10: PrismNet-style probe

- Kather lab PathPrism: frozen encoder → PCA (~32) → logistic regression.
- Train on a few regions per class drawn in QuPath, **outside** the ROIs.
- Then annotate where it is uncertain (entropy map) and retrain.

### #11: Dense token probe

- Virchow2 patch tokens (16×16 per 224 px tile, 7 µm each, carrying tile context) + linear probe → ~7 µm map.
- The same tokens under each nucleus give cell-level features.

### #12: Existing Virchow2 + MLP

- Source: TSPC `src/HE` (`zs_feature_extraction.py`, `mlp_train.py`, `mlp_utils.py`, `mlp_predict.py`).
- Setup: 224 px at 0.5 µm/px; MLP 512-256-128; patient-level CV; QuPath export.
- Limits:
  - Tiles mix cell types at interfaces.
  - Training uses only tiles fully inside polygons.
  - The MLP may overfit with few patients.

### #13: Pipeline prototype (transfer to mIF)

- **Decided 2026-12-23:** register with VALIS → predict on the original H&E with option M1 of #8 (CytoFormer epithelium on top of IGNITE) → GeoJSON → move the outlines to the mIF → label cells.
- **Drafted:** `pipeline/predict_he.py` (slide in, GeoJSON out). Only predicts the part covered by the mIF if it gets the crop box of the registration. Steps, tokens and requirements: [pipeline/README.md](pipeline/README.md).
- **Checked on one 400 µm box:** same nuclei as in the tests of #8, 95% of the area with the same class (the rest is mostly small gaps that the export fills).
- **Time:** a median slide has about 200,000 nuclei, ~6 h on the Mac.
- **Models are fixed (2026-12-23):** IGNITE, NuLite and CytoFormer, scoring all nuclei, with both outlines together, as the default. `--fast` stays an option. No further tissue models (#10 and #11 dropped), that would be overengineering.
- **What matters on the mIF:** tumour vs healthy epithelium, necrosis and alveolar tissue. Stroma is not needed.
- **Order (2026-12-24):** predict all H&E slides → work on VALIS separately, until it works on most samples → move the regions to the mIF (`pipeline/geojson_to_mif.py`, tested on one biopsy) → check against compartments and panCK+ cells → subworkflow of tanevskilab/tspc.
- The moved regions work with `transfer_geojson_adata`. `carcinoma` (tissue class) is not the hand-drawn `tumor` (region of interest for the spatial analysis). How both fit together, and what happens to `adjacent_healthy`, is decided with the first results ([pipeline/README.md](pipeline/README.md)).
- **Against tumour called healthy (2026-12-24):** an area is only healthy if the averages over 40 µm and 20 µm do not disagree. A lower cut-off would reduce this error further, but costs healthy epithelium (table in [pipeline/README.md](pipeline/README.md)). It can still be changed after the cluster run, because drawing the regions again needs no GPU.
- Best H&E region model → TSPC VALIS registration → TSPC `he_embedding_to_mif.py` warp + join → predicted compartment per mIF cell.
- Compare with the hand-drawn compartments.
- Registration error is ~4–9 µm median, fine at region level.

---

## 5. Phase 2: benchmark (cluster)

- **Split:** patient-level, fixed once. No test patient is used in any fitting, including PCA. The TSPC cohort PCA must not be reused.
- **Ground truth:**
  - G1, regions: existing QuPath polygons.
  - G2, cells: warped mIF cells on the ~15 registered slides (phenotype + region label).
  - G3, hard set: pathologist-reviewed cells at interfaces and hard cases.
- **Metrics:**
  - Macro F1 over all classes plus per class.
  - For tumour vs normal epithelium: AUROC, balanced accuracy, F1 of `normal_epi`.
  - Calibration; slide-level tumour-epithelium fraction.
  - Bootstrap CIs over patients, split by subtype and sample type.
- **Also:**
  - Nucleus detector comparison (NuLite, CellViT, HistoPLUS, HoVer-NeXt; recall of mIF panCK+ cells)
  - cell-level FM features + probe
  - CellViT++ (CUDA)
  - HoVer-NeXt
  - WSSS4LUAD as an external check

---

## 6. Open questions

- Subtype mix (adenocarcinoma vs squamous) and the share of biopsies and LN samples.
- Does the mIF panel contain a marker that separates tumour from normal epithelium (beyond Ki67 and PD-L1)?
- Pathologist time for the G3 hard set?
- Licences: most models used here are non-commercial (CC BY-NC / NC-SA / NC-ND). Fine for research; check before any other use.

## 7. References

- HoVer-NeXt: https://github.com/digitalpathologybern/hover_next_inference
- SRMA / SRA: https://github.com/christianabbet/SRA
- IGNITE: https://arxiv.org/abs/2507.16855 ; https://zenodo.org/records/15674785 ; https://github.com/DIAGNijmegen/ignite-data-toolkit
- CytoFormer: https://arxiv.org/abs/2608.16718 ; https://github.com/zhihuanglab/CytoFormer
- PathoSAM: https://github.com/computational-cell-analytics/patho-sam
- PathPrism / PrismNet: https://github.com/KatherLab/PathPrism
- CellViT (original, PanNuke): https://github.com/TIO-IKIM/CellViT
- CellViT++: https://arxiv.org/abs/2501.05269
- HistoPLUS: https://github.com/owkin/histoplus ; https://arxiv.org/abs/2508.09926
- LazySlide: https://github.com/rendeirolab/lazyslide ; https://lazyslide.readthedocs.io
- SPIDER: https://huggingface.co/collections/histai/spider-models-and-datasets-6814834eca365b006389c117
- ClassPose: https://huggingface.co/classpose/classpose
- WSSS4LUAD: https://arxiv.org/abs/2204.06455
