# Approach 3: SPIDER-thorax

A ready-made lung tissue classifier from HistAI. It gives every 112 µm tile one of 14 classes and also looks at the tiles around it.

## Method

- **Model:** Hibou-L image encoder plus a small attention layer over 5 × 5 tiles (224 px at 0.5 µm/px). Applied as released, no training.
- **Our version:** `spider_model.py` builds it from standard `transformers` classes and loads the released weights. No code from the model repository is run and no separate environment is needed.
- **Whole slides:** every tile is encoded once and shared by its neighbours. Neighbours without tissue all get the features of one glass-coloured tile.

| SPIDER class | Our class |
|---|---|
| Tumor non-small cell, Tumor small cell, Tumor soft | `tumor` |
| Alveoli | `healthy_alveolar` |
| Bronchial glands | `healthy_epithelial` |
| Fibrosis, Chronic inflammation + fibrosis, Vessel, Pleura, Pigment | `stroma` |
| Lymph node | `lymphatic_stroma` |
| Detritus | `necrosis` |
| Hemorrhage | `blood` |
| Bronchial cartilage | `cartilage` |

**Main limit: there is no class for healthy bronchial epithelium**, only for glands. The model has to call it something else; `original_classes.csv` shows what.

## Run

1. Request access to [histai/SPIDER-thorax-model](https://huggingface.co/histai/SPIDER-thorax-model) and run `hf auth login`. The weights (1.2 GB) are downloaded on first use.
2. `python approaches/03_spider_thorax/run_spider.py` (`--only slide_a` for one slide, `--results-only` to redo pictures and tables)
3. Quick test on annotated tiles only, about 25 min for 42 slides: `python approaches/03_spider_thorax/run_spider.py --annotated 6`

## Outputs

`outputs/03_spider_thorax/`: `results/report.html` (same package as the other approaches), `original_classes.csv` (the 14 original classes per annotated class), `tiles/` (scores per tile). The quick test writes `annotated_tiles.csv` and `annotated_tiles_classes.csv`.

Licence of the weights: CC BY-NC 4.0.

## Results log

**2026-12-23, first tests: the released classifier does not work on our slides.** It calls almost everything `Pleura`.

- 46 annotated tiles from 9 slides with their real surroundings: 40 called `Pleura`, including all 15 tumour tiles.
- 420 annotated tiles from 14 slides, each tile used as its own surroundings: 3 of 123 tumour tiles called `Tumor non-small cell`, 91 `Pleura`.
- Not an error in our version: the steps match the released code, GPU and CPU agree, and the attention layer recomputed by hand gives the same scores.
- Not the staining strength: white glass, paler, darker and less blue images still give `Pleura`.
- Others see the same kind of failure: on TCGA lung slides most tissue became `Pigment` ([issue 1](https://github.com/HistAI/SPIDER/issues/1), unanswered).
- The image encoder (Hibou-L) is fine. A simple classifier trained on its features finds 89% of tumour, 88% of healthy epithelium and 94% of alveolar tiles on slides it was not trained on (stroma 77%, necrosis 38%; same 420 tiles).

**Skipped for now**, so there are no whole-slide results. Not checked: SPIDER's own training images, which need separate access.
