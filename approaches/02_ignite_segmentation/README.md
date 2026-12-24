# Approach 2: IGNITE segmentation (nnU-Net)

Labels every pixel of an H&E slide with one of 15 NSCLC tissue classes, including tumour, bronchial and reactive epithelium.
It uses the segmentation model that the IGNITE authors trained on their public NSCLC dataset, as released, without retraining.

## Method

- **Model:** nnU-Net, average of 5 networks (one per cross-validation fold), input at 0.5 µm/px.
- **Our version:** the released code needs an old nnU-Net fork and CUDA. `ignite_model.py` rebuilds the network in plain PyTorch and loads the released weights, so it also runs on a Mac.
- **Check:** on 3 IGNITE test images it agrees with the published predictions in more than 99.9% of pixels (`check_against_published.py`).
- **Whole slides:** windows of 768 µm with a 64 µm margin that is thrown away, half precision. This agrees with the published predictions in 97–99% of pixels.
- **Colours:** raw colours, no stain normalisation. None of the established methods helps (next section).
- **Two adjustments for our slides**, only used by the pipeline (`segment(..., tuned=True)`):
  - Alveolar tissue gets 10 times its probability. IGNITE misses much of it, but what it calls alveolar nearly always is.
  - Necrosis becomes blood where IGNITE's blood probability is not negligible (over 3%, averaged over about 50 µm). Blood clot looks like necrosis to IGNITE.

## Which settings are best?

Tested on 2026-12-24 on 172 windows of 640 µm around the annotated areas of all 42 slides. The first two columns are the epithelial nuclei with the right label after the whole pipeline (31 slides), the others the annotated area found by IGNITE (17 and 14 slides).

| Setting | Tumour right | Healthy epithelium right | Necrosis | Alveolar |
|---|---|---|---|---|
| **As released: raw colours, 0.5 µm/px** | 87% | 95% | 71% | 74% |
| Macenko | 87% | 95% | 62% | 75% |
| Vahadane | 75% | 90% | 70% | 70% |
| Reinhard | 87% | 95% | 65% | 72% |
| Glass made white | 87% | 95% | 70% | 75% |
| Stain strength as in IGNITE | 87% | 95% | 58% | 74% |
| Zoom 0.43 µm/px | 87% | 95% | 71% | 74% |
| Zoom 0.6 µm/px | 86% | 95% | 73% | 76% |
| Average with a rotated image | 87% | 95% | 71% | 75% |
| Average of 7 settings (7 times slower) | 87% | 95% | 71% | 77% |

- All settings use the alveolar weight. Differences of 1 to 2 points are within the noise.
- The stain was matched to 6 IGNITE training images, estimated once per slide.
- **Correction:** the test of 2026-12-23 used a faulty Reinhard version (matched per RGB channel, some slides turned yellow). `stain.py` and the table now have the published version in LAB colour space. The conclusion stays the same.

| Adjustment | Before | After | Price |
|---|---|---|---|
| Alveolar weight 10 | 54% of alveolar tissue found | 74% | below 1% of tumour, stroma, healthy epithelium and necrosis becomes alveolar |
| Clot rule | 10 pieces that look like clot (7 slides): all necrosis | 25% of their area still necrosis | annotated necrosis found: 72% to 70%, nearly all on one slide |

The clot pieces were picked by eye and are not annotated, so this rule still has to be confirmed. Two whole biopsies support it: the largest pieces that became blood consist of red blood cells, and on the neighbouring section only 7% of the predicted blood is panCK+.

## Run

1. Download `models.zip` from [Zenodo 15674785](https://zenodo.org/records/15674785) (2.1 GB) and unpack it into `data/ignite/` (git-ignored).
2. List the slides in `config/local.yaml`.
3. Run:

   ```
   python approaches/02_ignite_segmentation/run_ignite.py                  # all slides
   python approaches/02_ignite_segmentation/run_ignite.py --only slide_a     # one slide
   python approaches/02_ignite_segmentation/run_ignite.py --results-only   # only redo pictures and tables
   ```

A biopsy takes 5–9 minutes on an M3 Pro. Slides that are already done are skipped.

## Outputs

`outputs/02_ignite_segmentation/results/` (git-ignored). Open `report.html` first; the files are described in `common/results.py`.

The IGNITE classes are renamed to the TSPC annotation names: bronchial epithelium = `healthy_epithelial`, reactive epithelium = `healthy_reactive`, alveolar tissue = `healthy_alveolar`, inflammation = `lymphatic_stroma`.

## Known limits

- On the authors' own test set the model finds 90% of tumour, but only 59% of bronchial and 50% of reactive epithelium. Most of what it misses is called stroma (table in `PLAN.md`).
- It was trained on 3DHistech and Aperio scans; ours are Hamamatsu.
- Licence: the dataset is CC BY-NC-SA 4.0, the code Apache-2.0. No licence is stated for the weights.

## Results log

### All 42 whole slides (2026-12-23)

Share of the tissue inside the annotated areas, averaged over slides. CONCH (approach 1) on the same areas for comparison.

| Annotated as | Slides | IGNITE: right | IGNITE: called tumour | CONCH: right | CONCH: called tumour |
|---|---|---|---|---|---|
| tumour | 42 | 73% | – | 92% | – |
| healthy epithelium | 31 | 31% | **32%** | 91% | **6%** |
| healthy alveolar | 14 | 60% | 1% | 94% | 2% |
| necrosis | 17 | 66% | 7% | 82% | 12% |
| stroma | 40 | 93% | 2% | 7% | 33% |

- **Main problem:** normal epithelium is called tumour. Of the pixels in healthy epithelium that IGNITE calls epithelium at all, 49% are called tumour (CONCH: 6%). It happens on clearly ciliated bronchial lining, and equally on both scan types (47% and 54%).
- **Tumour is rarely missed as healthy:** 99% of the epithelium it finds in tumour areas is called tumour.
- **Outlines are good:** epithelium is separated from stroma along the real border. The areas were drawn roughly and contain some stroma, so part of the "stroma" answers in tumour (23%) and healthy epithelium (34%) is correct. The "right" column is therefore too low for IGNITE, and CONCH, with one class per 112 µm tile, does not have this disadvantage.
- Stroma counts as right for stroma, inflammation and muscle; healthy epithelium for bronchial and reactive epithelium.
- The CONCH words were chosen on these same slides; IGNITE was not adapted at all.
