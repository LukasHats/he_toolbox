"""SPIDER-thorax on whole slides, then the shared results package (see common/results.py).

    python approaches/03_spider_thorax/run_spider.py                  # all slides in config/local.yaml
    python approaches/03_spider_thorax/run_spider.py --only slide_a     # one slide
    python approaches/03_spider_thorax/run_spider.py --results-only   # only redo pictures and tables
    python approaches/03_spider_thorax/run_spider.py --annotated 6    # quick test: 6 annotated tiles per class and slide

Output: outputs/03_spider_thorax/tiles/<slide>.npz (scores of the 14 original classes per tile), results/ and
original_classes.csv (which of the 14 classes the annotated areas got). The quick test writes annotated_tiles.csv (scores per tile)
and annotated_tiles_classes.csv (which of the 14 classes the tiles of each annotated class got, mean over slides).
"""

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "common")]
from cells import ANNOTATED, roi_map, sample_tiles  # noqa: E402
from results import INDEX, MAP_MPP, ROI_ORDER, Slide, load_config, write_results  # noqa: E402
from spider_model import CLASSES, CONTEXT, MPP, TILE, load_spider  # noqa: E402

APPROACH = "03_spider_thorax"
STEP = int(TILE * MPP / MAP_MPP)  # tile size in map pixels
SHARED_NAME = {  # there is no class for healthy bronchial epithelium, only for glands
    "Alveoli": "healthy_alveolar", "Bronchial glands": "healthy_epithelial", "Bronchial cartilage": "cartilage",
    "Chronic inflammation + fibrosis": "stroma", "Fibrosis": "stroma", "Pigment": "stroma", "Pleura": "stroma", "Vessel": "stroma",
    "Lymph node": "lymphatic_stroma", "Detritus": "necrosis", "Hemorrhage": "blood",
    "Tumor non-small cell": "tumor", "Tumor small cell": "tumor", "Tumor soft": "tumor",
}
TO_SHARED = np.array([INDEX[SHARED_NAME[c]] for c in CLASSES], np.uint8)


def read_tile(slide, row, col):
    """RGB tile (224 px at 0.5 µm/px) of the tile grid, white outside the slide."""
    f = MPP / slide.mpp
    level = slide.osr.get_best_level_for_downsample(f)
    n = int(round(TILE * f / slide.osr.level_downsamples[level]))
    region = slide.osr.read_region((int(round(col * TILE * f)), int(round(row * TILE * f))), level, (n, n))
    rgba = np.asarray(region)
    image = np.where(rgba[..., 3:] > 0, rgba[..., :3], 255).astype(np.uint8)
    return cv2.resize(image, (TILE, TILE), interpolation=cv2.INTER_AREA)


@torch.inference_mode()
def score_tiles(slide, model, batch_size=32, all_neighbours=False, wanted=None):
    """Tiles (row, col) and their class scores: all tiles with tissue, or only the `wanted` ones.

    Neighbours without tissue are all glass. They share the features of one glass-coloured tile (all_neighbours: encode each).
    """
    device = model.head.weight.device
    rows, cols = -(-slide.shape[0] // STEP), -(-slide.shape[1] // STEP)
    padded = np.zeros((rows * STEP, cols * STEP), bool)
    padded[:slide.shape[0], :slide.shape[1]] = slide.tissue
    share = padded.reshape(rows, STEP, cols, STEP).mean((1, 3))
    tissue = np.pad(share > 0.01, CONTEXT // 2)
    grid = np.zeros(tissue.shape, np.uint8)
    wanted = np.argwhere(share > 0.01) if wanted is None else np.asarray(wanted)
    grid[tuple((wanted + CONTEXT // 2).T)] = 1
    needed = cv2.dilate(grid, np.ones((CONTEXT, CONTEXT), np.uint8)) > 0
    encode = np.argwhere(needed if all_neighbours else needed & tissue)
    glass = np.median(slide.image[~slide.tissue & (slide.image.min(-1) > 120)][::101], axis=0).astype(np.uint8)
    features = torch.zeros((*grid.shape, 1024), dtype=torch.float16)
    glass_tile = torch.from_numpy(np.broadcast_to(glass, (1, TILE, TILE, 3)).copy())
    features[:] = model.encode(glass_tile).float().cpu().half()[0]

    load = lambda batch: torch.from_numpy(np.stack([read_tile(slide, r - CONTEXT // 2, c - CONTEXT // 2) for r, c in batch]))
    batches, start = [encode[i:i + batch_size] for i in range(0, len(encode), batch_size)], time.time()
    with ThreadPoolExecutor(1) as pool:  # openslide reads the next batch while the GPU works
        upcoming = pool.submit(load, batches[0]) if batches else None
        for i, batch in enumerate(batches):
            images = upcoming.result()
            if i + 1 < len(batches):
                upcoming = pool.submit(load, batches[i + 1])
            features[batch[:, 0], batch[:, 1]] = model.encode(images).float().cpu().half()
            if (i + 1) % 100 == 0 or i + 1 == len(batches):
                print(f"  {slide.name}: {min((i + 1) * batch_size, len(encode))}/{len(encode)} tiles, {(time.time() - start) / 60:.1f} min", flush=True)

    scores = np.zeros((len(wanted), len(CLASSES)), np.float32)
    d = np.arange(CONTEXT)
    for i in range(0, len(wanted), 512):
        r, c = wanted[i:i + 512].T
        around = features[r[:, None, None] + d[:, None], c[:, None, None] + d].reshape(len(r), CONTEXT ** 2, -1)
        scores[i:i + 512] = model.classify(around.to(device, model.head.weight.dtype)).float().cpu().numpy()
    return wanted, scores


def label_map(slide, tiles, classes):
    labels = np.zeros(slide.shape, np.uint8)
    for (r, c), k in zip(tiles, classes):
        labels[r * STEP:(r + 1) * STEP, c * STEP:(c + 1) * STEP] = k
    return labels


def test_annotated(entries, model, per_class, out):
    """Score random annotated tiles of every slide with their real surroundings and write the two tables of the quick test."""
    rows = []
    for entry in entries:
        slide = Slide(entry)
        labels = roi_map(slide)
        tiles = sample_tiles(slide, labels, per_class)
        if not tiles:
            continue
        tiles, scores = score_tiles(slide, model, wanted=tiles)
        for (r, c), s in zip(tiles, scores):
            inside = labels[r * STEP:(r + 1) * STEP, c * STEP:(c + 1) * STEP]
            rows.append({"slide": slide.name, "row": r, "col": c, "annotated": ROI_ORDER[np.bincount(inside[inside > 0]).argmax() - 1],
                         "spider": CLASSES[s.argmax()], **dict(zip(CLASSES, s))})
    table = pd.DataFrame(rows)
    table.to_csv(out / "annotated_tiles.csv", index=False)
    share = pd.crosstab([table["slide"], table["annotated"]], table["spider"], normalize="index").reindex(columns=CLASSES, fill_value=0)
    mean = share.groupby("annotated").mean().reindex(ANNOTATED)
    mean.insert(0, "tiles", table["annotated"].value_counts())
    mean.insert(0, "slides", table.groupby("annotated")["slide"].nunique())
    mean.to_csv(out / "annotated_tiles_classes.csv")
    print(mean.round(2).T.to_string())
    for other in ANNOTATED[1:]:  # does the tumour score at least rank tumour above the other classes? 0.5 = chance
        two = table[table["annotated"].isin(["tumor", other])]
        print(f"tumour score, tumour above {other}: AUC {roc_auc_score(two['annotated'] == 'tumor', two['Tumor non-small cell']):.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", help="only slides whose name contains one of these")
    parser.add_argument("--results-only", action="store_true")
    parser.add_argument("--annotated", type=int, metavar="N", help="quick test on N annotated tiles per class and slide, no whole slides")
    parser.add_argument("--scores-only", action="store_true", help="no pictures and tables")
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    _, output_root, entries = load_config()
    out = output_root / APPROACH
    (out / "tiles").mkdir(parents=True, exist_ok=True)
    if args.annotated:
        chosen = [e for e in entries if not args.only or any(t in Path(e["slide_path"]).stem for t in args.only)]
        model = load_spider().to(args.device)
        return test_annotated(chosen, model if args.device == "cpu" else model.half(), args.annotated, out)
    file = lambda e: out / "tiles" / f"{Path(e['slide_path']).stem}.npz"
    todo = [e for e in entries if not args.results_only and not file(e).exists() and (not args.only or any(t in file(e).stem for t in args.only))]
    failed = []
    if todo:
        model = load_spider().to(args.device)
        model = model if args.device == "cpu" else model.half()
        for entry in todo:
            try:
                tiles, scores = score_tiles(Slide(entry), model)
                np.savez(file(entry), tiles=tiles, scores=scores, classes=CLASSES)
            except Exception as error:  # go on with the other slides
                failed.append(f"{file(entry).stem} ({type(error).__name__}: {error})")
    if not args.scores_only:
        maps, original = {}, []
        for entry in entries:
            if file(entry).exists():
                slide, data = Slide(entry), np.load(file(entry))
                best = data["scores"].argmax(1)
                maps[slide.name] = label_map(slide, data["tiles"], TO_SHARED[best])
                exact = label_map(slide, data["tiles"], best + 1)
                for roi in ROI_ORDER:
                    masks = [slide.roi_mask(g) for _, name, g in slide.rois if name == roi]
                    if masks:
                        n = np.bincount(exact[np.any(masks, 0) & slide.tissue], minlength=len(CLASSES) + 1)[1:]
                        if n.sum():
                            original.append({"slide": slide.name, "annotated": roi, "mm2": n.sum() * MAP_MPP ** 2 / 1e6, **dict(zip(CLASSES, n / n.sum()))})
        original = pd.DataFrame(original)
        original.to_csv(out / "original_classes.csv", index=False)
        print(original.groupby("annotated")[CLASSES].mean().round(2).T.to_string())
        write_results(out, "SPIDER-thorax", "Lung tissue classifier of HistAI with 14 classes, applied as released, one label per 112 µm tile. "
                      "It has no class for healthy bronchial epithelium, only for bronchial glands.", entries, maps)
    if failed:
        sys.exit("FAILED: " + "; ".join(failed))


if __name__ == "__main__":
    main()
