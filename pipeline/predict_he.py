"""One H&E slide in, one GeoJSON out: carcinoma, healthy epithelium, necrosis, stroma, alveolar tissue, ...

    python pipeline/predict_he.py slide.ndpi --out predictions
    python pipeline/predict_he.py slide.ndpi --out predictions --crop <registration>/he_crop/<slide>_autocrop.json

1. IGNITE segments the tissue.
2. NuLite finds the nuclei.
3. CytoFormer scores every nucleus as tumour, healthy epithelium or other.
4. Epithelium is what the nuclei or IGNITE outline as epithelium. The nuclei decide whether it is tumour or healthy
   (common/cell_mask.py). Everything else keeps the IGNITE class.
   Tumour or healthy depends on TUMOUR_CUT in that file: important, read the note there before using a new cohort.

--crop predicts only the part of the slide that the mIF covers (box saved by the registration, level-0 pixels).
--fast (not the default, misses more healthy epithelium) uses only IGNITE's outline and scores one nucleus per 30 µm inside it.

Output in --out:
  <slide>.geojson       QuPath annotations in level-0 pixels of the whole H&E slide, also with --crop
  <slide>_nuclei.csv    position and CytoFormer probabilities of every scored nucleus
  <slide>_ignite.npz    IGNITE's label map
  <slide>_summary.json  settings, mm² per class, minutes per step
The nuclei and the IGNITE map are the slow part. If they are there, only the regions are drawn again, in seconds and
without a GPU: this is how a new TUMOUR_CUT is applied to finished slides. --redo starts from zero.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "common"), *(str(ROOT / "approaches" / a) for a in ("02_ignite_segmentation", "04_nulite", "05_cytoformer"))]
import run_cytoformer  # noqa: E402
import run_nulite  # noqa: E402
from cell_mask import IGNITE_EPITHELIUM, TUMOUR_CUT, broaden, cartilage, combine, label_epithelium, outline_from_nuclei  # noqa: E402
from cells import STEP, cells_in_tiles  # noqa: E402
from ignite_model import default_device, load_models  # noqa: E402
from results import MAP_MPP, NAMES, OUTPUT_NAME, Slide, for_export, write_geojson  # noqa: E402
from run_ignite import segment  # noqa: E402

FAST_UM = 30


def write(path, save):
    """A half-written file never has the final name."""
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "wb") as f:
        save(f)
    temporary.replace(path)


def tiles_with(mask):
    """Tiles (row, col of the 112 µm grid) that contain a True pixel."""
    rows, cols = np.nonzero(mask)
    return np.unique(np.c_[rows // STEP, cols // STEP], axis=0)


def score_nuclei(slide, where, area, fast, device, readers):
    """CytoFormer probabilities of the nuclei in all tiles that touch `where`."""
    model = run_nulite.load_model()
    model.model.to(device)
    cells, _ = cells_in_tiles(slide, tiles_with(where), model, run_nulite.CLASSES, 512, device, batch_size=16 if device == "cuda" else 4)
    cells["row"], cells["col"] = (cells["y"] / slide.scale).astype(int), (cells["x"] / slide.scale).astype(int)
    cells = cells[(cells["row"] < area.shape[0]) & (cells["col"] < area.shape[1])]
    cells = cells[(where if fast else area)[cells["row"], cells["col"]]]
    if fast:
        cells = cells.groupby([cells["row"] * MAP_MPP // FAST_UM, cells["col"] * MAP_MPP // FAST_UM]).head(1)
    print(f"{len(cells)} nuclei to score", flush=True)
    if cells.empty:
        return cells.assign(p_tumor=[], p_Epithelium=[], p_Chondrocyte=[])
    model = run_cytoformer.load_cytoformer()
    model = (model if device == "cpu" else model.half()).to(device)
    scores = run_cytoformer.run(slide, cells.assign(annotation=""), model, batch_size=64 if device == "cuda" else 16, readers=readers)
    return pd.concat([cells[["x", "y", "row", "col"]].reset_index(drop=True), scores.filter(like="p_")], axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("slide", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--crop", type=Path, help="JSON with x0, y0, w, h of the part to predict")
    parser.add_argument("--fast", action="store_true", help="not the default, see above")
    parser.add_argument("--redo", action="store_true", help="do not reuse the saved nuclei and IGNITE map")
    parser.add_argument("--readers", type=int, default=4, help="threads that read the slide")
    parser.add_argument("--device", default=default_device())
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    slide = Slide({"slide_path": args.slide})
    file = lambda ending: args.out / f"{slide.name}{ending}"
    area, box, minutes, start = np.ones(slide.shape, bool), None, {}, time.time()
    if args.crop:
        box = json.loads(args.crop.read_text())
        x0, y0, x1, y1 = (round(v / slide.scale) for v in (box["x0"], box["y0"], box["x0"] + box["w"], box["y0"] + box["h"]))
        area[:] = False
        area[max(y0, 0):y1, max(x0, 0):x1] = True
        slide.tissue = slide.tissue & area  # every step below only looks at tissue
    print(f"{slide.name}: {slide.tissue.sum() * MAP_MPP ** 2 / 1e6:.1f} mm² tissue, tumour cut-off {TUMOUR_CUT}", flush=True)

    def finished(step):
        nonlocal start
        minutes[step], start = round((time.time() - start) / 60, 1), time.time()

    # saved results only count for the same part of the slide and the same mode
    mode = json.dumps({"crop": box and [box[k] for k in ("x0", "y0", "w", "h")], "fast": args.fast})
    saved = None if args.redo or not file("_ignite.npz").exists() else np.load(file("_ignite.npz"))
    if saved is not None and str(saved["mode"]) == mode:
        ignite = saved["labels"]
        print("IGNITE map reused", flush=True)
    else:
        file("_nuclei.csv").unlink(missing_ok=True)
        models = load_models(ROOT / "data" / "ignite", device=args.device)
        ignite = segment(slide, [m if args.device == "cpu" else m.half() for m in models], tuned=True)
        del models
        write(file("_ignite.npz"), lambda f: np.savez_compressed(f, labels=ignite, mode=mode))
        finished("ignite")
    ignite_epithelium = np.isin(ignite, IGNITE_EPITHELIUM) & slide.tissue
    if file("_nuclei.csv").exists():
        print("scored nuclei reused", flush=True)
    else:
        cells = score_nuclei(slide, ignite_epithelium if args.fast else slide.tissue, area, args.fast, args.device, args.readers)
        write(file("_nuclei.csv"), lambda f: cells.round(6).to_csv(f, index=False))
        finished("nuclei")
    cells = pd.read_csv(file("_nuclei.csv"))  # always from the file, so that drawing again gives the same regions

    outline = ignite_epithelium & ~cartilage(cells, slide.shape)
    if not args.fast:
        outline = outline | outline_from_nuclei(cells, slide.shape, slide.tissue)  # each finds epithelium that the other misses
    labels = for_export(slide, broaden(combine(ignite, label_epithelium(outline, cells))))
    count = write_geojson(file(".geojson"), labels, slide)
    finished("regions")
    mm2 = np.bincount(labels[slide.tissue], minlength=len(NAMES)) * MAP_MPP ** 2 / 1e6
    if len(minutes) == 1 and file("_summary.json").exists():  # only drawn again: keep the times of the slow steps
        minutes = {**json.loads(file("_summary.json").read_text())["minutes"], **minutes}
    summary = {"slide": slide.name, "tumour_cut": TUMOUR_CUT, **json.loads(mode), "tissue_mm2": round(float(slide.tissue.sum()) * MAP_MPP ** 2 / 1e6, 2), "nuclei": len(cells),
               "annotations": count, "minutes": minutes, "mm2": {OUTPUT_NAME.get(n, n): round(float(a), 3) for n, a in zip(NAMES, mm2) if a > 0 and n != "none"}}
    write(file("_summary.json"), lambda f: f.write(json.dumps(summary, indent=1).encode()))
    print(f"{count} annotations -> {file('.geojson')}, minutes: {minutes}")


if __name__ == "__main__":
    main()
