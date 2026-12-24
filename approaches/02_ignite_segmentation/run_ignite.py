"""IGNITE segmentation of whole slides, then the shared results package (see common/results.py).

    python approaches/02_ignite_segmentation/run_ignite.py                      # all slides in the config
    python approaches/02_ignite_segmentation/run_ignite.py --only slide_a slide_b   # slides whose name contains this
    python approaches/02_ignite_segmentation/run_ignite.py --results-only       # redo pictures and tables

Slides that already have a label map are skipped (--redo runs them again).
"""

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "common")]
from ignite_model import CLASSES, MPP, default_device, load_models  # noqa: E402
from results import INDEX, MAP_MPP, REPO_ROOT, Slide, load_config, write_results  # noqa: E402
from stain import METHODS, StainProfile, convert, glass_mask  # noqa: E402

APPROACH = "02_ignite_segmentation"
WINDOW, MARGIN = 1536, 128  # pixels at 0.5 µm/px; the margin is only context and is thrown away
CORE = WINDOW - 2 * MARGIN
FACTOR = int(MAP_MPP / MPP)
SHARED_NAME = {
    "Tumor epithelium": "tumor", "Reactive epithelium": "healthy_reactive", "Stroma": "stroma", "Inflammation": "lymphatic_stroma",
    "Alveolar tissue": "healthy_alveolar", "Fatty tissue": "adipose_tissue", "Necrotic tissue": "necrosis", "Erythrocytes": "blood",
    "Bronchial epithelium": "healthy_epithelial", "Mucus/Plasma/Fluids": "mucus", "Cartilage/Bone": "cartilage",
    "Macrophages": "macrophages", "Muscle": "muscle", "Liver": "liver", "Keratinization": "keratin",
}
TO_SHARED = np.array([INDEX[SHARED_NAME.get(c, "none")] for c in CLASSES], np.uint8)

# Adjustments for our slides (tuned=True, used by pipeline/, tests in the README)
ALVEOLAR, NECROSIS, BLOOD = (CLASSES.index(c) for c in ("Alveolar tissue", "Necrotic tissue", "Erythrocytes"))
ALVEOLAR_WEIGHT = 10  # IGNITE misses much alveolar tissue, but what it calls alveolar nearly always is
CLOT_SHARE, CLOT_UM = 0.03, 50  # necrosis becomes blood where p_blood / (p_blood + p_necrosis), averaged over this sigma, is higher


def read(slide, x, y, size):
    """RGB window at 0.5 µm/px; x, y = top left corner in 0.5 µm pixels."""
    f = MPP / slide.mpp
    level = slide.osr.get_best_level_for_downsample(f)
    n = int(round(size * f / slide.osr.level_downsamples[level]))
    region = np.asarray(slide.osr.read_region((int(round(x * f)), int(round(y * f))), level, (n, n)).convert("RGB"))
    return cv2.resize(region, (size, size), interpolation=cv2.INTER_AREA)


def slide_profile(slide, n=24):
    """Stain profile from random tissue places of the slide."""
    ys, xs = np.nonzero(slide.tissue[::32, ::32])
    pick = np.random.default_rng(0).choice(len(ys), n)
    return StainProfile([read(slide, xs[k] * 32 * FACTOR, ys[k] * 32 * FACTOR, 512) for k in pick])


def clot_to_blood(labels, blood, necrosis):
    """Blood clot looks like necrosis to IGNITE, but only there p_blood is not zero. blood, necrosis: probabilities at 1/4 of the map resolution."""
    blur = lambda p: cv2.GaussianBlur(p, (0, 0), CLOT_UM / MAP_MPP / 4)
    clot = blur(blood) / (blur(blood + necrosis) + 1e-6) > CLOT_SHARE
    rows, cols = np.nonzero(labels == INDEX["necrosis"])
    here = clot[rows // 4, cols // 4]
    labels[rows[here], cols[here]] = INDEX["blood"]
    return labels


@torch.inference_mode()
def segment(slide, models, stain="raw", reference=None, batch_size=2, tuned=False):
    """Label map of the slide. tuned: with the adjustments for our slides above, otherwise as released."""
    device = next(models[0].parameters()).device
    dtype = next(models[0].parameters()).dtype
    step = CORE // FACTOR
    h, w = slide.shape
    labels = np.zeros((h + step, w + step), np.uint8)
    dead = np.zeros((2, h // 4 + step, w // 4 + step), np.float32) if tuned else None
    windows = [(r, c) for r in range(0, h, step) for c in range(0, w, step) if slide.tissue[r:r + step, c:c + step].mean() > 0.001]
    profile = slide_profile(slide) if stain != "raw" else None

    def load(rc):
        image = read(slide, rc[1] * FACTOR - MARGIN, rc[0] * FACTOR - MARGIN, WINDOW)
        return torch.from_numpy(convert(image, profile, reference, stain) if profile else image.copy())

    start = time.time()
    batches = [windows[i:i + batch_size] for i in range(0, len(windows), batch_size)]
    with ThreadPoolExecutor(1) as pool:  # openslide reads the next batch while the GPU works
        upcoming = pool.submit(lambda b: torch.stack([load(rc) for rc in b]), batches[0]) if batches else None
        for i, batch in enumerate(batches):
            images = upcoming.result()
            if i + 1 < len(batches):
                upcoming = pool.submit(lambda b: torch.stack([load(rc) for rc in b]), batches[i + 1])
            x = images.permute(0, 3, 1, 2).to(device, dtype) / 255
            probs = sum(m(x).float().softmax(1) for m in models)[:, :, MARGIN:-MARGIN, MARGIN:-MARGIN]
            probs = torch.nn.functional.avg_pool2d(probs, FACTOR) / len(models)
            if tuned:
                coarse = torch.nn.functional.avg_pool2d(probs[:, [BLOOD, NECROSIS]], 4).cpu().numpy()
                for (r, c), p in zip(batch, coarse):
                    dead[:, r // 4:(r + step) // 4, c // 4:(c + step) // 4] = p
                probs[:, ALVEOLAR] *= ALVEOLAR_WEIGHT
            found = probs.argmax(1).cpu().numpy()
            for (r, c), p in zip(batch, found):
                labels[r:r + step, c:c + step] = TO_SHARED[p]
            if (i + 1) % 10 == 0 or i + 1 == len(batches):
                print(f"  {slide.name}: {i + 1}/{len(batches)} batches, {(time.time() - start) / 60:.1f} min", flush=True)
    labels = labels[:h, :w]
    return clot_to_blood(labels, *dead) if tuned else labels


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", help="only slides whose name contains one of these")
    parser.add_argument("--stain", choices=METHODS, default="raw", help="stain correction (default raw: worked best on our ROIs)")
    parser.add_argument("--reference", help="folder with IGNITE training images, needed for --stain other than raw")
    parser.add_argument("--redo", action="store_true")
    parser.add_argument("--results-only", action="store_true")
    parser.add_argument("--maps-only", action="store_true", help="segment, but do not write pictures and tables")
    parser.add_argument("--limit", type=int, help="segment at most this many slides")
    args = parser.parse_args()

    _, output_root, entries = load_config()
    out = output_root / (APPROACH if args.stain == "raw" else f"{APPROACH}_{args.stain}")
    maps_dir = out / "label_maps"
    maps_dir.mkdir(parents=True, exist_ok=True)
    selected = [e for e in entries if not args.only or any(t in Path(e["slide_path"]).stem for t in args.only)]
    todo = [e for e in selected if not args.results_only and (args.redo or not (maps_dir / f"{Path(e['slide_path']).stem}.npy").exists())]
    todo = todo[:args.limit]
    failed = []
    if todo:
        reference = None
        if args.stain != "raw":
            from PIL import Image
            reference = StainProfile([np.array(Image.open(p).convert("RGB")) for p in sorted(Path(args.reference).glob("*.png"))])
        models = load_models(REPO_ROOT / "data" / "ignite")
        if default_device() != "cpu":
            models = [m.half() for m in models]
        for entry in todo:
            try:
                slide = Slide(entry)
                np.save(maps_dir / f"{slide.name}.npy", segment(slide, models, args.stain, reference))
            except Exception as error:  # go on with the other slides
                failed.append(f"{Path(entry['slide_path']).stem} ({type(error).__name__}: {error})")
    if args.maps_only:
        sys.exit("FAILED: " + "; ".join(failed) if failed else 0)
    maps = {p.stem: np.load(p) for p in maps_dir.glob("*.npy")}
    write_results(out, "IGNITE nnU-Net" + ("" if args.stain == "raw" else f" ({args.stain})"),
                  "Pixel-level segmentation model trained on the public IGNITE NSCLC dataset, applied as released. "
                  "Predicted at 0.5 µm/px, shown at 2 µm/px.", entries, maps)
    if failed:
        sys.exit("FAILED, not in the results: " + "; ".join(failed))


if __name__ == "__main__":
    main()
