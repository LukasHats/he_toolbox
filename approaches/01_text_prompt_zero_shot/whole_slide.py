"""Text-prompt prediction of whole slides (CONCH or KEEP), then the shared results package (see common/results.py).

    python approaches/01_text_prompt_zero_shot/whole_slide.py                      # all slides, default model and vocabulary
    python approaches/01_text_prompt_zero_shot/whole_slide.py --only slide_a slide_b   # process only these new slides
    python approaches/01_text_prompt_zero_shot/whole_slide.py --model keep --vocabulary "found by search, KEEP"

The slow part (features of every 112 µm tile) runs once per slide and model and is saved. Notebook 01 makes the tiles
and the KEEP features; CONCH then uses the same tiles.
Changing the vocabulary (vocabularies.py) only repeats the fast part.
"""

import argparse
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "common")]
from results import INDEX, MAP_MPP, Slide, load_config, write_results  # noqa: E402
from run_slides import APPROACH, TILE_PX, run_dir, run_notebook  # noqa: E402
from vocabularies import DEFAULT, DEFAULT_MODEL, SCORING, VOCABULARIES, predict, text_embeddings, unit  # noqa: E402

MPP = 0.5  # 224 px tiles at 0.5 µm/px = 112 µm


def tiles_folder(output_root, entry):
    return run_dir(output_root, entry["slide_path"], MPP, whole_slide=True)


def load_tiles(folder):
    """Tile centres (level-0 pixels) and KEEP features (unit length), in the same order."""
    tiles = pd.read_csv(folder / "zs_keep_epithelium_tiles.csv")[["tile_id", "x", "y"]]
    table = ad.read_zarr(folder / "wsi.zarr" / "tables" / "keep_tiles")
    assert (table.obs["tile_id"].to_numpy() == tiles["tile_id"].to_numpy()).all()
    return tiles, unit(np.asarray(table.X, np.float32))


def features_of(entry, folder, rows, model):
    """Features (unit length) of the tiles in these rows. For other models than KEEP they are computed when missing."""
    if model == "keep":
        return load_tiles(folder)[1][rows]
    file = folder / f"{model}_features.npz"
    saved = dict(np.load(file)) if file.exists() else {"rows": np.zeros(0, int), "features": None}
    new = np.setdiff1d(rows, saved["rows"])
    if len(new):
        import lazyslide as zs
        from wsidata import open_wsi
        wsi = open_wsi(entry["slide_path"], store=str(folder / "wsi.zarr"))  # only read, nothing is written to the store
        wsi.shapes["part"] = wsi.shapes["tiles"].iloc[new].reset_index(drop=True)
        wsi.attrs["tile_spec"]["part"] = wsi.attrs["tile_spec"]["tiles"]
        zs.tl.feature_extraction(wsi, model, tile_key="part", batch_size=32, pbar=False)
        x = unit(np.asarray(wsi.tables[f"{model}_part"].X, np.float32))
        saved = {"rows": np.r_[saved["rows"], new], "features": x if saved["features"] is None else np.r_[saved["features"], x]}
        np.savez(file.with_suffix(".tmp.npz"), **saved)
        file.with_suffix(".tmp.npz").replace(file)
    order = np.argsort(saved["rows"])
    return saved["features"][order[np.searchsorted(saved["rows"], rows, sorter=order)]]


def is_done(folder, model):
    """Are the features of every tile of the slide there?"""
    if not (folder / "zs_keep_epithelium_tiles.csv").exists():
        return False
    file = folder / f"{model}_features.npz"
    return model == "keep" or (file.exists() and len(np.load(file)["rows"]) == len(pd.read_csv(folder / "zs_keep_epithelium_tiles.csv", usecols=["tile_id"])))


def tile_index(slide, tiles):
    """Map of the slide at MAP_MPP: which tile covers each pixel (-1 = none)."""
    index = np.full(slide.shape, -1, np.int32)
    um, half = slide.mpp / MAP_MPP, TILE_PX * MPP / 2 / MAP_MPP
    for i, (x, y) in enumerate(zip(tiles["x"] * um, tiles["y"] * um)):
        r0, r1, c0, c1 = (max(0, int(round(v))) for v in (y - half, y + half, x - half, x + half))
        index[r0:r1, c0:c1] = i
    return index


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", help="process only new slides whose name contains one of these")
    parser.add_argument("--model", choices=["keep", "conch"], default=DEFAULT_MODEL)
    parser.add_argument("--vocabulary", choices=list(VOCABULARIES), default=DEFAULT[0])
    parser.add_argument("--scoring", choices=SCORING, default=DEFAULT[1])
    parser.add_argument("--features-only", action="store_true", help="only the slow part, no pictures and tables")
    parser.add_argument("--results-only", action="store_true", help="only the fast part")
    args = parser.parse_args()

    _, output_root, entries = load_config()
    done = lambda e: is_done(tiles_folder(output_root, e), args.model)
    failed = []
    for entry in entries:
        name = Path(entry["slide_path"]).stem
        if not args.results_only and not done(entry) and (not args.only or any(t in name for t in args.only)):
            folder, start = tiles_folder(output_root, entry), time.time()
            if not is_done(folder, "keep") and not run_notebook(output_root, entry, MPP, ["keep"], whole_slide=True):
                failed.append(name)  # go on with the other slides
            elif args.model != "keep":
                features_of(entry, folder, np.arange(len(load_tiles(folder)[0])), args.model)
                print(f"  {name}: {args.model} features done ({(time.time() - start) / 60:.1f} min)", flush=True)
    if not args.features_only:
        vocabulary, maps = VOCABULARIES[args.vocabulary], {}
        text = text_embeddings(output_root / APPROACH / "text_embeddings", args.model)
        for entry in filter(done, entries):
            folder = tiles_folder(output_root, entry)
            slide, tiles = Slide(entry), load_tiles(folder)[0]
            features = features_of(entry, folder, np.arange(len(tiles)), args.model)
            classes = np.array([INDEX[c] for c in predict(vocabulary, features, text, args.scoring)] + [0], np.uint8)
            maps[slide.name] = classes[tile_index(slide, tiles)]  # tile -1 -> last entry -> 0 = no prediction
        words = "; ".join(f"{c}: {', '.join(w)}" for c, w in vocabulary.items())
        write_results(output_root / APPROACH, f"{args.model.upper()} text prompts",
                      f"No training: every 112 µm tile gets the class whose text prompt fits best. Vocabulary: {args.vocabulary} ({args.scoring}). {words}.", entries, maps)
    if failed:
        sys.exit(f"FAILED: {', '.join(failed)}")


if __name__ == "__main__":
    main()
