"""Shared parts of the cell-level approaches: where to look, how to score, and the QuPath file.

Cell models are slow on whole slides, so they are first compared on random 112 µm tiles inside the annotations
(the same tiles for every model). A cell counts for the annotated class its centre lies in.

What matters is tumour vs healthy epithelium. An annotated area also contains other cells (lymphocytes, fibroblasts),
so the score only looks at cells that the model calls epithelial, healthy or tumour:

    annotated tumour              share called tumour      (high is good)
    annotated healthy epithelium  share called tumour      (low is good)
"""

import argparse
import json
import os
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from geometry import valid_geometry
from results import CLASSES as COLOURS
from results import MAP_MPP, OUTPUT_NAME, ROI_ORDER, Slide, load_config
from scipy.ndimage import find_objects
from shapely.geometry import Polygon, mapping

TILE_UM = 112
MPP = 0.25  # µm/px the nucleus models were trained at
TILE = int(TILE_UM / MPP)
STEP = int(TILE_UM / MAP_MPP)
ANNOTATED = ["tumor", "healthy_epithelial", "healthy_alveolar", "stroma", "necrosis"]


def roi_map(slide):
    """Index in ROI_ORDER + 1 of the annotation at every map pixel, 0 = none."""
    labels = np.zeros(slide.shape, np.uint8)
    for _, name, geometry in slide.rois:
        if name in ROI_ORDER:
            labels[slide.roi_mask(geometry)] = ROI_ORDER.index(name) + 1
    return labels


def sample_tiles(slide, labels, per_class=30, seed=0):
    """Random tiles (row, col of a 112 µm grid) with at least 20% annotated tissue, up to `per_class` for every class."""
    rows, cols = slide.shape[0] // STEP, slide.shape[1] // STEP
    chosen, rng = set(), np.random.default_rng(seed)
    for name in ANNOTATED:
        inside = (labels == ROI_ORDER.index(name) + 1) & slide.tissue
        share = inside[:rows * STEP, :cols * STEP].reshape(rows, STEP, cols, STEP).mean((1, 3))
        tiles = np.argwhere(share >= 0.2)
        chosen |= {tuple(t) for t in rng.choice(tiles, min(per_class, len(tiles)), replace=False)} if len(tiles) else set()
    return sorted((int(r), int(c)) for r, c in chosen)


def annotation_at(slide, labels, x, y):
    """Annotated class at level-0 coordinates."""
    r = np.clip((np.asarray(y) / slide.scale).astype(int), 0, slide.shape[0] - 1)
    c = np.clip((np.asarray(x) / slide.scale).astype(int), 0, slide.shape[1] - 1)
    return np.array(["none", *ROI_ORDER])[labels[r, c]]


def performance(cells, tumour, epithelium, min_cells=10):
    """One row per slide and annotated class: share of each cell class, and share of tumour among the epithelial cells."""
    rows = []
    for (slide, roi), group in cells[cells["annotation"] != "none"].groupby(["slide", "annotation"]):
        epithelial = group["cell_class"].isin([*tumour, *epithelium])
        rows.append({"slide": slide, "annotation": roi, "cells": len(group), "epithelial_cells": int(epithelial.sum()),
                     "tumour_among_epithelial": group.loc[epithelial, "cell_class"].isin(tumour).mean() if epithelial.sum() >= min_cells else np.nan,
                     **group["cell_class"].value_counts(normalize=True).to_dict()})
    table = pd.DataFrame(rows)
    classes = sorted(cells["cell_class"].unique())  # also those that only occur outside the annotations
    return table.reindex(columns=[*table.columns, *[c for c in classes if c not in table]]).fillna({c: 0 for c in classes})


def report(cells, tumour, epithelium, out):
    """Write cells.csv, performance.csv and print the mean over slides."""
    table = performance(cells, tumour, epithelium)
    table.to_csv(out / "performance.csv", index=False)
    mean = table.groupby("annotation").agg(slides=("slide", "nunique"), cells=("cells", "sum"), tumour_among_epithelial=("tumour_among_epithelial", "mean"),
                                           **{c: (c, "mean") for c in sorted(cells["cell_class"].unique())})
    mean = mean.reindex([a for a in ANNOTATED if a in mean.index])
    mean.to_csv(out / "summary.csv")
    print(mean.round(2).to_string())
    return mean


def write_cells_geojson(path, cells, outlines, names):
    """QuPath detections, one per cell. outlines: level-0 polygon per cell; names: cell class -> TSPC annotation name."""
    colour = lambda n: [int(COLOURS.get(n, "#808080")[i:i + 2], 16) for i in (1, 3, 5)]
    features = []
    for cell_class, outline in zip(cells["cell_class"], outlines):
        shared = names.get(cell_class, cell_class)
        name = OUTPUT_NAME.get(shared, shared)
        geometry = valid_geometry(Polygon(outline))  # QuPath refuses the whole file if one outline crosses itself
        if geometry is None:
            continue
        geometry = max(getattr(geometry, "geoms", [geometry]), key=lambda part: part.area)
        features.append({"type": "Feature", "id": str(uuid.uuid4()), "geometry": mapping(geometry),
                         "properties": {"objectType": "detection", "name": name, "classification": {"name": name, "color": colour(shared)}}})
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"type": "FeatureCollection", "features": features}))
    os.replace(tmp, path)


def read_window(slide, x, y, size):
    """RGB window with its top left corner at (x, y), both in 0.25 µm pixels."""
    f = MPP / slide.mpp
    n = int(round(size * f))
    region = np.asarray(slide.osr.read_region((int(round(x * f)), int(round(y * f))), 0, (n, n)))
    image = np.where(region[..., 3:] > 0, region[..., :3], 255).astype(np.uint8)
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA if f > 1 else cv2.INTER_CUBIC)


def nuclei(instances, probabilities):
    """Centre, area, mean class probabilities and outline of every nucleus whose centre is not in the margin."""
    found, size = [], instances.shape[0]
    margin = (size - TILE) / 2
    for i, box in enumerate(find_objects(instances.astype(int)), 1):
        if box is None:
            continue
        mask = instances[box] == i
        rows, cols = np.nonzero(mask)
        x, y = cols.mean() + box[1].start, rows.mean() + box[0].start
        if not (margin <= x < size - margin and margin <= y < size - margin):
            continue  # belongs to the next tile
        contour = max(cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=len)[:, 0]
        if len(contour) < 3:
            continue
        p = probabilities[1:, box[0], box[1]][:, mask].mean(1)
        found.append((x, y, mask.sum() * MPP ** 2, p / p.sum(), contour + [box[1].start, box[0].start]))
    return found


def cells_in_tiles(slide, tiles, model, classes, window, device, batch_size=4):
    """Every nucleus in these tiles (row, col of the 112 µm grid), and its outline. model: a lazyslide segmentation model with classes = background + `classes`."""
    margin = (window - TILE) / 2
    corners = [(c * TILE - margin, r * TILE - margin) for r, c in tiles]
    transform, f, rows, outlines = model.get_transform(), MPP / slide.mpp, [], []
    load = lambda batch: torch.stack([transform(read_window(slide, *xy, window)) for xy in batch])
    batches = [corners[i:i + batch_size] for i in range(0, len(corners), batch_size)]
    with ThreadPoolExecutor(1) as pool:
        upcoming = pool.submit(load, batches[0]) if batches else None
        for i, batch in enumerate(batches):
            images = upcoming.result()
            if i + 1 < len(batches):
                upcoming = pool.submit(load, batches[i + 1])
            output = model.segment(images.to(device))
            for (x0, y0), instances, probabilities in zip(batch, output.instance_map, output.probability_map):
                for x, y, area, p, outline in nuclei(instances, probabilities):
                    rows.append([slide.name, (x0 + x) * f, (y0 + y) * f, area, classes[p.argmax()], *p])
                    outlines.append((outline + [x0, y0]) * f)
    return pd.DataFrame(rows, columns=["slide", "x", "y", "area_um2", "cell_class", *[f"p_{c}" for c in classes]]), outlines


def find_cells(slide, model, classes, window, device, per_class, batch_size):
    """Every nucleus in random tiles inside the annotations."""
    labels = roi_map(slide)
    tiles = sample_tiles(slide, labels, per_class)
    cells, outlines = cells_in_tiles(slide, tiles, model, classes, window, device, batch_size)
    cells["annotation"] = annotation_at(slide, labels, cells["x"], cells["y"]) if len(cells) else []
    return cells, outlines, len(tiles)


def run_nucleus_model(doc, approach, load_model, classes, shared_name, window, batch_size=4):
    """Command line of the approaches that find and classify nuclei in one step (NuLite, HistoPLUS)."""
    parser = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", help="only slides whose name contains one of these")
    parser.add_argument("--per-class", type=int, default=30, help="random 112 µm tiles per annotated class and slide")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    _, output_root, entries = load_config()
    out = output_root / approach
    for folder in ("cells", "geojson"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    file = lambda e: out / "cells" / f"{Path(e['slide_path']).stem}.csv"
    todo = [e for e in entries if e.get("rois_geojson") and not args.report_only and not file(e).exists() and (not args.only or any(t in file(e).stem for t in args.only))]
    failed = []
    if todo:
        model = load_model()
        model.model.to(args.device)
        for entry in todo:
            start = time.time()
            try:
                cells, outlines, tiles = find_cells(Slide(entry), model, classes, window, args.device, args.per_class, batch_size)
                write_cells_geojson(out / "geojson" / f"{file(entry).stem}_cells.geojson", cells, outlines, shared_name)
                cells.to_csv(file(entry), index=False)
                print(f"  {file(entry).stem}: {len(cells)} nuclei in {tiles} tiles, {time.time() - start:.0f} s", flush=True)
            except Exception as error:  # go on with the other slides
                failed.append(f"{file(entry).stem} ({type(error).__name__}: {error})")
    done = [pd.read_csv(p) for p in sorted((out / "cells").glob("*.csv"))]
    if done:
        tumour, epithelium = ([c for c in classes if shared_name.get(c) == n] for n in ("tumor", "healthy_epithelial"))
        report(pd.concat(done), tumour, epithelium, out)
    if failed:
        sys.exit("FAILED: " + "; ".join(failed))
