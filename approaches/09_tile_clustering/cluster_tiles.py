"""Clustering of the tile embeddings of approach 1: which tissue types does the model separate without labels or words?

    python approaches/09_tile_clustering/cluster_tiles.py                 # KEEP, 20 clusters
    python approaches/09_tile_clustering/cluster_tiles.py --model conch
    python approaches/09_tile_clustering/cluster_tiles.py --score-only    # only the tables and the cluster examples

1. PCA and k-means on the 112 µm tiles of all slides together (the same number per slide, so large slides do not dominate).
2. Every cluster gets the name of the annotated class it collects best, or 'none' if it collects no class clearly better than
   chance (mostly glass and tissue edges). This is the only place where annotations are used.
3. Score like the prompt benchmark of approach 1: for every patient the clusters are named with the other patients only.

Output in outputs/09_tile_clustering/<model>/: scores.csv (several numbers of clusters), clusters.csv, clusters.jpg (example
tiles per cluster), cluster_maps/<slide>.jpg, and results/ (the shared package, see common/results.py).
"""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "common"), str(ROOT / "approaches" / "01_text_prompt_zero_shot")]
from benchmark_prompts import MEASURES, annotated_tiles, measure  # noqa: E402
from results import CLASSES, INDEX, ROI_ORDER, Slide, load_config, write_results  # noqa: E402
from run_slides import APPROACH as TILES, TILE_PX  # noqa: E402
from whole_slide import MPP, features_of, is_done, load_tiles, tile_index, tiles_folder  # noqa: E402

PER_SLIDE, COMPONENTS, SWEEP = 700, 50, (5, 10, 20, 30, 50, 100)
MIN_SLIDES = 3  # a class needs annotations on this many slides to name a cluster
MIN_ENRICHMENT = 1.5  # share of the class in the cluster / share of all tiles in the cluster
EXAMPLES = 10


def fit(features, k, seed=0):
    """Clustering of all slides. Returns a function: features -> cluster and distance to its centre."""
    rng = np.random.default_rng(seed)
    x = np.concatenate([f[rng.choice(len(f), min(PER_SLIDE, len(f)), replace=False)] for f in features])
    pca = PCA(COMPONENTS, random_state=seed).fit(x)
    kmeans = KMeans(k, n_init=5, random_state=seed).fit(pca.transform(x))

    def assign(f):
        distance = kmeans.transform(pca.transform(f))
        return distance.argmin(1), distance.min(1)
    return assign


def class_shares(annotated, k):
    """slides x clusters x classes: share of the annotated area of a class that lies in the cluster (NaN: class not on the slide)."""
    area = np.stack([[np.bincount(s["cluster"], s["area"][:, c], k) for c in range(len(ROI_ORDER))] for s in annotated]).transpose(0, 2, 1)
    total = area.sum(1, keepdims=True)
    return np.where(total > 0, area / np.maximum(total, 1), np.nan)


def names(shares, size):
    """Annotated class that every cluster collects best. size: share of all tiles in every cluster."""
    enough = (~np.isnan(shares[:, 0])).sum(0) >= MIN_SLIDES
    mean = np.nanmean(shares[:, :, enough], axis=0)
    return np.where(mean.max(1) > MIN_ENRICHMENT * size, np.array(ROI_ORDER)[enough][mean.argmax(1)], "none")


def scores(annotated, k, size):
    """Mean over slides of every measure of the prompt benchmark, clusters named without the patient that is scored."""
    shares, rows = class_shares(annotated, k), []
    patients = np.array([s["patient"] for s in annotated])
    for patient in np.unique(patients):
        named = names(shares[patients != patient], size)
        rows += [measure(named[annotated[i]["cluster"]], annotated[i]) for i in np.flatnonzero(patients == patient)]
    return pd.DataFrame(rows)[list(MEASURES)].mean()


def plot_clusters(path, table, picks, slides):
    """Rows = clusters, with the tiles closest to the centre, each from another slide."""
    fig, axes = plt.subplots(len(table), EXAMPLES + 1, figsize=(EXAMPLES * 1.25 + 4, len(table) * 1.27), width_ratios=[3, *[1] * EXAMPLES])
    for ax in axes.ravel():
        ax.set_axis_off()
    for (cluster, row), line in zip(table.iterrows(), axes):
        line[0].add_patch(plt.Rectangle((0, 0.1), 0.04, 0.8, fc=CLASSES[row["name"]], ec="#999999", lw=0.5))
        inside = ", ".join(f"{c} {row[c]:.0%}" for c in ROI_ORDER if row.get(c, 0) >= 0.05)
        line[0].text(0.08, 0.5, f"{cluster}: {row['name']}\n{row['tissue']:.0%} of tiles, {row['slides']:.0f} slides\n{inside}", va="center", fontsize=7.5, wrap=True)
        line[0].set(xlim=(0, 1), ylim=(0, 1))
        for ax, (s, x, y) in zip(line[1:], picks[cluster]):
            n = int(round(TILE_PX * MPP / slides[s].mpp))
            ax.imshow(cv2.resize(np.asarray(slides[s].osr.read_region((int(x - n / 2), int(y - n / 2)), 0, (n, n)).convert("RGB")), (160, 160), interpolation=cv2.INTER_AREA))
    fig.tight_layout(pad=0.3)
    fig.savefig(path, dpi=130, pil_kwargs={"quality": 88})
    plt.close(fig)


def cluster_map(job):
    """H&E and clusters of one slide; returns the map of cluster names."""
    entry, folder, cluster, named, path = job
    slide = Slide(entry)
    index = np.where(slide.tissue, tile_index(slide, load_tiles(folder)[0]), -1)
    used = np.unique(cluster)
    colours = np.vstack([plt.get_cmap("tab20")(np.arange(len(named)) % 20)[:, :3], [1, 1, 1]])
    step = max(1, max(slide.shape) // 1600)
    shown = np.r_[cluster, len(named)][index[::step, ::step]]
    h, w = shown.shape
    fig, axes = plt.subplots(*((1, 2) if w < 1.6 * h else (2, 1)), figsize=(20, 20 * h / w / 2 + 1.5) if w < 1.6 * h else (20, 40 * h / w + 1.5))
    axes[0].imshow(slide.image[::step, ::step])
    axes[1].imshow(colours[shown])
    for ax in axes:
        ax.set_axis_off()
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=colours[c], label=f"{c}: {named[c]}") for c in used], loc="lower center", ncol=7, frameon=False, fontsize=11)
    fig.tight_layout(rect=(0, 1 / fig.get_figheight(), 1, 1))
    fig.savefig(path, dpi=100, pil_kwargs={"quality": 88})
    plt.close(fig)
    return slide.name, np.r_[[INDEX[named[c]] for c in cluster], 0].astype(np.uint8)[index]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=["conch", "keep"], default="keep")
    parser.add_argument("--clusters", type=int, default=20)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    _, output_root, entries = load_config()
    entries = [e for e in entries if is_done(tiles_folder(output_root, e), args.model)]
    folders = [tiles_folder(output_root, e) for e in entries]
    out = output_root / "09_tile_clustering" / args.model
    (out / "cluster_maps").mkdir(parents=True, exist_ok=True)
    tiles = [load_tiles(f)[0] for f in folders]
    features = [features_of(e, f, np.arange(len(t)), args.model) for e, f, t in zip(entries, folders, tiles)]
    annotated = [annotated_tiles(e, f, output_root / TILES / "prompt_benchmark" / "cache", args.model) for e, f in zip(entries, folders) if e.get("rois_geojson")]

    results = {}
    for k in sorted({*SWEEP, args.clusters}):
        assign = fit(features, k)
        assigned = [assign(f) for f in features]
        counts = np.stack([np.bincount(c, minlength=k) / len(c) for c, _ in assigned])  # slides x clusters
        for s in annotated:
            s["cluster"] = assign(s["features"])[0]
        results[k] = scores(annotated, k, counts.mean(0))
        if k == args.clusters:
            shares, chosen = class_shares(annotated, k), (assigned, counts)
    results = pd.DataFrame(results).T.rename_axis("clusters")
    results.to_csv(out / "scores.csv")
    print((100 * results).round().astype(int).to_string())

    k, (assigned, counts) = args.clusters, chosen
    named = names(shares, counts.mean(0))
    table = pd.DataFrame(np.nan_to_num(np.nansum(shares, axis=0) / (~np.isnan(shares)).sum(0).clip(1)), columns=ROI_ORDER).assign(name=named, tissue=counts.mean(0), slides=(counts >= 0.01).sum(0), largest_slide=counts.max(0) / counts.sum(0))
    table = table.sort_values("name", key=lambda n: n.map(INDEX), kind="stable").rename_axis("cluster")
    table.to_csv(out / "clusters.csv")
    print(table[["name", "tissue", "slides", "largest_slide", *ROI_ORDER]].round(2).to_string())
    picks = {}
    for c in range(k):
        best = [(d[i := np.where(a == c, d, np.inf).argmin()], s, *tiles[s].loc[i, ["x", "y"]]) for s, (a, d) in enumerate(assigned) if (a == c).any()]
        picks[c] = [b[1:] for b in sorted(best)[:EXAMPLES]]
    plot_clusters(out / "clusters.jpg", table, picks, [Slide({"slide_path": e["slide_path"]}) for e in entries])
    if args.score_only:
        return

    jobs = [(e, f, a, named, out / "cluster_maps" / f"{Path(e['slide_path']).stem}.jpg") for e, f, (a, _) in zip(entries, folders, assigned)]
    with ProcessPoolExecutor(3) as pool:
        maps = dict(pool.map(cluster_map, jobs))
    write_results(out, f"{args.model.upper()} tile clusters", f"{k} clusters of 112 µm tiles, found without labels. Every cluster has the name of the annotated class it collects best.", entries, maps)


if __name__ == "__main__":
    main()
