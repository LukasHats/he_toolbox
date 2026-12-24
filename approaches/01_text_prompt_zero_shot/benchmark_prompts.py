"""Compare all prompt vocabularies on the annotated slides.

    python approaches/01_text_prompt_zero_shot/benchmark_prompts.py

Uses the tile features saved by whole_slide.py, so no image is processed again.
Every number is the share of the annotated tissue area that got a right class, per slide and then averaged over slides.

    score = mean of: tumour called tumour, and healthy tissue called healthy
            (healthy = mean of healthy epithelium and healthy alveolar; any healthy class counts)

Nothing is trained. But picking the best of many vocabularies is a choice too, so the pick is also made on one half of
the patients and checked on the other half, 200 times.

Output: outputs/01_text_prompt_zero_shot/prompt_benchmark/ (benchmark.csv, per_slide.csv, benchmark.png, best_per_slide.png)
"""

import hashlib
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "common")]
from results import EXPECTED, HEALTHY, MAP_MPP, ROI_ORDER, Slide, load_config  # noqa: E402
from run_slides import APPROACH  # noqa: E402
from vocabularies import DEFAULT, SCORING, VOCABULARIES, predict, text_embeddings  # noqa: E402
from whole_slide import features_of, load_tiles, tile_index, tiles_folder  # noqa: E402

MIN_TISSUE_MM2 = 0.01  # a slide counts for an annotated class from this tissue area on
MEASURES = {  # column: (annotated class, predictions that count, True if a high share is good)
    "tumour → tumour": ("tumor", ["tumor"], True),
    "healthy epithelium → healthy": ("healthy_epithelial", HEALTHY, True),
    "healthy alveolar → healthy": ("healthy_alveolar", HEALTHY, True),
    "necrosis → necrosis": ("necrosis", ["necrosis"], True),
    "stroma → not tumour": ("stroma", ["tumor"], False),
    "stroma → stroma": ("stroma", EXPECTED["stroma"], True),
}

TISSUE_RULE = b"darker than glass"  # part of the cache name: change it when Slide.tissue changes


def annotated_tiles(entry, folder, cache_dir, model="keep", sample=None):
    """Features of the annotated tiles and the tissue area (map pixels) of each annotated class in them.

    sample: use at most this many random tiles per class (the same ones for every model).
    """
    key = hashlib.sha1(Path(entry["rois_geojson"]).read_bytes() + str((folder / "zs_keep_epithelium_tiles.csv").stat().st_mtime).encode() + TISSUE_RULE).hexdigest()[:10]
    name = Path(entry["slide_path"]).stem
    cache = cache_dir / f"{name}_{key}.npz"
    if not cache.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        slide, (tiles, _) = Slide(entry), load_tiles(folder)
        index = np.where(slide.tissue, tile_index(slide, tiles), -1)
        area = np.zeros((len(tiles), len(ROI_ORDER)), np.int64)
        for _, roi, geometry in slide.rois:
            if roi in ROI_ORDER:
                inside = index[slide.roi_mask(geometry)]
                area[:, ROI_ORDER.index(roi)] += np.bincount(inside[inside >= 0], minlength=len(tiles))
        rows = np.flatnonzero(area.sum(1))
        np.savez(cache, rows=rows, area=area[rows])
    data = np.load(cache)
    rows, area = data["rows"], data["area"]
    if sample:
        rng, kept = np.random.default_rng(0), np.zeros_like(area)
        for c in range(area.shape[1]):
            tiles = np.flatnonzero(area[:, c])
            tiles = rng.choice(tiles, min(sample, len(tiles)), replace=False)
            kept[tiles, c] = area[tiles, c]
        used = kept.any(1)
        rows, area = rows[used], kept[used]
    match = re.search(r"R\d+_\d{4}", name)
    return {"slide": name, "patient": match[0] if match else name, "features": features_of(entry, folder, rows, model), "area": area}


def measure(called, slide):
    out = {}
    for column, (roi, right, good) in MEASURES.items():
        area = slide["area"][:, ROI_ORDER.index(roi)]
        if area.sum() * MAP_MPP ** 2 / 1e6 >= MIN_TISSUE_MM2:
            share = area[np.isin(called, right)].sum() / area.sum()
            out[column] = share if good else 1 - share
    return out


def summarise(per_slide):
    """Mean over slides per vocabulary, with the score."""
    mean = per_slide.groupby(["vocabulary", "scoring"], sort=False)[list(MEASURES)].mean()
    healthy = mean[["healthy epithelium → healthy", "healthy alveolar → healthy"]].mean(axis=1)
    mean.insert(0, "score", (mean["tumour → tumour"] + healthy) / 2)
    return mean


def check_pick(per_slide, rounds=200):
    """Pick the best vocabulary on half of the patients, look at its score on the other half."""
    rng, patients, picked, scores = np.random.default_rng(0), per_slide["patient"].unique(), [], []
    for _ in range(rounds):
        half = rng.permutation(patients)[: len(patients) // 2]
        first, second = (summarise(per_slide[per_slide["patient"].isin(half) == side])["score"] for side in (True, False))
        if first.notna().any() and second.notna().any():
            picked.append(first.idxmax())
            scores.append(second[first.idxmax()])
    return pd.Series([" · ".join(p) for p in picked]).value_counts(normalize=True), np.array(scores)


def plot_benchmark(path, table, counts, title="KEEP prompts against your annotations"):
    columns = ["score", *MEASURES]
    label = lambda i: i[0] + ("  · best wording" if i[1] == "best wording" else "")
    fig, ax = plt.subplots(figsize=(13.5, 0.36 * len(table) + 2.6))
    ax.imshow(table[columns], cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for y, row in enumerate(table[columns].to_numpy()):
        for x, v in enumerate(row):
            ax.text(x, y, "–" if np.isnan(v) else f"{v:.0%}", ha="center", va="center", fontsize=10, color="white" if v > 0.6 else "#222222", fontweight="bold" if x == 0 else None)
    ax.set_xticks(range(len(columns)), ["SCORE\ntumour + healthy"] + [c.replace(" → ", "\n→ ") + f"\n({counts[c]} slides)" for c in MEASURES], fontsize=9.5)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(table)), [label(i) for i in table.index], fontsize=10)
    ax.set_xticks(np.arange(-0.5, len(columns)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(table)), minor=True)
    ax.grid(which="minor", color="white", lw=2)
    ax.axvline(0.5, color="white", lw=8)
    ax.tick_params(which="both", length=0)
    ax.spines[:].set_visible(False)
    ax.set_title(f"{title}\nShare of area that is right, mean over slides (darker = better)", loc="left", fontsize=11, pad=14)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_per_slide(path, per_slide, names):
    """One dot per slide for a few vocabularies."""
    columns = list(MEASURES)[:4]
    fig, axes = plt.subplots(1, len(columns), figsize=(15, 0.55 * len(names) + 1.8), sharey=True)
    for ax, column in zip(axes, columns):
        for y, name in enumerate(names):
            v = per_slide[(per_slide["vocabulary"] == name[0]) & (per_slide["scoring"] == name[1])][column].dropna()
            ax.scatter(v, np.full(len(v), y) + np.linspace(-0.18, 0.18, len(v)), s=42, color="#2a78d6", alpha=0.6, lw=0)
            ax.plot([v.mean()] * 2, [y - 0.32, y + 0.32], color="#222222", lw=2.5)
        ax.set(xlim=(-0.03, 1.03), title=column)
        ax.set_xticks([0, 0.5, 1], ["0%", "50%", "100%"])
        ax.grid(axis="x", color="#e5e5e5")
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(names)), [n[0] + (" · best wording" if n[1] == "best wording" else "") for n in names])
    axes[0].set_ylim(len(names) - 0.5, -0.5)
    fig.suptitle("One dot per slide, line = mean", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    _, output_root, entries = load_config()
    out = output_root / APPROACH / "prompt_benchmark"
    out.mkdir(parents=True, exist_ok=True)
    text = text_embeddings(output_root / APPROACH / "text_embeddings")
    entries = [e for e in entries if e.get("rois_geojson") and (tiles_folder(output_root, e) / "zs_keep_epithelium_tiles.csv").exists()]
    slides = [annotated_tiles(e, tiles_folder(output_root, e), out / "cache") for e in entries]
    rows = []
    for name, vocabulary in VOCABULARIES.items():
        for scoring in SCORING if max(map(len, vocabulary.values())) > 1 else SCORING[:1]:
            for s in slides:
                rows.append({"vocabulary": name, "scoring": scoring, "slide": s["slide"], "patient": s["patient"], **measure(predict(vocabulary, s["features"], text, scoring), s)})
    per_slide = pd.DataFrame(rows)
    per_slide.to_csv(out / "per_slide.csv", index=False)
    table = summarise(per_slide).sort_values("score", ascending=False)
    table.to_csv(out / "benchmark.csv")
    first = per_slide[per_slide["vocabulary"] == next(iter(VOCABULARIES))]
    counts = first[list(MEASURES)].notna().sum()
    plot_benchmark(out / "benchmark.png", table, counts)
    plot_per_slide(out / "best_per_slide.png", per_slide, [*table.index[:4], *([DEFAULT] if DEFAULT not in table.index[:4] else [])])
    pd.set_option("display.width", 250, "display.max_columns", 20)
    print(f"{len(slides)} slides, {per_slide['patient'].nunique()} patients; slides per class: {counts.to_dict()}")
    print(table.round(2).to_string())
    picked, scores = check_pick(per_slide)
    print(f"\npicked on half of the patients, checked on the other half: score {scores.mean():.2f} ± {scores.std():.2f}\n{picked.head(5).round(2).to_string()}")
    print("written to", out)


if __name__ == "__main__":
    main()
