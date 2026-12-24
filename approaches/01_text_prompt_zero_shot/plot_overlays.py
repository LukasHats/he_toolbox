"""Draw the tile predictions on the H&E, one picture per slide (after run_slides.py).

    python approaches/01_text_prompt_zero_shot/plot_overlays.py --mpp 0.5

Rows = your ROIs. Columns = H&E, KEEP with the lung-specific prompts, KEEP and CONCH with the
malignant/benign epithelium prompts (highest probability wins).
Pictures go to outputs/01_text_prompt_zero_shot/summary/overlays/.
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import openslide
import pandas as pd
from matplotlib.patches import Patch, Rectangle
from shapely.geometry import shape

from run_slides import APPROACH, TILE_PX, load_config, run_dir

COLORS = {"tumor": "#ff0000", "normal_alveolar": "#db7dea", "normal_epithelium": "#228b22", "stroma": "#6495ed",
          "lymphoid": "#aac8dd", "necrosis": "#8b4513", "blood": "#ff8c00", "mucus": "#40e0d0", "adipose": "#ffd700",
          "cartilage": "#333333", "malignant_epithelium": "#ff0000", "benign_epithelium": "#228b22", "immune": "#aac8dd"}


def draw_slide(slide, out, mpp, path, width=500):
    osr = openslide.OpenSlide(str(slide["slide_path"]))
    tile = TILE_PX * mpp / float(osr.properties["openslide.mpp-x"])  # tile side in level-0 pixels
    data = json.loads(Path(slide["rois_geojson"]).read_text())
    features = data["features"] if isinstance(data, dict) else data
    maps = [("KEEP, lung-specific", "keep_lung_specific"), ("KEEP, malignant/benign", "keep_epithelium"),
            ("CONCH, malignant/benign", "conch_epithelium")]
    columns = [("H&E + your ROI", None)] + [(title, pd.read_csv(out / f"zs_{key}_tiles.csv")) for title, key in maps]

    fig, axes = plt.subplots(len(features), 4, figsize=(16, 4.1 * len(features)), squeeze=False)
    order = sorted(range(len(features)), key=lambda i: features[i]["properties"]["name"])
    for row, i in enumerate(order):
        geom, name = shape(features[i]["geometry"]), features[i]["properties"]["name"]
        x0, y0, x1, y1 = geom.bounds
        side = max(x1 - x0, y1 - y0) * 1.1 + tile
        x0, y0 = (x0 + x1 - side) / 2, (y0 + y1 - side) / 2
        level = osr.get_best_level_for_downsample(side / width)
        px = int(side / osr.level_downsamples[level])
        image = osr.read_region((int(x0), int(y0)), level, (px, px)).convert("RGB")
        for ax, (title, tiles) in zip(axes[row], columns):
            ax.imshow(image, extent=(x0, x0 + side, y0 + side, y0))
            for poly in getattr(geom, "geoms", [geom]):
                ax.plot(*poly.exterior.xy, color="black", lw=1.5)
            if tiles is not None:
                for t in tiles[tiles["roi_id"] == i].itertuples():
                    ax.add_patch(Rectangle((t.x - tile / 2, t.y - tile / 2), tile, tile, lw=0.5, ec="white",
                                           fc=COLORS.get(tiles.at[t.Index, "class"], "#999999"), alpha=0.45))
            ax.set(xlim=(x0, x0 + side), ylim=(y0 + side, y0), xticks=[], yticks=[])
            ax.set_title(f"ROI {i}: {name}" if tiles is None else title, fontsize=11,
                         fontweight="bold" if tiles is None else "normal")
    used = [c for c in COLORS if any(c in set(tiles["class"]) for _, tiles in columns[1:])]
    fig.legend(handles=[Patch(color=COLORS[c], alpha=0.6, label=c) for c in used], loc="upper center",
               ncol=len(used), bbox_to_anchor=(0.5, 1.0), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.5 / (4.1 * len(features))))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpp", type=float, default=0.5)
    args = parser.parse_args()
    _, output_root, slides = load_config()
    summary = output_root / APPROACH / "summary"
    (summary / "overlays").mkdir(parents=True, exist_ok=True)
    for slide in slides:
        stem = Path(slide["slide_path"]).stem
        path = summary / "overlays" / f"{stem}_{args.mpp}mpp.png"
        draw_slide(slide, run_dir(output_root, slide["slide_path"], args.mpp), args.mpp, path)
        print(path)


if __name__ == "__main__":
    main()
