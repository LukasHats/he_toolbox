"""The same results package for every approach.

An approach hands over one label map per slide (class per 2 µm pixel). This module turns it into

    outputs/<approach>/results/
      report.html                      everything on one page: open this first
      <slide>_overview.jpg             whole tissue: H&E and prediction side by side, ROIs outlined
      <slide>_rois.jpg                 every ROI close up: H&E and prediction
      <slide>_predictions.geojson      drag onto the slide in QuPath, then switch on View > Fill annotations
      <slide>_labels.npz               the label map itself
      class_area.csv / .png            mm² and share of tissue per class and slide
      roi_performance.csv / .png       what each hand-drawn ROI was called

Class names and colours are shared (CLASSES), so approaches can be compared directly.
Empty glass is left out of all numbers.
"""

import html
import json
import os
import uuid
from functools import cached_property
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openslide
import pandas as pd
import yaml
from geometry import valid_geometry
from matplotlib.patches import Patch
from scipy.ndimage import distance_transform_edt
from shapely.geometry import Polygon, mapping, shape

REPO_ROOT = Path(__file__).resolve().parents[1]
MAP_MPP = 2.0  # µm per pixel of the label maps
MIN_REGION_UM2 = 200  # smaller regions get the class around them in the GeoJSON (the numbers use the full map)

# Index in the label map = position in this list; 0 = no prediction / glass.
# The names are those of the TSPC annotations, because annotation_utils.py of the mIF pipeline works by name:
# 'healthy...' relabels panCK+ cells as healthy, 'necrosis', 'adipose', 'mucus' and 'cartilage' become compartments.
CLASSES = {
    "none": "#ffffff", "tumor": "#e41a1c", "healthy_epithelial": "#1a9641", "healthy_reactive": "#ff9900",
    "healthy": "#66bd63", "healthy_alveolar": "#db7dea", "stroma": "#6495ed", "lymphatic_stroma": "#17becf",
    "macrophages": "#5e3c99", "necrosis": "#6b3e14", "blood": "#99004c", "mucus": "#40e0d0", "adipose_tissue": "#ffd700",
    "cartilage": "#333333", "muscle": "#e6c88c", "liver": "#808000", "keratin": "#ff69b4",
}
NAMES = list(CLASSES)
INDEX = {name: i for i, name in enumerate(NAMES)}
OUTPUT_NAME = {"tumor": "carcinoma"}  # called tumor in the code, carcinoma in GeoJSON files and legends, like the hand-drawn annotations
RGB = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in CLASSES.values()], np.uint8)

# Annotated classes, and which predictions count as right for them
HEALTHY = ["healthy_epithelial", "healthy_alveolar", "healthy_reactive", "healthy"]
EXPECTED = {
    "tumor": ["tumor", "keratin"], "healthy_epithelial": HEALTHY, "healthy_alveolar": HEALTHY,
    "stroma": ["stroma", "muscle", "lymphatic_stroma"], "necrosis": ["necrosis"],
    "lymphatic_stroma": ["lymphatic_stroma"], "adipose_tissue": ["adipose_tissue"],
}
ROI_ORDER = list(EXPECTED)
ROI_SHORT = {"tumor": "T", "healthy_epithelial": "EPI", "healthy_alveolar": "ALV", "stroma": "S", "necrosis": "N", "lymphatic_stroma": "LY", "adipose_tissue": "AD"}
MAX_CLOSE_UPS = {"healthy_epithelial": 12, "tumor": 6}  # per slide, largest first; 3 of every other type
# Other names used in annotation files
ROI_ALIAS = {"carcinoma": "tumor", "tumor_core": "tumor", "normal_epithelium": "healthy_epithelial", "normal_alveolar": "healthy_alveolar"}


def load_config():
    path = Path(os.environ.get("HE_TOOLBOX_CONFIG", REPO_ROOT / "config" / "local.yaml"))
    config = yaml.safe_load(path.read_text())
    root = Path(config.get("output_root") or "outputs")
    slides = config.get("slides") or [{"slide_path": config["slide_path"], "rois_geojson": config.get("rois_geojson")}]
    missing = [Path(s["slide_path"]).name for s in slides if not Path(s["slide_path"]).exists()]
    if missing:
        print(f"{len(missing)} slides in the config are not on this computer, skipped", flush=True)
    return config, root if root.is_absolute() else REPO_ROOT / root, [s for s in slides if Path(s["slide_path"]).exists()]


class Slide:
    """A slide at the resolution of the label maps, with its ROIs."""

    def __init__(self, entry):
        self.path = Path(entry["slide_path"])
        self.name = self.path.stem
        self.osr = openslide.OpenSlide(str(self.path))
        self.mpp = float(self.osr.properties["openslide.mpp-x"])
        self.scale = MAP_MPP / self.mpp  # level-0 pixels per map pixel
        w, h = self.osr.dimensions
        self.shape = int(np.ceil(h / self.scale)), int(np.ceil(w / self.scale))
        self.rois = []
        if entry.get("rois_geojson"):
            data = json.loads(Path(entry["rois_geojson"]).read_text())
            for i, f in enumerate(data["features"] if isinstance(data, dict) else data):
                props = f["properties"]
                name = props.get("name") or (props.get("classification") or {}).get("name") or f"roi_{i}"
                name = ROI_ALIAS.get(name.lower(), name.lower())
                if f["geometry"]["type"] in ("Polygon", "MultiPolygon"):
                    self.rois.append((i, name, shape(f["geometry"])))

    @cached_property
    def image(self):
        """RGB image of the whole slide at MAP_MPP."""
        level = self.osr.get_best_level_for_downsample(self.scale)
        full = np.asarray(self.osr.read_region((0, 0), level, self.osr.level_dimensions[level]).convert("RGB"))
        return cv2.resize(full, self.shape[::-1], interpolation=cv2.INTER_AREA)

    @cached_property
    def glass(self):
        """Colour of empty glass: the most common bright, colourless value. It differs between scans (about 200 or 250)."""
        pixels = self.image[::4, ::4].reshape(-1, 3)
        pixels = pixels[(pixels.min(1) > 150) & (np.ptp(pixels, axis=1) < 15)]
        return np.array([np.bincount(c, minlength=256).argmax() for c in pixels.T]) if len(pixels) else np.full(3, 255)

    @cached_property
    def tissue(self):
        """True where there is tissue: at least 5% darker than this slide's glass in one colour, and not the black area outside the scan."""
        smooth = cv2.GaussianBlur(self.image, (0, 0), 1.5)  # 3 µm, against noise in pale areas
        return (smooth < 0.95 * self.glass).any(-1) & (self.image.max(-1) > 30)

    def roi_mask(self, geometry):
        mask = np.zeros(self.shape, np.uint8)
        for polygon in getattr(geometry, "geoms", [geometry]):
            cv2.fillPoly(mask, [np.round(np.array(polygon.exterior.coords) / self.scale).astype(np.int32)], 1)
            for hole in polygon.interiors:
                cv2.fillPoly(mask, [np.round(np.array(hole.coords) / self.scale).astype(np.int32)], 0)
        return mask.astype(bool)


def _polygons(labels, scale):
    """(class index, polygon rings in level-0 pixels, area in map pixels) for every connected region."""
    for index in np.unique(labels[labels > 0]):
        # double the resolution so that regions one pixel wide keep an area
        mask = cv2.resize((labels == index).astype(np.uint8), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        contours, tree = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        for i, contour in enumerate(contours):
            if tree[0][i][3] != -1 or len(contour) < 3:
                continue  # a hole, handled with its outer ring
            rings, area, child = [contour], cv2.contourArea(contour), tree[0][i][2]
            while child != -1:
                hole = cv2.contourArea(contours[child])
                if hole * MAP_MPP ** 2 / 4 >= MIN_REGION_UM2 / 2:
                    rings.append(contours[child])
                    area -= hole
                child = tree[0][child][0]
            if area * MAP_MPP ** 2 / 4 < MIN_REGION_UM2:
                continue
            rings = [cv2.approxPolyDP(r, 1.0, True)[:, 0] for r in rings]
            yield index, [np.round((r + 0.5) / 2 * scale, 1) for r in rings if len(r) >= 3], area / 4


def for_export(slide, labels):
    """Label map for the polygons: tissue plus 10 µm around it, so that cells at pale spots and edges are inside one too.

    Regions below MIN_REGION_UM2 and pixels without a class get the nearest class (up to 30 µm away) instead of a gap.
    """
    near = cv2.dilate(slide.tissue.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 0
    labels = np.where(near, labels, 0).astype(np.uint8)
    for index in np.unique(labels[labels > 0]):
        _, parts, stats, _ = cv2.connectedComponentsWithStats((labels == index).astype(np.uint8), connectivity=8)
        small = stats[:, cv2.CC_STAT_AREA] * MAP_MPP ** 2 < MIN_REGION_UM2
        small[0] = False
        labels[small[parts]] = 0
    distance, nearest = distance_transform_edt(labels == 0, return_indices=True)
    fill = near & (labels == 0) & (distance * MAP_MPP <= 30)
    labels[fill] = labels[nearest[0][fill], nearest[1][fill]]
    return labels


def write_geojson(path, labels, slide):
    """One annotation per region, for QuPath and for the mIF pipeline. Coordinates: level-0 pixels of the H&E slide.

    The pipeline reads the label from properties.name and tests whether a cell lies inside a polygon.
    """
    features = []
    for index, rings, area in _polygons(labels, slide.scale):
        if len(rings) == 0 or len(rings[0]) < 3:
            continue
        geometry = valid_geometry(Polygon(rings[0], rings[1:]))
        if geometry is None:
            continue
        name = OUTPUT_NAME.get(NAMES[index], NAMES[index])
        features.append({"type": "Feature", "id": str(uuid.uuid4()), "geometry": mapping(geometry),
                         "properties": {"objectType": "annotation", "name": name, "classification": {"name": name, "color": RGB[index].tolist()},
                                        "measurements": {"Area um2": round(float(area) * MAP_MPP ** 2, 1)}}})
    temporary = path.with_suffix(".tmp")  # a half-written file never has the final name
    temporary.write_text(json.dumps({"type": "FeatureCollection", "features": features}))
    temporary.replace(path)
    return len(features)


def _paint(image, labels, alpha=0.6):
    out = image.astype(np.float32)
    on = labels > 0
    out[on] = out[on] * (1 - alpha) + RGB[labels[on]] * alpha
    return out.astype(np.uint8)


def _outline(ax, slide, geometry, scale, offset=(0, 0), **style):
    for polygon in getattr(geometry, "geoms", [geometry]):
        xy = np.array(polygon.exterior.coords) / scale - np.array(offset)
        ax.plot(*xy.T, **{"color": "black", "lw": 1.2, **style})


def _legend(fig, used, **kwargs):
    fig.legend(handles=[Patch(color=CLASSES[n], label=OUTPUT_NAME.get(n, n)) for n in NAMES[1:] if n in used], frameon=False, **kwargs)


def plot_overview(path, slide, labels, title):
    """Whole tissue: H&E (left or top) and prediction, ROIs outlined and numbered."""
    # frame = tissue pieces above 0.02 mm² (not dust) and the ROIs, plus a margin
    small = cv2.resize(slide.tissue.astype(np.uint8), None, fx=1 / 8, fy=1 / 8, interpolation=cv2.INTER_AREA)
    _, _, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(small, np.ones((3, 3), np.uint8)))
    x, y, w, h, _ = stats[1:][stats[1:, 4] * (8 * MAP_MPP) ** 2 > 2e4].T * 8
    boxes = [(x.min(), y.min(), (x + w).max(), (y + h).max())] + [np.array(g.bounds) / slide.scale for *_, g in slide.rois]
    x0, y0 = np.clip(np.min(boxes, axis=0)[:2] - 100, 0, None).astype(int)
    x1, y1 = np.minimum(np.max(boxes, axis=0)[2:] + 100, slide.shape[::-1]).astype(int)
    step = max(1, int(np.ceil(max(y1 - y0, x1 - x0) / 2600)))
    crop = np.s_[y0:y1:step, x0:x1:step]
    image, lab = slide.image[crop], np.where(slide.tissue, labels, 0)[crop]
    h, w = image.shape[:2]
    side_by_side = w < 1.6 * h
    cols, rows = (2, 1) if side_by_side else (1, 2)
    width = 22
    fig, axes = plt.subplots(rows, cols, figsize=(width, width / cols * h / w * rows + 1.4), squeeze=False)
    for ax, img, name in zip(axes.ravel(), [image, _paint(image, lab, 0.7)], ["H&E with your ROIs", title]):
        ax.imshow(img, interpolation="nearest")
        for i, roi, geometry in slide.rois:
            _outline(ax, slide, geometry, slide.scale * step, (x0 / step, y0 / step))
            if len(slide.rois) > 20:  # too many for full names
                roi = ROI_SHORT.get(roi, roi[:3])
            x, y, *_ = np.array(geometry.bounds) / (slide.scale * step) - np.array([x0, y0, x0, y0]) / step
            ax.text(x, y - 5, f"{i} {roi}", fontsize=8 if len(slide.rois) <= 20 else 5, va="bottom", bbox=dict(fc="white", ec="none", alpha=0.7, pad=1))
        bar = 1000 / MAP_MPP / step
        ax.plot([w * 0.02, w * 0.02 + bar], [h * 0.985] * 2, color="black", lw=4)
        ax.text(w * 0.02, h * 0.975, "1 mm", fontsize=11, va="bottom")
        ax.set_title(name, fontsize=15)
        ax.set(xlim=(0, w), ylim=(h, 0))
        ax.set_axis_off()
    _legend(fig, {NAMES[i] for i in np.unique(lab)}, loc="lower center", ncol=9, fontsize=12)
    fig.tight_layout(rect=(0, 0.9 / fig.get_figheight(), 1, 1))
    fig.savefig(path, dpi=min(240, 2600 * cols / width), pil_kwargs={"quality": 88})
    plt.close(fig)


def plot_rois(path, slide, labels, cols=3):
    """ROIs close up: H&E next to the prediction (all of them, or the largest per type if there are more than 20)."""
    order = sorted(slide.rois, key=lambda r: (ROI_ORDER.index(r[1]) if r[1] in ROI_ORDER else 99, r[0]))
    if len(order) > 20:
        keep = [r for t in ROI_ORDER for r in sorted((r for r in order if r[1] == t), key=lambda r: -r[2].area)[:MAX_CLOSE_UPS.get(t, 3)]]
        order = [r for r in order if r in keep]
    rows = int(np.ceil(len(order) / cols))
    fig, axes = plt.subplots(rows, cols * 2, figsize=(cols * 7, rows * 3.7 + 0.8), squeeze=False)
    for ax in axes.ravel():
        ax.set_axis_off()
    used = set()
    for k, (i, name, geometry) in enumerate(order):
        x0, y0, x1, y1 = geometry.bounds
        side = max(x1 - x0, y1 - y0) * 1.25
        x0, y0 = int((x0 + x1 - side) / 2), int((y0 + y1 - side) / 2)
        level = slide.osr.get_best_level_for_downsample(side / 700)
        px = int(side / slide.osr.level_downsamples[level])
        image = cv2.resize(np.asarray(slide.osr.read_region((x0, y0), level, (px, px)).convert("RGB")), (700, 700), interpolation=cv2.INTER_AREA)
        grid = ((np.arange(700) + 0.5) / 700 * side)
        r = np.clip((y0 + grid) / slide.scale, 0, slide.shape[0] - 1).astype(int)
        c = np.clip((x0 + grid) / slide.scale, 0, slide.shape[1] - 1).astype(int)
        lab = np.where(slide.tissue[np.ix_(r, c)], labels[np.ix_(r, c)], 0)
        used |= {NAMES[j] for j in np.unique(lab)}
        for ax, img, title in zip(axes[k // cols, (k % cols) * 2:(k % cols) * 2 + 2], [image, _paint(image, lab, 0.5)], [f"ROI {i}: {name}", "prediction"]):
            ax.imshow(img)
            _outline(ax, slide, geometry, side / 700, (x0 * 700 / side, y0 * 700 / side), lw=1.5)
            ax.set(xlim=(0, 700), ylim=(700, 0))
            ax.set_title(title, fontsize=11)
    _legend(fig, used, loc="lower center", ncol=9, fontsize=11)
    fig.tight_layout(rect=(0, 0.6 / fig.get_figheight(), 1, 1))
    fig.savefig(path, dpi=150, pil_kwargs={"quality": 88})
    plt.close(fig)


def class_area(slide, labels):
    counts = np.bincount(labels[slide.tissue & (labels > 0)], minlength=len(NAMES))
    return [{"slide": slide.name, "class": NAMES[i], "area_mm2": counts[i] * MAP_MPP ** 2 / 1e6, "share": counts[i] / max(counts.sum(), 1)}
            for i in range(1, len(NAMES)) if counts[i]]


def roi_performance(slide, labels):
    rows = []
    for i, name, geometry in slide.rois:
        inside = labels[slide.roi_mask(geometry) & slide.tissue]
        counts = np.bincount(inside, minlength=len(NAMES))
        rows.append({"slide": slide.name, "roi_id": i, "roi": name, "tissue_mm2": inside.size * MAP_MPP ** 2 / 1e6,
                     "covered": 1 - counts[0] / max(inside.size, 1), **{f"px_{n}": int(counts[j]) for j, n in enumerate(NAMES) if j}})
    return rows


def _shares(table, by):
    px = table.groupby(by, sort=False)[[c for c in table if c.startswith("px_")]].sum()
    px.columns = [c[3:] for c in px.columns]
    return px.div(px.sum(axis=1).clip(lower=1), axis=0)


def key_numbers(perf):
    """Per ROI type: share called the right class and share called tumour, pooled over the slides."""
    share = _shares(perf, "roi")
    per_slide = _shares(perf.assign(key=perf["roi"] + "|" + perf["slide"]), "key")["tumor"]
    rows = []
    for roi in [r for r in ROI_ORDER if r in share.index]:
        s = share.loc[roi]
        rows.append({"ROI": roi, "ROIs": int((perf["roi"] == roi).sum()), "slides": perf.loc[perf["roi"] == roi, "slide"].nunique(),
                     "tissue mm²": round(perf.loc[perf["roi"] == roi, "tissue_mm2"].sum(), 2),
                     "called the right class": f"{s[EXPECTED[roi]].sum():.0%}" if EXPECTED.get(roi) else "no such class", "called tumor": f"{s['tumor']:.0%}",
                     "called tumor, per slide (median, range)": "{:.0%} ({:.0%}–{:.0%})".format(*(lambda v: (v.median(), v.min(), v.max()))(per_slide[[k for k in per_slide.index if k.startswith(roi + "|")]])),
                     "not covered by a prediction": f"{1 - np.average(perf.loc[perf['roi'] == roi, 'covered'], weights=perf.loc[perf['roi'] == roi, 'tissue_mm2']):.0%}"})
    return pd.DataFrame(rows)


def plot_performance(path, perf):
    """What was predicted inside the ROIs: all slides pooled, then one panel per ROI type with a row per slide."""
    known = [r for r in ROI_ORDER if (perf["roi"] == r).any()]
    perf = perf[perf["roi"].isin(known)]
    tables = [("all slides pooled", _shares(perf, "roi").reindex(known), None)]
    if perf["slide"].nunique() > 1:
        tables += [(f"{r}, per slide", _shares(perf[perf["roi"] == r], "slide"), r) for r in known]
    shown = [n for n in NAMES[1:] if max(t[n].max() for _, t, _ in tables) >= 0.01]
    heights = [len(t) for _, t, _ in tables]
    fig, axes = plt.subplots(len(tables), 1, figsize=(0.95 * len(shown) + 4.5, 0.4 * sum(heights) + 0.75 * len(tables) + 1), height_ratios=heights, squeeze=False)
    for ax, (title, t, roi_type) in zip(axes[:, 0], tables):
        t = t[shown]
        ax.imshow(t, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for y, row in enumerate(t.index):
            if not t.loc[row].sum():
                ax.text(0, y, "no prediction", ha="center", va="center", fontsize=8, color="#777777")
            for x, n in enumerate(shown):
                v = t.iloc[y, x]
                ax.text(x, y, f"{v:.0%}" if v >= 0.005 else "", ha="center", va="center", fontsize=9, color="white" if v > 0.55 else "black")
        for x, n in enumerate(shown):
            right = [y for y, row in enumerate(t.index) if n in EXPECTED.get(roi_type or row, [])]
            for y in right:
                ax.add_patch(plt.Rectangle((x - 0.5, y - 0.5), 1, 1, fill=False, ec="#1a9641", lw=2))
        ax.set_yticks(range(len(t)), [str(i)[:32] for i in t.index], fontsize=9)
        ax.set_xticks(range(len(shown)), shown if ax is axes[0, 0] else [], rotation=35, ha="left")
        ax.xaxis.tick_top()
        ax.set_title(title, fontsize=11, loc="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_class_area(path, area):
    table = area.pivot(index="slide", columns="class", values="share").fillna(0)
    table = table[[n for n in NAMES if n in table]]
    total = area.groupby("slide")["area_mm2"].sum()
    fig, ax = plt.subplots(figsize=(14, 0.8 * len(table) + 1.8))
    left = np.zeros(len(table))
    for n in table:
        ax.barh(range(len(table)), table[n], left=left, color=CLASSES[n], label=n)
        for y, (a, v) in enumerate(zip(left, table[n])):
            if v > 0.04:
                ax.text(a + v / 2, y, f"{v:.0%}", ha="center", va="center", fontsize=10, color="white")
        left += table[n].to_numpy()
    ax.set_yticks(range(len(table)), [f"{s}\n{total[s]:.0f} mm² tissue" for s in table.index], fontsize=9)
    ax.set(xlim=(0, 1), xlabel="share of tissue area")
    ax.invert_yaxis()
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(ncol=8, frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.25), fontsize=9)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def write_results(approach_dir, title, description, entries, label_maps):
    """entries: slides from the config; label_maps: slide name -> label map (uint8, indices into NAMES)."""
    out = Path(approach_dir) / "results"
    out.mkdir(parents=True, exist_ok=True)
    area, perf, done = [], [], []
    for entry in entries:
        name = Path(entry["slide_path"]).stem
        if name not in label_maps:
            continue
        slide, labels = Slide(entry), label_maps[name]
        assert labels.shape == slide.shape, (labels.shape, slide.shape)
        np.savez_compressed(out / f"{name}_labels.npz", labels=labels, names=np.array(NAMES), mpp=MAP_MPP)
        plot_overview(out / f"{name}_overview.jpg", slide, labels, title)
        if slide.rois:
            plot_rois(out / f"{name}_rois.jpg", slide, labels)
        n = write_geojson(out / f"{name}_predictions.geojson", for_export(slide, labels), slide)
        area += class_area(slide, labels)
        perf += roi_performance(slide, labels)
        done.append((name, n))
        print(f"  results: {name} ({n} QuPath regions)", flush=True)
    area, perf = pd.DataFrame(area), pd.DataFrame(perf)
    area.to_csv(out / "class_area.csv", index=False)
    plot_class_area(out / "class_area.png", area)
    parts = [f"<h1>{html.escape(title)}</h1><p>{html.escape(description)}</p>"]
    if len(perf):
        perf.to_csv(out / "roi_performance.csv", index=False)
        plot_performance(out / "roi_performance.png", perf)
        parts += ["<h2>Performance on your ROIs</h2>", key_numbers(perf).to_html(index=False, border=0),
                  "<p>Shares are of the tissue area inside the ROIs; glass is left out. Rows below = what you drew, columns = what was predicted. Green frame = right class.</p>",
                  "<img src='roi_performance.png' style='max-width:900px'>"]
    mm2 = area.pivot(index="class", columns="slide", values="area_mm2").fillna(0)
    parts += ["<h2>Class statistics (whole tissue)</h2>", "<img src='class_area.png'>", "<h3>Area in mm²</h3>",
              mm2.reindex([n for n in NAMES if n in mm2.index]).round(2).to_html(border=0)]
    for name, n in done:
        parts += [f"<h2>{html.escape(name)}</h2><p>QuPath file: <a href='{name}_predictions.geojson'>{name}_predictions.geojson</a> ({n} regions). In QuPath, switch on View > Fill annotations to see filled colours.</p>",
                  f"<a href='{name}_overview.jpg'><img src='{name}_overview.jpg'></a>"]
        if (out / f"{name}_rois.jpg").exists():
            parts += ["<h3>Your ROIs close up</h3>", f"<a href='{name}_rois.jpg'><img src='{name}_rois.jpg'></a>"]
    style = ("body{font-family:sans-serif;margin:2em auto;max-width:1500px;padding:0 1em}img{max-width:100%;border:1px solid #ddd}"
             "table{border-collapse:collapse}td,th{padding:4px 12px;border-bottom:1px solid #ddd;text-align:right}h2{margin-top:2em}")
    (out / "report.html").write_text(f"<!doctype html><meta charset='utf-8'><title>{html.escape(title)}</title><style>{style}</style>{''.join(parts)}")
    print("report:", out / "report.html", flush=True)
    return area, perf
