"""Tumour vs healthy epithelium: all approaches on the same nuclei.

    python common/compare.py          # needs the results of approaches 1, 2, 4, 5 and 7

Nuclei: the random ones CytoFormer was run on (up to 60 per annotated class and slide). Only nuclei that NuLite or
CytoFormer takes for epithelial are used, because annotated areas also contain lymphocytes and fibroblasts.
CONCH and IGNITE get the class of their map at the nucleus. HistoPLUS finds its own nuclei: the nearest one within 5 µm
counts, a nucleus it did not find is not tumour.

The most probable class is not always the best choice (CytoFormer rarely gives "tumor" the highest probability, but the
probability itself separates well). The cell models are therefore also scored with a cut-off on
tumour share = p_tumour / (p_tumour + p_epithelium). For every slide the cut-off is chosen on the other slides only;
the cut-off to use on new slides (chosen on all of them) is printed, and the AUROC (each slide counts the same).

Output in outputs/comparison/: tumour_vs_healthy.csv (mean over slides), per_slide.csv, nuclei.csv.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score
from results import NAMES, Slide, load_config

MAPS = {"CONCH": "01_text_prompt_zero_shot", "IGNITE": "02_ignite_segmentation"}
CELL_MODELS = {"NuLite": ("04_nulite", "Neoplastic", "Epithelial"), "CytoFormer": ("05_cytoformer", "tumor", "Epithelium"),
               "HistoPLUS": ("07_histoplus", "Cancer cell", "Epithelial")}
CUTS = np.r_[0, np.geomspace(1e-5, 0.9, 60), 1 - np.geomspace(0.09, 1e-6, 40)]
AREAS = ["tumor", "healthy_epithelial"]


def at_nuclei(slide, cells, labels):
    row, col = ((cells[c] / slide.scale).astype(int).clip(0, n - 1) for c, n in zip(("y", "x"), labels.shape))
    return labels[row, col]


def share(called, cells):
    """Share called tumour per slide (rows) and annotated class (columns)."""
    return called.groupby([cells["slide"], cells["annotation"]]).mean().unstack()


def best_cut(shares, slides):
    """Cut-off with the best mean of 'tumour found' and 'healthy epithelium not called tumour'."""
    return max(CUTS, key=lambda c: shares[c].loc[slides, "tumor"].mean() - shares[c].loc[slides, "healthy_epithelial"].mean())


def main():
    _, root, entries = load_config()
    parts = []
    for entry in entries:
        name = Path(entry["slide_path"]).stem
        file = root / "05_cytoformer" / "cells" / f"{name}.csv"
        if not file.exists():
            continue
        slide, cells = Slide(entry), pd.read_csv(file, dtype={"slide": str})
        for model, folder in MAPS.items():
            saved = np.load(root / folder / "results" / f"{name}_labels.npz")
            cells[model] = at_nuclei(slide, cells, saved["labels"])
        for model, (folder, tumour, healthy) in CELL_MODELS.items():
            other = pd.read_csv(root / folder / "cells" / f"{name}.csv")
            distance, nearest = cKDTree(other[["x", "y"]]).query(cells[["x", "y"]])
            found, other = distance * slide.mpp < 5, other.iloc[nearest].reset_index(drop=True)
            cells[f"{model}_class"] = other["cell_class"].where(found, "not found")
            cells[f"{model}_share"] = (other[f"p_{tumour}"] / (other[f"p_{tumour}"] + other[f"p_{healthy}"])).where(found, -1)
        parts.append(cells)
    cells = pd.concat(parts, ignore_index=True)
    for model in MAPS:
        cells[model] = np.array(NAMES)[cells[model]]
    epithelial = cells["nulite_class"].isin(["Neoplastic", "Epithelial"]) | cells["cell_class"].isin(["tumor", "Epithelium"])
    used = cells[epithelial & cells["annotation"].isin(AREAS)]
    weight = 1 / used.groupby(["slide", "annotation"])["x"].transform("size")

    models = {"CONCH (best words)": share(used["CONCH"] == "tumor", used), "IGNITE": share(used["IGNITE"] == "tumor", used)}
    for model, (_, tumour, _) in CELL_MODELS.items():
        shares = {c: share(used[f"{model}_share"] > c, used) for c in CUTS}
        slides = shares[0].index
        models[f"{model} as released"] = share(used[f"{model}_class"] == tumour, used)
        models[f"{model}, cut-off from other slides"] = pd.DataFrame({s: shares[best_cut(shares, slides.drop(s))].loc[s] for s in slides}).T
        auroc = roc_auc_score(used["annotation"] == "tumor", used[f"{model}_share"], sample_weight=weight)
        print(f"{model}: AUROC {auroc:.2f}, cut-off for new slides {best_cut(shares, slides):.2g}, nuclei found {(used[f'{model}_class'] != 'not found').mean():.0%}")
    per_slide = pd.concat(models, names=["model"])[AREAS]
    rng, rows = np.random.default_rng(0), {}
    for model, table in models.items():
        row = {}
        for area, text in zip(AREAS, ("tumour found", "healthy called tumour")):
            x = table[area].dropna().to_numpy()
            low, high = np.percentile([rng.choice(x, len(x)).mean() for _ in range(5000)], [2.5, 97.5])
            row |= {text: x.mean(), f"{text}, 95% interval": f"{low:.2f}-{high:.2f}", f"{text}, slides": len(x)}
        rows[model] = row
    table = pd.DataFrame(rows).T
    out = root / "comparison"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "tumour_vs_healthy.csv", index_label="model")
    per_slide.to_csv(out / "per_slide.csv")
    cells.to_csv(out / "nuclei.csv", index=False)
    print(f"{len(used)} epithelial nuclei on {used['slide'].nunique()} slides")
    print(table.to_string(float_format="{:.2f}".format))


if __name__ == "__main__":
    main()
