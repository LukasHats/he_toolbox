"""Run notebook 01 inside the ROIs of several slides, at several tile scales, then summarise the ROI results.
(Whole slides, with overview pictures and QuPath files: whole_slide.py.)

The notebook does the work; this script only runs it once per slide and tile scale (headless)
and pools the exported CSVs over slides.

Usage (he_classification env, from the repository root):

    python approaches/01_text_prompt_zero_shot/run_slides.py                  # tile_mpp from the config
    python approaches/01_text_prompt_zero_shot/run_slides.py --mpp 0.5 0.25   # both tile scales
    python approaches/01_text_prompt_zero_shot/run_slides.py --mpp 0.5 0.25 --summary-only

Slides come from `slides:` in config/local.yaml (each with slide_path and rois_geojson),
otherwise from slide_path / rois_geojson. Per run, the outputs and the executed notebook go to
outputs/01_text_prompt_zero_shot/<slide>/<tile_px>px_<mpp>mpp/; the summary goes to
outputs/01_text_prompt_zero_shot/summary/.
"""

import argparse
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
import yaml
from nbclient import NotebookClient
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
REPO_ROOT = next(p for p in [HERE, *HERE.parents] if (p / "PLAN.md").exists())
APPROACH = "01_text_prompt_zero_shot"
NOTEBOOK = HERE / f"{APPROACH}.ipynb"
TILE_PX = 224  # same as TILE_PX in the notebook

# Same as in notebook section 8
ROI_TRUTH = {
    "tumor_core": "malignant",
    "tumor": "malignant",
    "normal_alveolar": "benign",
    "normal_epithelium": "benign",
    "bronchus": "benign",
}
# ROI name -> lung_specific class that counts as the right call (tissue map check)
ROI_EXPECTED_CLASS = {
    "tumor_core": "tumor",
    "tumor": "tumor",
    "normal_alveolar": "normal_alveolar",
    "normal_epithelium": "normal_epithelium",
    "bronchus": "normal_epithelium",
    "stroma": "stroma",
    "necrosis": "necrosis",
}
PAIRS = ["malignant_vs_benign_epithelium", "carcinoma_vs_normal_lung_epithelium", "tumor_vs_healthy", "nuclear_description"]
# Prompt set -> class that means tumour (notebook section 4)
TUMOR_CLASS = {"lung_specific": "tumor", "generic": "tumor", "epithelium": "malignant_epithelium"}
BASELINE = "tissue_map"  # lung_specific map: log P(tumor) - log P(normal_alveolar + normal_epithelium)


def load_config():
    path = Path(os.environ.get("HE_TOOLBOX_CONFIG", REPO_ROOT / "config" / "local.yaml"))
    config = yaml.safe_load(path.read_text())
    output_root = Path(config.get("output_root") or "outputs")
    if not output_root.is_absolute():
        output_root = REPO_ROOT / output_root
    slides = config.get("slides") or [{"slide_path": config["slide_path"], "rois_geojson": config.get("rois_geojson")}]
    return config, output_root, slides


def run_dir(output_root, slide_path, mpp, whole_slide=False):
    return output_root / APPROACH / Path(slide_path).stem / f"{TILE_PX}px_{mpp}mpp{'_whole_slide' if whole_slide else ''}"


def run_notebook(output_root, slide, mpp, models, whole_slide=False):
    out = run_dir(output_root, slide["slide_path"], mpp, whole_slide)
    out.mkdir(parents=True, exist_ok=True)
    run_config = {
        "slide_path": str(slide["slide_path"]),
        "rois_geojson": str(slide["rois_geojson"]) if slide.get("rois_geojson") else "",
        "tile_only_rois": not whole_slide,
        "output_root": str(output_root),
        "tile_mpp": mpp,
        "models": models,
    }
    config_path = out / "run_config.yaml"
    config_path.write_text(yaml.safe_dump(run_config, sort_keys=False))
    os.environ["HE_TOOLBOX_CONFIG"] = str(config_path)  # the kernel inherits this

    nb = nbformat.read(NOTEBOOK, as_version=4)
    client = NotebookClient(nb, timeout=None, kernel_name="python3", resources={"metadata": {"path": str(HERE)}})
    start, ok = time.time(), False
    try:
        client.execute()
        status, ok = "ok", True
    except Exception as e:  # keep going with the other slides
        lines = [x for x in re.sub(r"\x1b\[[0-9;]*m", "", str(e)).splitlines() if x.strip()]
        status = f"FAILED: {lines[-1] if lines else type(e).__name__}"
    finally:
        nbformat.write(nb, out / f"{APPROACH}.executed.ipynb")
    print(f"  {Path(slide['slide_path']).stem} @ {mpp} µm/px: {status} ({(time.time() - start) / 60:.1f} min)", flush=True)
    return ok


def load_tiles(output_root, slides, mpp, model):
    """Tiles of all slides for one scale and model: ROI, truth, tissue-map probabilities, binary scores."""
    frames = []
    for slide in slides:
        out = run_dir(output_root, slide["slide_path"], mpp)
        zs_csv, mb_csv = out / f"zs_{model}_lung_specific_tiles.csv", out / f"mb_{model}_tiles.csv"
        if not (zs_csv.exists() and mb_csv.exists()):
            continue
        zs = pd.read_csv(zs_csv)
        mb = pd.read_csv(mb_csv)[["tile_id", "epithelial", *[f"score_{p}" for p in [BASELINE, *PAIRS]]]]
        df = zs.merge(mb, on="tile_id", validate="one_to_one")
        df.insert(0, "slide", Path(slide["slide_path"]).stem)
        frames.append(df)
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    df = df[df["roi"] != "none"].copy()
    df["roi"] = df["roi"].str.lower()
    df["truth"] = df["roi"].map(ROI_TRUTH)
    return df


def auroc(y, score):
    return roc_auc_score(y, score) if 0 < y.sum() < len(y) else np.nan


def learned_cutoffs(df, score):
    """Cut-off for "tumour" set on all slides but one, applied to the slide left out.

    The cut-off maximises, averaged over the training slides, tumour recall + specificity of the
    worst non-tumour ROI type. Returns the fraction of tiles called tumour per ROI name.
    """
    called = lambda d, t: (d[f"score_{score}"] > t).groupby(d["roi"]).mean()
    is_tumor = lambda r: r.index.map(ROI_TRUTH) == "malignant"
    rows = []
    for held_out in df["slide"].unique():
        train = df[df["slide"] != held_out]

        def quality(t):
            values = []
            for _, d in train.groupby("slide"):
                r = called(d, t)
                if is_tumor(r).any() and not is_tumor(r).all():
                    values.append((r[is_tumor(r)].mean() + 1 - r[~is_tumor(r)].max()) / 2)
            return np.mean(values) if values else np.nan

        candidates = np.quantile(train[f"score_{score}"], np.linspace(0, 1, 400)) if len(train) else []
        q = np.array([quality(t) for t in candidates])
        if len(q) == 0 or np.isnan(q).all():
            continue
        cutoff = np.median(candidates[q >= np.nanmax(q) - 1e-9])
        rows.append({"held_out_slide": held_out, "score": score, "cutoff": cutoff, **called(df[df["slide"] == held_out], cutoff)})
    return rows


def summarise(output_root, slides, mpps, models):
    summary_dir = output_root / APPROACH / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    auroc_rows, class_rows, mb_rows, cutoff_rows, set_rows = [], [], [], [], []

    for mpp in mpps:
        for model in models:
            df = load_tiles(output_root, slides, mpp, model)
            if df is None:
                print(f"no outputs for {model} @ {mpp} µm/px")
                continue
            scores = [BASELINE, *PAIRS]

            # 1. Malignant vs benign: AUROC per slide and pooled, tile level; pooled ROI level (mean score per ROI)
            labelled = df[df["truth"].notna()]
            # "tumor vs all other ROIs" also counts stroma, necrosis, ... as not malignant
            everything = df.assign(truth=np.where(df["truth"] == "malignant", "malignant", "other"))
            for subset, sub in [("epithelial tiles", labelled[labelled["epithelial"]]), ("all ROI tiles", labelled),
                                ("tumor vs all other ROIs", everything)]:
                groups = [(s, g) for s, g in sub.groupby("slide")] + [("pooled", sub)]
                for slide, g in groups:
                    y = (g["truth"] == "malignant").astype(int).to_numpy()
                    for score in scores:
                        auroc_rows.append({"mpp": mpp, "model": model, "tiles": subset, "level": "tile", "slide": slide,
                                           "score": score, "AUROC": auroc(y, g[f"score_{score}"].to_numpy()),
                                           "n_malignant": int(y.sum()), "n_benign": int(len(y) - y.sum())})
                # Coarser check: one sample per ROI polygon (mean score), because neighbouring tiles are not independent
                per_roi = sub.groupby(["slide", "roi_id"]).agg(truth=("truth", "first"),
                                                               **{s: (f"score_{s}", "mean") for s in scores})
                y = (per_roi["truth"] == "malignant").astype(int).to_numpy()
                for score in scores:
                    auroc_rows.append({"mpp": mpp, "model": model, "tiles": subset, "level": "ROI",
                                       "slide": "pooled", "score": score, "AUROC": auroc(y, per_roi[score].to_numpy()),
                                       "n_malignant": int(y.sum()), "n_benign": int(len(y) - y.sum())})

            # 2. Tissue map check: fraction of tiles per predicted class, per ROI name (pooled and per slide)
            for slide, g in [*df.groupby("slide"), ("pooled", df)]:
                for roi, r in g.groupby("roi"):
                    fractions = r["class"].value_counts(normalize=True)
                    expected = ROI_EXPECTED_CLASS.get(roi)
                    class_rows.append({"mpp": mpp, "model": model, "slide": slide, "roi": roi, "n_tiles": len(r),
                                       "expected": expected,
                                       "correct": fractions.get(expected, 0.0) if expected else np.nan,
                                       **{f"frac_{c}": v for c, v in fractions.items()}})

            # Prompt sets compared: share of tiles whose best class is the tumour class (no cut-off)
            for set_name, tumor_class in TUMOR_CLASS.items():
                for slide in slides:
                    t = pd.read_csv(run_dir(output_root, slide["slide_path"], mpp) / f"zs_{model}_{set_name}_tiles.csv")
                    t = t[t["roi"] != "none"]
                    set_rows += [{"mpp": mpp, "model": model, "prompt_set": set_name, "slide": Path(slide["slide_path"]).stem,
                                  "roi": roi.lower(), "n_tiles": len(g), "n_called_tumour": int((g["class"] == tumor_class).sum())}
                                 for roi, g in t.groupby("roi")]

            # 3. Cut-off learned on the other slides (all ROI tiles)
            for score in scores:
                cutoff_rows += [{"mpp": mpp, "model": model, **row} for row in learned_cutoffs(df, score)]

            # 4. Fraction of epithelial tiles called malignant (score > 0) per ROI name
            epi = df[df["epithelial"]]
            for slide, g in [*epi.groupby("slide"), ("pooled", epi)]:
                for roi, r in g.groupby("roi"):
                    mb_rows.append({"mpp": mpp, "model": model, "slide": slide, "roi": roi, "truth": ROI_TRUTH.get(roi),
                                    "n_epithelial": len(r),
                                    **{p: (r[f"score_{p}"] > 0).mean() for p in PAIRS}})

    auroc_table = pd.DataFrame(auroc_rows)
    class_table = pd.DataFrame(class_rows)
    mb_table = pd.DataFrame(mb_rows)
    auroc_table.to_csv(summary_dir / "auroc_malignant_vs_benign.csv", index=False)
    class_table.fillna({c: 0.0 for c in class_table.columns if c.startswith("frac_")}).to_csv(
        summary_dir / "roi_tissue_classes.csv", index=False)
    set_table = pd.DataFrame(set_rows)
    set_table.to_csv(summary_dir / "prompt_sets_called_tumour.csv", index=False)
    cutoff_table = pd.DataFrame(cutoff_rows)
    cutoff_table.to_csv(summary_dir / "cutoff_leave_one_slide_out.csv", index=False)
    mb_table.to_csv(summary_dir / "roi_fraction_called_malignant.csv", index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    if not auroc_table.empty:
        print("\n=== AUROC malignant vs benign (tile level, per slide and pooled) ===")
        tile = auroc_table[auroc_table["level"] == "tile"]
        for (mpp, subset), t in tile.groupby(["mpp", "tiles"], sort=False):
            print(f"\n-- {mpp} µm/px, {subset}")
            print(t.pivot_table(index=["model", "score"], columns="slide", values="AUROC", sort=False).round(3).to_string())
            counts = t.drop_duplicates(["model", "slide"]).set_index(["model", "slide"])[["n_malignant", "n_benign"]]
            print("tiles (malignant / benign):",
                  "; ".join(f"{m} {s}: {r.n_malignant}/{r.n_benign}" for (m, s), r in counts.iterrows()))
        print("\n=== AUROC, pooled, one sample per ROI polygon (mean score) ===")
        roi = auroc_table[auroc_table["level"] == "ROI"]
        print(roi.pivot_table(index=["model", "score"], columns=["mpp", "tiles"], values="AUROC", sort=False)
              .round(3).to_string())
        counts = roi.drop_duplicates(["mpp", "model", "tiles"])
        print("ROIs (malignant / benign):",
              "; ".join(f"{r.model} {r.mpp} {r.tiles}: {r.n_malignant}/{r.n_benign}" for r in counts.itertuples()))
    if not class_table.empty:
        print("\n=== Tissue map (lung_specific): fraction of tiles with the expected class, pooled ===")
        pooled = class_table[class_table["slide"] == "pooled"]
        print(pooled.pivot_table(index=["roi", "expected"], columns=["mpp", "model"], values="correct", sort=False)
              .round(2).to_string())
        print("\n=== Tissue map (lung_specific): class fractions per ROI name, pooled ===")
        frac_cols = [c for c in pooled.columns if c.startswith("frac_")]
        for (mpp, model), t in pooled.groupby(["mpp", "model"], sort=False):
            print(f"\n-- {model} @ {mpp} µm/px")
            shown = t.set_index("roi")[["n_tiles", *frac_cols]].fillna(0.0)
            shown = shown.loc[:, (shown != 0).any()]
            shown.columns = [c.removeprefix("frac_") for c in shown.columns]
            print(shown.round(2).to_string())
    if not mb_table.empty:
        print("\n=== Fraction of epithelial tiles called malignant (score > 0), pooled ===")
        pooled = mb_table[mb_table["slide"] == "pooled"]
        for (mpp, model), t in pooled.groupby(["mpp", "model"], sort=False):
            print(f"\n-- {model} @ {mpp} µm/px")
            print(t.set_index("roi")[["truth", "n_epithelial", *PAIRS]].round(2).to_string())
    if not set_table.empty:
        print("\n=== Prompt sets: share of tiles called tumour, pooled (highest probability wins, no cut-off) ===")
        g = set_table.groupby(["mpp", "model", "prompt_set", "roi"], sort=False)[["n_called_tumour", "n_tiles"]].sum()
        print((g["n_called_tumour"] / g["n_tiles"]).unstack("roi").round(2).to_string())
    if not cutoff_table.empty:
        print("\n=== Fraction called tumour on each slide, cut-off set on the other slides ===")
        print(cutoff_table.round(2).to_string(index=False))
    print("\nsummary CSVs in", summary_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpp", type=float, nargs="+", help="tile scales in µm/px (default: tile_mpp from the config)")
    parser.add_argument("--models", nargs="+", help="models (default: models from the config, else keep conch)")
    parser.add_argument("--jobs", type=int, default=2, help="notebooks to run at the same time (default 2)")
    parser.add_argument("--summary-only", action="store_true", help="only pool existing outputs")
    args = parser.parse_args()

    config, output_root, slides = load_config()
    slides = [s for s in slides if s.get("rois_geojson")]  # this script only looks at the ROIs; see whole_slide.py
    mpps = args.mpp or [float(config.get("tile_mpp", 0.5))]
    models = args.models or config.get("models") or ["keep", "conch"]

    runs = [(slide, mpp) for mpp in mpps for slide in slides]
    if not args.summary_only:
        print(f"{len(runs)} runs, models {models}, {args.jobs} at a time", flush=True)
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            jobs = [pool.submit(run_notebook, output_root, slide, mpp, models) for slide, mpp in runs]
            failed = [run for run, job in zip(runs, jobs) if not job.result()]
        if failed:  # no summary: it would silently mix in outputs of older runs
            sys.exit(f"{len(failed)} of {len(runs)} runs failed, no summary written")
    summarise(output_root, slides, mpps, models)


if __name__ == "__main__":
    main()
