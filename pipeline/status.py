"""What is done, what failed and how good the registrations are, for all slides of the sheets.

    python pipeline/status.py --sheets sheets --predictions predictions --registration <valis results> --on-mif on_mif

Writes status.csv and pairs_todo.csv (pairs without a registration) into the sheets folder and prints a short overview with the jobs that have
to run again.
"""

import argparse
import json
from pathlib import Path

import pandas as pd


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("--sheets", "--predictions", "--registration", "--on-mif"):
        parser.add_argument(name, type=Path, required=True)
    args = parser.parse_args()

    slides, pairs = pd.read_csv(args.sheets / "he.csv", dtype=str), pd.read_csv(args.sheets / "pairs.csv", dtype=str)
    rows = []
    for slide in slides["slide"]:
        s = read(args.predictions / f"{slide}_summary.json")
        rows.append({"slide": slide, "predicted": bool(s), "tissue_mm2": s.get("tissue_mm2"), "nuclei": s.get("nuclei"), "tumour_cut": s.get("tumour_cut"),
                     "minutes": sum(s.get("minutes", {}).values()) or None, **{f"mm2_{k}": s.get("mm2", {}).get(k, 0) if s else None for k in ("carcinoma", "healthy_epithelial", "healthy_alveolar", "necrosis")}})
    table = pd.DataFrame(rows)
    sheet = pairs[["sample", "comet", "he"]]
    pairs["slide"] = [Path(p).stem for p in pairs["he"]]
    more = []
    for sample in pairs["sample"]:
        best, moved = read(args.registration / sample / "best_run.json"), read(args.on_mif / f"{sample}_transfer.json")
        more.append({"registered": bool(best.get("best_run")), "registration_failed": bool(best) and not best.get("best_run"), "reason": best.get("reason"),
                     "median_um": best.get("median_um"), "moved": bool(moved), "regions_on_mif": moved.get("regions_mif")})
    pairs = pd.concat([pairs[["sample", "slide"]], pd.DataFrame(more, index=pairs.index)], axis=1)
    table.merge(pairs, on="slide", how="left").to_csv(args.sheets / "status.csv", index=False)

    def show(what, done, script):
        missing = [str(i) for i, d in done.items() if not d]  # index = row of the sheet = array index
        print(f"{what}: {len(done) - len(missing)} of {len(done)}" + (f", missing: sbatch --array={','.join(missing)} {script}" if missing else ""))

    show("predicted", table["predicted"], "pipeline/slurm/predict_he.sh")
    todo = sheet[~(pairs["registered"] | pairs["registration_failed"])]  # own sheet: valis_variants.sh takes a sheet, not single rows
    todo.to_csv(args.sheets / "pairs_todo.csv", index=False)
    print(f"registration finished: {len(pairs) - len(todo)} of {len(pairs)}" +
          (f", missing: sbatch --array=0-{len(todo) - 1}%8 valis_variants.sh {(args.sheets / 'pairs_todo.csv').resolve()} --no-export" if len(todo) else ""))
    for row in pairs[pairs["registration_failed"]].itertuples():
        print(f"  not usable: {row.sample}: {row.reason}")
    show("moved to the mIF, of the usable registrations", pairs["moved"][pairs["registered"]], "pipeline/slurm/geojson_to_mif.sh")
    if table["tumour_cut"].nunique() > 1:
        print(f"WARNING: slides with different tumour cut-offs: {sorted(table['tumour_cut'].dropna().unique())}")
    if pairs["median_um"].notna().any():
        print("registration error, median per sample (µm):", pairs["median_um"].describe()[["min", "50%", "max"]].round(1).to_dict())


if __name__ == "__main__":
    main()
