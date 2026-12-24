"""Finds the H&E slides and the mIF image that belongs to each, and writes the sheets for the SLURM arrays.

    python pipeline/make_sheets.py --he-dir <pre_staining_HE/40X> [more folders] --mif-dir <backsub> --cohort <sheets with sample_id> --out sheets

Only reads file names. If the storage is mounted somewhere else than on the cluster (Mac):
    ... --he-dir /Volumes/<share>/... --mif-dir /Volumes/<share>/... --rename /Volumes/<share> /mnt/sds-hd/<share>

A pair has the same sample ID (<number>_<R number>_<year>_<block>) in <date>_<ID>_pre_HE_40x.ndpi and
<date>_<ID>_Panel2_TRITC_backsub.ome.tif. Upper and lower case and the date do not matter.
--cohort: only these mIF images (column sample_id). Needed if the mIF folder holds other tissues or repeated scans.

Output in --out:
  he.csv        slide,he          every H&E slide        -> slurm/predict_he.sh
  pairs.csv     sample,comet,he   every safe pair        -> valis_variants.sh (TSPC) and slurm/geojson_to_mif.sh
  problems.csv  what was left out and why: look at this one first
"""

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

NAME = re.compile(r"^\d{8}_(?P<id>\d+_.+?)_(?:Panel\d+.*|pre_HE_40x)$", re.IGNORECASE)


def sample_id(stem):
    match = NAME.match(stem)
    return match["id"].lower() if match else None


def files(folders, endings):
    """File name without ending -> path. Only the folders themselves, not their subfolders (duplicates, not_used)."""
    found = {}
    for folder in folders:
        for path in sorted(folder.iterdir()):
            ending = next((e for e in endings if path.name.lower().endswith(e)), None)
            if ending and not path.name.startswith("."):
                stem = path.name[:-len(ending)]
                if stem in found:
                    sys.exit(f"the same file name twice, the results would overwrite each other: {found[stem]} and {path}")
                found[stem] = path
    return found


def pair(he, mif, wanted):
    """he, mif: name -> path. wanted: names of the mIF images to use, None for all."""
    pairs, problems = [], []
    by_id = {}
    for stem in he:
        by_id.setdefault(sample_id(stem), []).append(stem)
    for stem in sorted(set(wanted) - set(mif)) if wanted is not None else []:
        problems.append((stem, "in the cohort sheet, but no such mIF file"))
    use = [s for s in mif if wanted is None or s in wanted]
    ids = pd.Series({s: sample_id(s) for s in use}, dtype=object)
    for stem in use:
        key = ids[stem]
        slides = by_id.get(key, []) if key else []
        if key is None:
            problems.append((stem, "mIF name does not follow the pattern"))
        elif (ids == key).sum() > 1:
            problems.append((stem, "more than one mIF image with this sample ID: choose one with --cohort"))
        elif len(slides) > 1:
            problems.append((stem, f"more than one H&E with this sample ID: {'; '.join(slides)}"))
        elif not slides:
            number = key.split("_")[0]
            near = [s for i, group in by_id.items() if i and i.split("_")[0] == number for s in group]
            problems.append((stem, f"no H&E with this sample ID, but the same number: {'; '.join(near)}" if near else "no H&E"))
        else:
            pairs.append((stem, mif[stem], he[slides[0]]))
    paired = {p[2] for p in pairs}
    problems += [(s, "H&E without a pair (predicted, but not moved to an mIF)") for s in he if he[s] not in paired]
    return pairs, problems


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--he-dir", type=Path, nargs="+", required=True)
    parser.add_argument("--mif-dir", type=Path, required=True)
    parser.add_argument("--cohort", type=Path, nargs="+", help="CSV files with a column sample_id")
    parser.add_argument("--rename", nargs=2, metavar=("HERE", "CLUSTER"), help="replace the start of every path")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    he, mif = files(args.he_dir, (".ndpi", ".svs")), files([args.mif_dir], (".ome.tif", ".ome.tiff"))
    wanted = set(pd.concat([pd.read_csv(f, dtype=str) for f in args.cohort])["sample_id"].str.strip()) if args.cohort else None
    pairs, problems = pair(he, mif, wanted)

    def written(path):
        path = str(path)
        if args.rename:
            if not path.startswith(args.rename[0]):
                sys.exit(f"{path} does not start with {args.rename[0]}")
            path = args.rename[1] + path[len(args.rename[0]):]
        return path

    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([(s, written(p)) for s, p in he.items()], columns=["slide", "he"]).to_csv(args.out / "he.csv", index=False)
    pd.DataFrame([(s, written(c), written(h)) for s, c, h in pairs], columns=["sample", "comet", "he"]).to_csv(args.out / "pairs.csv", index=False)
    pd.DataFrame(problems, columns=["name", "problem"]).to_csv(args.out / "problems.csv", index=False)
    print(f"{len(he)} H&E slides, {len(pairs)} pairs, {len(problems)} problems -> {args.out}")


if __name__ == "__main__":
    main()
