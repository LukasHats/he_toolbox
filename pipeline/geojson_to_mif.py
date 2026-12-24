"""Moves the regions predicted on an H&E slide to the pixels of its mIF image, with the saved VALIS registration.

    conda activate valis
    python pipeline/geojson_to_mif.py predictions/<slide>.geojson --registration <valis results>/<sample> --out on_mif

--registration is the folder that run_valis.py --variants (TSPC_NSCLC_ICB) writes per sample. best_run.json in there
names the registration to use; a sample without a usable one stops here. For a registration made in another way:

    python pipeline/geojson_to_mif.py <slide>.geojson --registrar <run>_registrar.pickle --sample <sample> --out on_mif
                                      [--crop <slide>_autocrop.json]

Steps: cut the regions to the part of the H&E that was registered -> more points on long edges, so that they can bend ->
pixels of the H&E crop -> VALIS (rigid + non-rigid) -> repair outlines that cross themselves.

Output: <out>/<sample>.geojson, the name that transfer_geojson_adata expects (sample = imageid of the mIF cells), and
<out>/<sample>_transfer.json with the registration that was used, its error and the number of regions.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import box, mapping, shape

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from geometry import valid_geometry  # noqa: E402

EDGE_UM = 20  # longest straight edge that is moved without extra points
MIN_MATCHES = 20  # rigid check of run_valis.py: with fewer matches the registration is not reliable


def chosen_run(folder):
    """Registrar, H&E slide, crop box and error of the best run of run_valis.py --variants."""
    best = json.loads((folder / "best_run.json").read_text())
    run = best.get("best_run")
    if not run:
        sys.exit(f"{folder.name}: no usable registration: {best.get('reason', 'no best run')}")
    settings = json.loads((folder / run / "run_settings.json").read_text())
    registered = settings.get("he_registered", settings["he"])
    crop = None if registered == settings["he"] else folder / "he_crop" / Path(registered).name.replace(".ome.tiff", ".json")
    return folder / run / "data" / f"{run}_registrar.pickle", Path(settings["he"]).stem, crop, {"run": run, "median_um": best.get("median_um"), "p90_um": best.get("p90_um")}


def to_crop(xy, crop):
    """Pixels of the whole H&E -> pixels of the registered H&E (the crop, mirrored if the section lay upside down)."""
    if crop is None:
        return xy
    x = crop["x0"] + crop["w"] - 1 - xy[:, 0] if crop["mirrored"] else xy[:, 0] - crop["x0"]
    return np.c_[x, xy[:, 1] - crop["y0"]]


def move(regions, he, mif, crop):
    """The regions (H&E pixels) in mIF pixels, None where nothing is left. All points go through VALIS in one call: one call per region takes hours."""
    w, h = he.slide_dimensions_wh[0]
    x0, y0 = (crop["x0"], crop["y0"]) if crop else (0, 0)
    regions = shapely.intersection(shapely.make_valid(np.array(regions, dtype=object)), box(x0, y0, x0 + w - 1, y0 + h - 1))
    regions = shapely.segmentize(regions, EDGE_UM / he.resolution)
    moved = shapely.set_coordinates(regions, he.warp_xy_from_to(to_crop(shapely.get_coordinates(regions), crop), mif))
    image = box(0, 0, *mif.slide_dimensions_wh[0])
    crossing = sum(not g.is_valid for g in moved)
    return [None if g.is_empty else valid_geometry(shapely.intersection(shapely.make_valid(g), image)) for g in moved], crossing


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("geojson", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--registration", type=Path, help="folder of the sample in the results of run_valis.py --variants")
    source.add_argument("--registrar", type=Path, help="registrar pickle of any VALIS run with one H&E and one mIF image")
    parser.add_argument("--crop", type=Path, help="with --registrar: JSON of the H&E crop that was registered (x0, y0, w, h, mirrored)")
    parser.add_argument("--sample", help="name of the output, default: name of the registration folder")
    args = parser.parse_args()
    if args.registrar and not args.sample:
        parser.error("--registrar needs --sample")

    pickle, crop_file, info = args.registrar, args.crop, {}
    if args.registration:
        pickle, he_name, crop_file, info = chosen_run(args.registration)
        if he_name != args.geojson.stem:
            sys.exit(f"{args.registration.name}: registered with the H&E {he_name}, but the regions are from {args.geojson.stem}")
    crop = json.loads(crop_file.read_text()) if crop_file else None
    sample = args.sample or args.registration.name
    data = json.loads(args.geojson.read_text())

    from valis import registration  # takes long, so only after the checks above
    try:
        registrar = registration.load_registrar(str(pickle))
        mif = registrar.get_ref_slide()
        others = [s for s in registrar.slide_dict.values() if s.name != mif.name]
        if len(others) != 1:
            sys.exit(f"{sample}: expected one H&E and one mIF image in the registration, found {len(others) + 1} images")
        he, matches = others[0], len(others[0].xy_matched_to_prev)
        if matches < MIN_MATCHES:
            sys.exit(f"{sample}: only {matches} matches between H&E and mIF, the registration is not reliable")
        moved, crossing = move([shape(f["geometry"]) for f in data["features"]], he, mif, crop)
    finally:
        registration.kill_jvm()

    features = [{**f, "geometry": mapping(g)} for f, g in zip(data["features"], moved) if g is not None]
    args.out.mkdir(parents=True, exist_ok=True)
    info = {"sample": sample, "he": args.geojson.stem, "registrar": str(pickle), **info, "rigid_matches": matches, "crop": crop, "regions_he": len(moved), "regions_mif": len(features), "repaired": crossing}
    for ending, content in ((".geojson", {**data, "features": features}), ("_transfer.json", info)):
        temporary = args.out / f"{sample}{ending}.tmp"  # a half-written file never has the final name
        temporary.write_text(json.dumps(content))
        temporary.replace(args.out / f"{sample}{ending}")
    print(f"{sample}: {len(features)} of {len(moved)} regions lie on the mIF, {crossing} outlines repaired, {matches} matches -> {args.out / sample}.geojson")


if __name__ == "__main__":
    main()
