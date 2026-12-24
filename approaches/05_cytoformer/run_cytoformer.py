"""CytoFormer (lung head) on the nuclei found by NuLite: 8 cell types, with separate classes for tumour and epithelium.

    python approaches/05_cytoformer/run_cytoformer.py                 # needs the cells of approach 4
    python approaches/05_cytoformer/run_cytoformer.py --only slide_a    # one slide
    python approaches/05_cytoformer/run_cytoformer.py --report-only

The model looks at a 56 µm square around one nucleus and is large (ViT-giant), so per slide only some random nuclei of
every annotated class are used (--per-class).

Weights: https://huggingface.co/zhihuanglab/CytoFormer (Penn Academic Software License: non-commercial research only,
access has to be requested there). Network definition: https://github.com/zhihuanglab/CytoFormer

Output in outputs/05_cytoformer/: cells/<slide>.csv (with the NuLite class of the same nucleus), geojson/<slide>_cells.geojson
(QuPath detections, tumour decided with TUMOUR_CUT), performance.csv, summary.csv (both with the classes as released).
"""

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import timm
import torch
from huggingface_hub import hf_hub_download
from scipy.spatial import cKDTree
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "common")]
from cell_mask import TUMOUR_CUT  # noqa: E402
from cells import ANNOTATED, report, write_cells_geojson  # noqa: E402
from results import Slide, load_config  # noqa: E402

APPROACH, NUCLEI = "05_cytoformer", "04_nulite"
REPO, REVISION = "zhihuanglab/CytoFormer", "6a3572026e491774e7530beb3485e31459fdbee5"
FIELD_UM, SIZE = 56, 224
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
LUNG = 9  # position of lung in the model's list of 16 organs
CLASSES = ["Chondrocyte", "Endothelium", "Epithelium", "Lymphocyte", "Macrophage", "Plasma_cell", "Stroma", "tumor"]
SHARED_NAME = {"Epithelium": "healthy_epithelial", "Lymphocyte": "lymphatic_stroma", "Plasma_cell": "lymphatic_stroma", "Macrophage": "macrophages",
               "Stroma": "stroma", "Endothelium": "stroma", "Chondrocyte": "cartilage"}


class CytoFormerLung(nn.Module):
    """Image encoder (same architecture as UNI2-h) and the linear layer for lung."""

    def __init__(self):
        super().__init__()
        self.uni_encoder = timm.create_model("vit_giant_patch14_224", pretrained=False, img_size=224, patch_size=14, depth=24, num_heads=24, init_values=1e-5,
                                             embed_dim=1536, mlp_ratio=2.66667 * 2, num_classes=0, no_embed_class=True, mlp_layer=timm.layers.SwiGLUPacked,
                                             act_layer=nn.SiLU, reg_tokens=8, dynamic_img_size=True)
        self.feat_norm = nn.LayerNorm(1536)
        self.head = nn.Linear(1536, len(CLASSES))

    def forward(self, patches):
        """uint8 patches (n, 224, 224, 3) -> class scores (n, 8)."""
        p = self.head.weight
        x = patches.to(p.device).permute(0, 3, 1, 2).to(p.dtype) / 255
        x = (x - x.new_tensor(MEAN)[:, None, None]) / x.new_tensor(STD)[:, None, None]
        return self.head(self.feat_norm(self.uni_encoder(x)))


def load_cytoformer():
    weights = torch.load(hf_hub_download(REPO, "checkpoint.pth", revision=REVISION), map_location="cpu", weights_only=True, mmap=True)
    weights = weights.get("state_dict", weights.get("model", weights))
    lung = {k.replace(f"head.heads.{LUNG}.", "head."): v for k, v in weights.items() if not k.startswith("head.") or k.startswith(f"head.heads.{LUNG}.")}
    with torch.device("meta"):
        model = CytoFormerLung()
    model.load_state_dict(lung, strict=True, assign=True)  # every weight has its place
    return model.eval()


def read_patch(slide, x, y):
    """56 µm around the nucleus as 224 px, white outside the slide."""
    n = 2 * max(8, int(round(0.5 * FIELD_UM / slide.mpp)))
    region = np.asarray(slide.osr.read_region((int(round(x)) - n // 2, int(round(y)) - n // 2), 0, (n, n)))
    image = np.where(region[..., 3:] > 0, region[..., :3], 255).astype(np.uint8)
    return cv2.resize(image, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


@torch.inference_mode()
def run(slide, cells, model, batch_size=16, readers=4):
    load = lambda part: torch.from_numpy(np.stack(list(reader.map(lambda p: read_patch(slide, *p), part))))
    xy = cells[["x", "y"]].to_numpy()
    batches, scores = [xy[i:i + batch_size] for i in range(0, len(xy), batch_size)], []
    with ThreadPoolExecutor(1) as pool, ThreadPoolExecutor(readers) as reader:  # several patches are read at once, or a fast GPU has to wait
        upcoming = pool.submit(load, batches[0])
        for i in range(len(batches)):
            patches = upcoming.result()
            if i + 1 < len(batches):
                upcoming = pool.submit(load, batches[i + 1])
            scores.append(model(patches).float().softmax(1).cpu().numpy())
    scores = np.concatenate(scores)
    cells = cells.rename(columns={"cell_class": "nulite_class"})[["slide", "x", "y", "area_um2", "nulite_class", "annotation"]].reset_index(drop=True)
    cells.insert(3, "cell_class", np.array(CLASSES)[scores.argmax(1)])
    return pd.concat([cells, pd.DataFrame(scores, columns=[f"p_{c}" for c in CLASSES])], axis=1)


def write_geojson(path, cells, nulite_file):
    """The classified nuclei with their NuLite outlines."""
    outlines = [np.array(f["geometry"]["coordinates"][0])[:-1] for f in json.loads(nulite_file.read_text())["features"]]
    distance, nearest = cKDTree([o.mean(0) for o in outlines]).query(cells[["x", "y"]].to_numpy())
    cells, nearest = cells[distance < 20].copy(), nearest[distance < 20]  # level-0 pixels, about 4 µm
    tumour = cells["p_tumor"] / (cells["p_tumor"] + cells["p_Epithelium"]) > TUMOUR_CUT
    cells.loc[cells["cell_class"].isin(["tumor", "Epithelium"]), "cell_class"] = np.where(tumour, "tumor", "Epithelium")[cells["cell_class"].isin(["tumor", "Epithelium"])]
    write_cells_geojson(path, cells, [outlines[i] for i in nearest], SHARED_NAME)
    return len(cells)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", help="only slides whose name contains one of these")
    parser.add_argument("--per-class", type=int, default=60, help="random nuclei per annotated class and slide")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    _, output_root, entries = load_config()
    out = output_root / APPROACH
    for folder in ("cells", "geojson"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    name = lambda e: Path(e["slide_path"]).stem
    nuclei = lambda e: output_root / NUCLEI / "cells" / f"{name(e)}.csv"
    todo = [e for e in entries if not args.report_only and nuclei(e).exists() and not (out / "cells" / f"{name(e)}.csv").exists()
            and (not args.only or any(t in name(e) for t in args.only))]
    failed = []
    if todo:
        model = load_cytoformer()
        model = (model if args.device == "cpu" else model.half()).to(args.device)
        for entry in todo:
            start = time.time()
            try:
                cells = pd.read_csv(nuclei(entry))
                cells = cells[cells["annotation"].isin(ANNOTATED)].sample(frac=1, random_state=0).groupby("annotation").head(args.per_class)
                result = run(Slide(entry), cells, model)
                result.to_csv(out / "cells" / f"{name(entry)}.csv", index=False)
                print(f"  {name(entry)}: {len(result)} nuclei, {time.time() - start:.0f} s", flush=True)
            except Exception as error:  # go on with the other slides
                failed.append(f"{name(entry)} ({type(error).__name__}: {error})")
    done = {p.stem: pd.read_csv(p) for p in sorted((out / "cells").glob("*.csv"))}
    if done:
        for stem, cells in done.items():
            write_geojson(out / "geojson" / f"{stem}_cells.geojson", cells, output_root / NUCLEI / "geojson" / f"{stem}_cells.geojson")
        done = pd.concat(done.values())
        report(done, ["tumor"], ["Epithelium"], out)
        same = done.assign(cell_class=done["nulite_class"])
        print("\nNuLite on the same nuclei:")
        (out / "nulite_same_nuclei").mkdir(exist_ok=True)
        report(same, ["Neoplastic"], ["Epithelial"], out / "nulite_same_nuclei")
    if failed:
        sys.exit("FAILED: " + "; ".join(failed))


if __name__ == "__main__":
    main()
