"""NuLite: finds every nucleus and gives it one of five classes (PanNuke: Neoplastic, Epithelial, Inflammatory, Connective, Dead).

    python approaches/04_nulite/run_nulite.py                 # random tiles inside the annotations, all slides
    python approaches/04_nulite/run_nulite.py --only slide_a    # one slide
    python approaches/04_nulite/run_nulite.py --report-only

Output in outputs/04_nulite/: cells/<slide>.csv (x, y in level-0 pixels, class, probabilities, annotation),
geojson/<slide>_cells.geojson (QuPath detections), performance.csv and summary.csv (see common/cells.py).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))
from cells import run_nucleus_model  # noqa: E402

CLASSES = ["Neoplastic", "Inflammatory", "Connective", "Dead", "Epithelial"]
SHARED_NAME = {"Neoplastic": "tumor", "Epithelial": "healthy_epithelial", "Inflammatory": "lymphatic_stroma", "Connective": "stroma", "Dead": "necrosis"}


def load_model():
    from lazyslide_models import MODEL_REGISTRY
    return MODEL_REGISTRY["nulite"](magnification="40x")


if __name__ == "__main__":
    run_nucleus_model(__doc__, "04_nulite", load_model, CLASSES, SHARED_NAME, window=512)  # 128 µm, so 8 µm margin around a tile
