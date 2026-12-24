"""HistoPLUS: finds every nucleus and gives it one of 14 classes, with separate classes for cancer and (healthy) epithelial cells.

    python approaches/07_histoplus/run_histoplus.py                 # random tiles inside the annotations, all slides
    python approaches/07_histoplus/run_histoplus.py --only slide_a    # one slide
    python approaches/07_histoplus/run_histoplus.py --report-only

Weights: https://huggingface.co/Owkin-Bioptimus/histoplus (CC BY-NC-ND 4.0, access has to be requested there).

Output in outputs/07_histoplus/: cells/<slide>.csv (x, y in level-0 pixels, class, probabilities, annotation),
geojson/<slide>_cells.geojson (QuPath detections), performance.csv and summary.csv (see common/cells.py).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))
from cells import run_nucleus_model  # noqa: E402

CLASSES = ["Cancer cell", "Lymphocytes", "Fibroblasts", "Plasmocytes", "Eosinophils", "Neutrophils", "Macrophages", "Muscle Cell",
           "Endothelial Cell", "Red blood cell", "Epithelial", "Apoptotic Body", "Mitotic Figures", "Minor Stromal Cell"]
SHARED_NAME = {"Cancer cell": "tumor", "Mitotic Figures": "tumor", "Epithelial": "healthy_epithelial", "Macrophages": "macrophages", "Muscle Cell": "muscle",
               "Red blood cell": "blood", "Apoptotic Body": "necrosis", "Fibroblasts": "stroma", "Endothelial Cell": "stroma", "Minor Stromal Cell": "stroma",
               "Lymphocytes": "lymphatic_stroma", "Plasmocytes": "lymphatic_stroma", "Eosinophils": "lymphatic_stroma", "Neutrophils": "lymphatic_stroma"}


def load_model():
    from lazyslide_models import MODEL_REGISTRY
    model = MODEL_REGISTRY["histoplus"](magnification="40x")
    assert list(model.classes[1:]) == CLASSES
    return model


if __name__ == "__main__":
    run_nucleus_model(__doc__, "07_histoplus", load_model, CLASSES, SHARED_NAME, window=476)  # near the 448 px it was trained on; the authors' 784 px calls far more healthy cells cancer
