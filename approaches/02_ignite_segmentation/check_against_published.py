"""Check that ignite_model.py reproduces the predictions published with IGNITE.

    python approaches/02_ignite_segmentation/check_against_published.py <images folder> <inference/he folder>

Both folders come from https://zenodo.org/records/15674785 (images.zip, inference.zip); file names match.
"""

import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from ignite_model import load_models, predict

images, published = map(Path, sys.argv[1:3])
models = load_models(Path(__file__).resolve().parents[2] / "data" / "ignite")
for path in sorted(images.glob("*_with_context.png")):
    image = np.array(Image.open(path).convert("RGB"))
    start = time.time()
    ours = predict(models, image).argmax(0)
    theirs = np.array(Image.open(published / path.name))
    print(f"{path.name}: {image.shape[1]}x{image.shape[0]} px, {time.time() - start:.1f} s, "
          f"same class in {(ours == theirs).mean():.2%} of pixels", flush=True)
