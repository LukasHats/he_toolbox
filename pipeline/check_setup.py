"""Is everything there that predict_he.py needs? Run it on the login node (internet), no GPU needed.

    python pipeline/check_setup.py               # only looks
    python pipeline/check_setup.py --download    # gets the missing weights of CytoFormer, NuLite and IGNITE

CytoFormer needs `hf auth login` once, with an account that has access to the model.
"""

import argparse
import importlib
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ["torch", "torchvision", "timm", "lazyslide_models", "transformers", "openslide", "cv2", "scipy", "shapely", "pandas", "matplotlib", "yaml", "huggingface_hub"]
WEIGHTS = {"CytoFormer": ("zhihuanglab/CytoFormer", "checkpoint.pth", "6a3572026e491774e7530beb3485e31459fdbee5"),
           "NuLite": ("RendeiroLab/LazySlide-models", "NuLite/NuLite_H_exported.pt2", None)}
IGNITE_ZIP = "https://zenodo.org/records/15674785/files/models.zip?download=1"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    problems = []

    def report(name, error=None):
        print(f"{'missing' if error else 'ok':8}{name}" + (f": {error}" if error else ""), flush=True)
        if error:
            problems.append(name)

    for name in PACKAGES:
        try:
            module = importlib.import_module(name)
            report(f"{name} {getattr(module, '__version__', '')}")
        except Exception as error:
            report(name, f"{type(error).__name__}: {error}")
    if "huggingface_hub" not in problems:
        from huggingface_hub import hf_hub_download
        for name, (repo, file, revision) in WEIGHTS.items():
            try:
                hf_hub_download(repo, file, revision=revision, local_files_only=not args.download)
                report(f"weights {name}")
            except Exception as error:
                report(f"weights {name}", f"{type(error).__name__} (run with --download on the login node)" if not args.download else error)

    folder = ROOT / "data" / "ignite"
    folds = lambda: list(folder.glob("models/he/nnUNet*/**/*.model"))
    if args.download and not folds():
        folder.mkdir(parents=True, exist_ok=True)
        archive = folder / "models.zip"
        print("downloading IGNITE (Zenodo)", flush=True)
        with urllib.request.urlopen(IGNITE_ZIP) as source, open(archive, "wb") as target:
            shutil.copyfileobj(source, target, 1 << 20)
        with zipfile.ZipFile(archive) as z:
            z.extractall(folder, [n for n in z.namelist() if n.startswith("models/he/")])
        archive.unlink()
    report("weights IGNITE", None if folds() else f"nothing in {folder}/models/he")
    sys.exit(f"{len(problems)} problems" if problems else 0)


if __name__ == "__main__":
    main()
