"""The released IGNITE H&E segmentation model (nnU-Net v1, 5-fold ensemble) in plain PyTorch.

The published code needs an old CUDA-only nnU-Net fork. This file rebuilds the same network and the
same sliding-window prediction, so the released weights run on MPS, CUDA or CPU.

Weights: models.zip from https://zenodo.org/records/15674785, unpacked in data/ignite/.
Input: RGB image at 0.5 µm/px. Output: probability of each of the 16 classes per pixel.
"""

from pathlib import Path

import numpy as np
import torch
from numpy._core.multiarray import scalar
from scipy.ndimage import gaussian_filter
from torch import nn

MPP = 0.5
PATCH = 512
CLASSES = ["Unannotated", "Background", "Tumor epithelium", "Reactive epithelium", "Stroma", "Inflammation",
           "Alveolar tissue", "Fatty tissue", "Necrotic tissue", "Erythrocytes", "Bronchial epithelium",
           "Mucus/Plasma/Fluids", "Cartilage/Bone", "Macrophages", "Muscle", "Liver", "Keratinization"]
WIDTHS = [32, 64, 128, 256, 480, 480, 480, 480]  # encoder stages; the bottleneck is 480


class ConvBlock(nn.Module):
    def __init__(self, c_in, c_out, stride=1):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1)
        self.instnorm = nn.BatchNorm2d(c_out)  # called instnorm in the checkpoint, but it is a batch norm

    def forward(self, x):
        return nn.functional.leaky_relu(self.instnorm(self.conv(x)), 0.01)


class Stack(nn.Module):
    def __init__(self, *channels, stride=1):
        super().__init__()
        self.blocks = nn.Sequential(*[ConvBlock(a, b, stride if i == 0 else 1)
                                      for i, (a, b) in enumerate(zip(channels, channels[1:]))])

    def forward(self, x):
        return self.blocks(x)


class UNet(nn.Module):
    """Same module names as nnU-Net's Generic_UNet, so the checkpoint loads with strict=True."""

    def __init__(self):
        super().__init__()
        c = [3, *WIDTHS]
        self.conv_blocks_context = nn.ModuleList(
            [Stack(a, b, b, stride=1 if i == 0 else 2) for i, (a, b) in enumerate(zip(c, c[1:]))]
            + [nn.Sequential(Stack(480, 480, stride=2), Stack(480, 480))])  # downsampling = strided convolution
        up = WIDTHS[::-1]
        self.tu = nn.ModuleList([nn.ConvTranspose2d(a, b, 2, 2, bias=False) for a, b in zip([480, *up], up)])
        self.conv_blocks_localization = nn.ModuleList([nn.Sequential(Stack(2 * b, b), Stack(b, b)) for b in up])
        self.seg_outputs = nn.ModuleList([nn.Conv2d(b, len(CLASSES), 1, bias=False) for b in up])

    def forward(self, x):
        skips = []
        for block in self.conv_blocks_context[:-1]:
            x = block(x)
            skips.append(x)
        x = self.conv_blocks_context[-1](x)
        for up, block, skip in zip(self.tu, self.conv_blocks_localization, reversed(skips)):
            x = block(torch.cat([up(x), skip], 1))
        return self.seg_outputs[-1](x)  # the other outputs were only used for training


def default_device():
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def load_models(model_dir, folds=(0, 1, 2, 3, 4), device=None):
    """One network per fold, in eval mode."""
    device = device or default_device()
    base = next(Path(model_dir).glob("models/he/nnUNet*"))
    # weights_only: the checkpoint cannot run code; it only needs these numpy types besides tensors
    allowed = [np.dtype, (scalar, "numpy.core.multiarray.scalar"), *(type(np.dtype(t)) for t in ("float64", "float32", "int64"))]
    models = []
    for fold in folds:
        with torch.serialization.safe_globals(allowed):
            checkpoint = torch.load(base / f"fold_{fold}" / "model_best.model", map_location="cpu", weights_only=True)
        net = UNet()
        net.load_state_dict(checkpoint["state_dict"], strict=True)
        models.append(net.eval().to(device))
    return models


def _starts(size):
    """Patch positions with at most half a patch between them (as in nnU-Net)."""
    n = int(np.ceil((size - PATCH) / (PATCH / 2))) + 1
    return [int(round((size - PATCH) / max(n - 1, 1) * i)) for i in range(n)]


def _window():
    w = np.zeros((PATCH, PATCH))
    w[PATCH // 2, PATCH // 2] = 1
    w = gaussian_filter(w, PATCH / 8, mode="constant")
    w = (w / w.max()).astype(np.float32)
    w[w == 0] = w[w > 0].min()
    return torch.from_numpy(w)


@torch.inference_mode()
def predict(models, image, batch_size=4):
    """Class probabilities (17, H, W) of an RGB uint8 image at 0.5 µm/px, averaged over the models."""
    device = next(models[0].parameters()).device
    h, w = image.shape[:2]
    pad = [max(PATCH - s, 0) for s in (h, w)]
    top, left = pad[0] // 2, pad[1] // 2
    image = np.pad(image, ((top, pad[0] - top), (left, pad[1] - left), (0, 0)), mode="constant")
    x = torch.from_numpy(image).permute(2, 0, 1).float() / 255
    window = _window()
    total = torch.zeros(len(CLASSES), *x.shape[1:])
    weight = torch.zeros(x.shape[1:])
    corners = [(r, c) for r in _starts(x.shape[1]) for c in _starts(x.shape[2])]
    for i in range(0, len(corners), batch_size):
        part = corners[i:i + batch_size]
        batch = torch.stack([x[:, r:r + PATCH, c:c + PATCH] for r, c in part]).to(device)
        probs = (sum(m(batch).softmax(1) for m in models) / len(models)).cpu()
        for (r, c), p in zip(part, probs):
            total[:, r:r + PATCH, c:c + PATCH] += p * window
            weight[r:r + PATCH, c:c + PATCH] += window
    return (total / weight)[:, top:top + h, left:left + w].numpy()
