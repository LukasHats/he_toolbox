"""Bring our slides closer to the colours IGNITE was trained on.

glass:    scale each channel so that empty glass has the brightness it has in IGNITE
macenko:  glass correction + Macenko stain normalisation (haematoxylin / eosin colour and strength)
reinhard: glass correction + matching mean and spread of the tissue colours in LAB colour space

Everything is estimated once per slide, never per tile, so tissue without nuclei is not distorted.
"""

import cv2
import numpy as np

METHODS = ["raw", "glass", "macenko", "reinhard"]


def glass_mask(rgb):
    """Pixels without tissue: bright and colourless."""
    rgb = rgb.astype(np.int16)
    return (rgb.min(-1) > 180) & (np.ptp(rgb, axis=-1) < 15)


def glass_color(rgb):
    pixels = rgb[glass_mask(rgb)]
    return np.median(pixels, axis=0) if len(pixels) > 200 else np.array([240.0, 240.0, 240.0])


def optical_density(rgb, glass):
    od = -np.log10(np.clip(rgb.astype(np.float32), 1, None) / np.asarray(glass, np.float32))
    return np.clip(od, -0.05, None)


def lab(rgb, glass):
    """LAB colours with the glass scaled to white."""
    white = np.clip(rgb.astype(np.float32) / np.asarray(glass, np.float32), 0, 1)
    return cv2.cvtColor(white, cv2.COLOR_RGB2LAB)


class StainProfile:
    """Glass colour, stain vectors and stain strength of one slide (or of the reference)."""

    def __init__(self, samples):
        """samples: list of RGB arrays at 0.5 µm/px that together show the slide's tissue."""
        self.glass = np.median([glass_color(s) for s in samples if glass_mask(s).sum() > 200] or [[240.0] * 3], axis=0)
        od = np.concatenate([optical_density(s, self.glass)[~glass_mask(s)] for s in samples])
        od = od[od.min(1) > 0.06]  # clearly stained pixels only
        od = od[np.random.default_rng(0).permutation(len(od))[:400_000]]
        tissue = np.concatenate([lab(s, self.glass)[~glass_mask(s)] for s in samples])
        self.mean, self.std = tissue.mean(0), tissue.std(0)
        _, vectors = np.linalg.eigh(np.cov(od.T))
        plane = vectors[:, [2, 1]] * np.sign(vectors[:, [2, 1]].sum(0))
        angle = np.arctan2(*(od @ plane)[:, ::-1].T)
        a, b = (plane @ [np.cos(q), np.sin(q)] for q in np.percentile(angle, [1, 99]))
        h, e = (a, b) if a[0] > b[0] else (b, a)  # haematoxylin absorbs more red
        self.stains = np.stack([h, e], 1)
        self.strength = np.percentile(np.linalg.lstsq(self.stains, od.T, rcond=None)[0], 99, axis=1)


def convert(rgb, slide, reference, method):
    if method == "raw":
        return rgb
    if method == "glass":
        return np.clip(rgb * (reference.glass / slide.glass), 0, 255).astype(np.uint8)
    if method == "macenko":
        od = optical_density(rgb, slide.glass)
        amounts = od.reshape(-1, 3) @ np.linalg.pinv(slide.stains).T
        out = reference.glass * 10 ** -(amounts * (reference.strength / slide.strength) @ reference.stains.T).reshape(od.shape)
    else:
        new = (lab(rgb, slide.glass) - slide.mean) / slide.std * reference.std + reference.mean
        out = reference.glass * cv2.cvtColor(new.astype(np.float32), cv2.COLOR_LAB2RGB)
    empty = glass_mask(rgb)
    out[empty] = rgb[empty] * (reference.glass / slide.glass)
    return np.clip(out, 0, 255).astype(np.uint8)
