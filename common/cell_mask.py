"""Broad tumour / healthy epithelium areas from classified nuclei (CytoFormer).

The outline comes from the nuclei themselves (`outline_from_nuclei`) or from a segmentation model (IGNITE's epithelium
classes); `label_outline` then decides tumour or healthy. Every nucleus votes on its surroundings, near ones more than
far ones (Gaussian weights):

1. epithelium or not (only outline_from_nuclei): average of p_tumor + p_Epithelium over the closest nuclei (EPITHELIUM_UM). Stroma and immune nuclei
   vote against, so they mark where the epithelium ends.
2. tumour or healthy: average of log(p_tumor / p_Epithelium) over a wider surrounding (LABEL_UM), epithelial nuclei only.
   A single mislabelled nucleus is outvoted by its neighbours. `label_epithelium` adds a check against the dangerous
   error, tumour called healthy: healthy only if a narrower average (NARROW_UM) does not clearly say tumour.
3. pieces of epithelium smaller than MIN_AREA_UM2 are dropped, holes of that size are filled, and a patch smaller than
   MIN_PATCH_UM2 inside the other class takes the label around it.
"""

import cv2
import numpy as np
from results import INDEX, MAP_MPP
from scipy.ndimage import distance_transform_edt

EPITHELIUM_UM, LABEL_UM = 8, 40  # sigma of the two averages
NARROW_UM, NARROW_MARGIN = 20, 1  # check of the healthy areas: sigma, and how far above the cut-off (log ratio) it has to be to overrule them
REACH_UM = 12  # nothing is drawn further than this from an epithelial nucleus
MIN_AREA_UM2, MIN_PATCH_UM2 = 1000, 5000
MIN_EPITHELIUM = 0.5
MAX_CARTILAGE = 0.3
BROADER_UM = 10  # the finished epithelium areas grow by this, so that they still fit after the registration to the next section

# IMPORTANT: decides tumour vs healthy epithelium, defined only here. Tumour if p_tumor / (p_tumor + p_Epithelium) is above it.
# As released (highest probability wins) CytoFormer misses about 2 of 3 tumour nuclei on our slides; with this value it finds 92%.
# Chosen on 42 annotated TSPC slides (common/compare.py). Keep it the same for all slides of a cohort, never tune it per
# slide. Check it again on annotated regions for another cohort, scanner or stain (pipeline/README.md).
TUMOUR_CUT = 0.0012
LABEL_CUT = np.log(TUMOUR_CUT / (1 - TUMOUR_CUT))  # the same cut-off on log(p_tumor / p_Epithelium)
EPS = 1e-6
IGNITE_EPITHELIUM = [INDEX[n] for n in ("tumor", "healthy_epithelial", "healthy_reactive")]
KEPT = [INDEX["necrosis"], INDEX["blood"]]  # these areas of IGNITE are not overwritten by the outline around the nuclei


def _blur(image, sigma_um):
    return cv2.GaussianBlur(image, (0, 0), sigma_um / MAP_MPP, borderType=cv2.BORDER_CONSTANT)


def _small(mask, max_um2):
    """Connected pieces of a mask below a size."""
    _, parts, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4)
    small = stats[:, cv2.CC_STAT_AREA] * MAP_MPP ** 2 < max_um2
    small[0] = False
    return small[parts]


def _points(cells, values, shape):
    image = np.zeros(shape, np.float32)
    np.add.at(image, (cells["row"].to_numpy(int), cells["col"].to_numpy(int)), np.asarray(values, np.float32))
    return image


def outline_from_nuclei(cells, shape, tissue, epithelium_um=EPITHELIUM_UM, min_epithelium=MIN_EPITHELIUM):
    """True where the closest nuclei are epithelial. cells: row, col (map pixels), p_tumor and p_Epithelium."""
    epithelial = (cells["p_tumor"] + cells["p_Epithelium"]).to_numpy()
    nuclei, votes = (_blur(_points(cells, v, shape), epithelium_um) for v in (np.ones(len(cells)), epithelial))
    share = np.divide(votes, nuclei, out=np.zeros(shape, np.float32), where=nuclei > 1e-8)
    distance = cv2.distanceTransform((_points(cells, epithelial > 0.5, shape) == 0).astype(np.uint8), cv2.DIST_L2, 5) * MAP_MPP
    mask = (share > min_epithelium) & (distance <= REACH_UM) & tissue
    mask |= _small(~mask & tissue, MIN_AREA_UM2)
    return mask & ~_small(mask, MIN_AREA_UM2)


def cartilage(cells, shape):
    """True where more than MAX_CARTILAGE of the nuclei around are cartilage cells: IGNITE sometimes calls cartilage tumour."""
    nuclei, votes = (_blur(_points(cells, v, shape), LABEL_UM) for v in (np.ones(len(cells)), cells["p_Chondrocyte"]))
    return (nuclei > 1e-8) & (votes > MAX_CARTILAGE * nuclei)


def label_outline(mask, cells, label_um=LABEL_UM, cut=LABEL_CUT, min_patch_um2=MIN_PATCH_UM2, whole_area=False):
    """Label map (INDEX of results.py): tumour or healthy for every pixel of the outline, 0 elsewhere.

    whole_area: one label for every connected piece instead of an average that can change inside it.
    """
    shape = mask.shape
    epithelial = (cells["p_tumor"] + cells["p_Epithelium"]).to_numpy()
    log_ratio = np.log(cells["p_tumor"].clip(lower=EPS) / cells["p_Epithelium"].clip(lower=EPS)).to_numpy()
    weight, label = (_blur(_points(cells, v, shape), label_um) for v in (epithelial, epithelial * log_ratio))
    ratio = np.divide(label, weight, out=np.full(shape, -99, np.float32), where=weight > 1e-10)
    if whole_area:
        n, parts = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
        inside = parts[cells["row"].to_numpy(int), cells["col"].to_numpy(int)]
        weights = np.bincount(inside, epithelial, n)
        mean = np.divide(np.bincount(inside, epithelial * log_ratio, n), weights, out=np.full(n, -99.0), where=weights > 0.5)
        ratio = np.where(weights[parts] > 0.5, mean[parts], ratio)  # a piece without its own nuclei keeps the average around it
    tumour = ratio > cut
    for side in (True, False) if not whole_area else ():  # small patches take the label around them, unless they are a piece of their own
        patch = _small(mask & (tumour == side), min_patch_um2)
        around = cv2.dilate(patch.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        _, parts = cv2.connectedComponents(patch.astype(np.uint8), connectivity=4)
        grown = cv2.dilate(parts.astype(np.float32), np.ones((3, 3), np.uint8)).astype(int)
        touching = np.unique(grown[around & ~patch & mask & (tumour != side)])
        tumour[np.isin(parts, touching[touching > 0])] = not side
    return np.where(mask & (ratio > -99), np.where(tumour, INDEX["tumor"], INDEX["healthy_epithelial"]), 0).astype(np.uint8)


def label_epithelium(mask, cells):
    """label_outline, but healthy areas where the narrower average clearly says tumour become tumour, never the reverse.

    Without it a small tumour nest directly below healthy epithelium is outvoted by the many healthy nuclei next to it.
    """
    wide = label_outline(mask, cells)
    narrow = label_outline(mask, cells, label_um=NARROW_UM, cut=LABEL_CUT + NARROW_MARGIN)
    return np.where((wide == INDEX["healthy_epithelial"]) & (narrow == INDEX["tumor"]), INDEX["tumor"], wide).astype(np.uint8)


def broaden(labels, um=BROADER_UM):
    """Epithelium grows into the tissue around it, every new pixel gets the closest epithelium label. Necrosis stays."""
    epithelium = np.isin(labels, IGNITE_EPITHELIUM)
    if not epithelium.any():
        return labels
    distance, (rows, cols) = distance_transform_edt(~epithelium, return_indices=True)
    new = (distance * MAP_MPP <= um) & ~epithelium & (labels != INDEX["necrosis"])
    labels = labels.copy()
    labels[new] = labels[rows[new], cols[new]]
    return labels


def combine(ignite, epithelium):
    """The epithelium of label_epithelium on top of IGNITE's other classes. IGNITE's necrosis and blood stay: the few nuclei
    in there are often called epithelial. Epithelium that only IGNITE sees becomes stroma."""
    others = np.where(np.isin(ignite, IGNITE_EPITHELIUM), INDEX["stroma"], ignite)
    return np.where((epithelium > 0) & ~np.isin(ignite, KEPT), epithelium, others).astype(np.uint8)
