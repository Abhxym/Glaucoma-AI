import numpy as np
import cv2


def extract_features(mask: np.ndarray) -> dict:
    """
    mask: H×W uint8 — 0=background, 1=OD, 2=OC
    Returns dict with vcdr, cup_area, disc_area, area_ratio.
    """
    # Morphological cleanup to remove noise before measurement
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    od_mask = cv2.morphologyEx((mask == 1).astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    oc_mask = cv2.morphologyEx((mask == 2).astype(np.uint8), cv2.MORPH_CLOSE, kernel)

    # Keep only the largest connected component (removes stray pixels)
    od_mask = _largest_component(od_mask)
    oc_mask = _largest_component(oc_mask)

    disc_diam = _vertical_diameter(od_mask)
    cup_diam = _vertical_diameter(oc_mask)
    disc_area = float(od_mask.sum())
    cup_area = float(oc_mask.sum())

    vcdr = cup_diam / disc_diam if disc_diam > 0 else 0.0
    area_ratio = cup_area / disc_area if disc_area > 0 else 0.0

    # Sanity clamp: VCDR physically cannot exceed 1.0
    vcdr = min(vcdr, 1.0)
    area_ratio = min(area_ratio, 1.0)

    return {
        "vcdr": vcdr,
        "cup_diameter": cup_diam,
        "disc_diameter": disc_diam,
        "cup_area": cup_area,
        "disc_area": disc_area,
        "area_ratio": area_ratio,
    }


def _vertical_diameter(binary_mask: np.ndarray) -> float:
    """Vertical span = number of rows that contain at least one foreground pixel."""
    row_has_fg = np.any(binary_mask, axis=1)   # axis=1 → collapse columns, result per row
    if not row_has_fg.any():
        return 0.0
    rows = np.where(row_has_fg)[0]
    return float(rows[-1] - rows[0] + 1)


def _largest_component(binary_mask: np.ndarray) -> np.ndarray:
    """Return mask containing only the largest connected component."""
    if binary_mask.sum() == 0:
        return binary_mask
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
    if num_labels <= 1:
        return binary_mask
    # stats[0] is background; find largest foreground component
    largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    return (labels == largest).astype(np.uint8)


def classify_vcdr(vcdr: float, threshold: float = 0.65) -> str:
    if vcdr == 0.0:
        return "undetermined"   # mask was empty — do not guess
    if vcdr >= threshold:
        return "suspicious_glaucoma"
    if vcdr >= 0.5:
        return "borderline"
    return "normal"
