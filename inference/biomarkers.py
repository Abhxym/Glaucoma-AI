import numpy as np
import cv2

def extract_extended_biomarkers(mask: np.ndarray, roi_image: np.ndarray = None) -> dict:
    """
    Extracts 9 clinical biomarkers from the segmentation mask.
    mask: H×W uint8 — 0=background, 1=Optic Disc (OD), 2=Optic Cup (OC)
    roi_image: Optional H×W×3 RGB image for estimating cup if missing.
    """
    # Morphological kernel for fallback estimations
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    
    def _fit_ellipse_mask(mask_layer):
        contours, _ = cv2.findContours(mask_layer, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return mask_layer
        cnt = max(contours, key=cv2.contourArea)
        if len(cnt) < 5:
            return mask_layer
        ellipse = cv2.fitEllipse(cnt)
        ellipse_mask = np.zeros_like(mask_layer)
        cv2.ellipse(ellipse_mask, ellipse, 1, -1)
        return ellipse_mask

    od_mask = (mask >= 1).astype(np.uint8)
    oc_mask = (mask == 2).astype(np.uint8)

    # 1. Keep only largest component to remove noise
    od_mask = _largest_component(od_mask)
    oc_mask = _largest_component(oc_mask)

    # 2. Fallback: Estimate Cup using brightness inside the Disc if Swin failed
    if np.sum(oc_mask) == 0 and roi_image is not None and np.sum(od_mask) > 0:
        gray = cv2.cvtColor(roi_image, cv2.COLOR_RGB2GRAY)
        disc_pixels = gray[od_mask == 1]
        if len(disc_pixels) > 0:
            threshold_val = np.percentile(disc_pixels, 75)
            _, estimated_cup = cv2.threshold(gray, threshold_val, 255, cv2.THRESH_BINARY)
            estimated_cup = cv2.bitwise_and(estimated_cup, estimated_cup, mask=od_mask)
            oc_mask = cv2.morphologyEx(estimated_cup, cv2.MORPH_OPEN, kernel)
            oc_mask = _largest_component((oc_mask > 0).astype(np.uint8))

    # 3. Fit perfect ellipses to the cleaned masks for mathematical VCDR synchronization
    od_mask = _fit_ellipse_mask(od_mask)
    oc_mask = _fit_ellipse_mask(oc_mask)

    # 1. VCDR & 2. HCDR
    v_disc = _vertical_diameter(od_mask)
    v_cup = _vertical_diameter(oc_mask)
    h_disc = _horizontal_diameter(od_mask)
    h_cup = _horizontal_diameter(oc_mask)

    vcdr = v_cup / v_disc if v_disc > 0 else 0.0
    hcdr = h_cup / h_disc if h_disc > 0 else 0.0
    
    # Clamp: cup cannot fully equal or exceed disc (segmentation artifact guard)
    vcdr = min(vcdr, 0.99)
    hcdr = min(hcdr, 0.99)

    # 3. Cup Area, 4. Disc Area, 5. Rim Area, 6. Cup/Disc Area Ratio
    disc_area = float(od_mask.sum())
    cup_area = float(oc_mask.sum())
    rim_area = max(0.0, disc_area - cup_area)
    area_ratio = cup_area / disc_area if disc_area > 0 else 0.0

    # 7. Neuroretinal Rim Thickness (Approximated in 4 quadrants)
    # 8. ISNT Rule Compliance
    rim_thicknesses = _calculate_rim_thickness(od_mask, oc_mask)
    
    # ISNT Rule: Inferior >= Superior >= Nasal >= Temporal
    # Without eye side metadata (Left/Right), we can't reliably distinguish Nasal/Temporal.
    # We will check if Inferior >= Superior as a partial check.
    isnt_compliant = False
    if rim_thicknesses['inferior'] >= rim_thicknesses['superior']:
        # We assume the larger of left/right is Nasal and smaller is Temporal
        horiz = sorted([rim_thicknesses['left'], rim_thicknesses['right']], reverse=True)
        nasal = horiz[0]
        temporal = horiz[1]
        if rim_thicknesses['superior'] >= nasal and nasal >= temporal:
            isnt_compliant = True

    # 9. Disc Asymmetry (Using shape circularity/eccentricity as a proxy for single image)
    eccentricity = _calculate_eccentricity(od_mask)

    return {
        "vcdr": min(vcdr, 1.0),
        "hcdr": min(hcdr, 1.0),
        "cup_area": cup_area,
        "disc_area": disc_area,
        "rim_area": rim_area,
        "cup_disc_area_ratio": min(area_ratio, 1.0),
        "rim_thickness_inferior": rim_thicknesses['inferior'],
        "rim_thickness_superior": rim_thicknesses['superior'],
        "rim_thickness_left": rim_thicknesses['left'],
        "rim_thickness_right": rim_thicknesses['right'],
        "isnt_compliance": float(isnt_compliant),
        "disc_eccentricity": eccentricity
    }

def _vertical_diameter(binary_mask: np.ndarray) -> float:
    row_has_fg = np.any(binary_mask, axis=1)
    if not row_has_fg.any():
        return 0.0
    rows = np.where(row_has_fg)[0]
    return float(rows[-1] - rows[0] + 1)

def _horizontal_diameter(binary_mask: np.ndarray) -> float:
    col_has_fg = np.any(binary_mask, axis=0)
    if not col_has_fg.any():
        return 0.0
    cols = np.where(col_has_fg)[0]
    return float(cols[-1] - cols[0] + 1)

def _largest_component(binary_mask: np.ndarray) -> np.ndarray:
    if binary_mask.sum() == 0:
        return binary_mask
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
    if num_labels <= 1:
        return binary_mask
    largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    return (labels == largest).astype(np.uint8)

def _calculate_rim_thickness(od_mask: np.ndarray, oc_mask: np.ndarray) -> dict:
    """Calculates rim thickness in 4 directions from the center of the disc."""
    if od_mask.sum() == 0:
        return {'superior': 0.0, 'inferior': 0.0, 'left': 0.0, 'right': 0.0}
    
    # Find center of mass of OD
    M = cv2.moments(od_mask)
    if M["m00"] == 0:
        return {'superior': 0.0, 'inferior': 0.0, 'left': 0.0, 'right': 0.0}
    cx = int(M["m10"] / M["m00"])
    cy = int(M["m01"] / M["m00"])

    h, w = od_mask.shape

    # Helper to find edge along a ray
    def get_edge_dist(mask, start_x, start_y, dx, dy):
        x, y = start_x, start_y
        dist = 0
        while 0 <= x < w and 0 <= y < h:
            if mask[y, x] == 0 and dist > 0: # Hit edge
                return dist
            x += dx
            y += dy
            dist += 1
        return dist

    # Calculate distances to OD and OC edges
    od_up = get_edge_dist(od_mask, cx, cy, 0, -1)
    oc_up = get_edge_dist(oc_mask, cx, cy, 0, -1)
    
    od_down = get_edge_dist(od_mask, cx, cy, 0, 1)
    oc_down = get_edge_dist(oc_mask, cx, cy, 0, 1)
    
    od_left = get_edge_dist(od_mask, cx, cy, -1, 0)
    oc_left = get_edge_dist(oc_mask, cx, cy, -1, 0)
    
    od_right = get_edge_dist(od_mask, cx, cy, 1, 0)
    oc_right = get_edge_dist(oc_mask, cx, cy, 1, 0)

    return {
        'superior': max(0.0, od_up - oc_up),
        'inferior': max(0.0, od_down - oc_down),
        'left': max(0.0, od_left - oc_left),
        'right': max(0.0, od_right - oc_right)
    }

def _calculate_eccentricity(mask: np.ndarray) -> float:
    """Calculates eccentricity of the mask (0 for circle, approaches 1 for ellipse)."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0
    cnt = max(contours, key=cv2.contourArea)
    if len(cnt) < 5:
        return 0.0
    (x, y), (MA, ma), angle = cv2.fitEllipse(cnt)
    a = ma / 2
    b = MA / 2
    if a == 0:
        return 0.0
    ecc = np.sqrt(1 - (b/a)**2) if a >= b else np.sqrt(1 - (a/b)**2)
    return float(ecc)
