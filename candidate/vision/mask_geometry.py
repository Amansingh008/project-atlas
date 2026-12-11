"""
Mask cleaning + spatial geometry, computed ONLY from the binary segmentation mask.

clean_mask():    morphological open (remove speckle) -> close (fill pinholes) -> keep the best
                 connected component (largest, or closest to a predicted position).
mask_geometry(): centroid (px + normalised), axis-aligned bbox, oriented bbox (min-area rect),
                 principal-axis angle from second-order central image moments, area (px, % frame).
"""
from __future__ import annotations

import math

import cv2
import numpy as np

_KERNELS: dict[int, np.ndarray] = {}


def _kernel(size: int) -> np.ndarray:
    if size not in _KERNELS:
        _KERNELS[size] = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    return _KERNELS[size]


def clean_mask(mask: np.ndarray, open_k: int = 5, close_k: int = 7, min_area: int = 40,
               prefer_point: tuple[float, float] | None = None) -> np.ndarray:
    """Return a uint8 {0,255} mask holding a single cleaned connected component (or all zeros)."""
    m = (mask > 0).astype(np.uint8) * 255
    if open_k > 1:
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, _kernel(open_k))
    if close_k > 1:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, _kernel(close_k))
    n, labels, stats, cents = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return np.zeros_like(m)
    best, best_score = -1, -1.0
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < min_area:
            continue
        score = float(area)
        if prefer_point is not None:
            # Favour the component nearest the predicted position (temporal consistency),
            # but still let a much larger blob win.
            d = math.hypot(cents[i][0] - prefer_point[0], cents[i][1] - prefer_point[1])
            score = area / (1.0 + d / 25.0)
        if score > best_score:
            best, best_score = i, score
    if best < 0:
        return np.zeros_like(m)
    return np.where(labels == best, 255, 0).astype(np.uint8)


def mask_geometry(mask: np.ndarray) -> dict | None:
    """Spatial metrics from a binary mask. Returns None if the mask is empty."""
    h, w = mask.shape[:2]
    mom = cv2.moments(mask, binaryImage=True)
    area = mom["m00"]
    if area <= 0:
        return None
    cx, cy = mom["m10"] / area, mom["m01"] / area
    # Principal-axis angle from central second moments (image coords: y points down).
    mu20, mu02, mu11 = mom["mu20"] / area, mom["mu02"] / area, mom["mu11"] / area
    theta = 0.5 * math.atan2(2.0 * mu11, mu20 - mu02)  # radians, major axis vs +x
    # Report in the conventional maths sense (counter-clockwise positive, y up), range (-90, 90].
    orientation_deg = -math.degrees(theta)
    if orientation_deg <= -90.0:
        orientation_deg += 180.0
    # Elongation (1 = round -> angle is ill-defined).
    common = math.sqrt(max(0.0, (mu20 - mu02) ** 2 + 4 * mu11 ** 2))
    l1, l2 = (mu20 + mu02 + common) / 2, (mu20 + mu02 - common) / 2
    elongation = math.sqrt(l1 / l2) if l2 > 1e-9 else float("inf")

    ys, xs = np.nonzero(mask)
    x0, y0 = int(xs.min()), int(ys.min())
    bw, bh = int(xs.max()) - x0 + 1, int(ys.max()) - y0 + 1
    pts = np.column_stack([xs, ys]).astype(np.float32)
    (rcx, rcy), (rw, rh), rang = cv2.minAreaRect(pts)
    obb = cv2.boxPoints(((rcx, rcy), (rw, rh), rang)).tolist()

    return {
        "centroid_px": [round(cx, 2), round(cy, 2)],
        "centroid_norm": [round(cx / w, 5), round(cy / h, 5)],
        "bbox": [x0, y0, bw, bh],
        "obb": [[round(px, 1), round(py, 1)] for px, py in obb],
        "orientation_deg": round(orientation_deg, 2),
        "elongation": round(elongation, 3) if math.isfinite(elongation) else None,
        "area_px": int(area),
        "area_pct": round(100.0 * area / (w * h), 4),
    }
