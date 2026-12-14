"""OpenCV-based dark-region candidate detection."""
from __future__ import annotations

import cv2
import numpy as np

from .models import PipelineParams


def find_dark_candidate_boxes(
    image_rgb: np.ndarray,
    min_area: int,
    max_area: int,
    bg_kernel_size: int,
    padding: int,
    min_dark_strength: int,
    kept_only: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """CLAHE -> blackhat -> Otsu -> connected components.

    Returns (boxes float32 [N,4], binary_mask uint8, blackhat uint8).
    binary_mask is the whole thresholded mask; with kept_only=True it holds
    only the components that passed the area / darkness filters (the ones
    that got a box).
    """
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray_eq = clahe.apply(gray)

    if bg_kernel_size % 2 == 0:
        bg_kernel_size += 1

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (bg_kernel_size, bg_kernel_size)
    )
    blackhat = cv2.morphologyEx(gray_eq, cv2.MORPH_BLACKHAT, kernel)
    blackhat = cv2.medianBlur(blackhat, 5)

    _, mask = cv2.threshold(blackhat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    clean_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, clean_k, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, clean_k, iterations=1)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    h, w = image_rgb.shape[:2]

    boxes = []
    kept_ids = []
    for lid in range(1, num_labels):
        x = stats[lid, cv2.CC_STAT_LEFT]
        y = stats[lid, cv2.CC_STAT_TOP]
        bw = stats[lid, cv2.CC_STAT_WIDTH]
        bh = stats[lid, cv2.CC_STAT_HEIGHT]
        area = stats[lid, cv2.CC_STAT_AREA]

        if area < min_area or area > max_area:
            continue
        if float(np.mean(blackhat[labels == lid])) < min_dark_strength:
            continue

        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(w - 1, x + bw + padding)
        y2 = min(h - 1, y + bh + padding)
        boxes.append([x1, y1, x2, y2])
        kept_ids.append(lid)

    if kept_only:
        mask = np.where(np.isin(labels, kept_ids), 255, 0).astype(np.uint8)

    return np.array(boxes, dtype=np.float32), mask, blackhat


def detect_candidates_scaled(
    image_rgb: np.ndarray,
    params: PipelineParams,
    scale: float,
    area_mult: float = 1.0,
    dark_mult: float = 1.0,
    kept_only: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run detection at the given processing scale.

    area_mult / dark_mult allow sensitivity adjustment (< 1 = more sensitive).
    """
    s2 = scale * scale
    return find_dark_candidate_boxes(
        image_rgb,
        min_area=max(1, int(round(params.min_area * s2 * area_mult))),
        max_area=max(1, int(round(params.max_area * s2))),
        bg_kernel_size=max(3, int(round(params.bg_kernel_size * scale))),
        padding=max(0, int(round(params.padding * scale))),
        min_dark_strength=max(0, int(round(params.min_dark_strength * dark_mult))),
        kept_only=kept_only,
    )


def find_candidates_in_roi(
    image_rgb: np.ndarray,
    roi: tuple,
    params: PipelineParams,
    scale: float,
    area_mult: float = 0.25,
    dark_mult: float = 0.5,
) -> np.ndarray:
    """Find candidates inside an ROI (x1, y1, x2, y2) with boosted sensitivity.

    Returns boxes in full-image coordinates (float32 [N, 4]), or empty array.
    """
    x1, y1, x2, y2 = (int(round(c)) for c in roi)
    h, w = image_rgb.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return np.array([], dtype=np.float32)

    roi_rgb = image_rgb[y1:y2, x1:x2]
    boxes_roi, _, _ = detect_candidates_scaled(
        roi_rgb, params, scale, area_mult=area_mult, dark_mult=dark_mult
    )
    if len(boxes_roi) == 0:
        return np.array([], dtype=np.float32)

    boxes_full = boxes_roi.copy()
    boxes_full[:, 0] += x1
    boxes_full[:, 1] += y1
    boxes_full[:, 2] += x1
    boxes_full[:, 3] += y1
    return boxes_full


def compute_near_miss_mask(
    image_rgb: np.ndarray,
    params: PipelineParams,
    scale: float,
    area_mult: float = 0.2,
    dark_mult: float = 0.4,
) -> np.ndarray:
    """Return a binary mask of regions that WOULD be detected at lower thresholds
    but were NOT caught by the standard run.  Used for near-miss overlay.
    Mask is at the original image resolution."""
    h, w = image_rgb.shape[:2]
    proc_rgb = image_rgb
    if scale != 1.0:
        pw, ph = int(round(w * scale)), int(round(h * scale))
        proc_rgb = cv2.resize(image_rgb, (pw, ph), interpolation=cv2.INTER_AREA)

    # Compare the regions each run KEEPS: the raw thresholded mask is the
    # same for both (the thresholds only filter its components), so
    # comparing raw masks always gave an empty result.
    _, sensitive_mask, _ = detect_candidates_scaled(
        proc_rgb, params, scale, area_mult=area_mult, dark_mult=dark_mult,
        kept_only=True,
    )
    _, standard_mask, _ = detect_candidates_scaled(proc_rgb, params, scale,
                                                   kept_only=True)

    near_miss = cv2.bitwise_and(sensitive_mask, cv2.bitwise_not(standard_mask))

    if scale != 1.0:
        near_miss = cv2.resize(near_miss, (w, h), interpolation=cv2.INTER_NEAREST)

    return near_miss
