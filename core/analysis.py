"""Pore shape analysis: circularity, distance measurement, colored overlay."""
from __future__ import annotations

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Color mapping
# ---------------------------------------------------------------------------

def circ_to_rgb(t: float) -> tuple[int, int, int]:
    """Map circularity [0, 1] -> RGB.  0 = red, 0.5 = yellow, 1 = green."""
    t = max(0.0, min(1.0, t))
    if t >= 0.5:
        s = (t - 0.5) * 2          # 0 -> 1 as circ goes 0.5 -> 1.0
        r = int(220 * (1 - s))
        g = int(180 + 58 * s)
        b = int(40 * (1 - s))
    else:
        s = t * 2                   # 0 -> 1 as circ goes 0.0 -> 0.5
        r = int(230 + 15 * s)
        g = int(50 + 130 * s)
        b = 40
    return (r, g, b)


# ---------------------------------------------------------------------------
# Circularity computation
# ---------------------------------------------------------------------------

def compute_circularity(
    label_img: np.ndarray,
    lid: int,
    area_px: float,
) -> tuple[float, float]:
    """Return (circularity, perimeter_px) for component *lid*.

    circularity = 4π × area / perimeter²  ∈ (0, 1].
    """
    comp = (label_img == lid).astype(np.uint8) * 255
    contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0, 0.0
    cnt = max(contours, key=cv2.contourArea)
    perim = float(cv2.arcLength(cnt, True))
    if perim <= 0:
        return 0.0, float(perim)
    circ = min(1.0, (4 * np.pi * area_px) / (perim ** 2))
    return round(float(circ), 4), round(perim, 2)


def circularity_stats(detections: list) -> dict:
    """Summary statistics for circularity across all detections."""
    circs = [d.get("circularity", 0.0) for d in detections]
    if not circs:
        return {"mean": 0.0, "min": 0.0, "max": 0.0, "min_id": 0, "max_id": 0}
    min_idx = int(np.argmin(circs))
    max_idx = int(np.argmax(circs))
    return {
        "mean": round(float(np.mean(circs)), 4),
        "min": circs[min_idx],
        "max": circs[max_idx],
        "min_id": detections[min_idx]["id"],
        "max_id": detections[max_idx]["id"],
    }


# ---------------------------------------------------------------------------
# Circularity overlay rendering
# ---------------------------------------------------------------------------

def render_circularity_map(
    image_rgb: np.ndarray,
    label_img: np.ndarray,
    detections: list,
) -> np.ndarray:
    """Render an RGB image where each pore is colored by its circularity.

    Background is dimmed.  Each pore is blended 70 % color / 30 % original.
    White centre dots + pore IDs are drawn on top.
    Requires each detection to have a ``_lid`` field (label index).
    """
    h, w = image_rgb.shape[:2]
    out = (image_rgb * 0.3).astype(np.uint8)

    for det in detections:
        lid = det.get("_lid", 0)
        if lid <= 0:
            continue
        circ = det.get("circularity", 0.0)
        r, g, b = circ_to_rgb(circ)
        color_arr = np.array([r, g, b], dtype=np.float32)
        mask = label_img == lid
        out[mask] = np.clip(
            0.3 * image_rgb[mask].astype(np.float32) + 0.7 * color_arr,
            0, 255,
        ).astype(np.uint8)

    for det in detections:
        cx = min(max(int(round(det["center_x_px"])), 0), w - 1)
        cy = min(max(int(round(det["center_y_px"])), 0), h - 1)
        cv2.circle(out, (cx, cy), 4, (0, 0, 0), -1)
        cv2.circle(out, (cx, cy), 3, (255, 255, 255), -1)
        label = str(det["id"])
        cv2.putText(out, label, (cx + 7, cy - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 2)
        cv2.putText(out, label, (cx + 7, cy - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)

    return out


# ---------------------------------------------------------------------------
# Distance measurement
# ---------------------------------------------------------------------------

def center_to_center_px(det1: dict, det2: dict) -> float:
    """Euclidean centre-to-centre distance in pixels."""
    dx = det1["center_x_px"] - det2["center_x_px"]
    dy = det1["center_y_px"] - det2["center_y_px"]
    return float(np.hypot(dx, dy))
