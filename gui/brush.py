"""Brush painting helpers for the manual edit canvas."""
import numpy as np
import cv2


def stamp_rough_circle(mask, x, y, radius, roughness, value, rng):
    x, y, radius = int(round(x)), int(round(y)), max(1, int(round(radius)))
    if roughness <= 0.01:
        cv2.circle(mask, (x, y), radius, value, -1)
        return
    n = max(10, int(2 * np.pi * radius / 5))
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    radii = radius * (1.0 + roughness * (rng.random(n) - 0.5))
    radii = np.clip(radii, 1, None)
    pts = np.stack(
        [x + radii * np.cos(angles), y + radii * np.sin(angles)], axis=1
    ).astype(np.int32)
    cv2.fillPoly(mask, [pts], value)


def paint_stroke(mask, x0, y0, x1, y1, radius, roughness, erase, rng):
    value = 0 if erase else 255
    radius = min(max(1.0, float(radius)), 16000.0)   # cv2 thickness <= 32767
    if roughness <= 0.01:
        cv2.line(
            mask,
            (int(round(x0)), int(round(y0))),
            (int(round(x1)), int(round(y1))),
            value,
            thickness=max(1, int(round(radius * 2))),
        )
        cv2.circle(mask, (int(round(x1)), int(round(y1))),
                   max(1, int(round(radius))), value, -1)
        return
    dist = float(np.hypot(x1 - x0, y1 - y0))
    step = max(1.0, radius / 2.0)
    steps = max(1, int(dist / step) + 1)
    for t in np.linspace(0.0, 1.0, steps):
        stamp_rough_circle(
            mask,
            x0 + (x1 - x0) * t,
            y0 + (y1 - y0) * t,
            radius, roughness, value, rng,
        )
