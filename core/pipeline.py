"""Per-image processing pipeline."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .analysis import compute_circularity, circularity_stats, render_circularity_map
from .io import write_detections_table
from .models import PipelineParams, PipelineResult
from .opencv_stage import detect_candidates_scaled
from .sam2_engine import Sam2Engine


def get_image_output_dir(base_output: str, stem: str) -> Path:
    return Path(base_output) / stem


def process_image(
    image_path: str,
    params: PipelineParams,
    engine: Sam2Engine,
    log,
    progress,
    params_note: str = "",
    metadata: dict | None = None,
) -> PipelineResult:
    """Full pipeline for ONE image; outputs go into an isolated per-image folder."""
    res = PipelineResult()
    res.params_note = params_note
    res.metadata = dict(metadata or {})
    image_path = Path(image_path)
    res.image_path = str(image_path)
    res.image_name = image_path.name

    # 1. Load
    progress(2, "Loading image...")
    image_pil = Image.open(image_path).convert("RGB")
    res.image_rgb = np.array(image_pil)
    h, w = res.image_rgb.shape[:2]
    res.image_w, res.image_h = w, h
    log(f"--- {image_path.name}  ({w} × {h}) ---")

    # 1b. Optional downscale
    scale = 1.0
    proc_rgb = res.image_rgb
    if params.max_side > 0 and max(h, w) > params.max_side:
        scale = params.max_side / max(h, w)
        pw, ph = int(round(w * scale)), int(round(h * scale))
        proc_rgb = cv2.resize(res.image_rgb, (pw, ph), interpolation=cv2.INTER_AREA)
        log(f"Downscaled for processing: {pw} × {ph}  (scale {scale:.3f})")
    res.proc_scale = scale

    # 2. OpenCV candidates
    progress(8, "Finding dark candidate regions (OpenCV)...")
    boxes_proc, candidate_mask_proc, _ = detect_candidates_scaled(proc_rgb, params, scale)
    log(f"Candidate boxes: {len(boxes_proc)}")

    if scale != 1.0:
        res.candidate_mask = cv2.resize(
            candidate_mask_proc, (w, h), interpolation=cv2.INTER_NEAREST
        )
        res.boxes = boxes_proc / scale if len(boxes_proc) else boxes_proc
    else:
        res.candidate_mask = candidate_mask_proc
        res.boxes = boxes_proc

    preview = res.image_rgb.copy()
    thickness = max(2, int(round(2 / scale)))
    for box in res.boxes:
        x1, y1, x2, y2 = box.astype(int)
        cv2.rectangle(preview, (x1, y1), (x2, y2), (0, 255, 0), thickness)
    res.boxes_preview = preview

    # 3. SAM2
    if len(boxes_proc) == 0:
        log("No candidates found - skipping SAM2 for this image.")
        combined_mask = np.zeros((h, w), dtype=np.uint8)
        res.device = engine.device_label if engine.predictor else "n/a"
        all_scores: list = []
    else:
        combined_proc, all_scores = engine.predict_boxes(proc_rgb, boxes_proc, progress)
        res.device = engine.device_label
        progress(92, "Combining masks...")
        combined_mask = (
            cv2.resize(combined_proc, (w, h), interpolation=cv2.INTER_NEAREST)
            if scale != 1.0
            else combined_proc
        )

    res.combined_mask = combined_mask
    res.mean_sam2_score = float(np.mean(all_scores)) if all_scores else 0.0

    finalize_result(res, params, log, progress)
    progress(100, "Done")
    return res


def render_overlay(image_rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Red-tinted defect overlay."""
    overlay = image_rgb.copy()
    red = np.zeros_like(image_rgb)
    red[:, :, 0] = 255
    mask_bool = mask > 0
    overlay[mask_bool] = (
        0.45 * image_rgb[mask_bool] + 0.55 * red[mask_bool]
    ).astype(np.uint8)
    return overlay


def finalize_result(
    res: PipelineResult, params: PipelineParams, log, progress
):
    """Build overlay, measure defects, save outputs.

    Used by both the automatic pipeline and manual-edit Apply & Save.
    """
    w, h = res.image_w, res.image_h
    combined_mask = res.combined_mask
    image_path = Path(res.image_path)

    res.overlay = render_overlay(res.image_rgb, combined_mask)

    # Measurements
    progress(95, "Measuring defects...")
    num_labels, label_img, stats, centroids = cv2.connectedComponentsWithStats(combined_mask, 8)

    um = params.um_per_pixel
    detections = []
    dropped = 0
    for lid in range(1, num_labels):
        area_px = int(stats[lid, cv2.CC_STAT_AREA])
        if area_px < params.min_area:
            dropped += 1
            continue
        cx, cy = centroids[lid]
        circ, perim = compute_circularity(label_img, lid, area_px)
        det: dict = {
            "id": len(detections) + 1,
            "area_px": area_px,
            "circularity": circ,
            "perimeter_px": perim,
            "center_x_px": float(cx),
            "center_y_px": float(cy),
            "_lid": lid,            # internal - stripped before export
        }
        if um > 0:
            det["area_um2"] = area_px * um * um
            det["center_x_um"] = cx * um
            det["center_y_um"] = cy * um
        detections.append(det)
    res.detections = detections
    if dropped:
        log(f"Note: {dropped} region(s) below Min area excluded.")

    # Circularity overlay (20x Analysis tab)
    res.circularity_overlay = render_circularity_map(res.image_rgb, label_img, detections)

    res.sum_area_px = sum(d["area_px"] for d in detections)
    res.optical_density = res.sum_area_px / (w * h)
    log(
        f"Defects: {len(detections)}   "
        f"sum area: {res.sum_area_px} px   "
        f"OD: {res.optical_density:.6f}"
    )

    # Strip internal tracking field before any export
    for det in detections:
        det.pop("_lid", None)

    # Save outputs
    if params.save_outputs and params.output_dir:
        progress(98, "Saving outputs...")
        stem = image_path.stem
        out_dir = get_image_output_dir(params.output_dir, stem)
        out_dir.mkdir(parents=True, exist_ok=True)

        res.saved_files = []
        for name, arr in {
            f"{stem}_opencv_candidate_mask.png": res.candidate_mask,
            f"{stem}_sam2_mask.png": res.combined_mask,
            f"{stem}_sam2_overlay.png": res.overlay,
            f"{stem}_candidate_boxes.png": res.boxes_preview,
        }.items():
            if arr is None:
                continue
            p = out_dir / name
            Image.fromarray(arr).save(p)
            res.saved_files.append(str(p))

        det_path = write_detections_table(out_dir, stem, detections, log=log,
                                          metadata=res.metadata)
        if det_path:
            res.saved_files.append(str(det_path))

        summary_path = out_dir / f"{stem}_summary.json"
        with open(summary_path, "w") as f:
            json.dump(
                {
                    "image": str(image_path),
                    "image_size": [w, h],
                    "device": res.device,
                    "model": params.model_key,
                    "params": {
                        "min_area": params.min_area,
                        "max_area": params.max_area,
                        "bg_kernel_size": params.bg_kernel_size,
                        "padding": params.padding,
                        "min_dark_strength": params.min_dark_strength,
                        "um_per_pixel": params.um_per_pixel,
                        "device_choice": params.device_choice,
                        "cpu_threads": params.cpu_threads,
                        "max_side": params.max_side,
                        "proc_scale": res.proc_scale,
                        "note": res.params_note or "global",
                    },
                    "candidate_boxes": int(len(res.boxes)) if res.boxes is not None else 0,
                    "defect_count": len(detections),
                    "sum_defect_area_px": res.sum_area_px,
                    "optical_density": res.optical_density,
                    "density_pct": res.density_pct,
                    "mean_sam2_score": res.mean_sam2_score,
                    "metadata": res.metadata,
                },
                f,
                indent=2,
            )
        res.saved_files.append(str(summary_path))
        log(f"Saved {len(res.saved_files)} files -> {out_dir}")


# Full-size arrays that are only needed for display / editing.  In batch mode
# they are released once the result is saved and no longer shown, then
# rebuilt from the source image and the saved PNGs when the user reopens it.
_ARRAY_FIELDS = (
    "image_rgb", "candidate_mask", "boxes_preview",
    "combined_mask", "overlay", "circularity_overlay",
)


def release_arrays(res: PipelineResult) -> bool:
    """Drop the full-size arrays of a result whose outputs are on disk."""
    if res.image_rgb is None or not res.saved_files:
        return False
    for name in _ARRAY_FIELDS:
        setattr(res, name, None)
    return True


def _match_detections(mask: np.ndarray, detections: list):
    """Match stored detections to the connected components of `mask` by
    (area, centroid).  Returns (label image, detections with '_lid', number
    of detections that have no matching component)."""
    _, label_img, stats, centroids = cv2.connectedComponentsWithStats(
        (mask > 0).astype(np.uint8), 8
    )
    lid_by_key = {
        (int(stats[lid, cv2.CC_STAT_AREA]),
         float(centroids[lid][0]), float(centroids[lid][1])): lid
        for lid in range(1, len(stats))
    }
    dets, missing = [], 0
    for d in detections:
        lid = lid_by_key.get((d["area_px"], d["center_x_px"], d["center_y_px"]), 0)
        missing += lid == 0
        dets.append({**d, "_lid": lid})
    return label_img, dets, missing


def restore_arrays(res: PipelineResult,
                   mask: np.ndarray | None = None) -> tuple[bool, str]:
    """Reload the arrays dropped by release_arrays() (or never loaded, for a
    result read from a project file).  Returns (ok, reason if not ok).

    The mask must reproduce the result's stored measurements exactly (every
    detection's area + centroid), otherwise it belongs to another image or
    run and is refused.  `mask` (the project's snapshot) is tried before the
    output files on disk, which a later run may have overwritten.  Disk
    images (candidate mask / boxes / overlay) are only used when the disk
    mask is identical to the verified one.
    """
    if res.image_rgb is not None:
        return True, ""
    img_path = Path(res.image_path)
    if not img_path.exists():
        return False, f"image file not found:\n{img_path}"
    with Image.open(img_path) as im:
        w, h = im.size
    if res.image_w and res.image_h and (w, h) != (res.image_w, res.image_h):
        return False, (f"{img_path.name} is {w} x {h} px but this result was "
                       f"measured on a {res.image_w} x {res.image_h} px image - "
                       "it is not the same image.")

    out_dir = Path(res.saved_files[0]).parent if res.saved_files else None
    stem = img_path.stem
    disk_mask = None
    if out_dir is not None and (out_dir / f"{stem}_sam2_mask.png").exists():
        disk_mask = np.array(Image.open(out_dir / f"{stem}_sam2_mask.png").convert("L"))

    chosen = None
    for m in (mask, disk_mask):
        if m is None or m.shape != (h, w):
            continue
        label_img, dets, missing = _match_detections(m, res.detections)
        if missing == 0:
            chosen = (m, label_img, dets)
            break
    if chosen is None:
        if mask is None and disk_mask is None:
            return False, "no saved mask for this result (outputs were not saved)."
        return False, ("the saved mask does not match this result's measurements - "
                       "the output files were probably overwritten by another "
                       "run. Re-run this image.")
    m, label_img, dets = chosen

    disk_ok = disk_mask is not None and np.array_equal(disk_mask > 0, m > 0)
    res.image_rgb = np.array(Image.open(img_path).convert("RGB"))
    res.combined_mask = m
    for name, suffix in (
        ("candidate_mask", "_opencv_candidate_mask.png"),
        ("boxes_preview", "_candidate_boxes.png"),
        ("overlay", "_sam2_overlay.png"),
    ):
        p = out_dir / f"{stem}{suffix}" if disk_ok else None
        arr = np.array(Image.open(p)) if p is not None and p.exists() else None
        if arr is not None and arr.shape[:2] != (h, w):
            arr = None
        setattr(res, name, arr)
    if res.overlay is None:
        res.overlay = render_overlay(res.image_rgb, m)
    if res.boxes_preview is None and res.boxes is not None and len(res.boxes):
        preview = res.image_rgb.copy()
        thickness = max(2, int(round(2 / (res.proc_scale or 1.0))))
        for box in np.asarray(res.boxes):
            x1, y1, x2, y2 = box.astype(int)
            cv2.rectangle(preview, (x1, y1), (x2, y2), (0, 255, 0), thickness)
        res.boxes_preview = preview
    res.circularity_overlay = render_circularity_map(res.image_rgb, label_img, dets)
    return True, ""
