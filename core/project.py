"""Project files (.sam2proj): a zip holding project.json plus one PNG per mask.

Images are referenced by path (absolute, plus relative to the project file so
a project moved together with its images still opens).  Masks are embedded so
a project restores even when "Save outputs to disk" was off.
"""
from __future__ import annotations

import hashlib
import json
import os
import zipfile
from dataclasses import fields as dc_fields
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .models import PipelineResult

PROJECT_EXT = ".sam2proj"
FORMAT_VERSION = 2       # 2: samples (metadata per sample)

# Scalar result fields stored in project.json (arrays are dropped).
_RESULT_FIELDS = (
    "image_path", "image_name", "image_w", "image_h", "detections",
    "sum_area_px", "optical_density", "mean_sam2_score", "device",
    "proc_scale", "saved_files", "params_note", "metadata", "error",
)


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o).__name__}")


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
def result_to_dict(res: PipelineResult) -> dict:
    d = {k: getattr(res, k) for k in _RESULT_FIELDS}
    d["boxes"] = np.asarray(res.boxes).tolist() if res.boxes is not None else None
    return d


def result_from_dict(d: dict) -> PipelineResult:
    known = {f.name for f in dc_fields(PipelineResult)}
    res = PipelineResult(**{k: v for k, v in d.items()
                            if k in known and k != "boxes"})
    if d.get("boxes") is not None:
        res.boxes = np.asarray(d["boxes"], dtype=np.float32).reshape(-1, 4)
    return res


# ---------------------------------------------------------------------------
# Masks
# ---------------------------------------------------------------------------
def mask_digest(mask: np.ndarray) -> bytes:
    return hashlib.blake2b(np.ascontiguousarray(mask), digest_size=16).digest()


def mask_to_png(mask: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", mask, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise ValueError("PNG encoding failed")
    return buf.tobytes()


def png_to_mask(data: bytes) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)


def encode_masks(jobs: list, cache: dict) -> tuple[dict, dict]:
    """Turn mask sources into PNG bytes.

    jobs:  [(zip_name, cache_key, source)] where source is an ndarray, PNG
           bytes, or a Path to a PNG on disk.
    cache: {cache_key: (digest, png)} from a previous save, so unchanged
           in-memory masks are not re-encoded.
    Returns ({zip_name: png}, updated cache entries).
    """
    members, new_cache = {}, {}
    for name, key, src in jobs:
        if isinstance(src, np.ndarray):
            dg = mask_digest(src)
            hit = cache.get(key)
            png = hit[1] if hit and hit[0] == dg else mask_to_png(src)
            new_cache[key] = (dg, png)
        elif isinstance(src, (bytes, bytearray)):
            png = bytes(src)
        else:
            try:
                png = Path(src).read_bytes()
            except OSError:
                continue
        members[name] = png
    return members, new_cache


# ---------------------------------------------------------------------------
# Read / write
# ---------------------------------------------------------------------------
def write_project(path: str | Path, data: dict, members: dict) -> Path:
    """Atomically write project.json + mask PNGs to `path`."""
    path = Path(path)
    data = {**data, "format": "sam2proj", "version": FORMAT_VERSION,
            "saved_at": datetime.now().isoformat(timespec="seconds")}
    tmp = path.with_name(path.name + ".tmp")
    with zipfile.ZipFile(tmp, "w") as zf:
        zf.writestr("project.json",
                    json.dumps(data, indent=1, default=_json_default),
                    compress_type=zipfile.ZIP_DEFLATED)
        for name, png in members.items():
            zf.writestr(name, png, compress_type=zipfile.ZIP_STORED)
    os.replace(tmp, path)
    return path


def read_project(path: str | Path) -> tuple[dict, dict]:
    """Returns (project.json data, {zip_name: png bytes})."""
    with zipfile.ZipFile(path) as zf:
        data = json.loads(zf.read("project.json"))
        if data.get("format") != "sam2proj":
            raise ValueError("Not a SAM2 project file.")
        if data.get("version", 0) > FORMAT_VERSION:
            raise ValueError("Project was saved by a newer version of the app.")
        members = {n: zf.read(n) for n in zf.namelist() if n.startswith("masks/")}
    return data, members


def resolve_image_path(stored: str, rel: str | None, project_dir: Path) -> str:
    """Find an image: as stored, else relative to the project file."""
    if Path(stored).exists():
        return stored
    if rel:
        cand = (project_dir / rel).resolve()
        if cand.exists():
            return str(cand)
    return stored


def relative_to(path: str, base: Path) -> str | None:
    try:
        return os.path.relpath(path, base)
    except ValueError:      # different drive on Windows
        return None
