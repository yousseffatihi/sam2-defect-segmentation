from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .constants import OVERRIDABLE_PARAMS


@dataclass
class PipelineParams:
    min_area: int = 30
    max_area: int = 999_999
    bg_kernel_size: int = 151
    padding: int = 15
    min_dark_strength: int = 10
    um_per_pixel: float = 0.0
    model_key: str = "tiny"
    checkpoint_path: str = ""
    output_dir: str = ""
    save_outputs: bool = True
    device_choice: str = "auto"
    cpu_threads: int = 0
    max_side: int = 0


def apply_override(base: PipelineParams, override: dict | None) -> PipelineParams:
    if not override:
        return replace(base)
    clean = {k: v for k, v in override.items() if k in OVERRIDABLE_PARAMS}
    return replace(base, **clean)


def describe_override(override: dict | None) -> str:
    if not override:
        return ""
    short = {
        "min_area": "min", "max_area": "max", "bg_kernel_size": "kernel",
        "padding": "pad", "min_dark_strength": "dark",
        "um_per_pixel": "um/px", "max_side": "max_side",
    }
    return "custom: " + ", ".join(
        f"{short.get(k, k)}={override[k]}"
        for k in OVERRIDABLE_PARAMS
        if k in override
    )


@dataclass
class PipelineResult:
    image_path: str = ""
    image_name: str = ""
    image_w: int = 0
    image_h: int = 0
    image_rgb: np.ndarray = None
    candidate_mask: np.ndarray = None
    boxes: np.ndarray = None
    boxes_preview: np.ndarray = None
    combined_mask: np.ndarray = None
    overlay: np.ndarray = None
    detections: list = field(default_factory=list)
    sum_area_px: int = 0
    optical_density: float = 0.0
    mean_sam2_score: float = 0.0
    device: str = "cpu"
    proc_scale: float = 1.0
    circularity_overlay: np.ndarray = None
    saved_files: list = field(default_factory=list)
    params_note: str = ""
    metadata: dict = field(default_factory=dict)   # {column header: value}
    error: str = ""

    @property
    def density_pct(self) -> float:
        return self.optical_density * 100.0
