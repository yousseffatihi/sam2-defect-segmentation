"""SAM2 predictor wrapper - loaded once, reused for the whole batch."""
from __future__ import annotations

import contextlib
from pathlib import Path

import numpy as np

from .constants import MODEL_PRESETS
from .device import resolve_device

# A point-prompt mask larger than this share of the image is the background
# around the pore, not a defect.
MAX_POINT_MASK_FRACTION = 0.10
# Below this SAM2 score the chosen point mask is reported for checking.
LOW_POINT_SCORE = 0.1


def _pick_point_mask(masks, scores, point) -> int | None:
    """Index of the mask to use for one positive point, or None.

    Masks covering more than MAX_POINT_MASK_FRACTION of the image are
    dropped; of the rest, those containing the clicked pixel come first,
    then the highest SAM2 score wins."""
    h, w = masks.shape[-2:]
    limit = MAX_POINT_MASK_FRACTION * h * w
    px = min(max(int(round(point[0])), 0), w - 1)
    py = min(max(int(round(point[1])), 0), h - 1)
    best, best_key = None, None
    for i in range(len(masks)):
        area = int((masks[i] > 0).sum())
        if area == 0 or area > limit:
            continue
        key = (bool(masks[i][py, px] > 0), float(scores[i]))
        if best_key is None or key > best_key:
            best, best_key = i, key
    return best


class Sam2Engine:
    """Holds the SAM2 predictor and manages device fallback."""

    def __init__(self, params, log):
        self.params = params
        self.log = log
        self.predictor = None
        self.device = None
        self.device_key = "cpu"
        self.fell_back = False
        self._model_cfg = None
        self._checkpoint = None

    # ------------------------------------------------------------------
    def load(self):
        import torch
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        if self.params.cpu_threads > 0:
            torch.set_num_threads(self.params.cpu_threads)
            self.log(f"CPU threads: {self.params.cpu_threads}")

        device, device_key = resolve_device(self.params.device_choice, self.log)

        model_cp, model_cfg = MODEL_PRESETS[self.params.model_key]
        checkpoint = Path(self.params.checkpoint_path)
        if checkpoint.is_dir():
            checkpoint = checkpoint / model_cp
        if not checkpoint.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
        self._model_cfg = model_cfg
        self._checkpoint = checkpoint
        self.log(f"Checkpoint: {checkpoint}")

        def _build(dev, key):
            model = build_sam2(model_cfg, str(checkpoint), device=dev)
            self.log(f"SAM2 loaded on {key}")
            return SAM2ImagePredictor(model)

        try:
            self.predictor = _build(device, device_key)
            self.device, self.device_key = device, device_key
        except Exception as e:
            if device_key != "cpu":
                self.log(f"SAM2 load failed on '{device_key}': {e}")
                self.log("Falling back to CPU...")
                self.predictor = _build("cpu", "cpu")
                self.device, self.device_key = "cpu", "cpu"
                self.fell_back = True
            else:
                raise

    def _rebuild_on_cpu(self):
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        model = build_sam2(self._model_cfg, str(self._checkpoint), device="cpu")
        self.predictor = SAM2ImagePredictor(model)
        self.device, self.device_key = "cpu", "cpu"
        self.fell_back = True
        self.log("SAM2 reloaded on CPU")

    # ------------------------------------------------------------------
    def _autocast_ctx(self):
        import torch
        if self.device_key == "cuda":
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    def predict_boxes(self, image_rgb, boxes, progress, pct_from=30, pct_to=90):
        """Predict one mask per box. Returns (merged uint8 0/255 mask, scores).

        Masks are OR-ed into one accumulator as they are produced: SAM2 returns
        full-size float32 masks, so keeping one per box exhausts RAM on images
        with many candidates."""
        import torch

        def _run():
            self.predictor.set_image(image_rgb)
            merged = np.zeros(image_rgb.shape[:2], dtype=np.uint8)
            scores_out = []
            n = len(boxes)
            with torch.inference_mode(), self._autocast_ctx():
                for i, box in enumerate(boxes):
                    masks, scores, _ = self.predictor.predict(
                        box=box, multimask_output=False
                    )
                    merged[masks[0] > 0] = 255
                    scores_out.append(float(scores[0]))
                    pct = pct_from + int((pct_to - pct_from) * (i + 1) / n)
                    progress(pct, f"SAM2 box {i + 1}/{n} ({self.device_key})")
            return merged, scores_out

        try:
            return _run()
        except Exception as e:
            if self.device_key != "cpu":
                self.log(f"SAM2 box inference failed on '{self.device_key}': {e}")
                self.log("Falling back to CPU...")
                self._rebuild_on_cpu()
                return _run()
            raise

    def predict_points(self, image_rgb, pos_points, neg_points,
                       progress, pct_from=10, pct_to=90):
        """Predict one mask per positive point. Returns (merged uint8 0/255 mask, scores).

        A single point is ambiguous: SAM2 often ranks "everything around the
        pore" (the whole background) highest.  So all three candidate masks
        are requested and the best plausible one is used - see _pick_point_mask.
        Points without a plausible mask add nothing and are logged."""
        import torch

        def _run():
            self.predictor.set_image(image_rgb)
            merged = np.zeros(image_rgb.shape[:2], dtype=np.uint8)
            scores_out = []
            skipped = []
            n = len(pos_points)
            neg = list(neg_points)
            with torch.inference_mode(), self._autocast_ctx():
                for i, p in enumerate(pos_points):
                    coords = np.array([p] + neg, dtype=np.float32)
                    labels = np.array([1] + [0] * len(neg), dtype=np.int32)
                    masks, scores, _ = self.predictor.predict(
                        point_coords=coords, point_labels=labels,
                        multimask_output=True,
                    )
                    best = _pick_point_mask(masks, scores, p)
                    if best is None:
                        skipped.append(p)
                    else:
                        merged[masks[best] > 0] = 255
                        scores_out.append(float(scores[best]))
                        if scores[best] < LOW_POINT_SCORE:
                            self.log(f"Point ({p[0]:.0f}, {p[1]:.0f}): low SAM2 "
                                     f"confidence ({float(scores[best]):.3f}) - "
                                     "check that mask before applying.")
                    pct = pct_from + int((pct_to - pct_from) * (i + 1) / n)
                    progress(pct, f"SAM2 point {i + 1}/{n} ({self.device_key})")
            for x, y in skipped:
                self.log(f"Point ({x:.0f}, {y:.0f}): SAM2 found no pore-sized "
                         "mask (only background) - nothing added. Click more "
                         "precisely inside the pore or use the Brush.")
            return merged, scores_out

        try:
            return _run()
        except Exception as e:
            if self.device_key != "cpu":
                self.log(f"SAM2 point inference failed on '{self.device_key}': {e}")
                self.log("Falling back to CPU...")
                self._rebuild_on_cpu()
                return _run()
            raise

    @property
    def device_label(self) -> str:
        return self.device_key + (" (fallback)" if self.fell_back else "")
