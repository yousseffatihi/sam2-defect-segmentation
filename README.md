# SAM2 Defect Segmentation

Desktop application for detecting and measuring **pores and dark defects in
micrographs**. A fast OpenCV detector proposes candidate regions, Meta's
**Segment Anything Model 2 (SAM2)** segments each one precisely, and the app
measures every defect (area, perimeter, circularity, optical density) and
exports the results to Excel.

![Main window](docs/images/overlay-result.png)

## Features

* **Two-stage segmentation** — OpenCV candidate boxes → SAM2 masks, on CUDA/ROCm,
  Apple MPS, Intel XPU, DirectML or CPU (automatic fallback to CPU).
* **Manual correction** — SAM2 point prompts, brush, eraser, re-scan of a
  region with higher sensitivity, undo; results are re-measured on *Apply & Save*.
* **Batch processing** — image queue grouped into samples by file name,
  per-image custom parameters, one Excel report for the whole batch.
* **Sample metadata** — laser power, scan speed, hatch spacing, energy density
  (or your own fields), typed in or imported from Excel/CSV.
* **20x analysis** — circularity map and pore-to-pore distance measurement.
* **Pore morphology** — K-means / Gaussian-mixture pore classes and
  descriptive statistics per batch, sample and image.
* **Projects** — save the whole session including masks, auto-save and crash
  recovery.

## Quick start

```bash
conda activate sam2                      # Python env with PyTorch + SAM2
pip install -r requirements.txt
python main.py
```

Then pick an image and a SAM2 checkpoint in the sidebar and click
**Run Full Pipeline**.

## Documentation

See the **[User Guide](docs/USER_GUIDE.md)** for installation, a walkthrough
of every feature with screenshots, the output-file reference and keyboard
shortcuts.

## Contributors

* [@yousseffatihi](https://github.com/yousseffatihi) — Youssef Fatihi
* [@mzniber](https://github.com/mzniber) — Mohammed Zniber

## Project layout

| Path | Content |
|------|---------|
| `main.py` | Entry point. |
| `core/` | Processing: OpenCV stage, SAM2 engine, pipeline, measurements, Excel I/O, metadata, samples, projects, morphology statistics. |
| `gui/` | Tkinter user interface: main window, canvases, toolbox, panels, theme. |
| `docs/` | User guide and screenshots. |
