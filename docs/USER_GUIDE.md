# SAM2 Defect Segmentation — User Guide

SAM2 Defect Segmentation is a desktop application for finding and measuring
**pores and other dark defects in micrographs**. It combines a fast classical
detector (OpenCV) with Meta's **Segment Anything Model 2 (SAM2)**:

1. **OpenCV** finds dark candidate regions and draws a box around each one.
2. **SAM2** receives every box as a prompt and returns a precise mask of the defect.
3. The app **measures** each defect (area, perimeter, circularity, centre),
   computes the **optical density** (defect area / image area), and writes
   images, Excel tables and a JSON summary.

On top of that you can **correct** the result by hand (points, brush,
eraser, region re-scan), process whole **batches** grouped into **samples**,
attach **process metadata** (laser power, scan speed, …) and run a
**pore-morphology** statistical analysis (K-means / Gaussian-mixture pore classes).

![Main window after analysing an image](images/main-window-annotated.png)

> All screenshots in this guide were taken from the running application on
> real 5x micrographs. Metadata values shown (laser power etc.) are
> **example values** typed in for the demonstration.

---

## Contents

1. [Installation and start-up](#1-installation-and-start-up)
2. [The main window](#2-the-main-window)
3. [Quick start: analyse one image](#3-quick-start-analyse-one-image)
4. [Settings reference](#4-settings-reference)
5. [Viewing the results](#5-viewing-the-results)
6. [Correcting a result by hand](#6-correcting-a-result-by-hand)
7. [Batch processing and samples](#7-batch-processing-and-samples)
8. [Sample metadata](#8-sample-metadata)
9. [Pore morphology analysis](#9-pore-morphology-analysis)
10. [Projects, auto-save and recovery](#10-projects-auto-save-and-recovery)
11. [Output files](#11-output-files)
12. [Keyboard and mouse reference](#12-keyboard-and-mouse-reference)
13. [Troubleshooting](#13-troubleshooting)

---

## 1. Installation and start-up

### Requirements

* Python 3.10 or newer with Tk (included in the Anaconda/Miniconda Python).
* **PyTorch** — install the build that matches your GPU first
  (see <https://pytorch.org>). CPU-only works too, just slower.
* **SAM2** from source and at least one SAM2.1 checkpoint (`.pt` file).
* The packages in `requirements.txt` (numpy, opencv-python, pillow,
  openpyxl, scikit-learn, scipy, matplotlib).

```bash
conda create -n sam2 python=3.11
conda activate sam2
# 1. PyTorch for your hardware (example: CUDA 12.x)
pip install torch --index-url https://download.pytorch.org/whl/cu124
# 2. SAM2 from source
pip install "git+https://github.com/facebookresearch/sam2.git"
# 3. The app's other dependencies
pip install -r requirements.txt
```

Download a checkpoint, e.g. with the `checkpoints/download_ckpts.sh` script of
the SAM2 repository. The app knows four SAM2.1 sizes:

| Model       | Checkpoint file                | Notes                              |
|-------------|--------------------------------|------------------------------------|
| `tiny`      | `sam2.1_hiera_tiny.pt`         | Fastest; recommended for CPU-only. |
| `small`     | `sam2.1_hiera_small.pt`        |                                    |
| `base_plus` | `sam2.1_hiera_base_plus.pt`    |                                    |
| `large`     | `sam2.1_hiera_large.pt`        | Most accurate, slowest.            |

> **Optional:** on Windows with an AMD or Intel GPU, install `torch-directml`
> and the app will offer a DirectML device.

### Starting the app

From the project folder:

```bash
conda activate sam2
python main.py
```

On first start the window is empty; the app detects the available compute
devices in the background and reports them in the log
(here: an NVIDIA GTX 1650 and the CPU).

![First launch](images/first-launch.png)

---

## 2. The main window

The window follows a familiar editor layout. The numbers refer to the
annotated screenshot at the top of this guide.

| # | Area | What it is for |
|---|------|----------------|
| 1 | **Menu bar** | Projects (File), mask editing (Edit) and layout (View). |
| 2 | **Sidebar – Files** | Single image or batch queue, SAM2 checkpoint, output folder, model size. |
| 3 | **Sidebar – Detection Parameters** | Thresholds for the OpenCV candidate detector and the µm/pixel calibration. |
| 4 | **Sidebar – Sample Metadata** | Process parameters attached to the selected sample. |
| 5 | **Sidebar – Summary** | Key numbers of the image shown (or of the whole batch). |
| 6 | **Run controls** | *Run Full Pipeline* / *Run Batch*, *Preview Candidates*, progress bar and status. They stay pinned at the bottom of the sidebar. |
| 7 | **Toolbox** | Pan/Zoom, Mark Points, Brush, Eraser and Scan ROI. |
| 8 | **Options bar** | Settings of the active tool (left) and edit actions: *Near-Misses*, *Undo*, *Reset*, *Apply & Save* (right). |
| 9 | **Viewer tabs** | Each processing stage, plus the *20x Analysis* and *Pore Morphology* tabs. |
| 10 | **Bottom panel** | *LOG* (everything the app does) and *DETECTIONS* (one row per defect). |
| 11 | **Status bar** | Mouse hints for the active tool, unsaved-edit marker, auto-save state, and buttons to show or hide the sidebar and the log panel. |

Every sidebar section can be folded by clicking its title. The sidebar width
and the panel height can be dragged; the app remembers the layout.

### Menus

| File | Edit | View |
|------|------|------|
| ![File menu](images/menu-file.png) | ![Edit menu](images/menu-edit.png) | ![View menu](images/menu-view.png) |

* **File** — New / Open / Open Recent / Save / Save As project, auto-save
  interval, *Export Results to Excel…* and Exit.
* **Edit** — Undo the last mask edit, *Apply & Save Edits*, clear the SAM2
  point prompts, reset the mask to its last saved state.
* **View** — toggle the sidebar (`Ctrl+B`) and the log panel (`Ctrl+J`),
  expand or collapse all sidebar sections.

---

## 3. Quick start: analyse one image

1. In **Files**, keep **Single image** selected.
2. Click **…** next to **Image** and pick a micrograph
   (`.tif`, `.tiff`, `.png`, `.jpg`, `.jpeg`, `.bmp`). It appears in the
   *Original* tab.
3. Click **…** next to **Checkpoint** and pick a SAM2 `.pt` file. The **Model**
   box is set automatically from the file name (check that it matches).
4. Choose an **Output dir** if *Save outputs to disk* is on.
5. Set the **Detection Parameters** (see [section 4](#4-settings-reference)).
   Enter the **µm/pixel** of your microscope to get areas in µm².

   ![Image and checkpoint selected](images/single-image-loaded.png)

6. *(Optional but recommended)* Click **Preview Candidates (OpenCV only)**.
   This runs only the fast OpenCV stage and shows the candidate boxes in green,
   so you can tune the parameters before running SAM2.

   ![Preview of the candidate boxes](images/preview-candidate-boxes.png)

7. Click **Run Full Pipeline**. The progress bar and the status line show the
   current step; the log lists everything that happens.

   ![Pipeline running](images/running.png)

8. When it finishes, the **Overlay (edit)** tab opens: every detected defect
   is tinted red. The **Summary** shows the counts, and the
   **DETECTIONS** tab of the bottom panel lists every defect.

   ![Result on the Overlay tab](images/overlay-result.png)

The SAM2 model is loaded once and kept in memory, so later runs with the same
checkpoint, model and device start immediately.

---

## 4. Settings reference

### Files

![Files section](images/sidebar-files.png)

| Setting | Meaning |
|---------|---------|
| Single image / Batch (queue) | Analyse one image, or a queue of images grouped into samples ([section 7](#7-batch-processing-and-samples)). |
| Image | The image to analyse (single-image mode). |
| Checkpoint | SAM2 checkpoint (`.pt`). A folder containing the checkpoints also works: the file matching *Model* is used. |
| Output dir | Where results are written. Required for batch mode when *Save outputs to disk* is on. Each image gets its own sub-folder named after the image. |
| Model | SAM2 size: `tiny`, `small`, `base_plus`, `large`. Must match the checkpoint. |

### Compute

![Compute section](images/sidebar-compute.png)

| Setting | Meaning |
|---------|---------|
| Device | `auto` picks the best available device in the order CUDA/ROCm → Apple MPS → Intel XPU → DirectML → CPU. You can force one. If SAM2 fails on a GPU, the app falls back to the CPU automatically and says so in the log. |
| CPU threads | Number of PyTorch CPU threads; `0` = automatic. |
| Max process size | Down-scales large images so their longest side is at most this many pixels before detection and SAM2 (`Off` = full resolution). Masks and measurements are scaled back to the original size. Useful on CPU-only machines (the app suggests `tiny` + ≤ 1536 px when no GPU is found). |

### Detection Parameters

![Detection parameters](images/sidebar-detection-params.png)

These control the **OpenCV candidate stage** (contrast-equalisation →
black-hat filter → Otsu threshold → connected components). Only candidates that
pass them are sent to SAM2.

| Parameter | Default | Meaning |
|-----------|---------|---------|
| Min area (px) | 30 | Ignore dark regions smaller than this. Raise it to drop noise and specks. |
| Max area (px) | 999 999 | Ignore regions larger than this. |
| BG kernel size | 151 | Size of the background-subtraction (black-hat) kernel. It should be clearly larger than the biggest defect; odd numbers are used. |
| Box padding (px) | 15 | Margin added around each candidate before its box is given to SAM2. |
| Min dark strength | 10 | How much darker than its surroundings a region must be (0–255). Raise it to keep only strong defects. |
| µm/pixel (0 = off) | 0 | Pixel size. When set, areas, distances and centres are also reported in µm / µm². |
| Save outputs to disk | on | Write images, tables and a JSON summary for every image (see [section 11](#11-output-files)). |

> **Tip:** tune *Min area* and *Min dark strength* with **Preview Candidates**
> first — it takes a second and does not need SAM2.

---

## 5. Viewing the results

All image tabs share the same navigation: **mouse wheel** = zoom at the
cursor, **drag** = pan (in the Overlay tab, drag with the middle button, or
choose the Pan tool), **double-click** = fit to the window.

| Tab | Shows |
|-----|-------|
| **Original** | The input image. |
| **Candidate Mask** | The binary mask of dark regions found by OpenCV. |
| **Candidate Boxes** | The boxes (green) that are sent to SAM2 as prompts. |
| **SAM2 Mask** | The final defect mask (white = defect). |
| **Overlay (edit)** | The image with the defects tinted red; this is where you correct the mask. |
| **20x Analysis** | Circularity map and distance measurement. |
| **Pore Morphology** | Batch-level statistics and pore classes ([section 9](#9-pore-morphology-analysis)). |

| Candidate Mask | SAM2 Mask |
|----------------|-----------|
| ![Candidate mask](images/candidate-mask.png) | ![SAM2 mask](images/sam2-mask.png) |

### Summary

![Summary](images/summary.png)

* **Defect count** and **sum defect area** (px, and µm² when calibrated).
* **Optical density** = total defect area ÷ image area (also in %).
* **Mean SAM2 score** — SAM2's own confidence, averaged over the defects.
* **Device** used, **mean circularity** with the most and least circular
  defect, and the number of files saved.

### Detections table

Click **DETECTIONS** in the bottom panel. Each row is one defect: ID, area in
px and µm², circularity, perimeter and centre. Click a column header to sort
(click again to reverse). Below, the defects are sorted by area, largest first.

![Detections table](images/detections-table.png)

**Circularity** is `4π × area / perimeter²`: 1.0 for a perfect circle,
approaching 0 for elongated or ragged shapes.

### 20x Analysis

The **20x Analysis** tab colours every defect by its circularity
(green ≈ 1.0 round, yellow ≈ 0.5, red ≈ 0.0 flat) and prints the mean, the most
circular and the least circular defect.

To **measure a distance**, click two pore centres on the map: the app draws a
line between them and shows the centre-to-centre distance in px (and µm when
*µm/pixel* is set). Hovering a pore highlights it with its circularity.
*Clear Selection* starts over; a third click starts a new pair.

![20x analysis with two pores selected](images/analysis-20x.png)

---

## 6. Correcting a result by hand

After a run (or a *Preview Candidates*), the mask on the **Overlay (edit)**
tab can be corrected. Pick a tool in the **toolbox** at the left edge of the
viewer — or press its shortcut key. The status bar always shows the mouse
actions of the active tool.

<img src="images/toolbox.png" alt="Toolbox" align="right" height="230">

| Tool | Key | Mouse |
|------|-----|-------|
| Pan / Zoom | `H` | Drag = pan, wheel = zoom, double-click = fit. |
| Mark Points | `P` | Left-click = defect point, right-click = background point; then **Run SAM2 on Points**. |
| Brush | `B` | Left-drag = paint defect, right-drag = erase. `[` / `]` = smaller / larger brush. |
| Eraser | `E` | Left-drag = erase, right-drag = paint defect. `[` / `]` = brush size. |
| Scan ROI | `R` | Drag a box → that area is re-scanned for missed pores with higher sensitivity. |

In every tool, the **middle mouse button** pans and the **wheel** zooms.

The **options bar** above the viewer changes with the tool:

| Tool | Options bar |
|------|-------------|
| Pan / Zoom | ![Pan options](images/options-pan.png) |
| Mark Points | ![Points options](images/options-points.png) |
| Brush / Eraser | ![Brush options](images/options-brush.png) |
| Scan ROI | ![Scan ROI options](images/options-scan-roi.png) |

The buttons on the right are always available:

* **Near-Misses** — outlines in cyan the regions that a *more sensitive*
  detection would have found but the current run did not. Use them as a guide
  for the Brush, Points or Scan ROI tools.
* **Undo** (`Ctrl+Z`) — undoes the last mask change (up to 16 steps).
* **Reset** — returns the mask to the last applied state.
* **Apply & Save** (`Ctrl+Enter`) — re-measures the corrected mask, updates
  the Summary, the Detections table and the 20x map, and rewrites the output
  files (and `batch_results.xlsx` in batch mode). Until then the status bar
  shows **unsaved edits**.

### Example workflow

1. Click **Near-Misses**: small or faint pores that the current thresholds
   rejected are outlined in cyan (tiny ones get a ring so they stay visible
   at any zoom).

   ![Near-misses outlined in cyan](images/near-misses.png)

   Then zoom in on an area of interest (mouse wheel, middle-drag to pan).

   ![Overlay zoomed in](images/overlay-zoomed.png)

2. **Mark Points** (`P`): left-click inside each missed pore (green markers);
   right-click on clean material to tell SAM2 what is *not* a defect
   (red markers). Click **Run SAM2 on Points** — SAM2 segments each marked
   pore and adds it to the mask.

   | Points marked | After *Run SAM2 on Points* |
   |---------------|----------------------------|
   | ![Point prompts](images/tool-points.png) | ![Point result](images/points-result.png) |

   A single point can be ambiguous (the pore, or everything around it). The
   app asks SAM2 for several candidate masks and keeps the best one that is
   pore-sized and contains the clicked pixel. If SAM2 only finds background,
   that point adds nothing; if its confidence is low, the log says so. In
   both cases, check the result, click more precisely or use the Brush
   (**Undo** reverts the whole point run).

3. **Brush** (`B`): paint defect pixels directly. The circle shows the brush
   size; *Roughness* adds a ragged edge to the stroke.

   ![Brush](images/tool-brush.png)

4. **Eraser** (`E`): remove false detections or trim a mask.

   ![Eraser](images/tool-eraser.png)

5. **Scan ROI** (`R`): drag a box over an area with faint pores. The area is
   re-detected with relaxed thresholds (*Sensitivity*: lower = finds fainter /
   smaller pores) and the candidates go through SAM2.

   ![Scan ROI](images/tool-scan-roi.png)

6. Click **Apply & Save**. The measurements and output files are updated
   (in batch mode the queue marks the image *Done: … (edited)*).

   ![After Apply & Save](images/applied-edits.png)

> Switching to another image while you have unsaved edits asks for
> confirmation first, so edits are never lost silently. Background jobs
> (SAM2 points, ROI scan, near-misses) that finish after you changed image are
> discarded and reported in the log, so they never land on the wrong image.

---

## 7. Batch processing and samples

Select **Batch (queue)** in the Files section. The queue replaces the image
field.

![Batch queue](images/batch-queue.png)

| Button | Action |
|--------|--------|
| + Add images… / + Add folder… | Add files, or every image of a folder. Images whose file name is already in the queue are refused (their output folders would collide). |
| Remove selected / Clear queue | Remove the selected rows (a sample row removes all its images) / empty the queue. |
| Set sample… | Put the selected images into a sample of your choice. |
| Auto samples | Return manually assigned images to the sample detected from the file name. |
| Re-run selected (custom params) | Re-process the selected image with the **current** Detection Parameters and remember them for that image. |
| Clear custom params | Forget the custom parameters of the selected image. |

### Samples

Several images of the same physical sample are grouped automatically **by
file name**: the first word, plus a magnification word if there is one.

| File names | Sample |
|------------|--------|
| `13 1.tif`, `13 4.tif`, `13.tif` | `13` |
| `13 5x.tif`, `13 5x random.tif` | `13 5x` |
| `AB4 dense 2.tif` | `AB4` |

Metadata is set per sample, and the Excel report adds a *Samples* sheet that
pools all images of each sample.

The queue columns show the processing **Status** (per image and *n/m done* per
sample), whether an image has custom **Params**, and how many metadata fields
of the sample are filled (**Meta**, e.g. `4/4`). Clicking an image shows its
result in all tabs.

### Running a batch

Click **Run Batch (n images, m samples)**. Images are processed one by one;
rows turn yellow while running, green when done and red on error. The batch
continues when one image fails.

![Batch running](images/batch-running.png)

When the batch finishes, the Summary shows the totals and
`batch_results.xlsx` is written to the output folder.

![Batch finished](images/batch-done.png)

### Per-image parameters

If one image needs different thresholds: select it, change the Detection
Parameters, and click **Re-run selected (custom params)**. The image is marked
`custom` and keeps its own parameters in later batch runs; selecting it loads
them back into the sidebar. *Clear custom params* removes them.

![Image with custom parameters](images/custom-params.png)

---

## 8. Sample metadata

The **Sample Metadata** section stores process parameters for the selected
sample — by default **Laser Power (W)**, **Scan Speed (mm/s)**, **Hatch
Spacing (mm)** and **Volumetric Energy Density (J/mm³)**. All images of a
sample share them, and they are written into every Excel output.

![Metadata panel](images/metadata-panel.png)

* Select a sample (or one of its images) in the queue and type the values.
  With several samples selected, a value you type is set on all of them;
  fields that differ between them show *mixed*.
* **Copy to all samples** — apply the values shown to every sample.
* **Clear** — remove the metadata of the selected sample(s).
* **Import Excel/CSV…** — read a table with one row per sample or image.
  The first column whose header is *Image*, *File*, *Name*, *Sample*, *ID* …
  identifies the row (sample name or image file name, with or without
  extension); value columns are matched by field name or common
  abbreviations (*Power/P*, *Speed/v*, *Hatch/h*, *VED/E* …). A report shows
  what was matched before anything is applied. A decimal comma is accepted.
* **Fields & units…** — rename, add or remove fields and set their units.
  Units are labels only; values are stored exactly as typed.

![Fields and units dialog](images/fields-dialog.png)

---

## 9. Pore morphology analysis

The **Pore Morphology** tab classifies all pores of a batch by shape and size
and computes descriptive statistics.

* **Source** — *Current batch results* (the app first writes
  `batch_results.xlsx` to the output folder from the results in memory) or
  any existing *batch_results.xlsx* (*Excel file*).
* **Min area** — pores smaller than this are left out.
* **Exclude pores touching the image border** — their shape is cut off, so
  they are excluded by default.
* **K-means k** (2–6) and **GMM k** (`auto`, 2 or 3) — the number of pore
  classes. Classes are ordered from most to least circular: *round*,
  (*intermediate*), *irregular*. With `auto`, the GMM picks k by
  leave-one-image-out held-out likelihood.

Click **Run analysis**. The tree on the left lists:

* **Data** — how many detections were read, dropped and analysed.
* **Batch**, **Per sample**, **Per image** — n, min, max, median, mean and
  standard deviation of circularity, area and perimeter.
* **K-means / GMM clusters** — size of each class (share of pores and of pore
  area), per-sample and per-image class shares, and the **Spearman
  correlation** between the number of irregular pores and the optical density
  (needs at least 5 images).
* **Model selection** — silhouette scores (K-means) and BIC / held-out
  log-likelihood (GMM) for each k.

The figure on the right shows the circularity distribution, the pores in the
circularity–area plane coloured by class, the GMM model selection and the
class share of every sample. It has the usual matplotlib toolbar (zoom, pan,
save). Hide the sidebar and the log panel (`Ctrl+B`, `Ctrl+J`) to give the
figure more room:

![Pore morphology results](images/morphology-result.png)

The results are also written back into `batch_results.xlsx` (new sheets and
class columns in *All Detections*) together with a full-size PNG of the
figure, `batch_results_pore_morphology.png`:

![Saved pore morphology figure](images/morphology-figure.png)

* **A** — histogram of pore circularity.
* **B** — every pore in the circularity–area plane, coloured by GMM class,
  with the 1σ / 2σ ellipses of each component; open markers are pores whose
  class is uncertain (probability < 0.9).
* **C** — held-out log-likelihood for each number of GMM components (the
  circled k is chosen); BIC values are printed for reference.
* **D** — share of each sample's pore area per class, with the sample's
  optical density, and the Spearman correlation between irregular pores and
  optical density.

> Close `batch_results.xlsx` in Excel/LibreOffice before running the analysis:
> if that program saves the file afterwards it overwrites the new sheets. The
> app warns you when it detects the file is open.

---

## 10. Projects, auto-save and recovery

A **project** (`.sam2proj`) stores your whole session: the queue and samples,
all settings, custom parameters, metadata, the results **with their masks**
(including manual edits not yet applied) — so a project restores even when
*Save outputs to disk* was off.

* **File → Save Project** (`Ctrl+S`) / **Save Project As…**
  (`Ctrl+Shift+S`). The window title shows the project name, with `*` when
  there are unsaved changes.
* **File → Open Project…** (`Ctrl+O`) and **Open Recent** (last 8 projects).
  Images are found again even if the project was moved together with its
  images.
* **File → New Project** (`Ctrl+N`) starts an empty session.

![Saved project and the Open Recent menu](images/open-recent.png)

**Auto-save** (File → Auto-save; every 5 minutes by default) saves the open
project in the background. An untitled session is auto-saved to a recovery
file instead. If the app did not close normally, it offers to restore that
work at the next start.

![Auto-save interval](images/autosave-menu.png)

The app also remembers the last settings, queue and layout between sessions
(in `~/.sam2_defect_gui.json`).

---

## 11. Output files

With *Save outputs to disk* on, every image gets a folder
`<Output dir>/<image name>/`:

| File | Content |
|------|---------|
| `<name>_opencv_candidate_mask.png` | OpenCV candidate mask. |
| `<name>_candidate_boxes.png` | Image with the candidate boxes. |
| `<name>_sam2_mask.png` | Final defect mask (white = defect). |
| `<name>_sam2_overlay.png` | Image with the defects tinted. |
| `<name>_detections.xlsx` | Sheet *Detections* (id, area, circularity, perimeter, centre — in px and µm) and *Metadata* (sample and its metadata). |
| `<name>_summary.json` | Image size, device, model, all parameters used, counts, optical density, mean SAM2 score, metadata. |

In batch mode, `<Output dir>/batch_results.xlsx` contains:

| Sheet | Content |
|-------|---------|
| Results | One row per image: sample, metadata, image size, total defect area, optical density. |
| Samples | One row per sample, its images pooled: defect count and area, pooled / mean / std optical density, circularity statistics. |
| Details | One row per image with all measurements, mean SAM2 score, device and processing scale. |
| All Detections | Every defect of every image with its sample. |
| Morphology Stats, Clusters K-means, Clusters GMM, Model Selection | Added by the pore morphology analysis, which also adds class columns to *All Detections*. |

*File → Export Results to Excel…* writes the same `batch_results.xlsx` to a
folder of your choice at any time. The morphology figure is saved as
`batch_results_pore_morphology.png`.

---

## 12. Keyboard and mouse reference

| Shortcut | Action |
|----------|--------|
| `Ctrl+N` / `Ctrl+O` | New / open project |
| `Ctrl+S` / `Ctrl+Shift+S` | Save / save project as |
| `Ctrl+Z` | Undo last mask edit |
| `Ctrl+Enter` | Apply & Save edits |
| `Ctrl+B` | Show / hide the sidebar |
| `Ctrl+J` | Show / hide the log panel |
| `H` `P` `B` `E` `R` | Pan, Mark Points, Brush, Eraser, Scan ROI |
| `[` / `]` | Smaller / larger brush |

Tool keys and `Ctrl+Z` are ignored while typing in a text field.

| Mouse (image views) | Action |
|---------------------|--------|
| Wheel | Zoom at the cursor |
| Drag (Pan tool) / middle-drag (any tool) | Pan |
| Double-click | Fit image to the window |

---

## 13. Troubleshooting

| Problem | What to do |
|---------|------------|
| *Select a valid SAM2 checkpoint* | The Checkpoint field must point to an existing `.pt` file (or a folder containing the file for the chosen Model). |
| *Batch mode requires an Output dir* | Set an output folder or turn off *Save outputs to disk*. |
| Images refused when adding to the queue | Another queued image has the same file name; outputs would overwrite each other. Rename it or use a separate project. |
| Device shows *CPU-only* | PyTorch was installed without GPU support. Reinstall the matching build, or use the `tiny` model with *Max process size* ≤ 1536. |
| *SAM2 load failed … falling back to CPU* | The GPU ran out of memory or is unsupported; the run continues on the CPU. Try a smaller model or a lower *Max process size*. |
| Too many / too few detections | Use *Preview Candidates* and adjust *Min area* and *Min dark strength*; correct individual images with the editing tools or per-image custom parameters. |
| Morphology warns the Excel file is open | Close `batch_results.xlsx` in Excel/LibreOffice and run again. |
| The app closes without a message | Native crashes are recorded in `~/.sam2_defect_gui_crash.log`. Work since the last auto-save is offered for recovery at the next start. |
