"""Main application window."""
from __future__ import annotations

import json
import queue
import threading
import traceback
from pathlib import Path

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image

from core.constants import (
    APP_TITLE, DEVICE_PRIORITY, DOWNSCALE_CHOICES,
    IMAGE_EXTENSIONS, MODEL_PRESETS, SETTINGS_FILE,
)
from core.device import detect_devices
from core.io import write_batch_xlsx
from core.models import PipelineParams, PipelineResult, apply_override, describe_override
from core.opencv_stage import (
    compute_near_miss_mask, detect_candidates_scaled, find_candidates_in_roi,
)
from core.pipeline import (
    finalize_result, process_image, release_arrays, restore_arrays,
)
from core.sam2_engine import Sam2Engine

from gui.analysis_canvas import AnalysisCanvas
from gui.brush import paint_stroke
from gui.canvas import EditCanvas, ImageCanvas
from gui.theme import C, MONO_FONT, UI_FONT, setup_theme

from core.analysis import center_to_center_px, circularity_stats

# Tk file dialogs on Linux match patterns case-sensitively, so list both cases.
IMAGE_FILETYPES = [
    ("Images", " ".join(
        f"*{e}" for ext in sorted(IMAGE_EXTENSIONS) for e in (ext, ext.upper())
    )),
    ("All files", "*"),
]


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(APP_TITLE)
        self.geometry("1480x940")
        self.minsize(1100, 720)

        setup_theme(self)

        self._msg_queue: queue.Queue = queue.Queue()
        self._worker: threading.Thread | None = None
        self._results_by_path: dict[str, PipelineResult] = {}
        self._per_image_params: dict[str, dict] = {}
        self._engine: Sam2Engine | None = None
        self._engine_key: tuple | None = None
        self._loading_override = False

        # manual edit session
        self._edit_result: PipelineResult | None = None
        self._edit_mask: np.ndarray | None = None
        self._edit_pos: list = []
        self._edit_neg: list = []
        self._edit_dirty = False
        self._undo_stack: list = []
        self._edit_rng = np.random.default_rng(0)

        self._build_vars()
        self._build_ui()
        self._load_settings()
        self._on_mode_change()
        self.after(100, self._poll_queue)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        threading.Thread(target=self._detect_devices_bg, daemon=True).start()

    # ------------------------------------------------------------------
    # Variables
    # ------------------------------------------------------------------
    def _build_vars(self):
        self.var_mode = tk.StringVar(value="single")
        self.var_image = tk.StringVar()
        self.var_checkpoint = tk.StringVar()
        self.var_output = tk.StringVar()
        self.var_model = tk.StringVar(value="tiny")

        self.var_min_area = tk.IntVar(value=30)
        self.var_max_area = tk.IntVar(value=999_999)
        self.var_bg_kernel = tk.IntVar(value=151)
        self.var_padding = tk.IntVar(value=15)
        self.var_dark_strength = tk.IntVar(value=10)
        self.var_um_per_px = tk.DoubleVar(value=0.0)
        self.var_save = tk.BooleanVar(value=True)

        self.var_device = tk.StringVar(value="auto")
        self.var_cpu_threads = tk.IntVar(value=0)
        self.var_max_side = tk.StringVar(value="Off")

        self.var_status = tk.StringVar(value="Ready")
        self.var_summary = tk.StringVar(value="No results yet")
        self.var_device_info = tk.StringVar(value="Detecting devices...")

        # 20x analysis
        self.var_circ_stats = tk.StringVar(value="Run the pipeline to see circularity stats")
        self.var_pore_a_label = tk.StringVar(value="-")
        self.var_pore_b_label = tk.StringVar(value="-")
        self.var_dist_px = tk.StringVar(value="-")
        self.var_dist_um = tk.StringVar(value="")

        # edit tools
        self.var_tool = tk.StringVar(value="pan")
        self.var_brush_size = tk.IntVar(value=15)
        self.var_brush_rough = tk.IntVar(value=0)
        self.var_scan_sensitivity = tk.DoubleVar(value=0.35)
        self.var_edit_info = tk.StringVar(value="")

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------
    def _build_ui(self):
        root = ttk.Frame(self, padding=8)
        root.pack(fill="both", expand=True)

        # ── Left panel ────────────────────────────────────────────────
        left = ttk.Frame(root, width=370)
        left.pack(side="left", fill="y", padx=(0, 8))
        left.pack_propagate(False)

        self._build_left_panel(left)

        # ── Right panel ───────────────────────────────────────────────
        right = ttk.Frame(root)
        right.pack(side="left", fill="both", expand=True)

        self._build_pore_toolbar(right)
        self._build_viewer(right)
        self._build_status_bar(right)

    # ── Left panel sections ──────────────────────────────────────────
    def _build_left_panel(self, parent):
        # Mode
        mode_f = ttk.LabelFrame(parent, text="Mode", padding=8)
        mode_f.pack(fill="x", pady=(0, 6))
        mrow = ttk.Frame(mode_f)
        mrow.pack(fill="x")
        ttk.Radiobutton(mrow, text="Single image", value="single",
                        variable=self.var_mode,
                        command=self._on_mode_change).pack(side="left")
        ttk.Radiobutton(mrow, text="Batch (queue)", value="batch",
                        variable=self.var_mode,
                        command=self._on_mode_change).pack(side="left", padx=(14, 0))

        # Files
        files_f = ttk.LabelFrame(parent, text="Files", padding=8)
        files_f.pack(fill="x", pady=(0, 6))

        self.single_frame = ttk.Frame(files_f)
        self.single_frame.pack(fill="x")
        self._path_row(self.single_frame, "Image", self.var_image, self._browse_image)

        self.batch_frame = ttk.Frame(files_f)
        self._build_queue_controls(self.batch_frame)

        self._checkpoint_row = self._path_row(
            files_f, "Checkpoint", self.var_checkpoint, self._browse_checkpoint
        )
        self._path_row(files_f, "Output dir", self.var_output, self._browse_output)

        model_row = ttk.Frame(files_f)
        model_row.pack(fill="x", pady=(4, 0))
        ttk.Label(model_row, text="Model", width=12).pack(side="left")
        ttk.Combobox(model_row, textvariable=self.var_model, state="readonly",
                     values=list(MODEL_PRESETS.keys()), width=14).pack(side="left")

        # Compute
        comp_f = ttk.LabelFrame(parent, text="Compute", padding=8)
        comp_f.pack(fill="x", pady=(0, 6))

        dev_row = ttk.Frame(comp_f)
        dev_row.pack(fill="x", pady=2)
        ttk.Label(dev_row, text="Device", width=18).pack(side="left")
        self.device_combo = ttk.Combobox(dev_row, textvariable=self.var_device,
                                         state="readonly", values=["auto"], width=13)
        self.device_combo.pack(side="left")

        thr_row = ttk.Frame(comp_f)
        thr_row.pack(fill="x", pady=2)
        ttk.Label(thr_row, text="CPU threads (0=auto)", width=18).pack(side="left")
        ttk.Spinbox(thr_row, textvariable=self.var_cpu_threads,
                    from_=0, to=128, width=13).pack(side="left")

        ds_row = ttk.Frame(comp_f)
        ds_row.pack(fill="x", pady=2)
        ttk.Label(ds_row, text="Max process size", width=18).pack(side="left")
        ttk.Combobox(ds_row, textvariable=self.var_max_side, state="readonly",
                     values=DOWNSCALE_CHOICES, width=13).pack(side="left")

        ttk.Label(comp_f, textvariable=self.var_device_info, style="Dim.TLabel",
                  wraplength=340, justify="left").pack(anchor="w", pady=(4, 0))

        # Detection params
        param_f = ttk.LabelFrame(parent, text="Detection Parameters", padding=8)
        param_f.pack(fill="x", pady=(0, 6))
        self._param_row(param_f, "Min area (px)", self.var_min_area, 1, 10_000)
        self._param_row(param_f, "Max area (px)", self.var_max_area, 100, 10_000_000)
        self._param_row(param_f, "BG kernel size", self.var_bg_kernel, 3, 501)
        self._param_row(param_f, "Box padding (px)", self.var_padding, 0, 100)
        self._param_row(param_f, "Min dark strength", self.var_dark_strength, 0, 255)
        self._param_row(param_f, "µm/pixel (0=off)", self.var_um_per_px, 0, 100,
                        is_float=True)
        ttk.Checkbutton(param_f, text="Save outputs to disk",
                        variable=self.var_save).pack(anchor="w", pady=(6, 0))

        # Action buttons
        act = ttk.Frame(parent)
        act.pack(fill="x", pady=(0, 6))
        self.btn_run = ttk.Button(act, text="Run Full Pipeline",
                                  style="Primary.TButton", command=self._run)
        self.btn_run.pack(fill="x")
        self.btn_preview = ttk.Button(act, text="Preview Candidates (OpenCV only)",
                                      command=self._run_preview)
        self.btn_preview.pack(fill="x", pady=(4, 0))

        self.progress = ttk.Progressbar(parent, maximum=100)
        self.progress.pack(fill="x", pady=(0, 2))
        ttk.Label(parent, textvariable=self.var_status,
                  style="Dim.TLabel", wraplength=355).pack(anchor="w")

        # Summary
        sum_f = ttk.LabelFrame(parent, text="Summary", padding=8)
        sum_f.pack(fill="x", pady=(6, 6))
        ttk.Label(sum_f, textvariable=self.var_summary,
                  justify="left", wraplength=345).pack(anchor="w")

        # Log
        log_f = ttk.LabelFrame(parent, text="Log", padding=4)
        log_f.pack(fill="both", expand=True)
        self.log_text = tk.Text(
            log_f, height=5, width=44, state="disabled",
            font=(MONO_FONT, 9),
            bg=C["mantle"], fg=C["text"],
            insertbackground=C["text"],
            selectbackground=C["blue"], selectforeground=C["crust"],
            relief="flat", borderwidth=0,
        )
        sb = ttk.Scrollbar(log_f, orient="vertical", command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=sb.set)
        self.log_text.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

    def _build_queue_controls(self, parent):
        row1 = ttk.Frame(parent)
        row1.pack(fill="x")
        ttk.Button(row1, text="+ Add images...",
                   command=self._add_images).pack(side="left", fill="x", expand=True)
        ttk.Button(row1, text="+ Add folder...",
                   command=self._add_folder).pack(side="left", fill="x", expand=True,
                                                   padx=(4, 0))
        row2 = ttk.Frame(parent)
        row2.pack(fill="x", pady=(4, 0))
        ttk.Button(row2, text="Remove selected",
                   command=self._remove_selected).pack(side="left", fill="x", expand=True)
        ttk.Button(row2, text="Clear queue",
                   command=self._clear_queue).pack(side="left", fill="x", expand=True,
                                                    padx=(4, 0))
        row3 = ttk.Frame(parent)
        row3.pack(fill="x", pady=(4, 4))
        ttk.Button(row3, text="Re-run selected (custom params)",
                   command=self._rerun_selected).pack(side="left", fill="x", expand=True)
        ttk.Button(row3, text="Clear custom params",
                   command=self._clear_override_selected).pack(
            side="left", fill="x", expand=True, padx=(4, 0))

        qframe = ttk.Frame(parent)
        qframe.pack(fill="x")
        self.queue_tree = ttk.Treeview(
            qframe, columns=("status", "params"),
            show="tree headings", height=5, selectmode="browse",
        )
        self.queue_tree.heading("#0", text="Image")
        self.queue_tree.heading("status", text="Status")
        self.queue_tree.heading("params", text="Params")
        self.queue_tree.column("#0", width=145)
        self.queue_tree.column("status", width=100)
        self.queue_tree.column("params", width=55, anchor="center")
        qs = ttk.Scrollbar(qframe, orient="vertical", command=self.queue_tree.yview)
        self.queue_tree.configure(yscrollcommand=qs.set)
        self.queue_tree.pack(side="left", fill="both", expand=True)
        qs.pack(side="right", fill="y")
        self.queue_tree.bind("<<TreeviewSelect>>", self._on_queue_select)

        # Tag colors for queue rows
        self.queue_tree.tag_configure("ok", foreground=C["green"])
        self.queue_tree.tag_configure("err", foreground=C["red"])
        self.queue_tree.tag_configure("running", foreground=C["yellow"])

    # ── Pore toolbar ─────────────────────────────────────────────────
    def _build_pore_toolbar(self, parent):
        toolbar = ttk.LabelFrame(
            parent, text="Pore Correction Tools  (active on Overlay tab)", padding=6
        )
        toolbar.pack(fill="x", pady=(0, 4))

        # Row 1 - tool selection
        row1 = ttk.Frame(toolbar)
        row1.pack(fill="x")
        ttk.Label(row1, text="Tool:", style="Accent.TLabel").pack(side="left")
        for label, val in (
            ("Pan / Zoom", "pan"),
            ("Mark Points", "points"),
            ("Brush", "brush"),
            ("Scan ROI", "scan_roi"),
        ):
            ttk.Radiobutton(row1, text=label, value=val, variable=self.var_tool,
                            command=self._on_tool_change).pack(side="left", padx=(8, 0))

        ttk.Separator(row1, orient="vertical").pack(side="left", fill="y",
                                                    padx=(12, 12))
        ttk.Label(row1, text="Brush size:").pack(side="left")
        ttk.Spinbox(row1, textvariable=self.var_brush_size, from_=2, to=300,
                    width=5).pack(side="left", padx=(3, 0))
        ttk.Label(row1, text="px  Roughness:").pack(side="left", padx=(6, 0))
        ttk.Spinbox(row1, textvariable=self.var_brush_rough, from_=0, to=100,
                    width=5).pack(side="left", padx=(3, 0))
        ttk.Label(row1, text="%").pack(side="left")

        # Row 2 - sensitivity + actions
        row2 = ttk.Frame(toolbar)
        row2.pack(fill="x", pady=(6, 0))

        ttk.Label(row2, text="ROI sensitivity:").pack(side="left")
        ttk.Scale(row2, from_=0.05, to=1.0, orient="horizontal",
                  variable=self.var_scan_sensitivity,
                  length=100).pack(side="left", padx=(4, 0))
        self.lbl_sensitivity = ttk.Label(row2, text="35 %", style="Dim.TLabel")
        self.lbl_sensitivity.pack(side="left", padx=(4, 12))
        self.var_scan_sensitivity.trace_add("write", self._update_sensitivity_label)

        ttk.Separator(row2, orient="vertical").pack(side="left", fill="y", padx=(0, 8))

        self.btn_sam2_points = ttk.Button(
            row2, text="Run SAM2 on Points", style="SAM2.TButton",
            command=self._run_sam2_points,
        )
        self.btn_sam2_points.pack(side="left")
        ttk.Button(row2, text="Clear Points",
                   command=self._edit_clear_points).pack(side="left", padx=(6, 0))
        ttk.Button(row2, text="Show Near-Misses", style="Warn.TButton",
                   command=self._show_near_misses).pack(side="left", padx=(6, 0))
        ttk.Button(row2, text="Undo",
                   command=self._edit_undo).pack(side="left", padx=(6, 0))
        ttk.Button(row2, text="Reset Mask",
                   command=self._edit_reset_mask).pack(side="left", padx=(6, 0))
        self.btn_apply = ttk.Button(
            row2, text="Apply & Save", style="Success.TButton",
            command=self._apply_manual,
        )
        self.btn_apply.pack(side="left", padx=(12, 0))
        ttk.Label(row2, textvariable=self.var_edit_info,
                  foreground=C["yellow"]).pack(side="left", padx=(10, 0))

        # Row 3 - hints
        hints = (
            "Points: L-click = defect   R-click = background  |  "
            "Brush: L-drag = paint   R-drag = erase  |  "
            "Scan ROI: drag to draw box -> auto-scan  |  "
            "Near-Misses: orange overlay of marginal candidates  |  "
            "Middle-drag = pan   Wheel = zoom"
        )
        ttk.Label(toolbar, text=hints, style="Dim.TLabel",
                  wraplength=900).pack(anchor="w", pady=(4, 0))

    # ── Image viewer (tabs) ──────────────────────────────────────────
    def _build_viewer(self, parent):
        self.tabs = ttk.Notebook(parent)
        self.tabs.pack(fill="both", expand=True)

        self.canvas_original = ImageCanvas(self.tabs)
        self.canvas_candidates = ImageCanvas(self.tabs)
        self.canvas_boxes = ImageCanvas(self.tabs)
        self.canvas_mask = ImageCanvas(self.tabs)
        self.canvas_overlay = EditCanvas(self.tabs, self)

        self.tabs.add(self.canvas_original, text="Original")
        self.tabs.add(self.canvas_candidates, text="Candidate Mask")
        self.tabs.add(self.canvas_boxes, text="Candidate Boxes")
        self.tabs.add(self.canvas_mask, text="SAM2 Mask")
        self.tabs.add(self.canvas_overlay, text="Overlay")

        # Detections table (now includes circularity + perimeter)
        det_tab = ttk.Frame(self.tabs)
        self.tabs.add(det_tab, text="Detections")
        cols = ("id", "area_px", "area_um2", "circularity", "perimeter_px",
                "center_x", "center_y")
        hdrs = ("ID", "Area (px)", "Area (µm²)", "Circularity", "Perimeter (px)",
                "Centre X", "Centre Y")
        widths = (40, 85, 85, 90, 105, 80, 80)
        self.tree = ttk.Treeview(det_tab, columns=cols, show="headings")
        for c, hdr, w in zip(cols, hdrs, widths):
            self.tree.heading(c, text=hdr,
                              command=lambda cc=c: self._sort_tree(cc, False))
            self.tree.column(c, width=w, anchor="e")
        vs = ttk.Scrollbar(det_tab, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=vs.set)
        self.tree.pack(side="left", fill="both", expand=True)
        vs.pack(side="right", fill="y")

        # 20x Analysis tab
        tab_20x = ttk.Frame(self.tabs)
        self.tabs.add(tab_20x, text="20x Analysis")
        self._build_20x_tab(tab_20x)

    def _build_20x_tab(self, parent):
        """Circularity overlay canvas + distance measurement strip."""
        self.canvas_20x = AnalysisCanvas(parent, self)
        self.canvas_20x.pack(fill="both", expand=True)

        strip = ttk.LabelFrame(parent, text="20x Pore Analysis", padding=(8, 5))
        strip.pack(fill="x")

        # ── Row 1: color legend + circularity stats ──────────────────
        row1 = ttk.Frame(strip)
        row1.pack(fill="x", pady=(0, 3))

        ttk.Label(row1, text="Circularity scale:", style="Accent.TLabel").pack(side="left")
        for color, txt in (
            (C["green"],  "  1.0 (circle)"),
            (C["yellow"], "   0.5"),
            (C["red"],    "   0.0 (flat)"),
        ):
            ttk.Label(row1, text=txt, foreground=color,
                      font=(UI_FONT, 9)).pack(side="left")

        ttk.Separator(row1, orient="vertical").pack(side="left", fill="y", padx=(14, 14))
        ttk.Label(row1, textvariable=self.var_circ_stats,
                  style="Dim.TLabel").pack(side="left")

        # ── Row 2: distance measurement ──────────────────────────────
        ttk.Separator(strip, orient="horizontal").pack(fill="x", pady=(3, 5))
        row2 = ttk.Frame(strip)
        row2.pack(fill="x")

        ttk.Label(row2, text="Measure distance:", style="Accent.TLabel").pack(side="left")

        ttk.Label(row2, text="  A:").pack(side="left")
        ttk.Label(row2, textvariable=self.var_pore_a_label,
                  foreground=C["sky"],
                  font=(UI_FONT, 9, "bold")).pack(side="left", padx=(4, 0))

        ttk.Label(row2, text="   ->   B:").pack(side="left")
        ttk.Label(row2, textvariable=self.var_pore_b_label,
                  foreground=C["mauve"],
                  font=(UI_FONT, 9, "bold")).pack(side="left", padx=(4, 0))

        ttk.Label(row2, text="   Distance:").pack(side="left")
        ttk.Label(row2, textvariable=self.var_dist_px,
                  foreground=C["peach"],
                  font=(UI_FONT, 10, "bold")).pack(side="left", padx=(4, 0))
        ttk.Label(row2, text="px",
                  style="Dim.TLabel").pack(side="left", padx=(2, 0))
        ttk.Label(row2, textvariable=self.var_dist_um,
                  foreground=C["peach"],
                  font=(UI_FONT, 10, "bold")).pack(side="left", padx=(8, 0))

        ttk.Button(row2, text="Clear Selection",
                   command=self._clear_20x_selection).pack(side="right")
        ttk.Label(row2, text="<- click two pore centres on the map above",
                  style="Dim.TLabel").pack(side="right", padx=(0, 10))

    def _build_status_bar(self, parent):
        bar = ttk.Frame(parent)
        bar.pack(fill="x", pady=(2, 0))
        ttk.Label(
            bar,
            text="Wheel = zoom  |  Drag = pan  |  Double-click = fit  |  "
                 "Click queued image to view result",
            style="Dim.TLabel",
        ).pack(anchor="w")

    # ── Widget helpers ────────────────────────────────────────────────
    def _path_row(self, parent, label, var, browse_cmd) -> ttk.Frame:
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=2)
        ttk.Label(row, text=label, width=11).pack(side="left")
        ttk.Entry(row, textvariable=var).pack(side="left", fill="x", expand=True)
        ttk.Button(row, text="...", width=3, command=browse_cmd).pack(
            side="left", padx=(3, 0)
        )
        return row

    def _param_row(self, parent, label, var, lo, hi, is_float=False):
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=2)
        ttk.Label(row, text=label, width=18).pack(side="left")
        ttk.Spinbox(
            row, textvariable=var, from_=lo, to=hi, width=12,
            increment=0.01 if is_float else 1,
        ).pack(side="left")

    def _update_sensitivity_label(self, *_):
        v = self.var_scan_sensitivity.get()
        self.lbl_sensitivity.configure(text=f"{int(v * 100)} %")

    # ------------------------------------------------------------------
    # Mode / queue
    # ------------------------------------------------------------------
    def _on_mode_change(self):
        if self.var_mode.get() == "batch":
            self.single_frame.pack_forget()
            self.batch_frame.pack(fill="x", before=self._checkpoint_row)
        else:
            self.batch_frame.pack_forget()
            self.single_frame.pack(fill="x", before=self._checkpoint_row)
        self._update_run_button()

    def _update_run_button(self):
        if self.var_mode.get() == "batch":
            n = len(self.queue_tree.get_children())
            self.btn_run.configure(
                text=f"Run Batch ({n} image{'s' if n != 1 else ''})"
            )
        else:
            self.btn_run.configure(text="Run Full Pipeline")

    def _queue_paths(self) -> list[str]:
        return [
            self.queue_tree.item(item, "tags")[0]
            for item in self.queue_tree.get_children()
            if self.queue_tree.item(item, "tags")
        ]

    def _add_paths_to_queue(self, paths):
        existing = set(self._queue_paths())
        added = 0
        for p in paths:
            p = str(Path(p))
            if p in existing:
                continue
            mark = "custom" if p in self._per_image_params else ""
            self.queue_tree.insert(
                "", "end", text=Path(p).name,
                values=("pending", mark), tags=(p,),
            )
            existing.add(p)
            added += 1
        if added:
            self._log(f"Added {added} image(s) ({len(self.queue_tree.get_children())} total)")
        self._update_run_button()

    def _add_images(self):
        paths = filedialog.askopenfilenames(
            title="Select images",
            filetypes=IMAGE_FILETYPES,
        )
        if paths:
            self._add_paths_to_queue(paths)

    def _add_folder(self):
        d = filedialog.askdirectory(title="Add all images from folder")
        if not d:
            return
        paths = sorted(p for p in Path(d).iterdir()
                       if p.suffix.lower() in IMAGE_EXTENSIONS)
        if not paths:
            messagebox.showinfo(APP_TITLE, "No image files found in that folder.")
            return
        self._add_paths_to_queue(paths)

    def _remove_selected(self):
        for item in self.queue_tree.selection():
            self.queue_tree.delete(item)
        self._update_run_button()

    def _clear_queue(self):
        self.queue_tree.delete(*self.queue_tree.get_children())
        self._update_run_button()

    def _queue_item_for_path(self, path):
        for item in self.queue_tree.get_children():
            tags = self.queue_tree.item(item, "tags")
            if tags and tags[0] == path:
                return item
        return None

    def _set_queue_status(self, path, status):
        item = self._queue_item_for_path(path)
        if item:
            mark = "custom" if path in self._per_image_params else ""
            tag = "ok" if status.startswith("Done") else ("err" if "error" in status.lower() else "running")
            self.queue_tree.item(item, values=(status, mark), tags=(path, tag))

    def _refresh_params_marker(self, path):
        item = self._queue_item_for_path(path)
        if item:
            status = self.queue_tree.item(item, "values")[0]
            mark = "custom" if path in self._per_image_params else ""
            self.queue_tree.item(item, values=(status, mark))

    def _selected_queue_path(self) -> str | None:
        sel = self.queue_tree.selection()
        if not sel:
            return None
        tags = self.queue_tree.item(sel[0], "tags")
        return tags[0] if tags else None

    def _on_queue_select(self, _event):
        path = self._selected_queue_path()
        if path is None:
            return
        override = self._per_image_params.get(path)
        if override:
            self._apply_override_to_panel(override)
            self._log(f"Loaded custom params for {Path(path).name}")
        res = self._results_by_path.get(path)
        if res is not None and restore_arrays(res):
            self._show_result(res, switch_tab=False, from_user=True)
            self._release_inactive_results(path)

    def _release_inactive_results(self, shown_path: str):
        """Free the full-size arrays of results that are neither displayed nor
        being edited (they are reloaded from disk when reopened)."""
        for path, res in self._results_by_path.items():
            if path != shown_path and res is not self._edit_result:
                release_arrays(res)

    # ------------------------------------------------------------------
    # Per-image custom params
    # ------------------------------------------------------------------
    def _collect_override_from_panel(self) -> dict:
        ms = self.var_max_side.get()
        return {
            "min_area": self.var_min_area.get(),
            "max_area": self.var_max_area.get(),
            "bg_kernel_size": self.var_bg_kernel.get(),
            "padding": self.var_padding.get(),
            "min_dark_strength": self.var_dark_strength.get(),
            "um_per_pixel": float(self.var_um_per_px.get()),
            "max_side": 0 if ms == "Off" else int(ms),
        }

    def _apply_override_to_panel(self, ov: dict):
        self._loading_override = True
        try:
            self.var_min_area.set(ov.get("min_area", self.var_min_area.get()))
            self.var_max_area.set(ov.get("max_area", self.var_max_area.get()))
            self.var_bg_kernel.set(ov.get("bg_kernel_size", self.var_bg_kernel.get()))
            self.var_padding.set(ov.get("padding", self.var_padding.get()))
            self.var_dark_strength.set(ov.get("min_dark_strength",
                                              self.var_dark_strength.get()))
            self.var_um_per_px.set(ov.get("um_per_pixel", self.var_um_per_px.get()))
            ms = ov.get("max_side")
            if ms is not None:
                self.var_max_side.set("Off" if ms == 0 else str(ms))
        finally:
            self._loading_override = False

    def _rerun_selected(self):
        if self._worker and self._worker.is_alive():
            return
        path = self._selected_queue_path()
        if path is None:
            messagebox.showinfo(APP_TITLE, "Select an image in the queue first.")
            return
        if not Path(path).exists():
            messagebox.showerror(APP_TITLE, f"Image no longer exists:\n{path}")
            return
        if not self._validate_common():
            return
        override = self._collect_override_from_panel()
        self._per_image_params[path] = override
        self._refresh_params_marker(path)
        self._log(f"Custom params for {Path(path).name}: {describe_override(override)}")
        self._save_settings()
        params = self._collect_params()
        self._set_busy(True)
        self._worker = threading.Thread(
            target=self._worker_run,
            args=(params, [path], True,
                  dict(self._per_image_params),
                  self._queue_paths(),
                  dict(self._results_by_path)),
            daemon=True,
        )
        self._worker.start()

    def _clear_override_selected(self):
        path = self._selected_queue_path()
        if path is None:
            messagebox.showinfo(APP_TITLE, "Select an image in the queue first.")
            return
        if path in self._per_image_params:
            del self._per_image_params[path]
            self._refresh_params_marker(path)
            self._log(f"Cleared custom params for {Path(path).name}")
        self._save_settings()

    # ------------------------------------------------------------------
    # Manual edit session
    # ------------------------------------------------------------------
    def edit_tool(self) -> str:
        return self.var_tool.get()

    def edit_points(self):
        return self._edit_pos, self._edit_neg

    def _edit_active(self) -> bool:
        return self._edit_result is not None and self._edit_mask is not None

    def _on_tool_change(self):
        tool = self.var_tool.get()
        if tool == "pan":
            return
        if not self._edit_active():
            messagebox.showinfo(
                APP_TITLE,
                "Run the pipeline (or Preview Candidates) first,\n"
                "then use the correction tools on the Overlay tab.",
            )
            self.var_tool.set("pan")
            return
        self.tabs.select(self.canvas_overlay)

    def _begin_edit_session(self, res: PipelineResult):
        self._edit_result = res
        h, w = res.image_rgb.shape[:2]
        self._edit_mask = (
            res.combined_mask.copy()
            if res.combined_mask is not None
            else np.zeros((h, w), dtype=np.uint8)
        )
        self._edit_pos, self._edit_neg = [], []
        self._edit_dirty = False
        self._undo_stack.clear()
        self.var_edit_info.set("")
        self.canvas_overlay.set_content(res.image_rgb, self._edit_mask)

    def _edit_mark_dirty(self):
        self._edit_dirty = True
        self.var_edit_info.set("edited - not saved  (Apply & Save)")

    def _push_undo(self):
        if self._edit_mask is None:
            return
        packed = np.packbits(self._edit_mask > 0)
        self._undo_stack.append((packed, self._edit_mask.shape))
        if len(self._undo_stack) > 16:
            self._undo_stack.pop(0)

    def _edit_undo(self):
        if not self._undo_stack:
            self._log("Nothing to undo.")
            return
        packed, shape = self._undo_stack.pop()
        restored = np.unpackbits(packed)[: shape[0] * shape[1]].reshape(shape)
        self._edit_mask[:] = restored.astype(np.uint8) * 255
        self._edit_mark_dirty()
        self.canvas_overlay._redraw()

    def edit_add_point(self, ix, iy, positive: bool):
        if not self._edit_active():
            return
        (self._edit_pos if positive else self._edit_neg).append((ix, iy))
        kind = "defect" if positive else "background"
        self._log(
            f"Point ({kind}) @ ({ix:.0f}, {iy:.0f})  "
            f"[{len(self._edit_pos)} pos / {len(self._edit_neg)} neg]"
        )
        self.canvas_overlay._redraw()

    def edit_stroke_begin(self):
        if not self._edit_active():
            return
        self._push_undo()

    def edit_stroke(self, x0, y0, x1, y1, erase: bool):
        if not self._edit_active():
            return
        radius = max(1, int(self.var_brush_size.get()) // 2)
        rough = max(0, min(100, int(self.var_brush_rough.get()))) / 100.0
        paint_stroke(self._edit_mask, x0, y0, x1, y1,
                     radius, rough, erase, self._edit_rng)
        self._edit_mark_dirty()
        self.canvas_overlay._redraw()

    def edit_scan_roi(self, roi: tuple):
        """Launch a worker that scans the selected ROI with boosted sensitivity."""
        if not self._edit_active():
            return
        if self._worker and self._worker.is_alive():
            self._log("A worker is already running - wait for it to finish.")
            return
        if not self._validate_common():
            return
        res = self._edit_result
        override = self._per_image_params.get(res.image_path)
        eff = apply_override(self._collect_params(), override)
        sensitivity = float(self.var_scan_sensitivity.get())
        self._set_busy(True)
        self._worker = threading.Thread(
            target=self._worker_scan_roi,
            args=(eff, res.image_rgb.copy(), roi, sensitivity),
            daemon=True,
        )
        self._worker.start()

    def _edit_clear_points(self):
        self._edit_pos, self._edit_neg = [], []
        self.canvas_overlay._redraw()
        self._log("Cleared all points.")

    def _edit_reset_mask(self):
        if not self._edit_active():
            return
        self._push_undo()
        src = self._edit_result.combined_mask
        self._edit_mask[:] = src if src is not None else 0
        self._edit_mark_dirty()
        self.canvas_overlay._redraw()
        self._log("Mask reset to last saved state.")

    def _show_near_misses(self):
        """Compute and overlay marginal candidates in yellow on the Overlay tab."""
        if not self._edit_active():
            messagebox.showinfo(APP_TITLE, "Run the pipeline first.")
            return
        if self._worker and self._worker.is_alive():
            return
        res = self._edit_result
        override = self._per_image_params.get(res.image_path)
        eff = apply_override(self._collect_params(), override)
        self._set_busy(True)
        self._worker = threading.Thread(
            target=self._worker_near_miss,
            args=(eff, res.image_rgb.copy()),
            daemon=True,
        )
        self._worker.start()

    def _run_sam2_points(self):
        if self._worker and self._worker.is_alive():
            return
        if not self._edit_active():
            messagebox.showinfo(APP_TITLE, "Load an image result first.")
            return
        if not self._edit_pos:
            messagebox.showinfo(
                APP_TITLE,
                "Mark at least one defect point (left-click with Mark Points) first."
            )
            return
        if not self._validate_common():
            return
        res = self._edit_result
        override = self._per_image_params.get(res.image_path)
        eff = apply_override(self._collect_params(), override)
        pos, neg = list(self._edit_pos), list(self._edit_neg)
        self._set_busy(True)
        self._worker = threading.Thread(
            target=self._worker_sam2_points,
            args=(eff, res.image_rgb.copy(), pos, neg),
            daemon=True,
        )
        self._worker.start()

    def _apply_manual(self):
        if self._worker and self._worker.is_alive():
            return
        if not self._edit_active():
            messagebox.showinfo(APP_TITLE, "Nothing to apply.")
            return
        if not self._edit_dirty:
            messagebox.showinfo(APP_TITLE, "No manual changes to apply.")
            return
        if self.var_save.get():
            try:
                import openpyxl  # noqa: F401
            except ImportError:
                messagebox.showerror(APP_TITLE, "openpyxl required:\n  pip install openpyxl")
                return
        res = self._edit_result
        override = self._per_image_params.get(res.image_path)
        eff = apply_override(self._collect_params(), override)
        note = res.params_note
        if "manual edit" not in note:
            note = (note + " + manual edit") if note else "manual edit"
        in_queue = res.image_path in self._queue_paths()
        self._set_busy(True)
        self._worker = threading.Thread(
            target=self._worker_apply_manual,
            args=(eff, res, self._edit_mask.copy(), note,
                  in_queue, self._queue_paths(), dict(self._results_by_path)),
            daemon=True,
        )
        self._worker.start()

    # ------------------------------------------------------------------
    # Device detection (startup, background)
    # ------------------------------------------------------------------
    def _detect_devices_bg(self):
        try:
            devices = detect_devices()
            self._msg_queue.put(("devices", devices))
        except Exception as e:
            self._msg_queue.put(("devices_error", str(e)))

    # ------------------------------------------------------------------
    # Browse handlers
    # ------------------------------------------------------------------
    def _browse_image(self):
        p = filedialog.askopenfilename(
            title="Select image",
            filetypes=IMAGE_FILETYPES,
        )
        if p:
            self.var_image.set(p)
            try:
                img = np.array(Image.open(p).convert("RGB"))
                self.canvas_original.set_image(img)
                self.tabs.select(self.canvas_original)
                self._log(f"Preview: {Path(p).name} ({img.shape[1]}×{img.shape[0]})")
            except Exception as e:
                self._log(f"Preview failed: {e}")

    def _browse_checkpoint(self):
        p = filedialog.askopenfilename(
            title="Select SAM2 checkpoint (.pt)",
            filetypes=[("PyTorch checkpoint", "*.pt *.PT"), ("All files", "*")],
        )
        if p:
            self.var_checkpoint.set(p)
            name = Path(p).name.lower()
            for key in MODEL_PRESETS:
                if key.replace("_", "") in name.replace("_", ""):
                    self.var_model.set(key)
                    break

    def _browse_output(self):
        p = filedialog.askdirectory(title="Select output directory")
        if p:
            self.var_output.set(p)

    # ------------------------------------------------------------------
    # Run
    # ------------------------------------------------------------------
    def _collect_params(self) -> PipelineParams:
        ms = self.var_max_side.get()
        return PipelineParams(
            min_area=self.var_min_area.get(),
            max_area=self.var_max_area.get(),
            bg_kernel_size=self.var_bg_kernel.get(),
            padding=self.var_padding.get(),
            min_dark_strength=self.var_dark_strength.get(),
            um_per_pixel=float(self.var_um_per_px.get()),
            model_key=self.var_model.get(),
            checkpoint_path=self.var_checkpoint.get().strip(),
            output_dir=self.var_output.get().strip(),
            save_outputs=self.var_save.get(),
            device_choice=self.var_device.get(),
            cpu_threads=self.var_cpu_threads.get(),
            max_side=0 if ms == "Off" else int(ms),
        )

    def _get_run_image_list(self) -> list[str]:
        if self.var_mode.get() == "batch":
            return self._queue_paths()
        p = self.var_image.get().strip()
        return [p] if p else []

    def _validate_common(self) -> bool:
        cp = self.var_checkpoint.get().strip()
        if not cp or not Path(cp).exists():
            messagebox.showerror(APP_TITLE, "Select a valid SAM2 checkpoint (.pt).")
            return False
        if self.var_save.get():
            if self.var_mode.get() == "batch" and not self.var_output.get().strip():
                messagebox.showerror(APP_TITLE, "Batch mode requires an Output dir.")
                return False
            try:
                import openpyxl  # noqa: F401
            except ImportError:
                messagebox.showerror(
                    APP_TITLE, "openpyxl required for xlsx output:\n  pip install openpyxl"
                )
                return False
        return True

    def _validate(self, need_checkpoint=True) -> bool:
        images = self._get_run_image_list()
        if not images:
            messagebox.showerror(
                APP_TITLE,
                "Add at least one image to the queue."
                if self.var_mode.get() == "batch"
                else "Please select an input image.",
            )
            return False
        missing = [p for p in images if not Path(p).exists()]
        if missing:
            messagebox.showerror(
                APP_TITLE,
                "Missing files:\n" + "\n".join(Path(m).name for m in missing[:5]),
            )
            return False
        if need_checkpoint and not self._validate_common():
            return False
        return True

    def _run(self):
        if self._worker and self._worker.is_alive():
            return
        if not self._validate():
            return
        self._save_settings()
        params = self._collect_params()
        images = self._get_run_image_list()
        is_batch = self.var_mode.get() == "batch"
        for p in images:
            self._set_queue_status(p, "pending")
        self._set_busy(True)
        self._worker = threading.Thread(
            target=self._worker_run,
            args=(params, images, is_batch,
                  dict(self._per_image_params),
                  self._queue_paths() if is_batch else list(images),
                  dict(self._results_by_path)),
            daemon=True,
        )
        self._worker.start()

    def _run_preview(self):
        if self._worker and self._worker.is_alive():
            return
        if self.var_mode.get() == "batch":
            sel = self.queue_tree.selection()
            items = sel or self.queue_tree.get_children()[:1]
            if not items:
                messagebox.showinfo(APP_TITLE, "Add an image to the queue first.")
                return
            image_path = self.queue_tree.item(items[0], "tags")[0]
        else:
            image_path = self.var_image.get().strip()
            if not image_path or not Path(image_path).exists():
                messagebox.showerror(APP_TITLE, "Please select a valid input image.")
                return
        self._save_settings()
        params = self._collect_params()
        self._set_busy(True)
        self._worker = threading.Thread(
            target=self._worker_preview, args=(params, image_path), daemon=True
        )
        self._worker.start()

    # ------------------------------------------------------------------
    # Workers
    # ------------------------------------------------------------------
    def _get_or_load_engine(self, params: PipelineParams) -> Sam2Engine:
        key = (params.checkpoint_path, params.model_key,
               params.device_choice, params.cpu_threads)
        if (self._engine is not None and self._engine_key == key
                and self._engine.predictor is not None):
            self._log_ts("Reusing cached SAM2 model.")
            return self._engine
        engine = Sam2Engine(params, self._log_ts)
        self._progress_ts(0, "Loading SAM2 model...")
        engine.load()
        self._engine, self._engine_key = engine, key
        return engine

    def _worker_run(self, params, images, is_batch, overrides,
                    queue_order, prior_results):
        try:
            engine = self._get_or_load_engine(params)
            n = len(images)
            new_results: dict[str, PipelineResult] = {}

            for idx, image_path in enumerate(images):
                prefix = f"[{idx + 1}/{n}] " if n > 1 else ""

                def prog(pct, text, _i=idx, _p=prefix):
                    self._progress_ts(
                        ((_i + pct / 100.0) / n) * 100.0, _p + text
                    )

                self._msg_queue.put(("queue_status", (image_path, "processing...")))
                override = overrides.get(image_path)
                eff = apply_override(params, override)
                note = describe_override(override)
                if note:
                    self._log_ts(f"{Path(image_path).name}: {note}")
                try:
                    res = process_image(image_path, eff, engine,
                                        self._log_ts, prog, params_note=note)
                    new_results[image_path] = res
                    self._msg_queue.put(("image_done", (image_path, res)))
                except Exception as e:
                    tb = traceback.format_exc()
                    self._log_ts(f"ERROR on {Path(image_path).name}:\n{tb}")
                    err = PipelineResult(
                        image_path=image_path,
                        image_name=Path(image_path).name,
                        params_note=note,
                        error=str(e),
                    )
                    new_results[image_path] = err
                    self._msg_queue.put(("queue_status", (image_path, "error")))

            xlsx_path = None
            if is_batch and params.save_outputs and params.output_dir:
                merged = {**prior_results, **new_results}
                ordered = [merged[p] for p in queue_order if p in merged]
                if ordered:
                    self._progress_ts(100, "Writing batch_results.xlsx...")
                    xlsx_path = write_batch_xlsx(
                        params.output_dir, ordered, params, self._log_ts
                    )

            self._msg_queue.put(
                ("run_done", (list(new_results.values()), xlsx_path, is_batch))
            )
        except Exception:
            self._msg_queue.put(("error", traceback.format_exc()))

    def _worker_preview(self, params, image_path):
        try:
            self._progress_ts(5, "Loading image...")
            image_rgb = np.array(Image.open(image_path).convert("RGB"))
            h, w = image_rgb.shape[:2]
            scale = 1.0
            proc_rgb = image_rgb
            if params.max_side > 0 and max(h, w) > params.max_side:
                scale = params.max_side / max(h, w)
                proc_rgb = cv2.resize(
                    image_rgb,
                    (int(round(w * scale)), int(round(h * scale))),
                    interpolation=cv2.INTER_AREA,
                )
                self._log_ts(f"Preview scale {scale:.3f}")

            self._progress_ts(30, "Running OpenCV candidate detection...")
            boxes, mask, _ = detect_candidates_scaled(proc_rgb, params, scale)

            if scale != 1.0:
                mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
                boxes = boxes / scale if len(boxes) else boxes

            preview = image_rgb.copy()
            for box in boxes:
                x1, y1, x2, y2 = box.astype(int)
                cv2.rectangle(preview, (x1, y1), (x2, y2), (0, 255, 0), 2)

            res = PipelineResult(
                image_path=str(image_path), image_name=Path(image_path).name,
                image_rgb=image_rgb, candidate_mask=mask,
                boxes=boxes, boxes_preview=preview, proc_scale=scale,
            )
            res.image_h, res.image_w = h, w
            self._log_ts(f"Candidate boxes: {len(boxes)}")
            self._progress_ts(100, "Preview done")
            self._msg_queue.put(("preview", res))
        except Exception:
            self._msg_queue.put(("error", traceback.format_exc()))

    def _worker_sam2_points(self, params, image_rgb, pos, neg):
        try:
            engine = self._get_or_load_engine(params)
            h, w = image_rgb.shape[:2]
            scale = 1.0
            proc_rgb = image_rgb
            if params.max_side > 0 and max(h, w) > params.max_side:
                scale = params.max_side / max(h, w)
                proc_rgb = cv2.resize(
                    image_rgb,
                    (int(round(w * scale)), int(round(h * scale))),
                    interpolation=cv2.INTER_AREA,
                )
            pos_s = [(x * scale, y * scale) for x, y in pos]
            neg_s = [(x * scale, y * scale) for x, y in neg]
            self._progress_ts(5, "Encoding image for point prompts...")
            merged, scores = engine.predict_points(proc_rgb, pos_s, neg_s,
                                                   self._progress_ts)
            if scale != 1.0:
                merged = cv2.resize(merged, (w, h), interpolation=cv2.INTER_NEAREST)
            mean_score = float(np.mean(scores)) if scores else 0.0
            self._progress_ts(100, "Points done")
            self._msg_queue.put(("points_done", (merged, mean_score, len(pos))))
        except Exception:
            self._msg_queue.put(("error", traceback.format_exc()))

    def _worker_scan_roi(self, params, image_rgb, roi, sensitivity):
        try:
            h, w = image_rgb.shape[:2]
            scale = 1.0
            proc_rgb = image_rgb
            if params.max_side > 0 and max(h, w) > params.max_side:
                scale = params.max_side / max(h, w)
                proc_rgb = cv2.resize(
                    image_rgb,
                    (int(round(w * scale)), int(round(h * scale))),
                    interpolation=cv2.INTER_AREA,
                )
            roi_scaled = tuple(c * scale for c in roi)
            self._progress_ts(10, "Scanning ROI for missed pores...")
            boxes = find_candidates_in_roi(
                proc_rgb, roi_scaled, params, scale,
                area_mult=sensitivity, dark_mult=sensitivity,
            )
            if len(boxes) == 0:
                self._log_ts("No candidates found in selected ROI.")
                self._progress_ts(100, "ROI scan: nothing found")
                self._msg_queue.put(
                    ("roi_scan_done", (np.zeros((h, w), dtype=np.uint8), 0.0, 0))
                )
                return
            self._log_ts(f"ROI scan: {len(boxes)} candidate(s) found")
            engine = self._get_or_load_engine(params)
            merged, scores = engine.predict_boxes(
                proc_rgb, boxes, self._progress_ts, 20, 90
            )
            if scale != 1.0:
                merged = cv2.resize(merged, (w, h), interpolation=cv2.INTER_NEAREST)
            mean_score = float(np.mean(scores)) if scores else 0.0
            self._progress_ts(100, "ROI scan done")
            self._msg_queue.put(("roi_scan_done", (merged, mean_score, len(boxes))))
        except Exception:
            self._msg_queue.put(("error", traceback.format_exc()))

    def _worker_near_miss(self, params, image_rgb):
        try:
            h, w = image_rgb.shape[:2]
            scale = 1.0
            if params.max_side > 0 and max(h, w) > params.max_side:
                scale = params.max_side / max(h, w)
            self._progress_ts(20, "Computing near-miss overlay...")
            nm_mask = compute_near_miss_mask(image_rgb, params, scale)
            self._progress_ts(100, "Near-miss overlay ready")
            self._msg_queue.put(("near_miss_done", nm_mask))
        except Exception:
            self._msg_queue.put(("error", traceback.format_exc()))

    def _worker_apply_manual(self, params, res, mask, note,
                             in_queue, queue_order, prior_results):
        try:
            res.combined_mask = mask
            res.params_note = note
            if res.device in ("", "n/a"):
                res.device = "manual"
            self._progress_ts(50, "Applying manual edits...")
            finalize_result(res, params, self._log_ts, self._progress_ts)
            xlsx_path = None
            if in_queue and params.save_outputs and params.output_dir:
                merged = {**prior_results, res.image_path: res}
                ordered = [merged[p] for p in queue_order if p in merged]
                if ordered:
                    self._progress_ts(95, "Updating batch_results.xlsx...")
                    xlsx_path = write_batch_xlsx(
                        params.output_dir, ordered, params, self._log_ts
                    )
            self._progress_ts(100, "Manual edits saved")
            self._msg_queue.put(("manual_applied", (res, xlsx_path)))
        except Exception:
            self._msg_queue.put(("error", traceback.format_exc()))

    # thread-safe
    def _log_ts(self, msg):
        self._msg_queue.put(("log", msg))

    def _progress_ts(self, pct, text):
        self._msg_queue.put(("progress", (pct, text)))

    # ------------------------------------------------------------------
    # Queue polling (UI thread)
    # ------------------------------------------------------------------
    def _poll_queue(self):
        try:
            while True:
                kind, payload = self._msg_queue.get_nowait()
                if kind == "log":
                    self._log(payload)
                elif kind == "progress":
                    pct, text = payload
                    self.progress["value"] = pct
                    self.var_status.set(text)
                elif kind == "devices":
                    self._apply_detected_devices(payload)
                elif kind == "devices_error":
                    self.var_device_info.set(
                        "Device detection failed (is torch installed?)."
                    )
                    self._log(f"Device detection error: {payload}")
                elif kind == "queue_status":
                    path, status = payload
                    self._set_queue_status(path, status)
                elif kind == "image_done":
                    path, res = payload
                    self._results_by_path[path] = res
                    self._set_queue_status(path, f"Done: {len(res.detections)} defects")
                    self._show_result(res)
                    self._release_inactive_results(path)
                elif kind == "points_done":
                    merged, mean_score, n_pos = payload
                    if self._edit_active():
                        self._push_undo()
                        np.bitwise_or(self._edit_mask, merged, out=self._edit_mask)
                        self._edit_pos = []
                        self._edit_mark_dirty()
                        self.canvas_overlay._redraw()
                        self._log(
                            f"SAM2 added masks for {n_pos} point(s) "
                            f"(score {mean_score:.4f}) -> Apply & Save when done."
                        )
                    self._set_busy(False)
                elif kind == "roi_scan_done":
                    merged, mean_score, n_boxes = payload
                    if self._edit_active() and n_boxes > 0:
                        self._push_undo()
                        np.bitwise_or(self._edit_mask, merged, out=self._edit_mask)
                        self._edit_mark_dirty()
                        self.canvas_overlay._redraw()
                        self._log(
                            f"ROI scan added {n_boxes} pore(s) "
                            f"(score {mean_score:.4f}) -> Apply & Save when done."
                        )
                    self._set_busy(False)
                elif kind == "near_miss_done":
                    nm_mask = payload
                    if self._edit_active():
                        self.canvas_overlay.near_miss_mask = nm_mask
                        self.canvas_overlay._redraw()
                        n = int(np.count_nonzero(nm_mask) > 0)
                        self._log(
                            "Near-miss overlay shown in yellow. "
                            "These regions passed a more sensitive scan - "
                            "use Brush or Scan ROI to include them."
                        )
                        self.tabs.select(self.canvas_overlay)
                    self._set_busy(False)
                elif kind == "manual_applied":
                    res, xlsx_path = payload
                    self._results_by_path[res.image_path] = res
                    self._set_queue_status(res.image_path,
                                           f"Done: {len(res.detections)} defects (edited)")
                    self._edit_dirty = False
                    self.var_edit_info.set("saved")
                    self._show_result(res, switch_tab=False)
                    self._begin_edit_session(res)
                    self.var_edit_info.set("saved")
                    if xlsx_path:
                        self._log(f"batch_results.xlsx updated -> {xlsx_path}")
                    self._set_busy(False)
                elif kind == "preview":
                    self._show_preview(payload)
                    self._set_busy(False)
                elif kind == "run_done":
                    self._on_run_done(*payload)
                    self._set_busy(False)
                elif kind == "error":
                    self._log("ERROR:\n" + payload)
                    self.var_status.set("Error - see log")
                    self._set_busy(False)
                    messagebox.showerror(
                        APP_TITLE,
                        "Run failed - see log for details.\n\n"
                        + payload.strip().splitlines()[-1],
                    )
        except queue.Empty:
            pass
        self.after(100, self._poll_queue)

    def _apply_detected_devices(self, devices: dict):
        keys = [k for k in DEVICE_PRIORITY if k in devices]
        self.device_combo["values"] = ["auto"] + keys
        if self.var_device.get() not in ("auto", *keys):
            self.var_device.set("auto")
        info = "Available: " + ", ".join(devices[k] for k in keys)
        if all(k not in devices for k in ("cuda", "mps", "xpu", "directml")):
            info += "\nCPU-only - try 'tiny' model + max size <= 1536."
        self.var_device_info.set(info)
        self._log(info.replace("\n", " "))

    def _on_run_done(self, results, xlsx_path, is_batch):
        ok = [r for r in results if not r.error]
        failed = [r for r in results if r.error]
        if is_batch:
            lines = [
                f"Batch done: {len(ok)} OK, {len(failed)} failed",
                f"Total defects: {sum(len(r.detections) for r in ok)}",
            ]
            if ok:
                mean_od = float(np.mean([r.optical_density for r in ok]))
                lines.append(f"Mean optical density: {mean_od:.6f}")
            if xlsx_path:
                lines.append(f"Report: {Path(xlsx_path).name}")
            self.var_summary.set("\n".join(lines))
            self.var_status.set("Batch complete")
            if xlsx_path:
                self._log(f"Batch results -> {xlsx_path}")
        else:
            self.var_status.set("Done")

    # ------------------------------------------------------------------
    # Displaying results
    # ------------------------------------------------------------------
    def _show_preview(self, res: PipelineResult):
        self.canvas_original.set_image(res.image_rgb)
        self.canvas_candidates.set_image(res.candidate_mask)
        self.canvas_boxes.set_image(res.boxes_preview)
        if not self._edit_dirty:
            self._begin_edit_session(res)
        self.tabs.select(self.canvas_boxes)
        self.var_summary.set(
            f"Preview: {res.image_name}\nCandidate boxes: {len(res.boxes)}"
        )

    def _show_result(self, res: PipelineResult,
                     switch_tab=True, from_user=False):
        same = (self._edit_result is not None
                and self._edit_result.image_path == res.image_path)
        if same or not self._edit_dirty:
            self._begin_edit_session(res)
        elif from_user:
            if messagebox.askyesno(
                APP_TITLE,
                f"You have unsaved edits on "
                f"{Path(self._edit_result.image_path).name}.\n\n"
                f"Discard and open {res.image_name}?",
            ):
                self._begin_edit_session(res)
            else:
                return

        self.canvas_original.set_image(res.image_rgb)
        self.canvas_candidates.set_image(res.candidate_mask)
        self.canvas_boxes.set_image(res.boxes_preview)
        self.canvas_mask.set_image(res.combined_mask)

        if switch_tab:
            self.tabs.select(self.canvas_overlay)

        self.tree.delete(*self.tree.get_children())
        for d in res.detections:
            self.tree.insert("", "end", values=(
                d["id"], d["area_px"],
                f"{d.get('area_um2', 0):.2f}" if "area_um2" in d else "-",
                f"{d.get('circularity', 0):.4f}",
                f"{d.get('perimeter_px', 0):.1f}",
                f"{d['center_x_px']:.1f}", f"{d['center_y_px']:.1f}",
            ))

        # 20x Analysis tab
        if res.circularity_overlay is not None and res.detections:
            self.canvas_20x.set_analysis(res.circularity_overlay, res.detections)
            self._clear_20x_selection()
            stats = circularity_stats(res.detections)
            self.var_circ_stats.set(
                f"Mean: {stats['mean']:.3f}   "
                f"Most circular: #{stats['max_id']} ({stats['max']:.3f})   "
                f"Least circular: #{stats['min_id']} ({stats['min']:.3f})"
            )
        elif not res.detections:
            self.var_circ_stats.set("No pores detected")

        um = float(self.var_um_per_px.get())
        lines = [
            f"Image: {res.image_name}",
            f"Defect count: {len(res.detections)}",
            f"Sum defect area: {res.sum_area_px} px"
            + (f"  ({res.sum_area_px * um * um:.1f} µm²)" if um > 0 else ""),
            f"Optical density: {res.optical_density:.6f}  ({res.density_pct:.4f} %)",
            f"Mean SAM2 score: {res.mean_sam2_score:.4f}",
            f"Device: {res.device}",
        ]
        if res.detections:
            stats = circularity_stats(res.detections)
            lines.append(
                f"Mean circularity: {stats['mean']:.3f}  "
                f"(best #{stats['max_id']}: {stats['max']:.3f}  "
                f"worst #{stats['min_id']}: {stats['min']:.3f})"
            )
        if res.proc_scale != 1.0:
            lines.append(f"Processed at scale: {res.proc_scale:.3f}")
        if res.saved_files:
            lines.append(f"Saved {len(res.saved_files)} files")
        self.var_summary.set("\n".join(lines))

    # ------------------------------------------------------------------
    # 20x Analysis callbacks
    # ------------------------------------------------------------------
    def on_pore_selected(self, selected: list):
        """Called by AnalysisCanvas when 0, 1, or 2 pores are clicked."""
        if not selected:
            self.var_pore_a_label.set("-")
            self.var_pore_b_label.set("-")
            self.var_dist_px.set("-")
            self.var_dist_um.set("")
            return
        p1 = selected[0]
        circ1 = p1.get("circularity", 0.0)
        self.var_pore_a_label.set(f"#{p1['id']}  circ={circ1:.3f}")
        if len(selected) < 2:
            self.var_pore_b_label.set("-")
            self.var_dist_px.set("-")
            self.var_dist_um.set("")
            return
        p2 = selected[1]
        circ2 = p2.get("circularity", 0.0)
        self.var_pore_b_label.set(f"#{p2['id']}  circ={circ2:.3f}")
        dist_px = center_to_center_px(p1, p2)
        self.var_dist_px.set(f"{dist_px:.1f}")
        um = float(self.var_um_per_px.get())
        if um > 0:
            self.var_dist_um.set(f"({dist_px * um:.2f} µm)")
        else:
            self.var_dist_um.set("(calibrate µm/px for µm)")

    def get_distance_text(self, p1: dict, p2: dict) -> str:
        """Distance label drawn on the canvas line."""
        dist_px = center_to_center_px(p1, p2)
        um = float(self.var_um_per_px.get())
        if um > 0:
            return f"{dist_px:.1f} px  /  {dist_px * um:.2f} µm"
        return f"{dist_px:.1f} px"

    def _clear_20x_selection(self):
        self.canvas_20x.clear_selection()
        self.var_pore_a_label.set("-")
        self.var_pore_b_label.set("-")
        self.var_dist_px.set("-")
        self.var_dist_um.set("")

    def _sort_tree(self, col, reverse):
        def key(item):
            v = self.tree.set(item, col)
            try:
                return float(v)
            except ValueError:
                return 0.0

        items = sorted(self.tree.get_children(""), key=key, reverse=reverse)
        for i, item in enumerate(items):
            self.tree.move(item, "", i)
        self.tree.heading(col, command=lambda: self._sort_tree(col, not reverse))

    # ------------------------------------------------------------------
    # Misc
    # ------------------------------------------------------------------
    def _set_busy(self, busy: bool):
        state = "disabled" if busy else "normal"
        for btn in (self.btn_run, self.btn_preview,
                    self.btn_sam2_points, self.btn_apply):
            btn.configure(state=state)
        if busy:
            self.progress["value"] = 0
        else:
            self._update_run_button()

    def _log(self, msg: str):
        self.log_text.configure(state="normal")
        self.log_text.insert("end", msg + "\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _save_settings(self):
        data = {
            "mode": self.var_mode.get(),
            "image": self.var_image.get(),
            "queue": self._queue_paths(),
            "checkpoint": self.var_checkpoint.get(),
            "output": self.var_output.get(),
            "model": self.var_model.get(),
            "min_area": self.var_min_area.get(),
            "max_area": self.var_max_area.get(),
            "bg_kernel": self.var_bg_kernel.get(),
            "padding": self.var_padding.get(),
            "dark_strength": self.var_dark_strength.get(),
            "um_per_px": float(self.var_um_per_px.get()),
            "save": self.var_save.get(),
            "device": self.var_device.get(),
            "cpu_threads": self.var_cpu_threads.get(),
            "max_side": self.var_max_side.get(),
            "brush_size": self.var_brush_size.get(),
            "brush_rough": self.var_brush_rough.get(),
            "scan_sensitivity": float(self.var_scan_sensitivity.get()),
            "per_image_params": self._per_image_params,
        }
        try:
            SETTINGS_FILE.write_text(json.dumps(data, indent=2))
        except OSError:
            pass

    def _load_settings(self):
        if not SETTINGS_FILE.exists():
            return
        try:
            data = json.loads(SETTINGS_FILE.read_text())
        except (OSError, json.JSONDecodeError):
            return
        self.var_mode.set(data.get("mode", "single"))
        self.var_image.set(data.get("image", ""))
        stored = data.get("per_image_params", {})
        if isinstance(stored, dict):
            self._per_image_params = {
                str(k): v for k, v in stored.items() if isinstance(v, dict)
            }
        for p in data.get("queue", []):
            if Path(p).exists():
                self._add_paths_to_queue([p])
        self.var_checkpoint.set(data.get("checkpoint", ""))
        self.var_output.set(data.get("output", ""))
        self.var_model.set(data.get("model", "tiny"))
        self.var_min_area.set(data.get("min_area", 30))
        self.var_max_area.set(data.get("max_area", 999_999))
        self.var_bg_kernel.set(data.get("bg_kernel", 151))
        self.var_padding.set(data.get("padding", 15))
        self.var_dark_strength.set(data.get("dark_strength", 10))
        self.var_um_per_px.set(data.get("um_per_px", 0.0))
        self.var_save.set(data.get("save", True))
        self.var_device.set(data.get("device", "auto"))
        self.var_cpu_threads.set(data.get("cpu_threads", 0))
        ms = str(data.get("max_side", "Off"))
        self.var_max_side.set(ms if ms in DOWNSCALE_CHOICES else "Off")
        self.var_brush_size.set(data.get("brush_size", 15))
        self.var_brush_rough.set(data.get("brush_rough", 0))
        self.var_scan_sensitivity.set(data.get("scan_sensitivity", 0.35))

    def _on_close(self):
        self._save_settings()
        self.destroy()
