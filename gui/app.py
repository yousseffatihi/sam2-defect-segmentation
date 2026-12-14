"""Main application window."""
from __future__ import annotations

import dataclasses
import gc
import json
import bisect
import queue
import threading
import traceback
from pathlib import Path

import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

import cv2
import numpy as np
from PIL import Image

from core.constants import (
    APP_TITLE, AUTOSAVE_CHOICES, DEFAULT_AUTOSAVE_MIN, DEVICE_PRIORITY,
    DOWNSCALE_CHOICES, IMAGE_EXTENSIONS, MODEL_PRESETS, RECOVERY_FILE,
    SETTINGS_FILE,
)
from core.device import detect_devices
from core.io import write_batch_xlsx
from core.metadata import default_fields, labeled
from core.models import PipelineParams, PipelineResult, apply_override, describe_override
from core.opencv_stage import (
    compute_near_miss_mask, detect_candidates_scaled, find_candidates_in_roi,
)
from core.pipeline import (
    finalize_result, process_image, release_arrays,
)
from core.sam2_engine import Sam2Engine
from core.samples import auto_sample, group_by_sample, natural_key

from gui.analysis_canvas import AnalysisCanvas
from gui.brush import paint_stroke
from gui.canvas import EditCanvas, ImageCanvas
from gui.layout import CollapsibleSection, ScrollableFrame, Tooltip
from gui.metadata_panel import MetadataPanel
from gui.morphology_tab import MorphologyTab
from gui.project_actions import ProjectMixin
from gui.theme import C, MONO_FONT, UI_FONT, setup_theme
from gui.toolbox import TOOL_HINTS, TOOL_SHORTCUTS, OptionsBar, Toolbox

from core.analysis import center_to_center_px, circularity_stats

# Tk file dialogs on Linux match patterns case-sensitively, so list both cases.
IMAGE_FILETYPES = [
    ("Images", " ".join(
        f"*{e}" for ext in sorted(IMAGE_EXTENSIONS) for e in (ext, ext.upper())
    )),
    ("All files", "*"),
]


BRUSH_MIN, BRUSH_MAX = 2, 1000      # px; OpenCV caps line thickness at 32767

# Widgets that consume plain-letter keys themselves (no tool shortcuts there).
_TEXT_INPUT_CLASSES = {"TEntry", "Entry", "TSpinbox", "Spinbox", "Text",
                       "TCombobox"}


class App(ProjectMixin, tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(APP_TITLE)
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        self.geometry(f"{min(1480, int(sw * 0.92))}x{min(940, int(sh * 0.88))}")
        self.minsize(900, 560)

        setup_theme(self)

        self._msg_queue: queue.Queue = queue.Queue()
        self._worker: threading.Thread | None = None
        self._results_by_path: dict[str, PipelineResult] = {}
        self._per_image_params: dict[str, dict] = {}
        self._engine: Sam2Engine | None = None
        self._engine_key: tuple | None = None
        self._loading_override = False

        # Images are grouped into samples (see core.samples); process
        # metadata belongs to a sample and is shared by all its images.
        self.meta_fields: list[dict] = default_fields()
        self.sample_meta: dict[str, dict] = {}       # sample -> {key: value}
        self.sample_override: dict[str, str] = {}   # path -> manual sample
        self._sample_iids: dict[str, str] = {}      # sample -> queue row

        # manual edit session
        self._edit_result: PipelineResult | None = None
        self._edit_mask: np.ndarray | None = None
        self._edit_pos: list = []
        self._edit_neg: list = []
        self._edit_dirty = False
        self._undo_stack: list = []
        self._edit_rng = np.random.default_rng(0)
        # Every edit session gets a new token.  Background jobs (SAM2 points,
        # ROI scan, near-misses, apply) carry the token of the session that
        # started them, and their result is dropped if the session changed -
        # so a result can never land on a different image.
        self._edit_token = 0
        self._syncing_selection = False

        self._init_project_state()
        self._build_vars()
        self._build_ui()
        self._suspend_dirty += 1
        try:
            self._load_settings()
            self._on_mode_change()
        finally:
            self._suspend_dirty -= 1
        self._watch_vars_for_changes()
        self._bind_shortcuts()
        self._update_title()
        self._schedule_autosave()
        self.after(100, self._poll_queue)
        self.after(400, self._check_recovery)

        # Tk objects (images, variables) may only be destroyed on this thread.
        # Python's cyclic GC can otherwise run inside a worker thread (SAM2,
        # morphology...) and finalise Tk garbage there, which crashes Tcl/Tk
        # (segfault, no traceback).  So automatic GC is off and the UI thread
        # collects on a timer instead.
        gc.disable()
        self._gc_ticks = 0
        self.after(1000, self._gc_tick)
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
        self.var_brush_size = tk.IntVar(value=15)          # see brush_size()
        self.var_brush_rough = tk.IntVar(value=0)
        self.var_scan_sensitivity = tk.DoubleVar(value=0.35)
        self.var_edit_info = tk.StringVar(value="")
        self.var_points_info = tk.StringVar(value="")
        self.var_hint = tk.StringVar(value=TOOL_HINTS["pan"])
        self.var_tool.trace_add(
            "write", lambda *_: self.var_hint.set(TOOL_HINTS[self.var_tool.get()]))

        # project / layout
        self.var_autosave_min = tk.IntVar(value=DEFAULT_AUTOSAVE_MIN)
        self.var_autosave_status = tk.StringVar(value="")
        self.var_det_title = tk.StringVar(value="DETECTIONS")

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------
    def _build_ui(self):
        self._build_menu()
        outer = ttk.Frame(self)
        outer.pack(fill="both", expand=True)
        self._build_status_bar(outer)

        # ── sidebar | work area (resizable) ───────────────────────────
        self.hpane = ttk.PanedWindow(outer, orient="horizontal")
        self.hpane.pack(fill="both", expand=True)

        self.sidebar = ttk.Frame(self.hpane, width=380)
        self._build_sidebar(self.sidebar)
        self.hpane.add(self.sidebar, weight=0)

        work = ttk.Frame(self.hpane)
        self.hpane.add(work, weight=1)

        # ── toolbox strip | options bar + viewer/panel ────────────────
        self.toolbox = Toolbox(work, self.var_tool, self._select_tool)
        self.toolbox.pack(side="left", fill="y")
        center = ttk.Frame(work)
        center.pack(side="left", fill="both", expand=True)

        self.options_bar = OptionsBar(center, self)
        self.options_bar.pack(fill="x")
        self.btn_sam2_points = self.options_bar.btn_sam2_points
        self.btn_apply = self.options_bar.btn_apply

        self.vpane = ttk.PanedWindow(center, orient="vertical")
        self.vpane.pack(fill="both", expand=True)
        viewer = ttk.Frame(self.vpane)
        self._build_viewer(viewer)
        self.vpane.add(viewer, weight=1)
        self.bottom_panel = ttk.Frame(self.vpane, style="Panel.TFrame", height=190)
        self._build_bottom_panel(self.bottom_panel)
        self.vpane.add(self.bottom_panel, weight=0)

        self._sidebar_width = 380 if self.winfo_screenwidth() >= 1400 else 330
        self._panel_height = 190
        self._sidebar_visible = True
        self._panel_visible = True
        self._panes_ready = False
        self.after(150, self._apply_pane_sizes)

    def _build_menu(self):
        opts = dict(bg=C["mantle"], fg=C["text"], activebackground=C["surface1"],
                    activeforeground=C["text"], tearoff=False, borderwidth=0,
                    selectcolor=C["blue"])
        bar = tk.Menu(self, **opts)

        fm = tk.Menu(bar, **opts)
        fm.add_command(label="New Project", accelerator="Ctrl+N",
                       command=self.new_project)
        fm.add_command(label="Open Project...", accelerator="Ctrl+O",
                       command=self.open_project)
        self.menu_recent = tk.Menu(fm, **opts)
        fm.add_cascade(label="Open Recent", menu=self.menu_recent)
        fm.add_separator()
        fm.add_command(label="Save Project", accelerator="Ctrl+S",
                       command=self.save_project)
        fm.add_command(label="Save Project As...", accelerator="Ctrl+Shift+S",
                       command=self.save_project_as)
        am = tk.Menu(fm, **opts)
        for minutes in AUTOSAVE_CHOICES:
            am.add_radiobutton(
                label="Off" if minutes == 0 else f"Every {minutes} min",
                value=minutes, variable=self.var_autosave_min,
                command=self._schedule_autosave,
            )
        fm.add_cascade(label="Auto-save", menu=am)
        fm.add_separator()
        fm.add_command(label="Export Results to Excel...",
                       command=self._export_results_xlsx)
        fm.add_separator()
        fm.add_command(label="Exit", command=self._on_close)
        bar.add_cascade(label="File", menu=fm)

        em = tk.Menu(bar, **opts)
        em.add_command(label="Undo Mask Edit", accelerator="Ctrl+Z",
                       command=self._edit_undo)
        em.add_command(label="Apply & Save Edits", accelerator="Ctrl+Enter",
                       command=self._apply_manual)
        em.add_separator()
        em.add_command(label="Clear Points", command=self._edit_clear_points)
        em.add_command(label="Reset Mask", command=self._edit_reset_mask)
        bar.add_cascade(label="Edit", menu=em)

        vm = tk.Menu(bar, **opts)
        vm.add_command(label="Toggle Sidebar", accelerator="Ctrl+B",
                       command=self._toggle_sidebar)
        vm.add_command(label="Toggle Log Panel", accelerator="Ctrl+J",
                       command=self._toggle_panel)
        vm.add_separator()
        vm.add_command(label="Expand All Sections",
                       command=lambda: self._set_all_sections(True))
        vm.add_command(label="Collapse All Sections",
                       command=lambda: self._set_all_sections(False))
        bar.add_cascade(label="View", menu=vm)

        self.configure(menu=bar)
        self._rebuild_recent_menu()

    # ── Sidebar ──────────────────────────────────────────────────────
    def _build_sidebar(self, parent):
        # Run controls stay pinned below the scrolling sections.
        act = ttk.Frame(parent, padding=(8, 6, 8, 8))
        act.pack(side="bottom", fill="x")
        self.btn_run = ttk.Button(act, text="Run Full Pipeline",
                                  style="Primary.TButton", command=self._run)
        self.btn_run.pack(fill="x")
        self.btn_preview = ttk.Button(act, text="Preview Candidates (OpenCV only)",
                                      command=self._run_preview)
        self.btn_preview.pack(fill="x", pady=(4, 4))
        self.progress = ttk.Progressbar(act, maximum=100)
        self.progress.pack(fill="x", pady=(0, 2))
        self._wrap_labels: list = []
        lbl = ttk.Label(act, textvariable=self.var_status, style="Dim.TLabel",
                        wraplength=355)
        lbl.pack(anchor="w")
        self._wrap_labels.append(lbl)
        ttk.Separator(parent).pack(side="bottom", fill="x")

        self.side_scroll = ScrollableFrame(parent)
        self.side_scroll.pack(fill="both", expand=True)
        body = self.side_scroll.body
        body.bind("<Configure>", self._on_sidebar_resize, add="+")
        self._sections: dict[str, CollapsibleSection] = {}

        def section(title, opened=True):
            sec = CollapsibleSection(body, title, opened,
                                     on_toggle=lambda *_: self._save_settings())
            sec.pack(fill="x", pady=(0, 1))
            self._sections[title] = sec
            return sec.body

        self._build_files_section(section("Files"))
        self._build_compute_section(section("Compute", opened=False))
        self._build_params_section(section("Detection Parameters"))
        self.metadata_panel = MetadataPanel(section("Sample Metadata"), self)
        self.metadata_panel.pack(fill="x")
        sum_body = section("Summary")
        lbl = ttk.Label(sum_body, textvariable=self.var_summary,
                        justify="left", wraplength=345)
        lbl.pack(anchor="w")
        self._wrap_labels.append(lbl)

    def _on_sidebar_resize(self, event):
        for lbl in self._wrap_labels:
            lbl.configure(wraplength=max(150, event.width - 30))

    def _build_files_section(self, parent):
        mrow = ttk.Frame(parent)
        mrow.pack(fill="x", pady=(0, 6))
        ttk.Radiobutton(mrow, text="Single image", value="single",
                        variable=self.var_mode,
                        command=self._on_mode_change).pack(side="left")
        ttk.Radiobutton(mrow, text="Batch (queue)", value="batch",
                        variable=self.var_mode,
                        command=self._on_mode_change).pack(side="left", padx=(14, 0))

        self.single_frame = ttk.Frame(parent)
        self.single_frame.pack(fill="x")
        self._path_row(self.single_frame, "Image", self.var_image, self._browse_image)

        self.batch_frame = ttk.Frame(parent)
        self._build_queue_controls(self.batch_frame)

        self._checkpoint_row = self._path_row(
            parent, "Checkpoint", self.var_checkpoint, self._browse_checkpoint
        )
        self._path_row(parent, "Output dir", self.var_output, self._browse_output)

        model_row = ttk.Frame(parent)
        model_row.pack(fill="x", pady=(4, 0))
        ttk.Label(model_row, text="Model", width=11).pack(side="left")
        ttk.Combobox(model_row, textvariable=self.var_model, state="readonly",
                     values=list(MODEL_PRESETS.keys()), width=14).pack(side="left")

    def _build_compute_section(self, parent):
        dev_row = ttk.Frame(parent)
        dev_row.pack(fill="x", pady=2)
        ttk.Label(dev_row, text="Device", width=18).pack(side="left")
        self.device_combo = ttk.Combobox(dev_row, textvariable=self.var_device,
                                         state="readonly", values=["auto"], width=13)
        self.device_combo.pack(side="left")

        thr_row = ttk.Frame(parent)
        thr_row.pack(fill="x", pady=2)
        ttk.Label(thr_row, text="CPU threads (0=auto)", width=18).pack(side="left")
        ttk.Spinbox(thr_row, textvariable=self.var_cpu_threads,
                    from_=0, to=128, width=13).pack(side="left")

        ds_row = ttk.Frame(parent)
        ds_row.pack(fill="x", pady=2)
        ttk.Label(ds_row, text="Max process size", width=18).pack(side="left")
        ttk.Combobox(ds_row, textvariable=self.var_max_side, state="readonly",
                     values=DOWNSCALE_CHOICES, width=13).pack(side="left")

        lbl = ttk.Label(parent, textvariable=self.var_device_info, style="Dim.TLabel",
                        wraplength=340, justify="left")
        lbl.pack(anchor="w", pady=(4, 0))
        self._wrap_labels.append(lbl)

    def _build_params_section(self, parent):
        self._param_row(parent, "Min area (px)", self.var_min_area, 1, 10_000)
        self._param_row(parent, "Max area (px)", self.var_max_area, 100, 10_000_000)
        self._param_row(parent, "BG kernel size", self.var_bg_kernel, 3, 501)
        self._param_row(parent, "Box padding (px)", self.var_padding, 0, 100)
        self._param_row(parent, "Min dark strength", self.var_dark_strength, 0, 255)
        self._param_row(parent, "µm/pixel (0=off)", self.var_um_per_px, 0, 100,
                        is_float=True)
        ttk.Checkbutton(parent, text="Save outputs to disk",
                        variable=self.var_save).pack(anchor="w", pady=(6, 0))

    # ── Bottom panel (Log / Detections) ──────────────────────────────
    def _build_bottom_panel(self, parent):
        head = tk.Frame(parent, bg=C["mantle"])
        head.pack(fill="x")
        body = ttk.Frame(parent)
        body.pack(fill="both", expand=True)

        # Log
        log_f = ttk.Frame(body)
        self.log_text = tk.Text(
            log_f, height=5, state="disabled",
            font=(MONO_FONT, 9),
            bg=C["mantle"], fg=C["text"],
            insertbackground=C["text"],
            selectbackground=C["blue"], selectforeground=C["crust"],
            relief="flat", borderwidth=0, padx=6, pady=4,
        )
        sb = ttk.Scrollbar(log_f, orient="vertical", command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.log_text.pack(side="left", fill="both", expand=True)

        # Detections table (circularity + perimeter)
        det_f = ttk.Frame(body)
        cols = ("id", "area_px", "area_um2", "circularity", "perimeter_px",
                "center_x", "center_y")
        hdrs = ("ID", "Area (px)", "Area (µm²)", "Circularity", "Perimeter (px)",
                "Centre X", "Centre Y")
        widths = (40, 85, 85, 90, 105, 80, 80)
        self.tree = ttk.Treeview(det_f, columns=cols, show="headings", height=4)
        for c, hdr, w in zip(cols, hdrs, widths):
            self.tree.heading(c, text=hdr,
                              command=lambda cc=c: self._sort_tree(cc, False))
            self.tree.column(c, width=w, anchor="e")
        vs = ttk.Scrollbar(det_f, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=vs.set)
        vs.pack(side="right", fill="y")
        self.tree.pack(side="left", fill="both", expand=True)

        self._panel_frames = {"log": log_f, "det": det_f}
        self._panel_tab_labels = {}
        for key, var in (("log", tk.StringVar(value="LOG")),
                         ("det", self.var_det_title)):
            lbl = tk.Label(head, textvariable=var, bg=C["mantle"], fg=C["subtext0"],
                           font=(UI_FONT, 8, "bold"), padx=10, pady=5,
                           cursor="hand2")
            lbl.pack(side="left")
            lbl.bind("<Button-1>", lambda _e, k=key: self._show_panel_tab(k))
            self._panel_tab_labels[key] = lbl

        def head_btn(text, cmd, tip):
            b = tk.Label(head, text=text, bg=C["mantle"], fg=C["subtext0"],
                         font=(UI_FONT, 9, "bold"), padx=8, cursor="hand2")
            b.pack(side="right")
            b.bind("<Button-1>", lambda _e: cmd())
            b.bind("<Enter>", lambda _e: b.configure(fg=C["text"]))
            b.bind("<Leave>", lambda _e: b.configure(fg=C["subtext0"]))
            Tooltip(b, tip)

        head_btn("x", self._toggle_panel, "Hide panel  (Ctrl+J)")
        head_btn("Clear", self._clear_log, "Clear the log")
        self._show_panel_tab("log")

    def _show_panel_tab(self, key):
        for k, f in self._panel_frames.items():
            on = k == key
            if on:
                f.pack(fill="both", expand=True)
            else:
                f.pack_forget()
            self._panel_tab_labels[k].configure(
                fg=C["text"] if on else C["subtext0"],
                font=(UI_FONT, 8, "bold underline" if on else "bold"),
            )
        self._panel_tab = key

    def _clear_log(self):
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")

    # ── Pane show/hide ───────────────────────────────────────────────
    def _apply_pane_sizes(self):
        if self.vpane.winfo_height() < 100:      # not mapped yet
            self.after(100, self._apply_pane_sizes)
            return
        if not self._sidebar_visible:
            self._sidebar_visible = True
            self._toggle_sidebar()
        elif self.hpane.panes():
            self.hpane.sashpos(0, self._sidebar_width)
        if not self._panel_visible:
            self._panel_visible = True
            self._toggle_panel()
        else:
            self._place_panel_sash()
        self._panes_ready = True

    def _place_panel_sash(self):
        h = self.vpane.winfo_height()
        if h > 50:
            self.vpane.sashpos(0, max(120, h - self._panel_height))

    def _remember_pane_sizes(self):
        if not self._panes_ready:
            return
        if self._sidebar_visible and len(self.hpane.panes()) > 1:
            self._sidebar_width = max(220, self.hpane.sashpos(0))
        if self._panel_visible and len(self.vpane.panes()) > 1:
            self._panel_height = max(
                60, self.vpane.winfo_height() - self.vpane.sashpos(0))

    def _toggle_sidebar(self):
        self._remember_pane_sizes()
        if self._sidebar_visible:
            self.hpane.forget(self.sidebar)
        else:
            self.hpane.insert(0, self.sidebar, weight=0)
            self.after_idle(lambda: self.hpane.sashpos(0, self._sidebar_width))
        self._sidebar_visible = not self._sidebar_visible

    def _toggle_panel(self, show=None):
        if show is not None and show == self._panel_visible:
            return
        self._remember_pane_sizes()
        if self._panel_visible:
            self.vpane.forget(self.bottom_panel)
        else:
            self.vpane.add(self.bottom_panel, weight=0)
            self.after_idle(self._place_panel_sash)
        self._panel_visible = not self._panel_visible

    def _set_all_sections(self, opened):
        for sec in self._sections.values():
            sec.set_open(opened)
        self._save_settings()

    # ── Keyboard shortcuts ───────────────────────────────────────────
    def _bind_shortcuts(self):
        def guarded(fn, allow_in_text=False):
            def handler(event):
                if not allow_in_text and event.widget.winfo_class() in _TEXT_INPUT_CLASSES:
                    return None
                fn()
                return "break"
            return handler

        for seq, fn in (
            ("<Control-n>", self.new_project),
            ("<Control-o>", self.open_project),
            ("<Control-s>", self.save_project),
            ("<Control-S>", self.save_project_as),
            ("<Control-Shift-S>", self.save_project_as),
            ("<Control-b>", self._toggle_sidebar),
            ("<Control-j>", self._toggle_panel),
            ("<Control-Return>", self._apply_manual),
        ):
            self.bind(seq, guarded(fn, allow_in_text=True))
        self.bind("<Control-z>", guarded(self._edit_undo))
        for key, tool in TOOL_SHORTCUTS.items():
            self.bind(f"<KeyPress-{key}>",
                      guarded(lambda t=tool: self._select_tool(t)))
        self.bind("<KeyPress-bracketleft>", guarded(lambda: self._nudge_brush(-1)))
        self.bind("<KeyPress-bracketright>", guarded(lambda: self._nudge_brush(1)))

    def brush_size(self) -> int:
        """Brush diameter in px, clamped to the allowed range (the box accepts
        any typed text, e.g. empty or 100000, which OpenCV would reject)."""
        try:
            size = int(float(self.var_brush_size.get()))
        except (tk.TclError, ValueError):
            return 15
        return max(BRUSH_MIN, min(BRUSH_MAX, size))

    def _nudge_brush(self, direction):
        size = self.brush_size()
        step = max(1, size // 5)
        self.var_brush_size.set(max(BRUSH_MIN, min(BRUSH_MAX, size + direction * step)))

    def _watch_vars_for_changes(self):
        for var in (
            self.var_mode, self.var_image, self.var_checkpoint, self.var_output,
            self.var_model, self.var_min_area, self.var_max_area,
            self.var_bg_kernel, self.var_padding, self.var_dark_strength,
            self.var_um_per_px, self.var_save, self.var_device,
            self.var_cpu_threads, self.var_max_side,
        ):
            var.trace_add("write", self.mark_dirty)
        self.var_image.trace_add("write", lambda *_: self._refresh_metadata_targets())

    # ── Left panel sections ──────────────────────────────────────────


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
        row_s = ttk.Frame(parent)
        row_s.pack(fill="x", pady=(4, 0))
        ttk.Button(row_s, text="Set sample...",
                   command=self._set_sample_selected).pack(
            side="left", fill="x", expand=True)
        ttk.Button(row_s, text="Auto samples",
                   command=self._auto_samples_selected).pack(
            side="left", fill="x", expand=True, padx=(4, 0))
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
            qframe, columns=("status", "params", "meta"),
            show="tree headings", height=10, selectmode="extended",
        )
        self.queue_tree.heading("#0", text="Sample / image")
        self.queue_tree.heading("status", text="Status")
        self.queue_tree.heading("params", text="Params")
        self.queue_tree.heading("meta", text="Meta")
        self.queue_tree.column("#0", width=120)
        self.queue_tree.column("status", width=95, stretch=False)
        self.queue_tree.column("params", width=52, anchor="center", stretch=False)
        self.queue_tree.column("meta", width=40, anchor="center", stretch=False)
        qs = ttk.Scrollbar(qframe, orient="vertical", command=self.queue_tree.yview)
        self.queue_tree.configure(yscrollcommand=qs.set)
        self.queue_tree.pack(side="left", fill="both", expand=True)
        qs.pack(side="right", fill="y")
        self.queue_tree.bind("<<TreeviewSelect>>", self._on_queue_select)
        lbl = ttk.Label(parent, style="Dim.TLabel", justify="left",
                        text="Images are grouped into samples by file name "
                             "(\"13 1\", \"13 2\" -> 13; \"13 5x\" -> 13 5x). "
                             "Metadata is set per sample.")
        lbl.pack(anchor="w", pady=(2, 0))
        self._wrap_labels.append(lbl)

        # Tag colors for queue rows
        self.queue_tree.tag_configure("ok", foreground=C["green"])
        self.queue_tree.tag_configure("err", foreground=C["red"])
        self.queue_tree.tag_configure("running", foreground=C["yellow"])
        self.queue_tree.tag_configure("sample", foreground=C["mauve"])

    # ── Pore toolbar ─────────────────────────────────────────────────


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
        self.tabs.add(self.canvas_overlay, text="Overlay  (edit)")

        # 20x Analysis tab
        tab_20x = ttk.Frame(self.tabs)
        self.tabs.add(tab_20x, text="20x Analysis")
        self._build_20x_tab(tab_20x)

        # Batch-level pore morphology (K-means / GMM classes + statistics)
        self.morph_tab = MorphologyTab(self.tabs, self)
        self.tabs.add(self.morph_tab, text="Pore Morphology")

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
        bar = ttk.Frame(parent, style="Status.TFrame", padding=(8, 2))
        bar.pack(side="bottom", fill="x")
        ttk.Label(bar, textvariable=self.var_hint, style="Status.TLabel").pack(
            side="left")
        for text, cmd, tip in (
            ("Log panel", self._toggle_panel, "Show / hide the log panel  (Ctrl+J)"),
            ("Sidebar", self._toggle_sidebar, "Show / hide the sidebar  (Ctrl+B)"),
        ):
            b = ttk.Button(bar, text=text, style="Status.TButton", command=cmd)
            b.pack(side="right", padx=(4, 0))
            Tooltip(b, tip)
        ttk.Label(bar, textvariable=self.var_autosave_status,
                  style="Status.TLabel").pack(side="right", padx=(0, 12))
        ttk.Label(bar, textvariable=self.var_edit_info, style="Status.TLabel",
                  foreground=C["yellow"]).pack(side="right", padx=(0, 16))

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
        self._refresh_metadata_targets()

    def _update_run_button(self):
        if self.var_mode.get() == "batch":
            n = len(self._queue_paths())
            ns = len(self.queue_tree.get_children())
            self.btn_run.configure(
                text=f"Run Batch ({n} image{'s' if n != 1 else ''}, "
                     f"{ns} sample{'s' if ns != 1 else ''})"
            )
        else:
            self.btn_run.configure(text="Run Full Pipeline")

    # ── Samples ──────────────────────────────────────────────────────
    def sample_of(self, path: str) -> str:
        return self.sample_override.get(path) or auto_sample(path)

    def _is_sample_item(self, item) -> bool:
        return self.queue_tree.parent(item) == ""

    def _sample_item(self, sample: str, create=False):
        """Queue row of `sample` (rows are kept in natural order)."""
        iid = self._sample_iids.get(sample)
        if iid is not None and self.queue_tree.exists(iid):
            return iid
        if not create:
            return None
        roots = self.queue_tree.get_children()
        keys = [natural_key(self.queue_tree.item(i, "text")) for i in roots]
        iid = self.queue_tree.insert(
            "", bisect.bisect(keys, natural_key(sample)), text=sample,
            open=True, tags=("sample",),
        )
        self._sample_iids[sample] = iid
        return iid

    def _image_items(self) -> list:
        return [i for s in self.queue_tree.get_children()
                for i in self.queue_tree.get_children(s)]

    def sample_images(self, sample: str) -> list[str]:
        item = self._sample_item(sample)
        if item is None:
            return []
        return [self.queue_tree.item(i, "tags")[0]
                for i in self.queue_tree.get_children(item)]

    def _insert_image_row(self, path, values, tags):
        parent = self._sample_item(self.sample_of(path), create=True)
        kids = self.queue_tree.get_children(parent)
        keys = [natural_key(self.queue_tree.item(i, "text")) for i in kids]
        return self.queue_tree.insert(
            parent, bisect.bisect(keys, natural_key(Path(path).name)),
            text=Path(path).name, values=values, tags=tags)

    def _refresh_sample_row(self, sample: str):
        item = self._sample_item(sample)
        if item is None:
            return
        kids = self.queue_tree.get_children(item)
        if not kids:
            self.queue_tree.delete(item)
            self._sample_iids.pop(sample, None)
            return
        statuses = [self.queue_tree.item(i, "values")[0] for i in kids]
        done = sum(1 for st in statuses if st.startswith("Done"))
        errs = sum(1 for st in statuses if "error" in st.lower())
        n = len(kids)
        status = f"{n} image{'s' if n != 1 else ''}"
        if done or errs:
            status = f"{done}/{n} done" + (f", {errs} err" if errs else "")
        custom = sum(1 for i in kids
                     if self.queue_tree.item(i, "tags")[0] in self._per_image_params)
        filled = len([f for f in self.meta_fields
                      if f["key"] in self.sample_meta.get(sample, {})])
        self.queue_tree.item(item, values=(
            status, f"{custom} custom" if custom else "",
            f"{filled}/{len(self.meta_fields)}" if filled else "",
        ))

    def _refresh_all_sample_rows(self):
        for item in self.queue_tree.get_children():
            self._refresh_sample_row(self.queue_tree.item(item, "text"))

    def _selected_samples(self) -> list[str]:
        """Samples of the selected rows (sample rows or their images)."""
        out = []
        for item in self.queue_tree.selection():
            s = (self.queue_tree.item(item, "text") if self._is_sample_item(item)
                 else self.sample_of(self.queue_tree.item(item, "tags")[0]))
            if s not in out:
                out.append(s)
        return out

    def _selected_or_sample_images(self) -> list[str]:
        """Selected images; a selected sample row stands for all its images."""
        out = []
        for item in self.queue_tree.selection():
            if self._is_sample_item(item):
                paths = self.sample_images(self.queue_tree.item(item, "text"))
            else:
                paths = [self.queue_tree.item(item, "tags")[0]]
            out += [p for p in paths if p not in out]
        return out

    def _assign_sample(self, paths, name: str | None):
        """Move images to sample `name` (None = back to the automatic one)."""
        old = group_by_sample(paths, self.sample_of)
        was = {p: smp for smp, ps in old.items() for p in ps}
        for p in paths:
            if not name or name == auto_sample(p):
                self.sample_override.pop(p, None)
            else:
                self.sample_override[p] = name
        new = group_by_sample(paths, self.sample_of)
        # Metadata follows the images when they move to a sample that has
        # none yet (e.g. renaming a sample keeps its metadata).
        for target, moved in new.items():
            if self.sample_meta.get(target):
                continue
            sources = {was[p] for p in moved}
            metas = [self.sample_meta[s] for s in sources if self.sample_meta.get(s)]
            if len(metas) == 1:
                self.sample_meta[target] = dict(metas[0])
        sel = set(paths)
        for item in self._image_items():
            p = self.queue_tree.item(item, "tags")[0]
            if p in sel:
                values = self.queue_tree.item(item, "values")
                tags = self.queue_tree.item(item, "tags")
                self.queue_tree.delete(item)
                self._insert_image_row(p, values, tags)
        for smp in set(old) | set(new):
            self._refresh_sample_row(smp)
        items = [i for i in map(self._queue_item_for_path, paths) if i]
        self._syncing_selection = True
        self.queue_tree.selection_set(items)
        if items:
            self.queue_tree.see(items[0])
        self.after_idle(self._end_selection_sync)
        self.mark_dirty()
        self._update_run_button()

    def _set_sample_selected(self):
        paths = self._selected_or_sample_images()
        if not paths:
            messagebox.showinfo(APP_TITLE, "Select images (or a sample) in the "
                                           "queue first.")
            return
        current = {self.sample_of(p) for p in paths}
        name = simpledialog.askstring(
            APP_TITLE,
            f"Sample name for {len(paths)} image(s).\n"
            "Images with the same sample name are analysed together.\n"
            "Leave empty to use the name detected from the file name.",
            initialvalue=current.pop() if len(current) == 1 else "",
            parent=self,
        )
        if name is None:
            return
        name = " ".join(name.split())
        self._assign_sample(paths, name or None)
        self._log(f"{len(paths)} image(s) -> sample "
                  f"{name or '(automatic from file name)'}")

    def _auto_samples_selected(self):
        paths = self._selected_or_sample_images() or self._queue_paths()
        manual = [p for p in paths if p in self.sample_override]
        if not manual:
            messagebox.showinfo(APP_TITLE, "These images already use the sample "
                                           "detected from their file name.")
            return
        if not messagebox.askyesno(
            APP_TITLE, f"Return {len(manual)} manually assigned image(s) to the "
                       "sample detected from their file name?"):
            return
        self._assign_sample(manual, None)

    # ── Queue ────────────────────────────────────────────────────────
    def _queue_paths(self) -> list[str]:
        """All queued images, sample by sample."""
        return [self.queue_tree.item(i, "tags")[0] for i in self._image_items()]

    def _add_paths_to_queue(self, paths, log=True, check_dupes=True):
        existing = set(self._queue_paths())
        stems = {Path(q).stem.lower(): q for q in existing}
        added, refused, touched = 0, [], set()
        for p in paths:
            p = str(Path(p))
            if p in existing:
                continue
            other = stems.get(Path(p).stem.lower())
            if other is not None:
                # Outputs go to <output>/<file name>/, so two images with the
                # same name would overwrite each other's masks and results.
                if check_dupes:
                    refused.append(f"{p}\n    (same name as {other})")
                    continue
                self._log(f"WARNING: {Path(p).name} and {other} share a file "
                          "name - their output folders collide.")
            stems[Path(p).stem.lower()] = p
            self._insert_image_row(p, self._queue_values(p, "pending"), (p,))
            touched.add(self.sample_of(p))
            existing.add(p)
            added += 1
        for smp in touched:
            self._refresh_sample_row(smp)
        if added:
            self.mark_dirty()
            if log:
                self._log(f"Added {added} image(s) ({len(existing)} images in "
                          f"{len(self.queue_tree.get_children())} samples)")
        if refused:
            msg = (f"{len(refused)} image(s) were NOT added because an image with "
                   "the same file name is already in the queue. Their outputs "
                   "would overwrite each other. Rename them or use a separate "
                   "project:\n\n" + "\n".join(refused[:8])
                   + ("\n..." if len(refused) > 8 else ""))
            self._log(msg)
            messagebox.showwarning(APP_TITLE, msg)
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
        paths = self._selected_or_sample_images()
        if not paths:
            return
        gone = {self.sample_of(p) for p in paths}
        for p in paths:
            item = self._queue_item_for_path(p)
            if item:
                self.queue_tree.delete(item)
            self.sample_override.pop(p, None)
        for smp in gone:
            self._refresh_sample_row(smp)
        self.mark_dirty()
        self._update_run_button()

    def _clear_queue(self):
        if self.queue_tree.get_children() and not messagebox.askyesno(
            APP_TITLE, "Remove all images from the queue?"
        ):
            return
        self.queue_tree.delete(*self.queue_tree.get_children())
        self._sample_iids.clear()
        self.mark_dirty()
        self._update_run_button()

    def _queue_item_for_path(self, path):
        item = self._sample_item(self.sample_of(path)) if path else None
        for i in (self.queue_tree.get_children(item) if item else ()):
            if self.queue_tree.item(i, "tags")[0] == path:
                return i
        return None

    def _queue_values(self, path, status):
        mark = "custom" if path in self._per_image_params else ""
        return status, mark, ""

    def _set_queue_status(self, path, status):
        item = self._queue_item_for_path(path)
        if item:
            tag = "ok" if status.startswith("Done") else ("err" if "error" in status.lower() else "running")
            self.queue_tree.item(item, values=self._queue_values(path, status),
                                 tags=(path, tag))
            self._refresh_sample_row(self.sample_of(path))

    def _refresh_params_marker(self, path):
        item = self._queue_item_for_path(path)
        if item:
            status = self.queue_tree.item(item, "values")[0]
            self.queue_tree.item(item, values=self._queue_values(path, status))
            self._refresh_sample_row(self.sample_of(path))

    def _selected_queue_path(self) -> str | None:
        paths = self._selected_queue_paths()
        return paths[0] if paths else None

    def _selected_queue_paths(self) -> list[str]:
        """Selected image rows (sample rows are not included)."""
        return [self.queue_tree.item(i, "tags")[0]
                for i in self.queue_tree.selection()
                if not self._is_sample_item(i)]

    def _on_queue_select(self, _event):
        self._refresh_metadata_targets()
        if self._syncing_selection:
            return
        path = self._selected_queue_path()
        if path is None:
            return
        if not self._confirm_leave_edits(path):
            # keep the queue highlight on the image that is actually shown
            self._select_queue_row(self._edit_result.image_path)
            return
        override = self._per_image_params.get(path)
        if override:
            self._apply_override_to_panel(override)
            self._log(f"Loaded custom params for {Path(path).name}")
        self._display_path(path)

    def _confirm_leave_edits(self, target_path) -> bool:
        """Ask before unsaved edits on another image are discarded."""
        if (not self._edit_dirty or not self._edit_active()
                or self._edit_result.image_path == target_path):
            return True
        return messagebox.askyesno(
            APP_TITLE,
            f"You have unsaved edits on "
            f"{Path(self._edit_result.image_path).name}.\n\n"
            f"Discard them and open {Path(target_path).name}?",
        )

    def _select_queue_row(self, path):
        """Highlight `path` in the queue without re-triggering a display."""
        item = self._queue_item_for_path(path) if path else None
        self._syncing_selection = True
        if item:
            self.queue_tree.selection_set(item)
            self.queue_tree.see(item)
        else:
            self.queue_tree.selection_set(())
        self.after_idle(self._end_selection_sync)

    def _end_selection_sync(self):
        self._syncing_selection = False
        self._refresh_metadata_targets()

    def _display_path(self, path):
        """Show `path` in every tab: its result, or the plain image with a
        clear 'not processed / cannot be shown' message - never a previous
        image's data."""
        res = self._results_by_path.get(path)
        why = None
        if res is not None and not res.error:
            ok, why = self._restore_result(res)
            if ok:
                self._show_result(res, switch_tab=False, keep_edits=True)
                self._release_inactive_results(path)
                return
            self._log(f"Cannot show the result of {Path(path).name}: {why}")
        elif res is not None:
            why = f"processing failed: {res.error}"
        self._show_unprocessed(path, why)
        self._release_inactive_results(path)

    def _end_edit_session(self):
        self._edit_token += 1
        self._edit_result = None
        self._edit_mask = None
        self._edit_pos, self._edit_neg = [], []
        self._edit_dirty = False
        self._undo_stack.clear()
        self.var_edit_info.set("")
        self._update_points_info()
        self.var_tool.set("pan")
        self.canvas_overlay.mask = None
        self.canvas_overlay.near_miss_mask = None

    def _clear_result_views(self):
        for cv in (self.canvas_original, self.canvas_candidates,
                   self.canvas_boxes, self.canvas_mask, self.canvas_overlay):
            cv.set_image(None)
        self.canvas_20x.set_analysis(None, [])
        self._clear_20x_selection()
        self.var_circ_stats.set("No result for this image")
        self.tree.delete(*self.tree.get_children())
        self.var_det_title.set("DETECTIONS")

    def _show_unprocessed(self, path, why=None):
        self._end_edit_session()
        self._clear_result_views()
        name = Path(path).name
        if Path(path).exists():
            try:
                self.canvas_original.set_image(
                    np.array(Image.open(path).convert("RGB")))
            except Exception as e:  # noqa: BLE001
                why = why or f"cannot read image: {e}"
        else:
            why = why or "image file not found"
        self.tabs.select(self.canvas_original)
        self.var_summary.set(
            f"Image: {name}\n"
            + (f"NO RESULT SHOWN - {why}" if why else
               "Not processed yet - run the batch to analyse it."))

    def _release_inactive_results(self, shown_path: str | None):
        """Free the full-size arrays of results that are neither displayed nor
        being edited (they are reloaded and re-verified when reopened)."""
        for path, res in self._results_by_path.items():
            if path != shown_path and res is not self._edit_result:
                release_arrays(res)

    # ------------------------------------------------------------------
    # Image metadata
    # ------------------------------------------------------------------
    def _metadata_targets(self) -> list[str]:
        """Samples whose metadata the panel edits."""
        if self.var_mode.get() == "batch":
            return self._selected_samples()
        p = self.var_image.get().strip()
        return [self.sample_of(p)] if p else []

    def _refresh_metadata_targets(self):
        if hasattr(self, "metadata_panel"):
            self.metadata_panel.load_targets(self._metadata_targets())

    def all_image_paths(self) -> list[str]:
        if self.var_mode.get() == "batch":
            return self._queue_paths()
        p = self.var_image.get().strip()
        return [p] if p else []

    def all_samples(self) -> dict[str, list[str]]:
        """{sample: [image paths]} of the current images."""
        return group_by_sample(self.all_image_paths(), self.sample_of)

    def set_metadata(self, samples, values: dict):
        """values: {field key: number or None (= clear)}."""
        for smp in samples:
            d = self.sample_meta.setdefault(smp, {})
            for k, v in values.items():
                if v is None:
                    d.pop(k, None)
                else:
                    d[k] = v
            if not d:
                del self.sample_meta[smp]
            self._refresh_sample_row(smp)
        self.mark_dirty()

    def set_meta_fields(self, fields: list[dict]):
        self.meta_fields = fields
        self.metadata_panel.rebuild_fields()
        self._refresh_all_sample_rows()
        self.mark_dirty()
        self._save_settings()

    def _migrate_path_metadata(self, old: dict):
        """Projects/settings from before samples stored metadata per image
        path; move it to the images' samples (first value wins on conflict)."""
        conflicts = set()
        for path, vals in old.items():
            if not isinstance(vals, dict):
                continue
            d = self.sample_meta.setdefault(self.sample_of(str(path)), {})
            for k, v in vals.items():
                if k in d and d[k] != v:
                    conflicts.add(self.sample_of(str(path)))
                d.setdefault(k, v)
        self.sample_meta = {k: v for k, v in self.sample_meta.items() if v}
        if conflicts:
            self._log("WARNING: images of these samples had different metadata; "
                      "the first image's values were kept: "
                      + ", ".join(sorted(conflicts, key=natural_key)))

    def _export_info(self, paths) -> dict:
        """What the exports need besides the results:
        meta    {path: {column header: value}} ({} if no metadata is set),
        samples {path: sample name}."""
        samples = {p: self.sample_of(p) for p in paths}
        meta = {}
        if any(self.sample_meta.get(smp) for smp in samples.values()):
            meta = {p: labeled(self.meta_fields, self.sample_meta.get(smp))
                    for p, smp in samples.items()}
        return {"meta": meta, "samples": samples}

    @staticmethod
    def _image_metadata(info: dict, path: str) -> dict:
        """Metadata written into one image's own detections table."""
        return {"Sample": info["samples"].get(path, ""),
                **info["meta"].get(path, {})}

    def _export_results_xlsx(self):
        paths = self._queue_paths() or list(self._results_by_path)
        results = [self._results_by_path[p] for p in paths
                   if p in self._results_by_path]
        if not results:
            messagebox.showinfo(APP_TITLE, "There are no results to export yet.")
            return
        out = filedialog.askdirectory(
            title="Folder for batch_results.xlsx",
            initialdir=self.var_output.get() or None,
        )
        if not out:
            return
        try:
            import openpyxl  # noqa: F401
        except ImportError:
            messagebox.showerror(APP_TITLE, "openpyxl required:\n  pip install openpyxl")
            return
        info = self._export_info(paths)
        path = write_batch_xlsx(out, results, self._collect_params(), self._log,
                                metadata=info["meta"], samples=info["samples"])
        if path:
            self._log(f"Exported {len(results)} result(s) -> {path}")
            self.var_status.set(f"Exported {Path(path).name}")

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
        self.mark_dirty()
        self._log(f"Custom params for {Path(path).name}: {describe_override(override)}")
        self._save_settings()
        params = self._collect_params()
        self._set_busy(True)
        self._worker = threading.Thread(
            target=self._worker_run,
            args=(params, [path], True,
                  dict(self._per_image_params),
                  self._queue_paths(),
                  dict(self._results_by_path),
                  self._export_info(self._queue_paths())),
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
            self.mark_dirty()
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

    def _select_tool(self, tool: str):
        if tool != "pan" and not self._edit_active():
            messagebox.showinfo(
                APP_TITLE,
                "Run the pipeline (or Preview Candidates) first,\n"
                "then use the correction tools on the Overlay tab.",
            )
            tool = "pan"
        self.var_tool.set(tool)
        if tool != "pan":
            self.tabs.select(self.canvas_overlay)

    def _begin_edit_session(self, res: PipelineResult):
        self._edit_token += 1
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
        self._update_points_info()
        self.canvas_overlay.set_content(res.image_rgb, self._edit_mask)

    def _job_tag(self) -> tuple:
        """Identity of the current edit session, attached to background jobs."""
        return self._edit_token, self._edit_result.image_path

    def _job_still_current(self, tag, what: str) -> bool:
        if self._edit_active() and self._job_tag() == tag:
            return True
        self._log(f"{what} for {Path(tag[1]).name} was DISCARDED: the image "
                  "shown changed while it was running. Run it again on that image.")
        self.var_status.set(f"{what} discarded (image changed)")
        return False

    def _update_points_info(self):
        n_pos, n_neg = len(self._edit_pos), len(self._edit_neg)
        self.var_points_info.set(
            f"{n_pos} defect / {n_neg} bg" if n_pos or n_neg else "")

    def _edit_mark_dirty(self):
        self._edit_dirty = True
        self.var_edit_info.set("unsaved edits")
        self.mark_dirty()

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
        self._update_points_info()
        self.mark_dirty()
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
        radius = max(1, self.brush_size() // 2)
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
            args=(eff, res.image_rgb.copy(), roi, sensitivity, self._job_tag()),
            daemon=True,
        )
        self._worker.start()

    def _edit_clear_points(self):
        self._edit_pos, self._edit_neg = [], []
        self._update_points_info()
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
        """Compute and outline marginal candidates (cyan) on the Overlay tab."""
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
            args=(eff, res.image_rgb.copy(), self._job_tag()),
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
            args=(eff, res.image_rgb.copy(), pos, neg, self._job_tag()),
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
            args=(eff, dataclasses.replace(res), self._edit_mask.copy(), note,
                  in_queue, self._queue_paths(), dict(self._results_by_path),
                  self._export_info(self._queue_paths() or [res.image_path]),
                  self._job_tag()),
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
            self._refresh_metadata_targets()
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
                  dict(self._results_by_path),
                  self._export_info(
                      self._queue_paths() if is_batch else list(images))),
            daemon=True,
        )
        self._worker.start()

    def _run_preview(self):
        if self._worker and self._worker.is_alive():
            return
        if self.var_mode.get() == "batch":
            image_path = next(iter(self._selected_or_sample_images()
                                   or self._queue_paths()), None)
            if image_path is None:
                messagebox.showinfo(APP_TITLE, "Add an image to the queue first.")
                return
        else:
            image_path = self.var_image.get().strip()
            if not image_path or not Path(image_path).exists():
                messagebox.showerror(APP_TITLE, "Please select a valid input image.")
                return
        if not self._confirm_leave_edits(image_path):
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
                    queue_order, prior_results, info):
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
                                        self._log_ts, prog, params_note=note,
                                        metadata=self._image_metadata(info, image_path))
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
                        params.output_dir, ordered, params, self._log_ts,
                        metadata=info["meta"], samples=info["samples"],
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

    def _worker_sam2_points(self, params, image_rgb, pos, neg, tag):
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
            self._msg_queue.put(("points_done", (merged, mean_score, len(pos), tag)))
        except Exception:
            self._msg_queue.put(("error", traceback.format_exc()))

    def _worker_scan_roi(self, params, image_rgb, roi, sensitivity, tag):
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
                    ("roi_scan_done", (np.zeros((h, w), dtype=np.uint8), 0.0, 0, tag))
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
            self._msg_queue.put(("roi_scan_done", (merged, mean_score, len(boxes), tag)))
        except Exception:
            self._msg_queue.put(("error", traceback.format_exc()))

    def _worker_near_miss(self, params, image_rgb, tag):
        try:
            h, w = image_rgb.shape[:2]
            scale = 1.0
            if params.max_side > 0 and max(h, w) > params.max_side:
                scale = params.max_side / max(h, w)
            self._progress_ts(20, "Computing near-miss overlay...")
            nm_mask = compute_near_miss_mask(image_rgb, params, scale)
            self._progress_ts(100, "Near-miss overlay ready")
            self._msg_queue.put(("near_miss_done", (nm_mask, tag)))
        except Exception:
            self._msg_queue.put(("error", traceback.format_exc()))

    def _worker_apply_manual(self, params, res, mask, note,
                             in_queue, queue_order, prior_results, info, tag):
        # `res` is a copy: the displayed result is never half-updated, and
        # releasing the original's arrays cannot break this worker.
        try:
            res.combined_mask = mask
            res.params_note = note
            res.metadata = self._image_metadata(info, res.image_path)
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
                        params.output_dir, ordered, params, self._log_ts,
                        metadata=info["meta"], samples=info["samples"],
                    )
            self._progress_ts(100, "Manual edits saved")
            self._msg_queue.put(("manual_applied", (res, xlsx_path, tag)))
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
                    self._project_masks.pop(path, None)
                    self.mark_dirty()
                    self._set_queue_status(path, f"Done: {len(res.detections)} defects")
                    if self._edit_dirty and self._edit_active():
                        # never pull the view away from unsaved edits
                        self._log(f"{Path(path).name} finished; still showing your "
                                  f"unsaved edits on "
                                  f"{Path(self._edit_result.image_path).name}.")
                        self._release_inactive_results(self._edit_result.image_path)
                    else:
                        self._show_result(res)
                        self._select_queue_row(path)
                        self._release_inactive_results(path)
                elif kind == "points_done":
                    merged, mean_score, n_pos, tag = payload
                    if self._job_still_current(tag, "SAM2 point result"):
                        self._push_undo()
                        np.bitwise_or(self._edit_mask, merged, out=self._edit_mask)
                        self._edit_pos = []
                        self._update_points_info()
                        self._edit_mark_dirty()
                        self.canvas_overlay._redraw()
                        self._log(
                            f"SAM2 added masks for {n_pos} point(s) "
                            f"(score {mean_score:.4f}) -> Apply & Save when done."
                        )
                    self._set_busy(False)
                elif kind == "roi_scan_done":
                    merged, mean_score, n_boxes, tag = payload
                    if self._job_still_current(tag, "ROI scan result") and n_boxes > 0:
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
                    nm_mask, tag = payload
                    if self._job_still_current(tag, "Near-miss overlay"):
                        self.canvas_overlay.near_miss_mask = nm_mask
                        self.canvas_overlay._redraw()
                        self._log(
                            "Near-misses outlined in cyan. "
                            "These regions passed a more sensitive scan - "
                            "use Brush or Scan ROI to include them."
                        )
                        self.tabs.select(self.canvas_overlay)
                    self._set_busy(False)
                elif kind == "manual_applied":
                    res, xlsx_path, tag = payload
                    self._results_by_path[res.image_path] = res
                    self._project_masks.pop(res.image_path, None)
                    self.mark_dirty()
                    self._set_queue_status(res.image_path,
                                           f"Done: {len(res.detections)} defects (edited)")
                    if self._edit_active() and self._job_tag() == tag:
                        # still on that image: show the applied result, but keep
                        # any edits made while the apply was running
                        later = self._edit_mask.copy()
                        self._show_result(res, switch_tab=False)
                        if not np.array_equal(later > 0, res.combined_mask > 0):
                            self._edit_mask[:] = later
                            self._edit_mark_dirty()
                            self.canvas_overlay._redraw()
                            self._log("Edits made during Apply are kept as unsaved.")
                        else:
                            self.var_edit_info.set("saved")
                    else:
                        self._log(f"Applied edits of {res.image_name} saved "
                                  "(another image is shown now).")
                        shown = (self._edit_result.image_path
                                 if self._edit_result else None)
                        self._release_inactive_results(shown)
                    if xlsx_path:
                        self._log(f"batch_results.xlsx updated -> {xlsx_path}")
                    self._set_busy(False)
                elif kind == "preview":
                    self._set_busy(False)
                    self._show_preview(payload)
                elif kind == "run_done":
                    self._on_run_done(*payload)
                    self._set_busy(False)
                elif kind == "morph_done":
                    self._set_busy(False)
                    self.morph_tab.on_done(*payload)
                elif kind == "morph_error":
                    self._set_busy(False)
                    self.var_status.set("Pore morphology: see message")
                    self.morph_tab.on_error(*payload)
                elif kind == "project_saved":
                    self._on_project_saved(*payload)
                elif kind == "project_save_failed":
                    self._on_project_save_failed(*payload)
                elif kind == "error":
                    self._toggle_panel(show=True)
                    self._show_panel_tab("log")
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

    def _gc_tick(self):
        self._gc_ticks += 1
        gc.collect(2 if self._gc_ticks % 60 == 0 else 0)
        self.after(1000, self._gc_tick)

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
            n_samples = len({self.sample_of(r.image_path) for r in results})
            lines = [
                f"Batch done: {len(ok)} OK, {len(failed)} failed "
                f"({n_samples} sample{'s' if n_samples != 1 else ''})",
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
        if (self._edit_dirty and self._edit_active()
                and self._edit_result.image_path != res.image_path):
            self._log(f"Preview of {res.image_name} not shown: you have unsaved "
                      f"edits on {Path(self._edit_result.image_path).name}.")
            return
        # every tab switches to the previewed image; SAM2-based tabs are emptied
        self._clear_result_views()
        self._begin_edit_session(res)
        self.canvas_original.set_image(res.image_rgb)
        self.canvas_candidates.set_image(res.candidate_mask)
        self.canvas_boxes.set_image(res.boxes_preview)
        if self._queue_item_for_path(res.image_path):
            self._select_queue_row(res.image_path)
        self.tabs.select(self.canvas_boxes)
        self.var_summary.set(
            f"Preview: {res.image_name}\nCandidate boxes: {len(res.boxes)}"
        )

    def _show_result(self, res: PipelineResult, switch_tab=True, keep_edits=False):
        """Put `res` in every tab.  Callers must have asked before discarding
        unsaved edits on another image (_confirm_leave_edits)."""
        same = (self._edit_result is not None
                and self._edit_result.image_path == res.image_path)
        if not (same and keep_edits and self._edit_dirty):
            self._begin_edit_session(res)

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
        self.var_det_title.set(f"DETECTIONS ({len(res.detections)})")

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
        else:
            self.canvas_20x.set_analysis(None, [])
            self._clear_20x_selection()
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

    def _work_settings(self) -> dict:
        """Settings that belong to a piece of work (saved in projects too)."""
        return {
            "mode": self.var_mode.get(),
            "image": self.var_image.get(),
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
            **self.morph_tab.settings_dict(),
        }

    def _apply_work_settings(self, data: dict):
        self.var_mode.set(data.get("mode", "single"))
        self.var_image.set(data.get("image", ""))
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
        self.var_brush_size.set(self.brush_size())
        self.var_brush_rough.set(data.get("brush_rough", 0))
        self.var_scan_sensitivity.set(data.get("scan_sensitivity", 0.35))
        self.morph_tab.apply_settings(data)

    def _reset_workspace(self):
        """Empty queue, results, metadata and edit session (New/Open project)."""
        self.queue_tree.delete(*self.queue_tree.get_children())
        self._sample_iids.clear()
        self._results_by_path.clear()
        self._per_image_params.clear()
        self.sample_meta.clear()
        self.sample_override.clear()
        self._project_masks.clear()
        self._mask_cache.clear()
        self._edit_result = None
        self._edit_mask = None
        self._edit_pos, self._edit_neg = [], []
        self._edit_dirty = False
        self._undo_stack.clear()
        self.var_edit_info.set("")
        self._update_points_info()
        self.var_tool.set("pan")
        self.canvas_overlay.mask = None
        self.canvas_overlay.near_miss_mask = None
        for cv in (self.canvas_original, self.canvas_candidates,
                   self.canvas_boxes, self.canvas_mask, self.canvas_overlay):
            cv.set_image(None)
        self.canvas_20x.set_analysis(None, [])
        self._clear_20x_selection()
        self.tree.delete(*self.tree.get_children())
        self.var_det_title.set("DETECTIONS")
        self.var_summary.set("No results yet")
        self.var_circ_stats.set("Run the pipeline to see circularity stats")
        self.var_image.set("")
        self.progress["value"] = 0
        self._update_run_button()
        self._refresh_metadata_targets()

    def _save_settings(self):
        if hasattr(self, "hpane"):
            self._remember_pane_sizes()
        data = {
            **self._work_settings(),
            "queue": self._queue_paths(),
            "per_image_params": self._per_image_params,
            "meta_fields": self.meta_fields,
            "sample_metadata": self.sample_meta,
            "sample_override": self.sample_override,
            "autosave_min": int(self.var_autosave_min.get()),
            "recent_projects": self._recent,
            "sections": {t: s.opened for t, s in self._sections.items()},
            "sidebar_width": self._sidebar_width,
            "panel_height": self._panel_height,
            "sidebar_visible": self._sidebar_visible,
            "panel_visible": self._panel_visible,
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
        stored = data.get("per_image_params", {})
        if isinstance(stored, dict):
            self._per_image_params = {
                str(k): v for k, v in stored.items() if isinstance(v, dict)
            }
        fields = data.get("meta_fields")
        if isinstance(fields, list) and fields:
            self.meta_fields = fields
            self.metadata_panel.rebuild_fields()
        override = data.get("sample_override", {})
        if isinstance(override, dict):
            self.sample_override = {str(k): str(v) for k, v in override.items()}
        meta = data.get("sample_metadata")
        if isinstance(meta, dict):
            self.sample_meta = {str(k): v for k, v in meta.items()
                                if isinstance(v, dict)}
        elif isinstance(data.get("metadata"), dict):
            self._migrate_path_metadata(data["metadata"])
        for p in data.get("queue", []):
            if Path(p).exists():
                self._add_paths_to_queue([p], log=False, check_dupes=False)
        self._apply_work_settings(data)

        minutes = data.get("autosave_min", DEFAULT_AUTOSAVE_MIN)
        self.var_autosave_min.set(minutes if minutes in AUTOSAVE_CHOICES
                                  else DEFAULT_AUTOSAVE_MIN)
        self._recent = [r for r in data.get("recent_projects", [])
                        if isinstance(r, str)]
        self._rebuild_recent_menu()
        for title, opened in data.get("sections", {}).items():
            if title in self._sections:
                self._sections[title].set_open(bool(opened))
        self._sidebar_width = int(data.get("sidebar_width", self._sidebar_width))
        self._panel_height = int(data.get("panel_height", 190))
        self._sidebar_visible = bool(data.get("sidebar_visible", True))
        self._panel_visible = bool(data.get("panel_visible", True))

    def _on_close(self):
        if not self._confirm_discard():
            return
        self._finish_saves()
        RECOVERY_FILE.unlink(missing_ok=True)
        self._save_settings()
        self.destroy()

