"""Photoshop-style tool strip + context-sensitive options bar."""
from __future__ import annotations

import math
import tkinter as tk
from tkinter import ttk

from .layout import Tooltip
from .theme import C

# key, name, shortcut, status-bar hint
TOOLS = (
    ("pan", "Pan / Zoom", "H",
     "Drag = pan   Wheel = zoom   Double-click = fit"),
    ("points", "Mark Points", "P",
     "L-click = defect point   R-click = background point   then Run SAM2"),
    ("brush", "Brush", "B",
     "L-drag = paint defect   R-drag = erase   [ / ] = brush size"),
    ("erase", "Eraser", "E",
     "L-drag = erase   R-drag = paint defect   [ / ] = brush size"),
    ("scan_roi", "Scan ROI", "R",
     "Drag a box -> scan it for missed pores"),
)
TOOL_HINTS = {k: h for k, _n, _s, h in TOOLS}
TOOL_SHORTCUTS = {s.lower(): k for k, _n, s, _h in TOOLS}

_CELL = 38


# ---------------------------------------------------------------------------
# Icons (vector, drawn on the tool's canvas centred at x, y)
# ---------------------------------------------------------------------------
def _icon_pan(c, x, y, col):
    for dx, dy in ((1, 0), (0, 1)):
        c.create_line(x - 10 * dx, y - 10 * dy, x + 10 * dx, y + 10 * dy,
                      fill=col, width=2, arrow="both", arrowshape=(5, 6, 3))


def _icon_points(c, x, y, col):
    c.create_oval(x - 8, y - 8, x + 8, y + 8, outline=col, width=2)
    c.create_line(x - 4, y, x + 5, y, fill=col, width=2)
    c.create_line(x, y - 4, x, y + 5, fill=col, width=2)


def _icon_brush(c, x, y, col):
    c.create_line(x + 9, y - 9, x - 1, y + 1, fill=col, width=3, capstyle="round")
    c.create_polygon(x - 1, y - 2, x + 2, y + 1, x - 3, y + 8, x - 10, y + 10,
                     x - 7, y + 3, fill=col, outline=col, smooth=True)


def _icon_erase(c, x, y, col):
    a = math.radians(-45)
    ca, sa = math.cos(a), math.sin(a)

    def rot(px, py):
        return x + px * ca - py * sa, y + 2 + px * sa + py * ca

    w, h = 10, 5
    body = [rot(-w, -h), rot(w, -h), rot(w, h), rot(-w, h)]
    tip = [rot(-w, -h), rot(-2, -h), rot(-2, h), rot(-w, h)]
    c.create_polygon(*[v for p in body for v in p], outline=col, fill="", width=2)
    c.create_polygon(*[v for p in tip for v in p], outline=col, fill=col)


def _icon_roi(c, x, y, col):
    c.create_rectangle(x - 10, y - 8, x + 10, y + 8, outline=col, width=2,
                       dash=(3, 2))
    c.create_line(x - 3, y, x + 4, y, fill=col, width=2)
    c.create_line(x, y - 3, x, y + 4, fill=col, width=2)


_ICONS = {"pan": _icon_pan, "points": _icon_points, "brush": _icon_brush,
          "erase": _icon_erase, "scan_roi": _icon_roi}


class Toolbox(tk.Frame):
    """Vertical strip of tool buttons bound to a StringVar."""

    def __init__(self, master, var_tool: tk.StringVar, on_select):
        super().__init__(master, bg=C["mantle"], width=_CELL + 6)
        self.var_tool = var_tool
        self._on_select = on_select
        self._cells: dict[str, tk.Canvas] = {}
        self._hover: str | None = None

        for key, name, short, _hint in TOOLS:
            cv = tk.Canvas(self, width=_CELL, height=_CELL, bg=C["mantle"],
                           highlightthickness=0, borderwidth=0, cursor="hand2")
            cv.pack(padx=3, pady=(4, 0))
            cv.bind("<Button-1>", lambda _e, k=key: self._on_select(k))
            cv.bind("<Enter>", lambda _e, k=key: self._set_hover(k))
            cv.bind("<Leave>", lambda _e: self._set_hover(None))
            Tooltip(cv, f"{name}  ({short})")
            self._cells[key] = cv

        var_tool.trace_add("write", lambda *_: self.refresh())
        self.refresh()

    def _set_hover(self, key):
        self._hover = key
        self.refresh()

    def refresh(self):
        active = self.var_tool.get()
        for key, cv in self._cells.items():
            on = key == active
            bg = C["surface1"] if on else (
                C["surface0"] if key == self._hover else C["mantle"])
            cv.configure(bg=bg)
            cv.delete("all")
            if on:
                cv.create_rectangle(0, 4, 2, _CELL - 4, fill=C["blue"], outline="")
            _ICONS[key](cv, _CELL / 2, _CELL / 2,
                        C["blue"] if on else C["subtext0"])


class OptionsBar(ttk.Frame):
    """Options for the active tool (left) + edit actions (right)."""

    def __init__(self, master, app):
        super().__init__(master, padding=(6, 4))
        self.app = app
        self.columnconfigure(0, weight=1)

        # left: tool name + its options;  right: edit actions.  When the bar
        # is too narrow the actions wrap onto a second row.
        self._left = ttk.Frame(self)
        self._left.grid(row=0, column=0, sticky="w")
        self.title = ttk.Label(self._left, style="Accent.TLabel", width=12)
        self.title.pack(side="left")
        self._ctx = ttk.Frame(self._left)
        self._ctx.pack(side="left", fill="x")
        self._frames = {
            "pan": self._build_pan(),
            "points": self._build_points(),
            "brush": self._build_brush(),
            "erase": self._build_brush(),
            "scan_roi": self._build_roi(),
        }

        self._right = right = ttk.Frame(self)
        right.grid(row=0, column=1, sticky="e")
        self._wrapped = False
        self._title_shown = True
        self.bind("<Configure>", lambda _e: self._relayout())
        b = ttk.Button(right, text="Near-Misses", style="WarnBar.TButton",
                       command=app._show_near_misses)
        b.pack(side="left")
        Tooltip(b, "Outline marginal candidates (cyan)")
        b = ttk.Button(right, text="Undo", style="Bar.TButton",
                       command=app._edit_undo)
        b.pack(side="left", padx=(4, 0))
        Tooltip(b, "Undo last mask change  (Ctrl+Z)")
        b = ttk.Button(right, text="Reset", style="Bar.TButton",
                       command=app._edit_reset_mask)
        b.pack(side="left", padx=(4, 0))
        Tooltip(b, "Reset the mask to the last applied state")
        self.btn_apply = ttk.Button(right, text="Apply & Save",
                                    style="SuccessBar.TButton",
                                    command=app._apply_manual)
        self.btn_apply.pack(side="left", padx=(8, 0))
        Tooltip(self.btn_apply, "Measure + save the corrected mask  (Ctrl+Enter)")

        app.var_tool.trace_add("write", lambda *_: self.refresh())
        self.refresh()

    # ---- per-tool option frames ----
    def _build_pan(self):
        f = ttk.Frame(self._ctx)
        ttk.Button(f, text="Fit to view",
                   command=lambda: self.app.canvas_overlay.fit()).pack(side="left")
        return f

    def _build_points(self):
        a = self.app
        f = ttk.Frame(self._ctx)
        self.btn_sam2_points = ttk.Button(f, text="Run SAM2 on Points",
                                          style="SAM2.TButton",
                                          command=a._run_sam2_points)
        self.btn_sam2_points.pack(side="left")
        ttk.Button(f, text="Clear Points",
                   command=a._edit_clear_points).pack(side="left", padx=(6, 0))
        ttk.Label(f, textvariable=a.var_points_info,
                  style="Dim.TLabel").pack(side="left", padx=(10, 0))
        return f

    def _build_brush(self):
        a = self.app
        f = ttk.Frame(self._ctx)
        ttk.Label(f, text="Size").pack(side="left")
        sb = ttk.Spinbox(f, textvariable=a.var_brush_size, from_=2, to=1000,
                         width=5)
        sb.pack(side="left", padx=(4, 0))

        def clamp(_e=None):
            a.var_brush_size.set(a.brush_size())
        # snap typed values back into range when the box loses focus / Enter
        sb.bind("<FocusOut>", clamp)
        sb.bind("<Return>", clamp)
        ttk.Label(f, text="px").pack(side="left", padx=(2, 12))
        ttk.Label(f, text="Roughness").pack(side="left")
        ttk.Spinbox(f, textvariable=a.var_brush_rough, from_=0, to=100,
                    width=5).pack(side="left", padx=(4, 0))
        ttk.Label(f, text="%").pack(side="left", padx=(2, 0))
        return f

    def _build_roi(self):
        a = self.app
        f = ttk.Frame(self._ctx)
        ttk.Label(f, text="Sensitivity").pack(side="left")
        ttk.Scale(f, from_=0.05, to=1.0, orient="horizontal",
                  variable=a.var_scan_sensitivity,
                  length=140).pack(side="left", padx=(6, 0))
        self.lbl_sensitivity = ttk.Label(f, style="Dim.TLabel", width=6)
        self.lbl_sensitivity.pack(side="left", padx=(6, 0))
        a.var_scan_sensitivity.trace_add("write", self._update_sensitivity)
        self._update_sensitivity()
        return f

    def _update_sensitivity(self, *_):
        try:
            v = float(self.app.var_scan_sensitivity.get())
        except (tk.TclError, ValueError):
            return
        self.lbl_sensitivity.configure(text=f"{int(v * 100)} %")

    def refresh(self):
        tool = self.app.var_tool.get()
        name = next((n for k, n, _s, _h in TOOLS if k == tool), "")
        self.title.configure(text=name)
        for k, f in self._frames.items():
            if k != tool:
                f.pack_forget()
        self._frames[tool].pack(side="left")
        self.after_idle(self._relayout)

    def _relayout(self):
        width = self.winfo_width()
        if width <= 1:
            return
        ctx_w = self._frames[self.app.var_tool.get()].winfo_reqwidth()
        title_w = self.title.winfo_reqwidth()
        right_w = self._right.winfo_reqwidth()

        show_title = ctx_w + title_w + 20 <= width
        if show_title != self._title_shown:
            self._title_shown = show_title
            if show_title:
                self.title.pack(side="left", before=self._ctx)
            else:
                self.title.pack_forget()
        left_w = ctx_w + (title_w if show_title else 0)

        wrap = left_w + right_w + 30 > width
        if wrap != self._wrapped:
            self._wrapped = wrap
            if wrap:
                self._right.grid(row=1, column=0, columnspan=2, sticky="w",
                                 pady=(4, 0))
            else:
                self._right.grid(row=0, column=1, columnspan=1, sticky="e",
                                 pady=0)
