"""Zoomable / pannable canvas and the manual-edit overlay canvas."""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from .theme import C, UI_FONT


class ImageCanvas(ttk.Frame):
    """Canvas that displays a numpy image with mouse-wheel zoom and drag pan."""

    def __init__(self, master):
        super().__init__(master)
        self.canvas = tk.Canvas(self, bg=C["crust"], highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)

        self._image_np: np.ndarray | None = None
        self._photo: ImageTk.PhotoImage | None = None
        self._zoom = 1.0
        self._offset = [0.0, 0.0]
        self._drag_start: tuple | None = None
        self._fit_pending = False

        self.canvas.bind("<MouseWheel>", self._on_wheel)
        self.canvas.bind("<Button-4>", lambda e: self._on_wheel(e, 1))
        self.canvas.bind("<Button-5>", lambda e: self._on_wheel(e, -1))
        self.canvas.bind("<ButtonPress-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<Double-Button-1>", lambda e: self.fit())
        self.canvas.bind("<Configure>", self._on_resize)

    def set_image(self, image_np: np.ndarray | None):
        if image_np is None:
            self._image_np = None
            self._photo = None
            self.canvas.delete("all")
            return
        if image_np.ndim == 2:
            image_np = np.stack([image_np] * 3, axis=-1)
        self._image_np = image_np
        self.fit()

    def fit(self):
        if self._image_np is None:
            return
        cw = max(self.canvas.winfo_width(), 50)
        ch = max(self.canvas.winfo_height(), 50)
        ih, iw = self._image_np.shape[:2]
        self._zoom = min(cw / iw, ch / ih)
        self._offset = [(cw - iw * self._zoom) / 2, (ch - ih * self._zoom) / 2]
        self._redraw()

    def _on_resize(self, _e):
        if self._image_np is not None and not self._fit_pending:
            self._fit_pending = True
            self.after(50, self._do_fit)

    def _do_fit(self):
        self._fit_pending = False
        self.fit()

    def _on_wheel(self, event, direction=None):
        if self._image_np is None:
            return
        if direction is None:
            direction = 1 if event.delta > 0 else -1
        factor = 1.2 if direction > 0 else 1 / 1.2
        new_zoom = max(0.02, min(20.0, self._zoom * factor))
        factor = new_zoom / self._zoom
        self._offset[0] = event.x - factor * (event.x - self._offset[0])
        self._offset[1] = event.y - factor * (event.y - self._offset[1])
        self._zoom = new_zoom
        self._redraw()

    def _on_press(self, event):
        self._drag_start = (event.x, event.y, self._offset[0], self._offset[1])

    def _on_drag(self, event):
        if self._drag_start is None:
            return
        sx, sy, ox, oy = self._drag_start
        self._offset = [ox + event.x - sx, oy + event.y - sy]
        self._redraw()

    def _redraw(self):
        if self._image_np is None:
            return
        cw = max(self.canvas.winfo_width(), 1)
        ch = max(self.canvas.winfo_height(), 1)
        ih, iw = self._image_np.shape[:2]

        x0 = max(0, int((-self._offset[0]) / self._zoom))
        y0 = max(0, int((-self._offset[1]) / self._zoom))
        x1 = min(iw, int((cw - self._offset[0]) / self._zoom) + 2)
        y1 = min(ih, int((ch - self._offset[1]) / self._zoom) + 2)
        if x1 <= x0 or y1 <= y0:
            self.canvas.delete("all")
            return

        crop = self._image_np[y0:y1, x0:x1]
        dw = max(1, int(crop.shape[1] * self._zoom))
        dh = max(1, int(crop.shape[0] * self._zoom))
        interp = cv2.INTER_AREA if self._zoom < 1 else cv2.INTER_NEAREST
        disp = cv2.resize(crop, (dw, dh), interpolation=interp)

        self._photo = ImageTk.PhotoImage(Image.fromarray(disp))
        self.canvas.delete("all")
        self.canvas.create_image(
            self._offset[0] + x0 * self._zoom,
            self._offset[1] + y0 * self._zoom,
            anchor="nw", image=self._photo,
        )


# ---------------------------------------------------------------------------
# Editable overlay canvas
# ---------------------------------------------------------------------------

class EditCanvas(ImageCanvas):
    """Overlay canvas with manual pore-correction tools.

    Tools (queried from the app):
      pan      - left-drag pans
      points   - LClick = positive SAM2 point, RClick = negative point
      brush    - LDrag = paint defect, RDrag = erase
      erase    - LDrag = erase, RDrag = paint defect
      scan_roi - LDrag draws a rectangle; on release, scan-ROI worker is launched
    Middle-drag always pans; mouse-wheel always zooms.
    """

    def __init__(self, master, app):
        super().__init__(master)
        self.app = app
        self.mask: np.ndarray | None = None
        self._near_miss_mask: np.ndarray | None = None  # outlined regions
        self._nm_outlines: list = []    # [(contour Nx2, bbox x0,y0,x1,y1)]
        self._last_paint: tuple | None = None
        self._roi_start: tuple | None = None           # (sx, sy, ix, iy) for scan_roi
        self._cursor_id: int | None = None

        self.canvas.bind("<ButtonPress-2>", self._mid_press)
        self.canvas.bind("<B2-Motion>", self._mid_drag)
        self.canvas.bind("<ButtonPress-3>", self._right_press)
        self.canvas.bind("<B3-Motion>", self._right_drag)
        self.canvas.bind("<ButtonRelease-1>", self._left_release)
        self.canvas.bind("<ButtonRelease-3>", self._right_release)
        self.canvas.bind("<Motion>", self._on_mouse_move)
        self.canvas.bind("<Leave>", self._on_mouse_leave)

    # ---- content ----
    @property
    def near_miss_mask(self) -> np.ndarray | None:
        return self._near_miss_mask

    @near_miss_mask.setter
    def near_miss_mask(self, mask: np.ndarray | None):
        """Near-miss regions are drawn as outlines; their contours are
        extracted once here, not on every redraw."""
        self._near_miss_mask = mask
        self._nm_outlines = []
        if mask is None or not mask.any():
            return
        contours, _ = cv2.findContours((mask > 0).astype(np.uint8),
                                       cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            pts = c.reshape(-1, 2).astype(np.float32)
            x0, y0 = pts.min(axis=0)
            x1, y1 = pts.max(axis=0)
            self._nm_outlines.append((pts, (x0, y0, x1, y1)))

    def set_content(self, base_rgb: np.ndarray, mask: np.ndarray):
        self.mask = mask
        self.near_miss_mask = None
        self.set_image(base_rgb)

    def screen_to_image(self, sx, sy) -> tuple[float, float]:
        ix = (sx - self._offset[0]) / self._zoom
        iy = (sy - self._offset[1]) / self._zoom
        if self._image_np is None:
            return ix, iy
        ih, iw = self._image_np.shape[:2]
        return min(max(ix, 0), iw - 1), min(max(iy, 0), ih - 1)

    # ---- mouse ----
    def _on_press(self, event):
        tool = self.app.edit_tool()
        if tool == "pan" or self._image_np is None:
            super()._on_press(event)
            return
        ix, iy = self.screen_to_image(event.x, event.y)
        if tool == "points":
            self.app.edit_add_point(ix, iy, positive=True)
        elif tool in ("brush", "erase"):
            self.app.edit_stroke_begin()
            self.app.edit_stroke(ix, iy, ix, iy, erase=tool == "erase")
            self._last_paint = (ix, iy)
        elif tool == "scan_roi":
            self._roi_start = (event.x, event.y, ix, iy)

    def _on_drag(self, event):
        tool = self.app.edit_tool()
        if self._image_np is None:
            return
        if tool == "pan":
            super()._on_drag(event)
            return
        if tool in ("brush", "erase"):
            ix, iy = self.screen_to_image(event.x, event.y)
            x0, y0 = self._last_paint or (ix, iy)
            self.app.edit_stroke(x0, y0, ix, iy, erase=tool == "erase")
            self._last_paint = (ix, iy)
            self._draw_brush_cursor(event.x, event.y)
        elif tool == "scan_roi" and self._roi_start:
            self._redraw()
            sx0, sy0, _, _ = self._roi_start
            self.canvas.create_rectangle(
                sx0, sy0, event.x, event.y,
                outline=C["yellow"], width=2, dash=(4, 4),
            )
            self.canvas.create_rectangle(
                sx0 - 1, sy0 - 1, event.x + 1, event.y + 1,
                outline=C["crust"], width=1,
            )

    def _left_release(self, event):
        tool = self.app.edit_tool()
        if tool == "scan_roi" and self._roi_start is not None:
            sx0, sy0, ix0, iy0 = self._roi_start
            self._roi_start = None
            ix1, iy1 = self.screen_to_image(event.x, event.y)
            x1, x2 = min(ix0, ix1), max(ix0, ix1)
            y1, y2 = min(iy0, iy1), max(iy0, iy1)
            if x2 - x1 > 5 and y2 - y1 > 5:
                self.app.edit_scan_roi((x1, y1, x2, y2))
            self._redraw()
        self._last_paint = None

    def _right_press(self, event):
        tool = self.app.edit_tool()
        if self._image_np is None:
            return
        ix, iy = self.screen_to_image(event.x, event.y)
        if tool == "points":
            self.app.edit_add_point(ix, iy, positive=False)
        elif tool in ("brush", "erase"):
            self.app.edit_stroke_begin()
            self.app.edit_stroke(ix, iy, ix, iy, erase=tool == "brush")
            self._last_paint = (ix, iy)

    def _right_drag(self, event):
        tool = self.app.edit_tool()
        if tool in ("brush", "erase") and self._image_np is not None:
            ix, iy = self.screen_to_image(event.x, event.y)
            x0, y0 = self._last_paint or (ix, iy)
            self.app.edit_stroke(x0, y0, ix, iy, erase=tool == "brush")
            self._last_paint = (ix, iy)
            self._draw_brush_cursor(event.x, event.y)

    def _right_release(self, _event):
        self._last_paint = None

    def _mid_press(self, event):
        self._drag_start = (event.x, event.y, self._offset[0], self._offset[1])

    def _mid_drag(self, event):
        if self._drag_start is None:
            return
        sx, sy, ox, oy = self._drag_start
        self._offset = [ox + event.x - sx, oy + event.y - sy]
        self._redraw()

    # ---- brush cursor ----
    def _on_mouse_move(self, event):
        tool = self.app.edit_tool()
        if tool in ("brush", "erase"):
            self._draw_brush_cursor(event.x, event.y)
        else:
            self._erase_cursor()

    def _on_mouse_leave(self, _event):
        self._erase_cursor()

    def _draw_brush_cursor(self, ex, ey):
        self._erase_cursor()
        r = max(1, self.app.var_brush_size.get() // 2) * self._zoom
        color = C["sky"] if self.app.edit_tool() == "erase" else C["yellow"]
        self._cursor_id = self.canvas.create_oval(
            ex - r, ey - r, ex + r, ey + r,
            outline=color, width=1, dash=(3, 3), tags="cursor",
        )

    def _erase_cursor(self):
        if self._cursor_id is not None:
            self.canvas.delete(self._cursor_id)
            self._cursor_id = None

    # ---- rendering ----
    def _redraw(self):
        if self._image_np is None:
            return
        cw = max(self.canvas.winfo_width(), 1)
        ch = max(self.canvas.winfo_height(), 1)
        ih, iw = self._image_np.shape[:2]

        x0 = max(0, int((-self._offset[0]) / self._zoom))
        y0 = max(0, int((-self._offset[1]) / self._zoom))
        x1 = min(iw, int((cw - self._offset[0]) / self._zoom) + 2)
        y1 = min(ih, int((ch - self._offset[1]) / self._zoom) + 2)
        if x1 <= x0 or y1 <= y0:
            self.canvas.delete("all")
            return

        crop = self._image_np[y0:y1, x0:x1].copy()

        # Defect mask (red tint)
        if self.mask is not None:
            m_crop = self.mask[y0:y1, x0:x1] > 0
            if m_crop.any():
                red = np.zeros_like(crop)
                red[:, :, 0] = 255
                crop[m_crop] = (
                    0.45 * crop[m_crop] + 0.55 * red[m_crop]
                ).astype(np.uint8)

        dw = max(1, int(crop.shape[1] * self._zoom))
        dh = max(1, int(crop.shape[0] * self._zoom))
        interp = cv2.INTER_AREA if self._zoom < 1 else cv2.INTER_NEAREST
        disp = cv2.resize(crop, (dw, dh), interpolation=interp)

        self._photo = ImageTk.PhotoImage(Image.fromarray(disp))
        self.canvas.delete("all")
        self.canvas.create_image(
            self._offset[0] + x0 * self._zoom,
            self._offset[1] + y0 * self._zoom,
            anchor="nw", image=self._photo,
        )
        self._draw_near_miss_outlines(cw, ch)
        self._draw_point_markers()

    # Near-miss outlines: bright cyan over a dark halo, visible on yellow,
    # orange and red images alike (a colour tint was not).
    _NM_COLOR = "#00e5ff"
    _NM_MIN_RING = 7          # px: regions smaller on screen get a ring

    def _draw_near_miss_outlines(self, cw, ch):
        z, (ox, oy) = self._zoom, self._offset
        for pts, (bx0, by0, bx1, by1) in self._nm_outlines:
            sx0, sy0 = ox + bx0 * z, oy + by0 * z
            sx1, sy1 = ox + bx1 * z, oy + by1 * z
            if sx1 < -10 or sy1 < -10 or sx0 > cw + 10 or sy0 > ch + 10:
                continue                      # off screen
            if max(sx1 - sx0, sy1 - sy0) < 2 * self._NM_MIN_RING or len(pts) < 3:
                cx, cy, r = (sx0 + sx1) / 2, (sy0 + sy1) / 2, self._NM_MIN_RING
                for width, color in ((4, C["crust"]), (2, self._NM_COLOR)):
                    self.canvas.create_oval(cx - r, cy - r, cx + r, cy + r,
                                            outline=color, width=width)
                continue
            flat = (pts * z + (ox, oy)).ravel().tolist()
            for width, color in ((4, C["crust"]), (2, self._NM_COLOR)):
                self.canvas.create_polygon(*flat, outline=color, fill="",
                                           width=width)

    def _draw_point_markers(self):
        pos, neg = self.app.edit_points()
        r = 7
        for px, py in pos:
            sx = self._offset[0] + px * self._zoom
            sy = self._offset[1] + py * self._zoom
            self.canvas.create_oval(
                sx - r, sy - r, sx + r, sy + r,
                outline="white", width=2, fill=C["green"],
            )
            self.canvas.create_text(sx, sy, text="+", fill=C["crust"],
                                    font=(UI_FONT, 8, "bold"))
        for px, py in neg:
            sx = self._offset[0] + px * self._zoom
            sy = self._offset[1] + py * self._zoom
            self.canvas.create_oval(
                sx - r, sy - r, sx + r, sy + r,
                outline="white", width=2, fill=C["red"],
            )
            self.canvas.create_line(sx - 4, sy - 4, sx + 4, sy + 4,
                                    fill="white", width=2)
            self.canvas.create_line(sx - 4, sy + 4, sx + 4, sy - 4,
                                    fill="white", width=2)
