"""20x Analysis canvas - circularity overlay with click-to-measure distance."""
from __future__ import annotations

from tkinter import ttk

from .canvas import ImageCanvas
from .theme import C, UI_FONT


class AnalysisCanvas(ImageCanvas):
    """Extends ImageCanvas with pore-selection for distance measurement.

    Left-click (no drag):  select nearest pore (up to 2).
    Left-drag:             pan (inherited).
    Hover:                 highlights nearest pore with its circularity.
    """

    def __init__(self, master, app):
        super().__init__(master)
        self.app = app
        self._detections: list = []
        self._selected: list[dict] = []   # 0, 1, or 2 selected detections
        self._hover: dict | None = None
        self._click_start: tuple | None = None

        self.canvas.bind("<ButtonRelease-1>", self._on_left_release)
        self.canvas.bind("<Motion>", self._on_motion)
        self.canvas.bind("<Leave>", lambda _: self._clear_hover())

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def set_analysis(self, overlay_rgb, detections: list):
        self._detections = detections
        self._selected = []
        self._hover = None
        self.set_image(overlay_rgb)

    def clear_selection(self):
        self._selected = []
        self._redraw()

    # ------------------------------------------------------------------
    # Interaction helpers
    # ------------------------------------------------------------------
    def _nearest(self, ix: float, iy: float) -> dict | None:
        if not self._detections:
            return None
        return min(
            self._detections,
            key=lambda d: (d["center_x_px"] - ix) ** 2 + (d["center_y_px"] - iy) ** 2,
        )

    def _screen_to_image(self, sx, sy) -> tuple[float, float]:
        ix = (sx - self._offset[0]) / self._zoom
        iy = (sy - self._offset[1]) / self._zoom
        if self._image_np is None:
            return ix, iy
        ih, iw = self._image_np.shape[:2]
        return min(max(ix, 0), iw - 1), min(max(iy, 0), ih - 1)

    # ------------------------------------------------------------------
    # Event handlers
    # ------------------------------------------------------------------
    def _on_press(self, event):
        self._click_start = (event.x, event.y)
        super()._on_press(event)            # start ImageCanvas pan tracking

    def _on_left_release(self, event):
        if self._click_start is None:
            return
        dx = abs(event.x - self._click_start[0])
        dy = abs(event.y - self._click_start[1])
        self._click_start = None
        if dx > 5 or dy > 5:
            return                          # was a drag pan, not a click
        if not self._detections or self._image_np is None:
            return
        ix, iy = self._screen_to_image(event.x, event.y)
        pore = self._nearest(ix, iy)
        if pore is None:
            return
        if len(self._selected) >= 2:
            self._selected = [pore]
        elif self._selected and self._selected[-1]["id"] == pore["id"]:
            return                          # clicked the same pore again
        else:
            self._selected.append(pore)
        self._redraw()
        self.app.on_pore_selected(self._selected)

    def _on_motion(self, event):
        if not self._detections or self._image_np is None:
            return
        ix, iy = self._screen_to_image(event.x, event.y)
        pore = self._nearest(ix, iy)
        if pore is not self._hover:
            self._hover = pore
            self._redraw()

    def _clear_hover(self):
        if self._hover is not None:
            self._hover = None
            self._redraw()

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------
    def _redraw(self):
        super()._redraw()
        if self._detections:
            self._draw_overlays()

    def _draw_overlays(self):
        z = self._zoom
        ox, oy = self._offset

        def s(px, py):
            return ox + px * z, oy + py * z

        # Hover highlight (dashed ring)
        if self._hover and self._hover not in self._selected:
            cx, cy = self._hover["center_x_px"], self._hover["center_y_px"]
            sx, sy = s(cx, cy)
            r = 13
            self.canvas.create_oval(sx - r, sy - r, sx + r, sy + r,
                                    outline=C["yellow"], width=2, dash=(3, 2))
            circ = self._hover.get("circularity", 0.0)
            self.canvas.create_text(
                sx, sy - r - 9,
                text=f"#{self._hover['id']}   circ = {circ:.3f}",
                fill=C["yellow"], font=(UI_FONT, 8),
            )

        # Selected pore rings (A = sky, B = mauve)
        colors = [C["sky"], C["mauve"]]
        labels = ["A", "B"]
        for i, pore in enumerate(self._selected):
            cx, cy = pore["center_x_px"], pore["center_y_px"]
            sx, sy = s(cx, cy)
            col = colors[i]
            r = 13
            self.canvas.create_oval(sx - r, sy - r, sx + r, sy + r,
                                    outline=col, width=3)
            circ = pore.get("circularity", 0.0)
            self.canvas.create_text(
                sx, sy - r - 11,
                text=f"{labels[i]}  #{pore['id']}   circ = {circ:.3f}",
                fill=col, font=(UI_FONT, 9, "bold"),
            )

        # Distance line + midpoint label
        if len(self._selected) == 2:
            p1, p2 = self._selected
            sx1, sy1 = s(p1["center_x_px"], p1["center_y_px"])
            sx2, sy2 = s(p2["center_x_px"], p2["center_y_px"])
            self.canvas.create_line(sx1, sy1, sx2, sy2,
                                    fill=C["crust"], width=3)
            self.canvas.create_line(sx1, sy1, sx2, sy2,
                                    fill=C["peach"], width=2, dash=(6, 3))
            mx, my = (sx1 + sx2) / 2, (sy1 + sy2) / 2
            dist_text = self.app.get_distance_text(p1, p2)
            self.canvas.create_text(mx + 1, my + 1, text=dist_text,
                                    fill=C["crust"],
                                    font=(UI_FONT, 10, "bold"))
            self.canvas.create_text(mx, my, text=dist_text,
                                    fill=C["peach"],
                                    font=(UI_FONT, 10, "bold"))
