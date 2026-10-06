"""Layout building blocks: scrollable sidebar, collapsible sections, tooltips.

Only Latin-1 glyphs are used in widget text (conda's Tk may lack Xft font
fallback), so chevrons and icons are drawn on small canvases instead.
"""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk

from .theme import C, UI_FONT

_NO_SIDEBAR_WHEEL = ("Treeview", "Text", "Listbox")


def wheel_steps(event) -> int:
    """+1 = up / -1 = down for <MouseWheel> and X11 <Button-4/5>."""
    if getattr(event, "num", None) == 4:
        return 1
    if getattr(event, "num", None) == 5:
        return -1
    return 1 if event.delta > 0 else -1


class ScrollableFrame(ttk.Frame):
    """Vertical scroll container; put children into `.body`.

    The scrollbar only appears when the content is taller than the view,
    and the mouse wheel scrolls it whenever the pointer is over it.
    """

    def __init__(self, master, **kw):
        super().__init__(master, **kw)
        self.canvas = tk.Canvas(self, bg=C["bg"], highlightthickness=0,
                                borderwidth=0)
        self.vsb = ttk.Scrollbar(self, orient="vertical",
                                 command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self._on_yscroll)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.body = ttk.Frame(self.canvas)
        self._win = self.canvas.create_window(0, 0, window=self.body, anchor="nw")
        self._vsb_shown = False

        self.body.bind("<Configure>", self._on_body_configure)
        self.canvas.bind("<Configure>", self._on_canvas_configure)
        for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            self.bind_all(seq, self._on_wheel, add="+")

    def _on_body_configure(self, _e):
        self.canvas.configure(scrollregion=(0, 0, self.body.winfo_reqwidth(),
                                            self.body.winfo_reqheight()))

    def _on_canvas_configure(self, e):
        self.canvas.itemconfigure(self._win, width=e.width)

    def _on_yscroll(self, first, last):
        need = float(first) > 0.0 or float(last) < 1.0
        if need != self._vsb_shown:
            self._vsb_shown = need
            if need:
                self.vsb.pack(side="right", fill="y", before=self.canvas)
            else:
                self.vsb.pack_forget()
        self.vsb.set(first, last)

    def _on_wheel(self, event):
        if not self._vsb_shown:
            return
        # Work with the Tk path string: winfo_containing() raises KeyError for
        # Tcl-only windows such as Tk's built-in file dialog.
        path = str(self.tk.call("winfo", "containing",
                                event.x_root, event.y_root))
        if not path.startswith(str(self)):
            return
        if self.tk.call("winfo", "class", path) in _NO_SIDEBAR_WHEEL:
            return
        self.canvas.yview_scroll(-wheel_steps(event) * 3, "units")

    def scroll_to(self, widget):
        """Scroll so that `widget` (inside body) is visible."""
        self.update_idletasks()
        total = max(1, self.body.winfo_height())
        y = widget.winfo_rooty() - self.body.winfo_rooty()
        self.canvas.yview_moveto(max(0.0, y / total))


class Chevron(tk.Canvas):
    """Tiny open/closed triangle."""

    def __init__(self, master, bg):
        super().__init__(master, width=12, height=12, bg=bg,
                         highlightthickness=0, borderwidth=0)
        self.set(True)

    def set(self, opened: bool):
        self.delete("all")
        pts = (2, 4, 10, 4, 6, 9) if opened else (4, 2, 9, 6, 4, 10)
        self.create_polygon(*pts, fill=C["subtext0"], outline="")


class CollapsibleSection(ttk.Frame):
    """VS Code-like sidebar section: clickable header + collapsible body."""

    def __init__(self, master, title: str, opened=True, on_toggle=None):
        super().__init__(master)
        self._opened = opened
        self._on_toggle = on_toggle
        self.title = title

        self.header = tk.Frame(self, bg=C["mantle"], cursor="hand2")
        self.header.pack(fill="x")
        self._chev = Chevron(self.header, C["mantle"])
        self._chev.pack(side="left", padx=(6, 4), pady=5)
        self._label = tk.Label(self.header, text=title.upper(), bg=C["mantle"],
                               fg=C["subtext1"], font=(UI_FONT, 8, "bold"))
        self._label.pack(side="left", pady=4)
        self.header_right = tk.Frame(self.header, bg=C["mantle"])
        self.header_right.pack(side="right", padx=4)

        for w in (self.header, self._chev, self._label):
            w.bind("<Button-1>", lambda _e: self.toggle())
            w.bind("<Enter>", lambda _e: self._hover(True))
            w.bind("<Leave>", lambda _e: self._hover(False))

        self.body = ttk.Frame(self, padding=(8, 6, 8, 8))
        self._apply()

    @property
    def opened(self) -> bool:
        return self._opened

    def _hover(self, on):
        bg = C["surface0"] if on else C["mantle"]
        for w in (self.header, self._chev, self._label, self.header_right):
            w.configure(bg=bg)

    def toggle(self):
        self.set_open(not self._opened)
        if self._on_toggle:
            self._on_toggle(self.title, self._opened)

    def set_open(self, opened: bool):
        self._opened = opened
        self._apply()

    def _apply(self):
        self._chev.set(self._opened)
        if self._opened:
            self.body.pack(fill="x")
        else:
            self.body.pack_forget()


class Tooltip:
    """Hover tooltip for any widget."""

    def __init__(self, widget, text: str, delay=450):
        self.widget, self.text, self.delay = widget, text, delay
        self._after = None
        self._tip = None
        widget.bind("<Enter>", self._schedule, add="+")
        widget.bind("<Leave>", self._hide, add="+")
        widget.bind("<ButtonPress>", self._hide, add="+")

    def _schedule(self, _e=None):
        self._cancel()
        self._after = self.widget.after(self.delay, self._show)

    def _cancel(self):
        if self._after:
            self.widget.after_cancel(self._after)
            self._after = None

    def _show(self):
        if self._tip or not self.text:
            return
        x = self.widget.winfo_rootx() + self.widget.winfo_width() + 6
        y = self.widget.winfo_rooty() + 4
        self._tip = tw = tk.Toplevel(self.widget)
        tw.wm_overrideredirect(True)
        tw.wm_geometry(f"+{x}+{y}")
        tk.Label(tw, text=self.text, bg=C["surface0"], fg=C["text"],
                 font=(UI_FONT, 9), padx=8, pady=4, justify="left",
                 relief="solid", borderwidth=1).pack()

    def _hide(self, _e=None):
        self._cancel()
        if self._tip:
            self._tip.destroy()
            self._tip = None
