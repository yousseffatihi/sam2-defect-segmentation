"""Modern dark theme (Catppuccin Mocha palette) for all ttk widgets."""
import sys
import tkinter as tk
from tkinter import ttk

# Segoe UI / Consolas only exist on Windows; pick native equivalents elsewhere.
if sys.platform == "win32":
    UI_FONT, MONO_FONT = "Segoe UI", "Consolas"
elif sys.platform == "darwin":
    UI_FONT, MONO_FONT = "Helvetica Neue", "Menlo"
else:
    # Tk guarantees these aliases even without Xft (e.g. conda's default tk).
    UI_FONT, MONO_FONT = "Helvetica", "Courier"

C = {
    "bg":       "#1e1e2e",
    "mantle":   "#181825",
    "crust":    "#11111b",
    "surface0": "#313244",
    "surface1": "#45475a",
    "surface2": "#585b70",
    "overlay0": "#6c7086",
    "overlay1": "#7f849c",
    "text":     "#cdd6f4",
    "subtext0": "#a6adc8",
    "subtext1": "#bac2de",
    "blue":     "#89b4fa",
    "green":    "#a6e3a1",
    "yellow":   "#f9e2af",
    "red":      "#f38ba8",
    "teal":     "#94e2d5",
    "mauve":    "#cba6f7",
    "peach":    "#fab387",
    "sky":      "#89dceb",
    "lavender": "#b4befe",
    "sapphire": "#74c7ec",
    "maroon":   "#eba0ac",
}


def setup_theme(root: tk.Tk) -> ttk.Style:
    root.configure(bg=C["bg"])
    s = ttk.Style(root)
    s.theme_use("clam")

    # Base
    s.configure(".",
                background=C["bg"], foreground=C["text"],
                fieldbackground=C["surface0"], bordercolor=C["surface1"],
                darkcolor=C["mantle"], lightcolor=C["surface1"],
                troughcolor=C["mantle"],
                selectbackground=C["blue"], selectforeground=C["crust"],
                insertcolor=C["text"],
                font=(UI_FONT, 9), relief="flat")

    # Frame / LabelFrame
    s.configure("TFrame", background=C["bg"])
    s.configure("TLabelframe", background=C["bg"], bordercolor=C["surface2"])
    s.configure("TLabelframe.Label",
                background=C["bg"], foreground=C["blue"],
                font=(UI_FONT, 9, "bold"))

    # Labels
    s.configure("TLabel", background=C["bg"], foreground=C["text"])
    s.configure("Dim.TLabel", background=C["bg"], foreground=C["overlay1"])
    s.configure("Success.TLabel", background=C["bg"], foreground=C["green"])
    s.configure("Warn.TLabel", background=C["bg"], foreground=C["yellow"])
    s.configure("Error.TLabel", background=C["bg"], foreground=C["red"])
    s.configure("Accent.TLabel",
                background=C["bg"], foreground=C["blue"],
                font=(UI_FONT, 9, "bold"))

    # Standard button
    s.configure("TButton",
                background=C["surface1"], foreground=C["text"],
                bordercolor=C["surface2"], focuscolor=C["blue"],
                padding=(8, 4))
    s.map("TButton",
          background=[("active", C["surface2"]), ("pressed", C["overlay0"]),
                      ("disabled", C["surface0"])],
          foreground=[("disabled", C["overlay0"])])

    # Primary (Run)
    s.configure("Primary.TButton",
                background=C["blue"], foreground=C["crust"],
                font=(UI_FONT, 10, "bold"), padding=(10, 6))
    s.map("Primary.TButton",
          background=[("active", C["sapphire"]), ("pressed", C["lavender"]),
                      ("disabled", C["surface1"])],
          foreground=[("disabled", C["overlay0"])])

    # Success (Apply & Save)
    s.configure("Success.TButton",
                background=C["green"], foreground=C["crust"],
                font=(UI_FONT, 9, "bold"), padding=(8, 4))
    s.map("Success.TButton",
          background=[("active", C["teal"]), ("pressed", "#7dc4a8"),
                      ("disabled", C["surface1"])],
          foreground=[("disabled", C["overlay0"])])

    # Warn (Near-Miss)
    s.configure("Warn.TButton",
                background=C["yellow"], foreground=C["crust"],
                font=(UI_FONT, 9), padding=(8, 4))
    s.map("Warn.TButton",
          background=[("active", C["peach"]), ("pressed", "#e6b87a"),
                      ("disabled", C["surface1"])],
          foreground=[("disabled", C["overlay0"])])

    # SAM2 button
    s.configure("SAM2.TButton",
                background=C["mauve"], foreground=C["crust"],
                font=(UI_FONT, 9, "bold"), padding=(8, 4))
    s.map("SAM2.TButton",
          background=[("active", C["lavender"]), ("pressed", C["blue"]),
                      ("disabled", C["surface1"])],
          foreground=[("disabled", C["overlay0"])])

    # Compact variants for the tool options bar
    for name, base in (("Bar", "TButton"), ("WarnBar", "Warn.TButton"),
                       ("SuccessBar", "Success.TButton")):
        s.configure(f"{name}.TButton", padding=(6, 3))
        s.map(f"{name}.TButton", **{k: v for k, v in (
            ("background", s.map(base, "background")),
            ("foreground", s.map(base, "foreground"))) if v})
    s.configure("WarnBar.TButton", background=C["yellow"], foreground=C["crust"])
    s.configure("SuccessBar.TButton", background=C["green"], foreground=C["crust"],
                font=(UI_FONT, 9, "bold"))

    # Entry
    s.configure("TEntry",
                fieldbackground=C["surface0"], foreground=C["text"],
                insertcolor=C["text"], bordercolor=C["surface1"], padding=(4, 2))
    s.map("TEntry", bordercolor=[("focus", C["blue"])])
    s.configure("Invalid.TEntry", bordercolor=C["red"], lightcolor=C["red"],
                fieldbackground=C["surface0"], foreground=C["red"])
    s.map("Invalid.TEntry", bordercolor=[("focus", C["red"])])

    # Combobox
    s.configure("TCombobox",
                fieldbackground=C["surface0"], foreground=C["text"],
                selectbackground=C["surface0"], selectforeground=C["text"],
                arrowcolor=C["text"], bordercolor=C["surface1"])
    s.map("TCombobox",
          fieldbackground=[("readonly", C["surface0"])],
          selectbackground=[("readonly", C["surface0"])],
          bordercolor=[("focus", C["blue"])])

    # Spinbox
    s.configure("TSpinbox",
                fieldbackground=C["surface0"], foreground=C["text"],
                arrowcolor=C["text"], bordercolor=C["surface1"])
    s.map("TSpinbox", bordercolor=[("focus", C["blue"])])

    # Checkbutton
    s.configure("TCheckbutton",
                background=C["bg"], foreground=C["text"],
                indicatorbackground=C["surface0"], focuscolor="")
    s.map("TCheckbutton",
          indicatorbackground=[("selected", C["blue"]), ("active", C["surface1"])],
          indicatorforeground=[("selected", C["crust"])])

    # Radiobutton
    s.configure("TRadiobutton",
                background=C["bg"], foreground=C["text"],
                indicatorbackground=C["surface0"], focuscolor="")
    s.map("TRadiobutton",
          indicatorbackground=[("selected", C["blue"]), ("active", C["surface1"])])

    # Progressbar
    s.configure("TProgressbar",
                troughcolor=C["surface0"], background=C["blue"],
                bordercolor=C["surface0"],
                lightcolor=C["blue"], darkcolor=C["sapphire"])

    # Notebook
    s.configure("TNotebook",
                background=C["mantle"], bordercolor=C["surface0"],
                tabmargins=(0, 0, 0, 0))
    s.configure("TNotebook.Tab",
                background=C["surface0"], foreground=C["subtext0"],
                padding=(12, 6), font=(UI_FONT, 9))
    s.map("TNotebook.Tab",
          background=[("selected", C["bg"]), ("active", C["surface1"])],
          foreground=[("selected", C["text"])],
          font=[("selected", (UI_FONT, 9, "bold"))])

    # Treeview
    s.configure("Treeview",
                background=C["surface0"], foreground=C["text"],
                fieldbackground=C["surface0"], bordercolor=C["surface1"],
                rowheight=24)
    s.configure("Treeview.Heading",
                background=C["mantle"], foreground=C["subtext0"],
                font=(UI_FONT, 9, "bold"), relief="flat")
    s.map("Treeview",
          background=[("selected", C["blue"])],
          foreground=[("selected", C["crust"])])
    s.map("Treeview.Heading",
          background=[("active", C["surface0"])])

    # Scrollbar
    s.configure("TScrollbar",
                background=C["surface0"], troughcolor=C["mantle"],
                arrowcolor=C["overlay1"], relief="flat", width=8,
                bordercolor=C["surface0"])
    s.map("TScrollbar",
          background=[("active", C["surface2"]), ("pressed", C["overlay1"])])

    # Scale (sensitivity slider)
    s.configure("TScale",
                background=C["bg"], troughcolor=C["surface0"],
                slidercolor=C["blue"])
    s.map("TScale", slidercolor=[("active", C["sapphire"])])

    # Separator
    s.configure("TSeparator", background=C["surface1"])

    # Sashes of the resizable panes
    s.configure("TPanedwindow", background=C["mantle"])
    s.configure("Sash", sashthickness=5, gripcount=0, background=C["mantle"])

    # Bottom panel / status bar
    s.configure("Panel.TFrame", background=C["mantle"])
    s.configure("Status.TFrame", background=C["crust"])
    s.configure("Status.TLabel", background=C["crust"], foreground=C["subtext0"],
                font=(UI_FONT, 8))
    s.configure("Status.TButton", background=C["crust"], foreground=C["subtext0"],
                font=(UI_FONT, 8), padding=(6, 0), borderwidth=0)
    s.map("Status.TButton", background=[("active", C["surface0"])])

    # Scrolling over these must not silently change their value (the sidebar
    # scrolls with the wheel now).
    for cls in ("TCombobox", "TSpinbox"):
        for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            root.unbind_class(cls, seq)

    return s
