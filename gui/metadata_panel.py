"""Sidebar panel for per-sample process metadata."""
from __future__ import annotations

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from core.constants import APP_TITLE
from core.metadata import format_value, import_table, make_key, parse_value

from .theme import C


class MetadataPanel(ttk.Frame):
    """Edits metadata of the current target sample(s); every image of a
    sample shares it.

    With several samples selected, typing in a field sets it on all of
    them; fields whose values differ between them show as 'mixed'.
    """

    def __init__(self, master, app):
        super().__init__(master)
        self.app = app
        self._targets: list[str] = []
        self._vars: dict[str, tk.StringVar] = {}
        self._entries: dict[str, ttk.Entry] = {}
        self._mixed: dict[str, ttk.Label] = {}
        self._loading = False

        self.lbl_target = ttk.Label(self, style="Dim.TLabel", wraplength=320,
                                    justify="left")
        self.lbl_target.pack(anchor="w", pady=(0, 6))

        self.grid_f = ttk.Frame(self)
        self.grid_f.pack(fill="x")
        self.grid_f.columnconfigure(1, weight=1)

        row = ttk.Frame(self)
        row.pack(fill="x", pady=(8, 0))
        ttk.Button(row, text="Copy to all samples",
                   command=self._copy_to_all).pack(side="left", fill="x", expand=True)
        ttk.Button(row, text="Clear", command=self._clear).pack(
            side="left", padx=(4, 0))
        row2 = ttk.Frame(self)
        row2.pack(fill="x", pady=(4, 0))
        ttk.Button(row2, text="Import Excel/CSV...",
                   command=self._import).pack(side="left", fill="x", expand=True)
        ttk.Button(row2, text="Fields & units...",
                   command=self._edit_fields).pack(side="left", fill="x",
                                                   expand=True, padx=(4, 0))
        self.rebuild_fields()

    # ------------------------------------------------------------------
    def rebuild_fields(self):
        for w in self.grid_f.winfo_children():
            w.destroy()
        self._vars.clear()
        self._entries.clear()
        self._mixed.clear()
        for i, f in enumerate(self.app.meta_fields):
            ttk.Label(self.grid_f, text=f["label"], wraplength=150,
                      justify="left").grid(row=i, column=0, sticky="w", pady=2)
            var = tk.StringVar()
            ent = ttk.Entry(self.grid_f, textvariable=var, width=10)
            ent.grid(row=i, column=1, sticky="ew", padx=(6, 4), pady=2)
            unit = ttk.Label(self.grid_f, text=f.get("unit", ""),
                             style="Dim.TLabel", width=7)
            unit.grid(row=i, column=2, sticky="w")
            mixed = ttk.Label(self.grid_f, text="", foreground=C["peach"])
            mixed.grid(row=i, column=3, sticky="w")
            var.trace_add("write", lambda *_a, k=f["key"]: self._on_edit(k))
            self._vars[f["key"]] = var
            self._entries[f["key"]] = ent
            self._mixed[f["key"]] = mixed
        self.load_targets(self._targets)

    def load_targets(self, samples: list[str]):
        self._targets = [s for s in samples if s]
        n = len(self._targets)
        if n == 0:
            self.lbl_target.configure(
                text="Select a sample or image in the queue (or pick an image) "
                     "to edit its sample's metadata.")
        elif n == 1:
            k = len(self.app.sample_images(self._targets[0]))
            self.lbl_target.configure(
                text=f"Sample: {self._targets[0]}"
                     + (f"  ({k} image{'s' if k != 1 else ''})" if k else ""))
        else:
            self.lbl_target.configure(
                text=f"{n} samples selected - edits apply to all of them.")

        self._loading = True
        try:
            for key, var in self._vars.items():
                vals = {format_value(self.app.sample_meta.get(s, {}).get(key))
                        for s in self._targets}
                var.set(vals.pop() if len(vals) == 1 else "")
                self._mixed[key].configure(text="mixed" if len(vals) > 1 else "")
                self._entries[key].configure(
                    state="normal" if n else "disabled", style="TEntry")
        finally:
            self._loading = False

    def _on_edit(self, key: str):
        if self._loading or not self._targets:
            return
        text = self._vars[key].get()
        ent = self._entries[key]
        if not text.strip():
            value = None
        else:
            value = parse_value(text)
            if value is None:
                ent.configure(style="Invalid.TEntry")
                return
        ent.configure(style="TEntry")
        self._mixed[key].configure(text="")
        self.app.set_metadata(self._targets, {key: value})

    # ------------------------------------------------------------------
    def _current_values(self) -> dict:
        out = {}
        for key, var in self._vars.items():
            v = parse_value(var.get()) if var.get().strip() else None
            if v is not None:
                out[key] = v
        return out

    def _copy_to_all(self):
        vals = self._current_values()
        samples = list(self.app.all_samples())
        if not vals:
            messagebox.showinfo(APP_TITLE, "Fill in at least one field first.")
            return
        if not samples:
            messagebox.showinfo(APP_TITLE, "There are no images in the queue.")
            return
        labels = {f["key"]: f["label"] for f in self.app.meta_fields}
        if not messagebox.askyesno(
            APP_TITLE,
            f"Set these values on all {len(samples)} sample(s)?\n\n"
            + "\n".join(f"{labels.get(k, k)} = {format_value(v)}"
                        for k, v in vals.items()),
            parent=self,
        ):
            return
        self.app.set_metadata(samples, vals)
        self.load_targets(self._targets)

    def _clear(self):
        if not self._targets:
            return
        if not messagebox.askyesno(
            APP_TITLE,
            f"Clear all metadata of {len(self._targets)} sample(s)?", parent=self,
        ):
            return
        self.app.set_metadata(self._targets,
                              {f["key"]: None for f in self.app.meta_fields})
        self.load_targets(self._targets)

    def _import(self):
        samples = self.app.all_samples()
        if not samples:
            messagebox.showinfo(APP_TITLE, "Add images to the queue first.")
            return
        fp = filedialog.askopenfilename(
            title="Import metadata table",
            filetypes=[("Excel / CSV", "*.xlsx *.XLSX *.xlsm *.csv *.CSV *.txt"),
                       ("All files", "*")],
        )
        if not fp:
            return
        try:
            found, report = import_table(fp, self.app.meta_fields, samples)
        except Exception as e:  # noqa: BLE001 - show any parse error to the user
            messagebox.showerror(APP_TITLE, f"Could not read the file:\n{e}")
            return
        for line in report:
            self.app._log(f"Import: {line}")
        if not found:
            messagebox.showwarning(APP_TITLE, "Nothing imported.\n\n" + "\n".join(report))
            return
        if not messagebox.askyesno(
            APP_TITLE, "\n".join(report) + "\n\nApply these values?", parent=self,
        ):
            return
        for smp, vals in found.items():
            self.app.set_metadata([smp], vals)
        self.load_targets(self._targets)

    def _edit_fields(self):
        FieldsDialog(self, self.app)


class FieldsDialog(tk.Toplevel):
    """Rename fields, change units, add or remove fields."""

    def __init__(self, master, app):
        super().__init__(master)
        self.app = app
        self.title("Metadata fields & units")
        self.configure(bg=C["bg"])
        self.transient(master.winfo_toplevel())
        self.resizable(False, False)

        outer = ttk.Frame(self, padding=12)
        outer.pack(fill="both", expand=True)
        ttk.Label(
            outer, style="Dim.TLabel", wraplength=380, justify="left",
            text="Units are labels only - values are stored exactly as typed. "
                 "Match them to your Excel column headers.",
        ).pack(anchor="w", pady=(0, 8))

        self.rows_f = ttk.Frame(outer)
        self.rows_f.pack(fill="x")
        ttk.Label(self.rows_f, text="Field", style="Accent.TLabel").grid(
            row=0, column=0, sticky="w")
        ttk.Label(self.rows_f, text="Unit", style="Accent.TLabel").grid(
            row=0, column=1, sticky="w", padx=(6, 0))
        self._rows: list[dict] = []
        for f in app.meta_fields:
            self._add_row(f["label"], f.get("unit", ""), f["key"])

        btns = ttk.Frame(outer)
        btns.pack(fill="x", pady=(10, 0))
        ttk.Button(btns, text="+ Add field",
                   command=lambda: self._add_row("", "", None)).pack(side="left")
        ttk.Button(btns, text="Cancel", command=self.destroy).pack(side="right")
        ttk.Button(btns, text="Save", style="Primary.TButton",
                   command=self._save).pack(side="right", padx=(0, 6))

        self.grab_set()
        self.bind("<Escape>", lambda _e: self.destroy())

    def _add_row(self, label, unit, key):
        r = len(self._rows) + 1
        lv, uv = tk.StringVar(value=label), tk.StringVar(value=unit)
        e1 = ttk.Entry(self.rows_f, textvariable=lv, width=30)
        e2 = ttk.Entry(self.rows_f, textvariable=uv, width=10)
        row = {"label": lv, "unit": uv, "key": key, "removed": False}
        b = ttk.Button(self.rows_f, text="x", width=2)
        widgets = (e1, e2, b)
        b.configure(command=lambda: self._remove_row(row, widgets))
        e1.grid(row=r, column=0, sticky="ew", pady=2)
        e2.grid(row=r, column=1, sticky="ew", padx=(6, 0), pady=2)
        b.grid(row=r, column=2, padx=(6, 0), pady=2)
        self._rows.append(row)
        if not label:
            e1.focus_set()

    def _remove_row(self, row, widgets):
        row["removed"] = True
        for w in widgets:
            w.grid_remove()

    def _save(self):
        fields, taken = [], set()
        for r in self._rows:
            label = r["label"].get().strip()
            if r["removed"] or not label:
                continue
            key = r["key"] or make_key(label, taken | {
                x["key"] for x in self._rows if x["key"]})
            taken.add(key)
            fields.append({"key": key, "label": label, "unit": r["unit"].get().strip()})
        if not fields:
            messagebox.showerror(APP_TITLE, "Keep at least one field.", parent=self)
            return
        self.app.set_meta_fields(fields)
        self.destroy()
