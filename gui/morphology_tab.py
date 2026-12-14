"""'Pore Morphology' tab: K-means / GMM pore classes + descriptive statistics."""
from __future__ import annotations

import threading
import traceback
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from core.constants import APP_TITLE
from core.morphology import (
    MorphologyError, MorphSettings, lock_file_for, run_on_file,
)

from .theme import C

GMM_K_CHOICES = ("auto", "2", "3")
_STAT_COLS = ("n", "min", "max", "median", "mean", "std", "info")


def _f(v, digits=4):
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.{digits}g}" if abs(v) >= 1e4 or (v and abs(v) < 1e-3) else f"{v:.{digits}f}".rstrip("0").rstrip(".")
    return str(v)


class MorphologyTab(ttk.Frame):
    def __init__(self, master, app):
        super().__init__(master)
        self.app = app
        self._fig = None
        self._canvas = None
        self._toolbar = None

        self.var_source = tk.StringVar(value="current")
        self.var_xlsx = tk.StringVar()
        self.var_min_area = tk.DoubleVar(value=50)
        self.var_border = tk.BooleanVar(value=True)
        self.var_km_k = tk.IntVar(value=2)
        self.var_gmm_k = tk.StringVar(value="auto")
        self.var_msg = tk.StringVar(
            value="Analyses the pores in 'All Detections' of a batch_results.xlsx.")

        self._build()

    # ------------------------------------------------------------------
    def _build(self):
        ctl = ttk.Frame(self, padding=(8, 6))
        ctl.pack(fill="x")

        r1 = ttk.Frame(ctl)
        r1.pack(fill="x")
        ttk.Label(r1, text="Source:", style="Accent.TLabel").pack(side="left")
        ttk.Radiobutton(r1, text="Current batch results", value="current",
                        variable=self.var_source).pack(side="left", padx=(8, 0))
        ttk.Radiobutton(r1, text="Excel file", value="file",
                        variable=self.var_source).pack(side="left", padx=(12, 4))
        ttk.Entry(r1, textvariable=self.var_xlsx).pack(side="left", fill="x",
                                                      expand=True)
        ttk.Button(r1, text="...", width=3, command=self._browse).pack(
            side="left", padx=(3, 0))

        r2 = ttk.Frame(ctl)
        r2.pack(fill="x", pady=(6, 0))
        ttk.Label(r2, text="Min area").pack(side="left")
        ttk.Spinbox(r2, textvariable=self.var_min_area, from_=0, to=1_000_000,
                    increment=10, width=7).pack(side="left", padx=(4, 0))
        ttk.Label(r2, text="px").pack(side="left", padx=(2, 12))
        ttk.Checkbutton(r2, text="Exclude pores touching the image border",
                        variable=self.var_border).pack(side="left", padx=(0, 12))
        ttk.Label(r2, text="K-means k").pack(side="left")
        ttk.Spinbox(r2, textvariable=self.var_km_k, from_=2, to=6,
                    width=4).pack(side="left", padx=(4, 12))
        ttk.Label(r2, text="GMM k").pack(side="left")
        ttk.Combobox(r2, textvariable=self.var_gmm_k, values=GMM_K_CHOICES,
                     state="readonly", width=6).pack(side="left", padx=(4, 12))
        self.btn_run = ttk.Button(r2, text="Run analysis", style="Primary.TButton",
                                  command=self.run)
        self.btn_run.pack(side="left")

        self.lbl_msg = ttk.Label(ctl, textvariable=self.var_msg, style="Dim.TLabel",
                                 wraplength=900, justify="left")
        self.lbl_msg.pack(anchor="w", pady=(6, 0))
        ctl.bind("<Configure>", lambda e: self.lbl_msg.configure(
            wraplength=max(200, e.width - 20)))

        body = ttk.PanedWindow(self, orient="horizontal")
        body.pack(fill="both", expand=True)

        tree_f = ttk.Frame(body)
        self.tree = ttk.Treeview(tree_f, columns=_STAT_COLS, show="tree headings")
        self.tree.heading("#0", text="Item")
        self.tree.column("#0", width=210, stretch=True)
        for c, w in zip(_STAT_COLS, (45, 60, 60, 60, 60, 60, 230)):
            self.tree.heading(c, text="std (ddof=1)" if c == "std" else c)
            self.tree.column(c, width=w, anchor="w" if c == "info" else "e",
                             stretch=c == "info")
        vs = ttk.Scrollbar(tree_f, orient="vertical", command=self.tree.yview)
        hs = ttk.Scrollbar(tree_f, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=vs.set, xscrollcommand=hs.set)
        vs.pack(side="right", fill="y")
        hs.pack(side="bottom", fill="x")
        self.tree.pack(side="left", fill="both", expand=True)
        body.add(tree_f, weight=1)

        self.fig_frame = ttk.Frame(body)
        self._placeholder = ttk.Label(
            self.fig_frame, style="Dim.TLabel",
            text="Run the analysis to see the figure here.")
        self._placeholder.pack(expand=True)
        body.add(self.fig_frame, weight=1)

    def _browse(self):
        p = filedialog.askopenfilename(
            title="Select batch_results.xlsx",
            filetypes=[("Excel", "*.xlsx *.XLSX"), ("All files", "*")])
        if p:
            self.var_xlsx.set(p)
            self.var_source.set("file")

    # ------------------------------------------------------------------
    def settings_dict(self) -> dict:
        return {"morph_min_area": self._safe(self.var_min_area, 50),
                "morph_border": bool(self.var_border.get()),
                "morph_kmeans_k": self._safe(self.var_km_k, 2),
                "morph_gmm_k": self.var_gmm_k.get(),
                "morph_xlsx": self.var_xlsx.get()}

    def apply_settings(self, d: dict):
        self.var_min_area.set(d.get("morph_min_area", 50))
        self.var_border.set(d.get("morph_border", True))
        self.var_km_k.set(d.get("morph_kmeans_k", 2))
        gk = str(d.get("morph_gmm_k", "auto"))
        self.var_gmm_k.set(gk if gk in GMM_K_CHOICES else "auto")
        self.var_xlsx.set(d.get("morph_xlsx", ""))

    @staticmethod
    def _safe(var, default):
        try:
            return var.get()
        except (tk.TclError, ValueError):
            return default

    def _message(self, text, error=False):
        self.var_msg.set(text)
        self.lbl_msg.configure(style="Error.TLabel" if error else "Dim.TLabel")

    # ------------------------------------------------------------------
    # Run (snapshot on the UI thread -> worker -> results via app queue)
    # ------------------------------------------------------------------
    def run(self):
        app = self.app
        if app._worker and app._worker.is_alive():
            messagebox.showinfo(APP_TITLE, "Wait for the running task to finish.")
            return
        try:
            s = MorphSettings(min_area=float(self.var_min_area.get()),
                              exclude_border=bool(self.var_border.get()),
                              kmeans_k=int(self.var_km_k.get()),
                              gmm_k=self.var_gmm_k.get())
        except (tk.TclError, ValueError):
            messagebox.showerror(APP_TITLE, "Check the settings: min area and "
                                            "K-means k must be numbers.")
            return
        if not 2 <= s.kmeans_k <= 6:
            messagebox.showerror(APP_TITLE, "K-means k must be between 2 and 6.")
            return

        regenerate = None
        if self.var_source.get() == "file":
            path = Path(self.var_xlsx.get().strip())
            if not path.is_file():
                messagebox.showerror(APP_TITLE, "Select an existing batch_results.xlsx.")
                return
        else:
            paths = app._queue_paths() or list(app._results_by_path)
            results = [app._results_by_path[p] for p in paths
                       if p in app._results_by_path]
            if not results:
                messagebox.showinfo(
                    APP_TITLE, "There are no batch results yet. Run the batch "
                               "first, or choose 'Excel file' and load a "
                               "batch_results.xlsx.")
                return
            out = app.var_output.get().strip()
            if not out:
                messagebox.showerror(APP_TITLE, "Set the Output dir: the analysis "
                                                "writes into its batch_results.xlsx.")
                return
            path = Path(out) / "batch_results.xlsx"
            regenerate = (out, list(results), app._collect_params(),
                          app._export_info(paths))

        lock = lock_file_for(path)
        if lock and not messagebox.askyesno(
            APP_TITLE,
            f"{path.name} seems to be open in another program (Excel/LibreOffice).\n\n"
            "The analysis writes new sheets into it; if that program saves the "
            "file afterwards it will overwrite them. Close it there first.\n\n"
            "Continue anyway?",
        ):
            return

        self._message(f"Running on {path} ...")
        app._set_busy(True)
        self.btn_run.configure(state="disabled")
        app._worker = threading.Thread(target=self._worker,
                                       args=(path, s, regenerate), daemon=True)
        app._worker.start()

    def _worker(self, path, s, regenerate):
        app = self.app
        try:
            if regenerate:
                from core.io import write_batch_xlsx
                out, results, params, info = regenerate
                app._progress_ts(1, "Writing batch_results.xlsx from current results...")
                written = write_batch_xlsx(out, results, params, app._log_ts,
                                           metadata=info["meta"],
                                           samples=info["samples"])
                if written is None:
                    raise MorphologyError("Could not write batch_results.xlsx "
                                          "(is openpyxl installed?).")
                path = Path(written)
            res, fig, png = run_on_file(path, s, app._progress_ts)
            app._progress_ts(100, "Pore morphology done")
            app._msg_queue.put(("morph_done", (res, fig)))
        except MorphologyError as e:
            app._msg_queue.put(("morph_error", (str(e), None)))
        except Exception as e:  # noqa: BLE001 - show anything else too
            app._msg_queue.put(("morph_error", (f"{type(e).__name__}: {e}",
                                                traceback.format_exc())))

    # called on the UI thread from App._poll_queue
    def on_error(self, msg, tb):
        self.btn_run.configure(state="normal")
        self._message(msg, error=True)
        if tb:
            self.app._log("Pore morphology failed:\n" + tb)
        else:
            self.app._log("Pore morphology: " + msg.replace("\n", " "))
        messagebox.showwarning(APP_TITLE, msg)

    def on_done(self, res, fig):
        self.btn_run.configure(state="normal")
        prep = res["prep"]
        ns = len(res["sample_names"])
        msg = (f"{prep['n']} pores analysed in {len(res['image_names'])} image(s)"
               + (f" of {ns} samples" if ns else "") + "  -  "
               f"K-means k={res['kmeans']['k']}, GMM k={res['gmm']['k']}.   "
               f"Saved: {res['xlsx_path']}  +  {Path(res['png_path']).name}")
        if res["notes"]:
            msg += "\nNote: " + "  ".join(res["notes"])
        self._message(msg)
        self.app._log(f"Pore morphology -> {res['xlsx_path']}, {res['png_path']}")
        for note in res["notes"]:
            self.app._log("  " + note)
        self._fill_tree(res)
        self._show_figure(fig)

    # ------------------------------------------------------------------
    def _fill_tree(self, res):
        t = self.tree
        t.delete(*t.get_children())

        def node(parent, text, values=(), open_=False):
            vals = list(values) + [""] * (len(_STAT_COLS) - len(values))
            return t.insert(parent, "end", text=text, values=vals, open=open_)

        def stat_rows(parent, st):
            for var in ("circularity", "area_px", "perimeter_px"):
                d = st[var]
                node(parent, var, [d["n"], _f(d["min"]), _f(d["max"]),
                                   _f(d["median"]), _f(d["mean"]), _f(d["std"])])

        prep = res["prep"]
        d = node("", "Data", open_=True)
        node(d, "Detections in sheet", [prep["n_total"]])
        node(d, f"Dropped: area < {prep['settings'].min_area:g} px", [prep["n_small"]])
        node(d, "Dropped: touching border", [prep["n_border"]])
        node(d, "Analysed pores", [prep["n"]])
        for note in res["notes"]:
            node(d, "Note", ["", "", "", "", "", "", note])

        b = node("", "Batch (all pores)", open_=True)
        stat_rows(b, res["batch_stats"])

        if res["sample_names"]:
            s_root = node("", f"Per sample ({len(res['sample_names'])})", open_=True)
            for sn in res["sample_names"]:
                info = res["sample_info"][sn]
                txt = f"{info['n_images']} image(s)"
                if info["od_pct"] is not None:
                    txt += f", pooled OD {info['od_pct']:.2f}%"
                stat_rows(node(s_root, sn, ["", "", "", "", "", "", txt]),
                          res["sample_stats"][sn])

        im_root = node("", f"Per image ({len(res['image_names'])})")
        for im in res["image_names"]:
            stat_rows(node(im_root, im), res["image_stats"][im])

        for key, label in (("kmeans", "K-means"), ("gmm", "GMM")):
            blk = res[key]
            extra = (f"chosen by {blk['method']}" if key == "gmm" else
                     "n_init=50, random_state=0")
            m = node("", f"{label} clusters (k={blk['k']})",
                     ["", "", "", "", "", "", extra], open_=True)
            for c in blk["summary"]:
                info = (f"{c['share_pores'] * 100:.1f}% of pores, "
                        f"{c['share_area'] * 100:.1f}% of pore area")
                if "n_uncertain" in c:
                    info += f", {c['n_uncertain']} uncertain"
                stat_rows(node(m, c["class"], [c["n"], "", "", "", "", "", info]),
                          c["stats"])
            if blk["per_sample"]:
                per = node(m, "Per sample: pores / area share by class")
                for r in blk["per_sample"]:
                    info = "   ".join(
                        f"{nm}: {r[f'n_{nm}']} ({r[f'area_share_{nm}'] * 100:.0f}%)"
                        for nm in blk["names"])
                    od = (f"OD {r['od_pct']:.2f}%  "
                          if r["od_pct"] is not None else "")
                    node(per, r["sample"], [r["n_pores"], "", "", "", "", "",
                                            od + info])
            per = node(m, "Per image: pores / area share by class")
            for r in blk["per_image"]:
                info = "   ".join(
                    f"{nm}: {r[f'n_{nm}']} ({r[f'area_share_{nm}'] * 100:.0f}%)"
                    for nm in blk["names"])
                od = f"OD {r['od_pct']:.2f}%  " if r["od_pct"] is not None else ""
                node(per, r["image"], [r["n_pores"], "", "", "", "", "", od + info])
            sp = blk["spearman"]
            if sp is None:
                txt = "not computed (needs >= 5 images with optical density)"
            elif sp["rho"] is None:
                txt = f"undefined ({sp['why']})"
            else:
                txt = (f"{sp['x']} vs optical density: rho = {sp['rho']:.3f}, "
                       f"p = {sp['p']:.3g}  ({sp['n_images']} images)")
            node(m, "Spearman correlation", ["", "", "", "", "", "", txt])

        sel = res["selection"]
        ms = node("", "Model selection")
        for k, v in sel["silhouette"].items():
            node(ms, f"K-means k={k}", ["", "", "", "", "", "",
                                        f"silhouette {v:.3f}"])
        for k, v in sel["bic"].items():
            ll = sel["loio"].get(k)
            node(ms, f"GMM k={k}", ["", "", "", "", "", "",
                                    f"BIC {v:.1f}" + (f",  held-out log-lik/pore "
                                                      f"{ll:.3f}" if ll is not None else "")])

    def _show_figure(self, fig):
        from matplotlib.backends.backend_tkagg import (
            FigureCanvasTkAgg, NavigationToolbar2Tk,
        )
        if self._canvas is not None:
            # tear the old figure down here, on the UI thread (its Tk images
            # and variables must not be garbage-collected in a worker thread)
            self._fig.clear()            # while its toolbar still exists
            self._toolbar.destroy()
            self._canvas.get_tk_widget().destroy()
            self._canvas = self._toolbar = self._fig = None
            import gc
            gc.collect()
        self._placeholder.pack_forget()
        self._fig = fig
        self._canvas = FigureCanvasTkAgg(fig, master=self.fig_frame)
        self._toolbar = NavigationToolbar2Tk(self._canvas, self.fig_frame,
                                             pack_toolbar=False)
        self._toolbar.configure(background=C["mantle"])
        self._toolbar.pack(side="bottom", fill="x")
        self._canvas.get_tk_widget().pack(fill="both", expand=True)
        self._canvas.draw_idle()
