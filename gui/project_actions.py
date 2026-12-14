"""Project New / Open / Save / auto-save, mixed into the main App window."""
from __future__ import annotations

import threading
import time
import traceback
from pathlib import Path
from tkinter import filedialog, messagebox

import numpy as np

from core.constants import (
    APP_TITLE, IMAGE_EXTENSIONS, MAX_RECENT_PROJECTS, RECOVERY_FILE,
)
from core.metadata import default_fields
from core.models import PipelineResult
from core.pipeline import restore_arrays
from core.project import (
    PROJECT_EXT, encode_masks, png_to_mask, read_project, relative_to,
    resolve_image_path, result_from_dict, result_to_dict, write_project,
)

PROJECT_FILETYPES = [("SAM2 project", f"*{PROJECT_EXT}"), ("All files", "*")]
_EDIT_KEY = "__edit__"


class ProjectMixin:
    """Expects the App to provide the queue/result/edit state it serialises."""

    def _init_project_state(self):
        self.project_path: Path | None = None
        self._dirty = False                 # unsaved vs. the project file
        self._autosave_pending = False      # changed since the last auto-save
        self._suspend_dirty = 0
        self._mask_cache: dict = {}         # key -> (digest, png) of last save
        self._project_masks: dict = {}      # image path -> png from project file
        self._save_lock = threading.Lock()
        self._saves_running = 0
        self._autosave_job = None
        self._recent: list[str] = []

    # ------------------------------------------------------------------
    # Dirty state / title
    # ------------------------------------------------------------------
    def mark_dirty(self, *_):
        if self._suspend_dirty:
            return
        self._autosave_pending = True
        if not self._dirty:
            self._dirty = True
            self._update_title()

    def _set_clean(self):
        self._dirty = False
        self._update_title()

    def _update_title(self):
        name = self.project_path.stem if self.project_path else "Untitled"
        self.title(f"{name}{' *' if self._dirty else ''}  -  {APP_TITLE}")

    # ------------------------------------------------------------------
    # Snapshot -> file
    # ------------------------------------------------------------------
    def _project_snapshot(self, target: Path) -> tuple[dict, list]:
        """Collect everything to save (UI thread).  Mask arrays are passed by
        reference: result masks are never modified in place, and the edit
        mask is copied."""
        base = target.parent
        queue = [
            {"path": self.queue_tree.item(item, "tags")[0],
             "status": self.queue_tree.item(item, "values")[0]}
            for item in self._image_items()
        ]
        jobs, results = [], []
        for i, (path, res) in enumerate(self._results_by_path.items()):
            d = result_to_dict(res)
            src = None
            if not res.error:
                if res.combined_mask is not None:
                    src = res.combined_mask
                elif path in self._project_masks:
                    src = self._project_masks[path]
                elif res.saved_files:
                    p = (Path(res.saved_files[0]).parent
                         / f"{Path(path).stem}_sam2_mask.png")
                    src = p if p.exists() else None
            if src is not None:
                d["mask"] = f"masks/r{i}.png"
                jobs.append((d["mask"], path, src))
            results.append(d)

        edit = None
        if self._edit_active():
            res = self._edit_result
            edit = {
                "path": res.image_path,
                "image_w": res.image_w, "image_h": res.image_h,
                "pos": [list(p) for p in self._edit_pos],
                "neg": [list(p) for p in self._edit_neg],
                "dirty": self._edit_dirty,
                "boxes": (np.asarray(res.boxes).tolist()
                          if res.boxes is not None else None),
            }
            if self._edit_dirty:
                edit["mask"] = "masks/edit.png"
                jobs.append((edit["mask"], _EDIT_KEY, self._edit_mask.copy()))

        paths = {q["path"] for q in queue} | set(self._results_by_path)
        paths |= set(self.sample_override) | set(self._per_image_params)
        if self.var_image.get():
            paths.add(self.var_image.get())
        if edit:
            paths.add(edit["path"])

        data = {
            "settings": self._work_settings(),
            "paths": {p: relative_to(p, base) for p in sorted(paths)},
            # file sizes identify images when relinking moved files
            "file_sizes": {p: Path(p).stat().st_size for p in sorted(paths)
                           if Path(p).is_file()},
            "queue": queue,
            "per_image_params": self._per_image_params,
            "meta_fields": self.meta_fields,
            "sample_metadata": self.sample_meta,
            "sample_override": self.sample_override,
            "results": results,
            "edit": edit,
            "ui": {
                "selected": self._selected_queue_paths(),
                "tab": self.tabs.index("current") if self.tabs.tabs() else 0,
            },
        }
        return data, jobs

    def _save_project_to(self, path: Path, autosave=False, background=True):
        """Write the project.  Returns True when done synchronously."""
        data, jobs = self._project_snapshot(path)
        cache = dict(self._mask_cache)
        was_dirty = self._dirty
        self._autosave_pending = False
        if path == self.project_path:
            self._set_clean()
        self._saves_running += 1

        def work():
            with self._save_lock:
                members, new_cache = encode_masks(jobs, cache)
                write_project(path, data, members)
            return new_cache

        if not background:
            try:
                self._on_project_saved(path, autosave, work())
                return True
            except Exception:
                self._on_project_save_failed(path, autosave, was_dirty,
                                             traceback.format_exc())
                return False

        def bg():
            try:
                new_cache = work()
                self._msg_queue.put(("project_saved", (path, autosave, new_cache)))
            except Exception:
                self._msg_queue.put(("project_save_failed",
                                     (path, autosave, was_dirty,
                                      traceback.format_exc())))

        if not autosave:
            self.var_status.set(f"Saving {path.name}...")
        threading.Thread(target=bg, daemon=True).start()
        return False

    def _on_project_saved(self, path: Path, autosave: bool, new_cache: dict):
        self._saves_running = max(0, self._saves_running - 1)
        self._mask_cache.update(new_cache)
        for key, (_dg, png) in new_cache.items():
            if key in self._results_by_path:
                self._project_masks[key] = png
        stamp = time.strftime("%H:%M")
        if autosave:
            self.var_autosave_status.set(f"Auto-saved {stamp}")
        else:
            self.var_status.set(f"Project saved: {path.name}")
            self._log(f"Project saved -> {path}")
        if path != RECOVERY_FILE:
            RECOVERY_FILE.unlink(missing_ok=True)

    def _on_project_save_failed(self, path, autosave, was_dirty, tb):
        self._saves_running = max(0, self._saves_running - 1)
        self._autosave_pending = True
        if was_dirty or path == self.project_path:
            self._dirty = True
            self._update_title()
        self._log(f"Saving {path} failed:\n{tb}")
        if autosave:
            self.var_autosave_status.set("Auto-save FAILED - see log")
        else:
            messagebox.showerror(APP_TITLE, f"Could not save the project:\n\n"
                                            f"{tb.strip().splitlines()[-1]}")

    # ------------------------------------------------------------------
    # Menu commands
    # ------------------------------------------------------------------
    def save_project(self, background=True) -> bool:
        if self.project_path is None:
            return self.save_project_as(background)
        self._save_project_to(self.project_path, background=background)
        return True

    def save_project_as(self, background=True) -> bool:
        p = filedialog.asksaveasfilename(
            title="Save project as", defaultextension=PROJECT_EXT,
            filetypes=PROJECT_FILETYPES,
            initialfile=(self.project_path.name if self.project_path
                         else f"project{PROJECT_EXT}"),
        )
        if not p:
            return False
        path = Path(p)
        if path.suffix.lower() != PROJECT_EXT:
            path = path.with_name(path.name + PROJECT_EXT)
        self.project_path = path
        self._add_recent(path)
        self._dirty = True        # so _save_project_to marks it clean
        self._save_project_to(path, background=background)
        return True

    def _confirm_discard(self) -> bool:
        """Ask to save unsaved work.  False = the user cancelled."""
        if not self._dirty:
            return True
        ans = messagebox.askyesnocancel(
            APP_TITLE,
            f"Save changes to "
            f"{self.project_path.name if self.project_path else 'the untitled project'}?",
        )
        if ans is None:
            return False
        if ans:
            return self.save_project(background=False) and not self._dirty
        return True

    def _worker_busy(self) -> bool:
        if self._worker and self._worker.is_alive():
            messagebox.showinfo(APP_TITLE, "Wait for the running task to finish.")
            return True
        return False

    def new_project(self):
        if self._worker_busy() or not self._confirm_discard():
            return
        self._suspend_dirty += 1
        try:
            self._reset_workspace()
        finally:
            self._suspend_dirty -= 1
        self.project_path = None
        self._autosave_pending = False
        self._set_clean()
        RECOVERY_FILE.unlink(missing_ok=True)
        self._log("New project.")

    def open_project(self, path=None):
        if self._worker_busy() or not self._confirm_discard():
            return
        if path is None:
            path = filedialog.askopenfilename(title="Open project",
                                              filetypes=PROJECT_FILETYPES)
            if not path:
                return
        path = Path(path)
        try:
            data, members = read_project(path)
        except Exception as e:  # noqa: BLE001 - any read error goes to the user
            messagebox.showerror(APP_TITLE, f"Could not open {path.name}:\n{e}")
            self._recent = [r for r in self._recent if r != str(path)]
            self._rebuild_recent_menu()
            return
        self._load_project_data(data, members, path.parent)
        self.project_path = path
        self._add_recent(path)
        self._set_clean()
        self._log(f"Opened project {path}  (saved {data.get('saved_at', '?')})")

    def _add_recent(self, path: Path):
        s = str(path)
        self._recent = [s] + [r for r in self._recent if r != s]
        del self._recent[MAX_RECENT_PROJECTS:]
        self._rebuild_recent_menu()

    def _rebuild_recent_menu(self):
        m = self.menu_recent
        m.delete(0, "end")
        if not self._recent:
            m.add_command(label="(none)", state="disabled")
            return
        for r in self._recent:
            m.add_command(label=r, command=lambda p=r: self.open_project(p))
        m.add_separator()
        m.add_command(label="Clear list", command=self._clear_recent)

    def _clear_recent(self):
        self._recent = []
        self._rebuild_recent_menu()

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------
    def _resolve_paths(self, data: dict, base: Path) -> dict:
        sizes = data.get("file_sizes", {})

        def same_file(old, cand) -> bool:
            """Sizes match (or the project predates size recording)."""
            return old not in sizes or Path(cand).stat().st_size == sizes[old]

        mapping = {}
        for p, rel in data.get("paths", {}).items():
            q = resolve_image_path(p, rel, base)
            mapping[p] = q if Path(q).exists() and same_file(p, q) else p
        missing = [p for p, q in mapping.items()
                   if not Path(q).exists() or not same_file(p, q)]
        changed = [p for p in missing if Path(p).exists()]
        if changed:
            self._log("WARNING: these images changed on disk since the project "
                      "was saved (different file size):\n  "
                      + "\n  ".join(changed))
        if missing and messagebox.askyesno(
            APP_TITLE,
            f"{len(missing)} of {len(mapping)} image(s) of this project were "
            f"not found, e.g.\n{missing[0]}\n\n"
            "Locate the folder that now contains them?",
        ):
            d = filedialog.askdirectory(title="Folder containing the project images")
            if d:
                by_name: dict[str, list] = {}
                for f in Path(d).rglob("*"):
                    if f.suffix.lower() in IMAGE_EXTENSIONS:
                        by_name.setdefault(f.name, []).append(str(f))
                found, ambiguous = 0, []
                for p in missing:
                    cands = [c for c in by_name.get(Path(p).name, [])
                             if same_file(p, c)]
                    if len(cands) == 1:
                        mapping[p] = cands[0]
                        found += 1
                    elif len(cands) > 1:
                        # never guess between same-named files
                        ambiguous.append(Path(p).name)
                self._log(f"Relinked {found} of {len(missing)} missing image(s).")
                if ambiguous:
                    msg = ("Not relinked - several different files have the same "
                           "name and size:\n" + ", ".join(ambiguous))
                    self._log(msg)
                    messagebox.showwarning(APP_TITLE, msg)
        return mapping

    def _load_project_data(self, data: dict, members: dict, base: Path):
        mapping = self._resolve_paths(data, base)

        def m(p):
            return mapping.get(p, p)

        self._suspend_dirty += 1
        try:
            self._reset_workspace()
            settings = dict(data.get("settings", {}))
            if settings.get("image"):
                settings["image"] = m(settings["image"])
            self._apply_work_settings(settings)

            self._per_image_params = {m(k): v for k, v in
                                      data.get("per_image_params", {}).items()}
            self.meta_fields = data.get("meta_fields") or default_fields()
            self.sample_override = {m(k): v for k, v in
                                    data.get("sample_override", {}).items()}
            if "sample_metadata" in data:
                self.sample_meta = dict(data["sample_metadata"])
            else:                         # version 1: metadata per image path
                self._migrate_path_metadata(
                    {m(k): v for k, v in data.get("metadata", {}).items()})
            self.metadata_panel.rebuild_fields()

            for r in data.get("results", []):
                res = result_from_dict(r)
                res.image_path = m(res.image_path)
                self._results_by_path[res.image_path] = res
                if r.get("mask") in members:
                    self._project_masks[res.image_path] = members[r["mask"]]

            for q in data.get("queue", []):
                p = m(q["path"])
                self._add_paths_to_queue([p], log=False, check_dupes=False)
                status = q.get("status", "pending")
                if status.startswith("Done") or "error" in status.lower():
                    self._set_queue_status(p, status)
            self._on_mode_change()

            self._restore_edit_session(data.get("edit"), members, m)

            ui = data.get("ui", {})
            sel = [m(p) for p in ui.get("selected", [])]
            if self._edit_result is not None:
                sel = [self._edit_result.image_path]
            items = [i for i in map(self._queue_item_for_path, sel) if i]
            if items:
                self.queue_tree.selection_set(items)
                self.queue_tree.see(items[0])
            try:
                self.tabs.select(int(ui.get("tab", 0)))
            except Exception:  # noqa: BLE001 - stale tab index
                pass
            self._refresh_metadata_targets()
        finally:
            self._suspend_dirty -= 1
        self._mask_cache.clear()
        self._autosave_pending = False

    def _restore_edit_session(self, edit, members, m):
        if not edit:
            return
        path = m(edit["path"])
        if not Path(path).exists():
            return
        res = self._results_by_path.get(path)
        if res is None:                   # edit started from a preview
            res = PipelineResult(image_path=path, image_name=Path(path).name,
                                 image_w=edit.get("image_w", 0),
                                 image_h=edit.get("image_h", 0))
            if edit.get("boxes") is not None:
                res.boxes = np.asarray(edit["boxes"], np.float32).reshape(-1, 4)
            from PIL import Image
            res.image_rgb = np.array(Image.open(path).convert("RGB"))
        elif not self._restore_result(res)[0]:
            return
        self._show_result(res, switch_tab=False)
        if edit.get("dirty") and edit.get("mask") in members:
            mask = png_to_mask(members[edit["mask"]])
            if mask is not None and mask.shape == self._edit_mask.shape:
                self._edit_mask[:] = mask
                self._edit_mark_dirty()
        self._edit_pos = [tuple(p) for p in edit.get("pos", [])]
        self._edit_neg = [tuple(p) for p in edit.get("neg", [])]
        self._update_points_info()
        self.canvas_overlay._redraw()

    def _restore_result(self, res: PipelineResult) -> tuple[bool, str]:
        """restore_arrays() using the project's mask snapshot first."""
        if res.image_rgb is not None:
            return True, ""
        png = self._project_masks.get(res.image_path)
        return restore_arrays(res, png_to_mask(png) if png else None)

    # ------------------------------------------------------------------
    # Auto-save + crash recovery
    # ------------------------------------------------------------------
    def _schedule_autosave(self):
        if self._autosave_job:
            self.after_cancel(self._autosave_job)
            self._autosave_job = None
        minutes = int(self.var_autosave_min.get())
        if minutes <= 0:
            self.var_autosave_status.set("Auto-save off")
            return
        self.var_autosave_status.set(f"Auto-save every {minutes} min")
        self._autosave_job = self.after(minutes * 60_000, self._autosave_tick)

    def _autosave_tick(self):
        self._autosave_job = None
        busy = (self._worker and self._worker.is_alive()) or self._saves_running
        if busy and self._autosave_pending:
            # don't snapshot results while a worker is producing them
            self._autosave_job = self.after(30_000, self._autosave_tick)
            return
        if self._autosave_pending:
            target = self.project_path or RECOVERY_FILE
            self._save_project_to(target, autosave=True)
            self._save_settings()
        minutes = int(self.var_autosave_min.get())
        if minutes > 0:
            self._autosave_job = self.after(minutes * 60_000, self._autosave_tick)

    def _check_recovery(self):
        if not RECOVERY_FILE.exists():
            return
        when = time.strftime("%Y-%m-%d %H:%M",
                             time.localtime(RECOVERY_FILE.stat().st_mtime))
        if messagebox.askyesno(
            APP_TITLE,
            "The app did not close normally last time.\n\n"
            f"Restore the auto-saved work from {when}?",
        ):
            try:
                data, members = read_project(RECOVERY_FILE)
            except Exception as e:  # noqa: BLE001
                messagebox.showerror(APP_TITLE, f"Recovery file unreadable:\n{e}")
                return
            self._load_project_data(data, members, Path.home())
            self.project_path = None
            self._dirty = False
            self.mark_dirty()
            self._log("Restored auto-saved work - use File > Save Project to keep it.")
        else:
            RECOVERY_FILE.unlink(missing_ok=True)

    def _finish_saves(self):
        """Block until an in-flight background save has finished."""
        with self._save_lock:
            pass
