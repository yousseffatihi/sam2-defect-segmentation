"""Entry point for the SAM2 Defect Segmentation GUI (modular v5).

Run from the project root inside your sam2 conda environment:
    conda activate sam2
    python main.py
"""

import faulthandler
import sys
import traceback
from pathlib import Path

# Ensure project root is on the import path when launched directly.
sys.path.insert(0, str(Path(__file__).parent))


def _run():
    # A crash inside native code (Tk, PyTorch, CUDA) kills the process without
    # a Python traceback; faulthandler still records where it happened.
    crash_file = open(Path.home() / ".sam2_defect_gui_crash.log", "a")
    faulthandler.enable(file=crash_file, all_threads=True)
    from gui.app import App
    App().mainloop()


if __name__ == "__main__":
    if getattr(sys, "frozen", False):
        # Packaged (PyInstaller) build has no visible console -- write
        # startup crashes to a log file next to the exe so testers can
        # report what went wrong.
        try:
            _run()
        except Exception:
            crash_log = Path(sys.executable).parent / "crash_log.txt"
            crash_log.write_text(traceback.format_exc())
            import tkinter.messagebox as mb
            mb.showerror(
                "SAM2 Defect Segmentation - Startup Error",
                f"The app failed to start.\nDetails written to:\n{crash_log}",
            )
            raise
    else:
        _run()
