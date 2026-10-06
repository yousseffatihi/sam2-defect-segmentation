from pathlib import Path

APP_TITLE = "SAM2 Defect Segmentation"
APP_VERSION = "v5 - modular"
SETTINGS_FILE = Path.home() / ".sam2_defect_gui.json"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}

MODEL_PRESETS = {
    "tiny":      ("sam2.1_hiera_tiny.pt",      "configs/sam2.1/sam2.1_hiera_t.yaml"),
    "small":     ("sam2.1_hiera_small.pt",     "configs/sam2.1/sam2.1_hiera_s.yaml"),
    "base_plus": ("sam2.1_hiera_base_plus.pt", "configs/sam2.1/sam2.1_hiera_b+.yaml"),
    "large":     ("sam2.1_hiera_large.pt",     "configs/sam2.1/sam2.1_hiera_l.yaml"),
}

# order defines "auto" preference
DEVICE_PRIORITY = ["cuda", "mps", "xpu", "directml", "cpu"]

DOWNSCALE_CHOICES = ["Off", "2048", "1536", "1024", "768"]

OVERRIDABLE_PARAMS = (
    "min_area", "max_area", "bg_kernel_size", "padding",
    "min_dark_strength", "um_per_pixel", "max_side",
)

# Unsaved work of an untitled session is auto-saved here (deleted on clean exit).
RECOVERY_FILE = Path.home() / ".sam2_defect_gui_recovery.sam2proj"

AUTOSAVE_CHOICES = (0, 1, 2, 5, 10, 15, 30)   # minutes, 0 = off
DEFAULT_AUTOSAVE_MIN = 5
MAX_RECENT_PROJECTS = 8
