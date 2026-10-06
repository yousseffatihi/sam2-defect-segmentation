from .constants import DEVICE_PRIORITY


def detect_devices() -> dict:
    """Return {device_key: human_label} for everything usable on this machine.
    Imports torch - call from a background thread."""
    import torch

    found = {"cpu": f"CPU ({torch.get_num_threads()} threads)"}

    if torch.cuda.is_available():
        found["cuda"] = f"CUDA/ROCm - {torch.cuda.get_device_name(0)}"

    mps = getattr(torch.backends, "mps", None)
    if mps is not None and torch.backends.mps.is_available():
        found["mps"] = "Apple MPS"

    if hasattr(torch, "xpu"):
        try:
            if torch.xpu.is_available():
                found["xpu"] = f"Intel XPU - {torch.xpu.get_device_name(0)}"
        except Exception:
            pass

    try:
        import torch_directml
        found["directml"] = f"DirectML - {torch_directml.device_name(0)}"
    except Exception:
        pass

    return found


def resolve_device(choice: str, log):
    """Return (device_for_torch, device_key). Falls back to CPU when needed."""
    available = detect_devices()

    if choice == "auto":
        for key in DEVICE_PRIORITY:
            if key in available:
                choice = key
                break

    if choice not in available:
        log(f"Device '{choice}' unavailable - falling back to CPU.")
        choice = "cpu"

    log(f"Using device: {available[choice]}")

    if choice == "directml":
        import torch_directml
        return torch_directml.device(), "directml"
    return choice, choice
