"""Apple Silicon (MPS) and CPU device utilities (no CUDA required)."""

import os
import platform
import torch


def configure_apple_silicon_env() -> None:
    """Enables safe MPS fallback for ops not yet implemented in Metal."""
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def select_device(preferred: str = "auto") -> torch.device:
    """Selects the best non-CUDA local device (MPS on Apple Silicon, else CPU).

    Args:
        preferred: ``"auto"``, ``"mps"``, or ``"cpu"``

    Returns:
        Selected ``torch.device``.
    """
    configure_apple_silicon_env()

    pref = preferred.lower().strip()
    if pref == "cpu":
        return torch.device("cpu")

    if pref in ("auto", "mps"):
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        if pref == "mps":
            raise RuntimeError(
                "Requested 'mps' device, but Apple Metal Performance Shaders "
                "(MPS) is not available on this host."
            )

    return torch.device("cpu")


def device_summary(device: torch.device) -> dict:
    """Returns diagnostic info about the selected compute device."""
    return {
        "device": str(device),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "torch_version": torch.__version__,
        "mps_available": bool(
            hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        ),
        "mps_fallback_enabled": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1",
    }
