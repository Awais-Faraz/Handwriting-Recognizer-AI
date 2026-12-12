"""CPU / GPU selection."""
from __future__ import annotations

import torch


def get_device(preference: str = "auto") -> torch.device:
    """Return a torch device. 'auto' uses CUDA when available, otherwise CPU.
    An explicit 'cuda' request silently falls back to CPU if no GPU exists."""
    pref = (preference or "auto").lower()
    if pref == "cpu":
        return torch.device("cpu")
    if pref in ("auto", "cuda", "gpu"):
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device("cpu")


def device_summary() -> str:
    if torch.cuda.is_available():
        return f"CUDA GPU: {torch.cuda.get_device_name(0)}"
    return "CPU (no CUDA GPU detected)"
