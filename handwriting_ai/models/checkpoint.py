"""Saving, loading and listing model checkpoints.

A checkpoint is a single ``.pt`` file containing everything needed to run (and resume
training of) a model - weights, architecture config, charset, optimiser state, training history,
measured metrics and free-form metadata such as the dataset it was trained on.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import nn

from handwriting_ai.utils.errors import ModelNotAvailableError

from .factory import MODEL_TYPES, build_model, count_parameters


@dataclass
class CheckpointInfo:
    path: Path
    model_type: str
    task: str
    charset: str
    epoch: int
    metrics: dict
    meta: dict
    created: str
    size_kb: float
    params: int = 0
    model_config: dict = field(default_factory=dict)

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def data_source(self) -> str:
        return str(self.meta.get("data_source", "unknown"))


def save_checkpoint(path: str | Path, model: nn.Module, model_type: str, charset: str, *, optimizer=None,
                    scheduler=None, epoch: int = 0, history: dict | None = None, metrics: dict | None = None,
                    meta: dict | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "format_version": 1,
        "model_type": model_type,
        "task": MODEL_TYPES[model_type][1],
        "model_config": model.model_config() if hasattr(model, "model_config") else {},
        "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "charset": charset,
        "epoch": int(epoch),
        "history": history or {},
        "metrics": metrics or {},
        "meta": meta or {},
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if optimizer is not None:
        state["optimizer_state"] = optimizer.state_dict()
    if scheduler is not None:
        state["scheduler_state"] = scheduler.state_dict()
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)           # atomic: never leave a half written checkpoint
    return path


def read_checkpoint(path: str | Path, map_location="cpu") -> dict:
    path = Path(path)
    if not path.exists():
        raise ModelNotAvailableError(f"Checkpoint not found: {path}")
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except Exception as exc:
        raise ModelNotAvailableError(f"Could not read checkpoint '{path.name}': {exc}") from exc


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> tuple[nn.Module, dict]:
    """Rebuild the model stored in a checkpoint. Returns (model in eval mode, raw checkpoint dict)."""
    ckpt = read_checkpoint(path, map_location="cpu")
    try:
        model = build_model(ckpt["model_type"], ckpt.get("model_config"))
        model.load_state_dict(ckpt["model_state"])
    except Exception as exc:
        raise ModelNotAvailableError(f"Checkpoint '{Path(path).name}' is incompatible: {exc}") from exc
    model.to(device).eval()
    return model, ckpt


def checkpoint_info(path: str | Path) -> CheckpointInfo:
    path = Path(path)
    ckpt = read_checkpoint(path)
    mt = ckpt["model_type"]
    model = build_model(mt, ckpt.get("model_config"))
    return CheckpointInfo(path=path, model_type=mt, task=ckpt.get("task", MODEL_TYPES[mt][1]),
                          charset=ckpt.get("charset", ""), epoch=int(ckpt.get("epoch", 0)),
                          metrics=ckpt.get("metrics", {}), meta=ckpt.get("meta", {}),
                          created=ckpt.get("created", ""), size_kb=path.stat().st_size / 1024.0,
                          params=count_parameters(model), model_config=ckpt.get("model_config", {}))


def list_checkpoints(directory: str | Path, task: str | None = None) -> list[CheckpointInfo]:
    """All readable checkpoints in a directory (sorted: newest first)."""
    directory = Path(directory)
    infos: list[CheckpointInfo] = []
    if not directory.exists():
        return infos
    for p in sorted(directory.glob("*.pt")):
        try:
            info = checkpoint_info(p)
        except ModelNotAvailableError:
            continue
        if task is None or info.task == task:
            infos.append(info)
    infos.sort(key=lambda i: i.created, reverse=True)
    return infos


def update_checkpoint_metrics(path: str | Path, new_metrics: dict, meta_updates: dict | None = None) -> None:
    """Add measured (e.g. test-set) metrics to an existing checkpoint without touching the weights."""
    ckpt = read_checkpoint(path)
    ckpt["metrics"] = {**ckpt.get("metrics", {}), **new_metrics}
    if meta_updates:
        ckpt["meta"] = {**ckpt.get("meta", {}), **meta_updates}
    tmp = Path(path).with_suffix(".tmp")
    torch.save(ckpt, tmp)
    tmp.replace(path)


def strip_checkpoint(src: str | Path, dst: str | Path) -> Path:
    """Write an inference-only copy (no optimizer / scheduler state) - roughly 3x smaller."""
    ckpt = read_checkpoint(src)
    for k in ("optimizer_state", "scheduler_state"):
        ckpt.pop(k, None)
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, dst)
    return dst
