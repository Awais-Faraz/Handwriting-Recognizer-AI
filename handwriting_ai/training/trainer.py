"""Training engine: epochs, validation, checkpoints (last + best), resume, progress callbacks.

Two concrete trainers share the same loop:
* :class:`ClassifierTrainer` - cross-entropy for the digit / character CNNs.
* :class:`CTCTrainer`        - CTC loss for the CNN+BiLSTM text-line model.
"""
from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import torch
from torch import nn

from handwriting_ai.data.charset import CharCodec
from handwriting_ai.decoding import decode_batch
from handwriting_ai.evaluation.metrics import cer, wer
from handwriting_ai.models.checkpoint import read_checkpoint, save_checkpoint
from handwriting_ai.models.crnn import CRNN

from .plots import save_history_plot

log = logging.getLogger(__name__)
ProgressCallback = Callable[[dict], None]


@dataclass
class TrainConfig:
    task: str = "digit"                 # digit | char | text
    data_source: str = "synthetic"      # synthetic | mnist | emnist | iam
    epochs: int = 5
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip: float = 5.0
    device: str = "auto"
    train_samples: int = 6000           # only used for synthetic data
    val_samples: int = 1000
    seed: int = 42
    run_name: str = ""
    checkpoint_dir: str = ""
    resume: str = ""                    # path of a checkpoint to continue from
    num_workers: int = 0
    max_train_samples: int = 0          # cap real datasets (0 = use everything)
    model_config: dict = field(default_factory=dict)


class BaseTrainer:
    metric_name = "val_loss"
    higher_is_better = False

    def __init__(self, model: nn.Module, model_type: str, charset: str, cfg: TrainConfig, train_loader, val_loader,
                 device: torch.device, ckpt_dir: Path, run_name: str, meta: dict | None = None,
                 progress: ProgressCallback | None = None, stop_event: threading.Event | None = None):
        self.model = model.to(device)
        self.model_type = model_type
        self.charset = charset
        self.cfg = cfg
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.ckpt_dir = Path(ckpt_dir)
        self.run_name = run_name
        self.meta = meta or {}
        self.progress = progress or (lambda info: None)
        self.stop_event = stop_event or threading.Event()
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=max(cfg.epochs, 1),
                                                                    eta_min=cfg.lr * 0.02)
        self.history: dict[str, list[float]] = {}
        self.start_epoch = 0
        self.best_score: float | None = None
        self.last_path = self.ckpt_dir / f"{run_name}_last.pt"
        self.best_path = self.ckpt_dir / f"{run_name}_best.pt"

    # -- to be provided by subclasses
    def train_epoch(self) -> dict: raise NotImplementedError
    def validate(self) -> dict: raise NotImplementedError

    # -- resume
    def resume_from(self, path: str | Path) -> None:
        ckpt = read_checkpoint(path, map_location="cpu")
        self.model.load_state_dict(ckpt["model_state"])
        if "optimizer_state" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer_state"])
        if "scheduler_state" in ckpt:
            self.scheduler.load_state_dict(ckpt["scheduler_state"])
        self.history = {k: list(v) for k, v in ckpt.get("history", {}).items()}
        self.start_epoch = int(ckpt.get("epoch", 0))
        self.best_score = ckpt.get("meta", {}).get("best_score")
        log.info("Resumed from %s at epoch %d", path, self.start_epoch)

    def _is_better(self, score: float) -> bool:
        if self.best_score is None:
            return True
        return score > self.best_score if self.higher_is_better else score < self.best_score

    def _save(self, path: Path, epoch: int, metrics: dict) -> None:
        meta = dict(self.meta, best_score=self.best_score, metric_name=self.metric_name, run_name=self.run_name,
                    train_config={k: v for k, v in asdict(self.cfg).items() if k != "model_config"})
        save_checkpoint(path, self.model, self.model_type, self.charset, optimizer=self.optimizer,
                        scheduler=self.scheduler, epoch=epoch, history=self.history, metrics=metrics, meta=meta)

    def fit(self) -> dict:
        total = self.cfg.epochs
        t0 = time.time()
        last_metrics: dict = {}
        stopped = False
        for epoch in range(self.start_epoch + 1, total + 1):
            if self.stop_event.is_set():
                stopped = True
                break
            te = time.time()
            tr = self.train_epoch()
            if tr.get("aborted"):
                stopped = True
                break
            va = self.validate()
            self.scheduler.step()
            row = {**tr, **va}
            for k, v in row.items():
                if isinstance(v, (int, float)):
                    self.history.setdefault(k, []).append(float(v))
            last_metrics = {k: v for k, v in row.items() if isinstance(v, (int, float))}
            score = last_metrics.get(self.metric_name, last_metrics.get("val_loss", 0.0))
            improved = self._is_better(score)
            if improved:
                self.best_score = float(score)
            self._save(self.last_path, epoch, last_metrics)
            if improved:
                self._save(self.best_path, epoch, last_metrics)
            info = {"epoch": epoch, "epochs": total, "metrics": last_metrics, "history": self.history,
                    "epoch_seconds": time.time() - te, "improved": improved, "lr": self.optimizer.param_groups[0]["lr"]}
            log.info("epoch %d/%d | %s", epoch, total,
                     " | ".join(f"{k}={v:.4f}" for k, v in last_metrics.items()))
            self.progress(info)
        result = {"history": self.history, "best_score": self.best_score, "metrics": last_metrics,
                  "best_checkpoint": str(self.best_path) if self.best_path.exists() else "",
                  "last_checkpoint": str(self.last_path) if self.last_path.exists() else "",
                  "stopped_early": stopped, "seconds": time.time() - t0}
        if self.history.get("train_loss"):
            try:
                save_history_plot(self.history, self.ckpt_dir / f"{self.run_name}_curves.png", self.cfg.task)
                (self.ckpt_dir / f"{self.run_name}_history.json").write_text(
                    json.dumps({"history": self.history, "config": asdict(self.cfg), "meta": self.meta}, indent=2),
                    encoding="utf-8")
            except Exception as exc:   # plotting must never break a finished training run
                log.warning("Could not save training curves: %s", exc)
        return result


class ClassifierTrainer(BaseTrainer):
    metric_name = "val_acc"
    higher_is_better = True

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    def train_epoch(self) -> dict:
        self.model.train()
        loss_sum, correct, n = 0.0, 0, 0
        for x, y in self.train_loader:
            if self.stop_event.is_set():
                return {"aborted": True}
            x, y = x.to(self.device), y.to(self.device)
            self.optimizer.zero_grad(set_to_none=True)
            logits = self.model(x)
            loss = self.criterion(logits, y)
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
            self.optimizer.step()
            loss_sum += loss.item() * len(y)
            correct += int((logits.argmax(1) == y).sum())
            n += len(y)
        return {"train_loss": loss_sum / max(n, 1), "train_acc": correct / max(n, 1)}

    @torch.no_grad()
    def validate(self) -> dict:
        from handwriting_ai.evaluation.evaluate import evaluate_classifier
        r = evaluate_classifier(self.model, self.val_loader, self.device)
        return {"val_loss": r["loss"], "val_acc": r["accuracy"]}


class CTCTrainer(BaseTrainer):
    metric_name = "val_cer"
    higher_is_better = False

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.codec = CharCodec(self.charset)
        self.criterion = nn.CTCLoss(blank=CharCodec.BLANK, zero_infinity=True)

    def train_epoch(self) -> dict:
        self.model.train()
        loss_sum, n = 0.0, 0
        for images, widths, targets, tlens, _ in self.train_loader:
            if self.stop_event.is_set():
                return {"aborted": True}
            images = images.to(self.device)
            self.optimizer.zero_grad(set_to_none=True)
            log_probs = self.model(images)                                  # (T, B, C)
            in_lens = torch.clamp(CRNN.output_lengths(widths), max=log_probs.shape[0])
            loss = self.criterion(log_probs, targets, in_lens, tlens)
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
            self.optimizer.step()
            loss_sum += loss.item() * len(widths)
            n += len(widths)
        return {"train_loss": loss_sum / max(n, 1)}

    @torch.no_grad()
    def validate(self) -> dict:
        self.model.eval()
        loss_sum, n = 0.0, 0
        refs, hyps = [], []
        for images, widths, targets, tlens, texts in self.val_loader:
            log_probs = self.model(images.to(self.device))
            in_lens = torch.clamp(CRNN.output_lengths(widths), max=log_probs.shape[0])
            loss_sum += float(self.criterion(log_probs, targets, in_lens, tlens)) * len(widths)
            n += len(widths)
            for res, ref in zip(decode_batch(log_probs, in_lens, self.codec), texts):
                refs.append(ref)
                hyps.append(res.text)
        return {"val_loss": loss_sum / max(n, 1), "val_cer": cer(refs, hyps), "val_wer": wer(refs, hyps)}
