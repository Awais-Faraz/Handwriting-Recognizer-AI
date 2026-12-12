"""High level training entry point shared by the CLI scripts and the GUI Training Dashboard."""
from __future__ import annotations

import json
import logging
import threading
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from handwriting_ai.config import PATHS
from handwriting_ai.data import synthetic
from handwriting_ai.data.charset import CHAR_CLASSES, DIGIT_CLASSES, TEXT_CHARSET, CharCodec
from handwriting_ai.data.datasets import GlyphDataset, LineDataset, make_ctc_collate
from handwriting_ai.data.idx_loader import load_emnist, load_mnist
from handwriting_ai.data.iam_loader import load_iam
from handwriting_ai.evaluation.evaluate import evaluate_classifier, evaluate_ctc
from handwriting_ai.models import build_model, count_parameters
from handwriting_ai.models.checkpoint import load_checkpoint, update_checkpoint_metrics
from handwriting_ai.models.factory import TASK_TO_MODEL
from handwriting_ai.utils.device import get_device
from handwriting_ai.utils.errors import DatasetNotFoundError, HandwritingAIError

from .trainer import ClassifierTrainer, CTCTrainer, ProgressCallback, TrainConfig

log = logging.getLogger(__name__)

SOURCES = {"digit": ("synthetic", "mnist"), "char": ("synthetic", "emnist"), "text": ("synthetic", "iam")}
SYNTHETIC_NOTE = ("Trained on SYNTHETIC font-based data (not real handwriting). Metrics only describe "
                  "performance on the same kind of synthetic data.")


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _split(X, y, val_fraction: float, seed: int):
    idx = np.random.default_rng(seed).permutation(len(X))
    n_val = max(1, int(len(X) * val_fraction))
    return (X[idx[n_val:]], y[idx[n_val:]]), (X[idx[:n_val]], y[idx[:n_val]])


def build_glyph_data(cfg: TrainConfig):
    classes = DIGIT_CLASSES if cfg.task == "digit" else CHAR_CLASSES
    if cfg.data_source == "synthetic":
        Xtr, ytr = synthetic.generate_glyph_arrays(classes, cfg.train_samples, cfg.seed)
        Xva, yva = synthetic.generate_glyph_arrays(classes, cfg.val_samples, cfg.seed + 1)
        Xte, yte = synthetic.generate_glyph_arrays(classes, cfg.val_samples, cfg.seed + 2)
    elif cfg.data_source == "mnist" and cfg.task == "digit":
        X, y = load_mnist(train=True)
        (Xtr, ytr), (Xva, yva) = _split(X, y, 0.1, cfg.seed)
        Xte, yte = load_mnist(train=False)
    elif cfg.data_source == "emnist" and cfg.task == "char":
        X, y = load_emnist("byclass", train=True)
        (Xtr, ytr), (Xva, yva) = _split(X, y, 0.05, cfg.seed)
        Xte, yte = load_emnist("byclass", train=False)
    else:
        raise HandwritingAIError(f"Data source '{cfg.data_source}' is not valid for task '{cfg.task}'. "
                                 f"Choose one of {SOURCES[cfg.task]}.")
    if cfg.max_train_samples and cfg.max_train_samples < len(Xtr):
        Xtr, ytr = Xtr[:cfg.max_train_samples], ytr[:cfg.max_train_samples]
    mk = lambda X, y, aug, shuffle: DataLoader(GlyphDataset(X, y, augment=aug, seed=cfg.seed), batch_size=cfg.batch_size,
                                               shuffle=shuffle, num_workers=cfg.num_workers)
    meta = {"train_samples": int(len(Xtr)), "val_samples": int(len(Xva)), "test_samples": int(len(Xte))}
    return mk(Xtr, ytr, True, True), mk(Xva, yva, False, False), mk(Xte, yte, False, False), classes, meta


def build_line_data(cfg: TrainConfig, codec: CharCodec):
    if cfg.data_source == "synthetic":
        tr = synthetic.generate_line_samples(cfg.train_samples, cfg.seed, charset=TEXT_CHARSET)
        va = synthetic.generate_line_samples(cfg.val_samples, cfg.seed + 1, charset=TEXT_CHARSET)
        te = synthetic.generate_line_samples(cfg.val_samples, cfg.seed + 2, charset=TEXT_CHARSET)
    elif cfg.data_source == "iam":
        lim = cfg.max_train_samples or None
        tr, va, te = (load_iam(s, codec=codec, limit=lim if s == "train" else None) for s in ("train", "val", "test"))
        if not tr:
            raise DatasetNotFoundError("IAM was found but no usable training lines were loaded.")
    else:
        raise HandwritingAIError(f"Data source '{cfg.data_source}' is not valid for task 'text'. Choose one of {SOURCES['text']}.")
    collate = make_ctc_collate(codec)
    mk = lambda s, aug, shuffle: DataLoader(LineDataset(s, codec, augment=aug, seed=cfg.seed), batch_size=cfg.batch_size,
                                            shuffle=shuffle, collate_fn=collate, num_workers=cfg.num_workers)
    meta = {"train_samples": len(tr), "val_samples": len(va), "test_samples": len(te)}
    return mk(tr, True, True), mk(va, False, False), mk(te, False, False), meta


def run_training(cfg: TrainConfig, progress: ProgressCallback | None = None,
                 stop_event: threading.Event | None = None) -> dict:
    """Train (or resume) a model according to ``cfg``. Returns a dict with measured results.

    Raises ``DatasetNotFoundError`` with setup instructions when a real dataset is missing.
    """
    if cfg.task not in TASK_TO_MODEL:
        raise HandwritingAIError(f"Unknown task '{cfg.task}'.")
    set_seed(cfg.seed)
    device = get_device(cfg.device)
    model_type = TASK_TO_MODEL[cfg.task]
    ckpt_dir = Path(cfg.checkpoint_dir) if cfg.checkpoint_dir else PATHS.checkpoints_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    run_name = cfg.run_name or f"{cfg.task}_{model_type}_{cfg.data_source}"

    if cfg.task == "text":
        codec = CharCodec(TEXT_CHARSET)
        train_loader, val_loader, test_loader, dmeta = build_line_data(cfg, codec)
        charset = TEXT_CHARSET
        mcfg = {"num_classes": codec.num_classes, **cfg.model_config}
        Trainer = CTCTrainer
    else:
        train_loader, val_loader, test_loader, charset, dmeta = build_glyph_data(cfg)
        mcfg = {"num_classes": len(charset), **cfg.model_config}
        Trainer = ClassifierTrainer
    model = build_model(model_type, mcfg)

    meta = {"data_source": cfg.data_source, "device": str(device), "synthetic": cfg.data_source == "synthetic",
            "parameters": count_parameters(model), **dmeta}
    if cfg.data_source == "synthetic":
        meta["note"] = SYNTHETIC_NOTE
    trainer = Trainer(model, model_type, charset, cfg, train_loader, val_loader, device, ckpt_dir, run_name,
                      meta=meta, progress=progress, stop_event=stop_event)
    if cfg.resume:
        trainer.resume_from(cfg.resume)
    result = trainer.fit()

    # ---- final measured evaluation on the untouched test split, using the best checkpoint
    best = result.get("best_checkpoint")
    if best and not result["stopped_early"]:
        best_model, _ = load_checkpoint(best, device)
        if cfg.task == "text":
            codec = CharCodec(charset)
            test = evaluate_ctc(best_model, test_loader, codec, device)
            test_metrics = {"test_cer": test["cer"], "test_wer": test["wer"], "test_line_acc": test["line_accuracy"]}
            result["test_examples"] = test["examples"]
        else:
            test = evaluate_classifier(best_model, test_loader, device, charset)
            test_metrics = {"test_acc": test["accuracy"], "test_loss": test["loss"], "test_macro_f1": test.get("macro_f1", 0.0)}
        result["test_metrics"] = test_metrics
        update_checkpoint_metrics(best, test_metrics, {"test_samples": dmeta["test_samples"]})
        (ckpt_dir / f"{run_name}_test_metrics.json").write_text(json.dumps(
            {**test_metrics, "data_source": cfg.data_source, "examples": result.get("test_examples", [])}, indent=2),
            encoding="utf-8")
    result["run_name"] = run_name
    return result
