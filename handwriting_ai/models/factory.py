"""Model registry: build any model from a (type, config) pair."""
from __future__ import annotations

from torch import nn

from handwriting_ai.data.charset import CHAR_CLASSES, DIGIT_CLASSES, TEXT_CHARSET

from .char_cnn import CharCNN
from .crnn import CRNN
from .digit_cnn import DigitCNN

#: model_type -> (class, task)
MODEL_TYPES = {
    "digit_cnn": (DigitCNN, "digit"),
    "char_cnn": (CharCNN, "char"),
    "crnn": (CRNN, "text"),
}
TASK_TO_MODEL = {task: mt for mt, (_, task) in MODEL_TYPES.items()}
TASK_LABELS = {"digit": "Digit recognition (CNN)", "char": "Character recognition (CNN)",
               "text": "Text-line recognition (CNN+BiLSTM+CTC)"}


def default_charset(task: str) -> str:
    return {"digit": DIGIT_CLASSES, "char": CHAR_CLASSES, "text": TEXT_CHARSET}[task]


def default_config(model_type: str) -> dict:
    if model_type == "digit_cnn":
        return dict(num_classes=10)
    if model_type == "char_cnn":
        return dict(num_classes=len(CHAR_CLASSES))
    if model_type == "crnn":
        return dict(num_classes=len(TEXT_CHARSET) + 1)
    raise KeyError(model_type)


def build_model(model_type: str, config: dict | None = None) -> nn.Module:
    if model_type not in MODEL_TYPES:
        raise KeyError(f"Unknown model type '{model_type}'. Known: {list(MODEL_TYPES)}")
    cls, _ = MODEL_TYPES[model_type]
    cfg = default_config(model_type)
    cfg.update(config or {})
    return cls(**cfg)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
