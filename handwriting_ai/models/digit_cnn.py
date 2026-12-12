"""CNN for isolated handwritten digit recognition (MNIST style, 28x28, 10 classes)."""
from __future__ import annotations

import torch
from torch import nn


def _conv_bn(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class DigitCNN(nn.Module):
    """Two conv blocks (2 x conv-BN-ReLU + max-pool + dropout) followed by a small MLP head."""

    def __init__(self, num_classes: int = 10, width: int = 32, hidden: int = 128, dropout: float = 0.3):
        super().__init__()
        self.cfg = dict(num_classes=num_classes, width=width, hidden=hidden, dropout=dropout)
        self.features = nn.Sequential(
            _conv_bn(1, width), _conv_bn(width, width), nn.MaxPool2d(2), nn.Dropout2d(dropout / 2),   # 28 -> 14
            _conv_bn(width, width * 2), _conv_bn(width * 2, width * 2), nn.MaxPool2d(2),              # 14 -> 7
            nn.Dropout2d(dropout / 2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(width * 2 * 7 * 7, hidden), nn.ReLU(inplace=True),
            nn.Dropout(dropout), nn.Linear(hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 1, 28, 28) float in [0, 1]. Returns logits (B, num_classes)."""
        return self.classifier(self.features(x))

    def model_config(self) -> dict:
        return dict(self.cfg)
