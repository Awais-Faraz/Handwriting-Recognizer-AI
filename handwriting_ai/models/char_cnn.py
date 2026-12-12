"""CNN for isolated handwritten character recognition (EMNIST byclass: 62 classes)."""
from __future__ import annotations

import torch
from torch import nn


class _ResBlock(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.skip = nn.Identity() if cin == cout else nn.Sequential(nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout))
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        y = self.act(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return self.act(y + self.skip(x))


class CharCNN(nn.Module):
    """Small residual CNN: 3 residual stages (28 -> 14 -> 7 -> 3) + global average pooling.

    Output classes follow the EMNIST *byclass* order: 0-9, A-Z, a-z.
    """

    def __init__(self, num_classes: int = 62, width: int = 32, dropout: float = 0.3):
        super().__init__()
        self.cfg = dict(num_classes=num_classes, width=width, dropout=dropout)
        w = width
        self.stem = nn.Sequential(nn.Conv2d(1, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True))
        self.stage1 = nn.Sequential(_ResBlock(w, w), nn.MaxPool2d(2))
        self.stage2 = nn.Sequential(_ResBlock(w, w * 2), nn.MaxPool2d(2))
        self.stage3 = nn.Sequential(_ResBlock(w * 2, w * 4), nn.MaxPool2d(2))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout),
                                  nn.Linear(w * 4, w * 4), nn.ReLU(inplace=True), nn.Dropout(dropout),
                                  nn.Linear(w * 4, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage3(self.stage2(self.stage1(x)))
        return self.head(x)

    def model_config(self) -> dict:
        return dict(self.cfg)
