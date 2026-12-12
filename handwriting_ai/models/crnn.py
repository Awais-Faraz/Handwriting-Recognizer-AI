"""CNN + BiLSTM + CTC model for handwritten text-line recognition."""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


def _block(cin: int, cout: int) -> list[nn.Module]:
    return [nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]


class CRNN(nn.Module):
    """Convolutional Recurrent Neural Network.

    Input : (B, 1, 32, W) images, ink bright (float in [0, 1]).
    CNN   : 4 stages, the width is reduced 4x and the height is collapsed to 1, producing
            a feature sequence of T = W // 4 time steps.
    RNN   : stacked bidirectional LSTM models the context along the line.
    Output: log-probabilities (T, B, num_classes) ready for ``nn.CTCLoss`` (blank = 0).
    """

    WIDTH_REDUCTION = 4
    IMG_HEIGHT = 32

    def __init__(self, num_classes: int, base: int = 32, rnn_hidden: int = 128, rnn_layers: int = 2,
                 dropout: float = 0.25):
        super().__init__()
        self.cfg = dict(num_classes=num_classes, base=base, rnn_hidden=rnn_hidden,
                        rnn_layers=rnn_layers, dropout=dropout)
        b = base
        layers: list[nn.Module] = []
        layers += _block(1, b) + [nn.MaxPool2d(2, 2)]                      # 32 x W   -> 16 x W/2
        layers += _block(b, b * 2) + [nn.MaxPool2d(2, 2)]                  # 16 x W/2 -> 8  x W/4
        layers += _block(b * 2, b * 4) + _block(b * 4, b * 4) + [nn.MaxPool2d((2, 1), (2, 1))]   # -> 4 x W/4
        layers += _block(b * 4, b * 8) + _block(b * 8, b * 8) + [nn.MaxPool2d((2, 1), (2, 1))]   # -> 2 x W/4
        layers += [nn.Conv2d(b * 8, b * 8, kernel_size=(2, 1), bias=False), nn.BatchNorm2d(b * 8), nn.ReLU(inplace=True)]  # -> 1
        self.cnn = nn.Sequential(*layers)
        self.proj_drop = nn.Dropout(dropout)
        self.rnn = nn.LSTM(b * 8, rnn_hidden, num_layers=rnn_layers, bidirectional=True,
                           dropout=dropout if rnn_layers > 1 else 0.0)
        self.fc = nn.Linear(rnn_hidden * 2, num_classes)

    @staticmethod
    def output_lengths(widths: torch.Tensor) -> torch.Tensor:
        """Number of CTC time steps produced for images of the given (unpadded) widths."""
        return torch.clamp(widths // CRNN.WIDTH_REDUCTION, min=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.cnn(x)                     # (B, C, 1, T)
        f = f.squeeze(2).permute(2, 0, 1)   # (T, B, C)
        f = self.proj_drop(f)
        out, _ = self.rnn(f)
        return F.log_softmax(self.fc(out), dim=-1)

    def model_config(self) -> dict:
        return dict(self.cfg)
