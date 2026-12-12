"""PyTorch Dataset classes and the CTC collate function."""
from __future__ import annotations

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .charset import CharCodec


class GlyphDataset(Dataset):
    """Isolated 28x28 glyph images (digits or characters).

    images: uint8 (N, 28, 28), ink bright. labels: int64 (N,).
    With ``augment=True`` small random shifts / rotations / scale are applied on the fly.
    """

    def __init__(self, images: np.ndarray, labels: np.ndarray, augment: bool = False, seed: int = 0):
        assert len(images) == len(labels)
        self.images = images
        self.labels = labels
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.images)

    def _augment(self, img: np.ndarray) -> np.ndarray:
        a = self.rng.uniform(-10, 10)
        s = self.rng.uniform(0.9, 1.1)
        tx, ty = self.rng.uniform(-2, 2, 2)
        m = cv2.getRotationMatrix2D((13.5, 13.5), a, s)
        m[:, 2] += (tx, ty)
        return cv2.warpAffine(img, m, (28, 28), flags=cv2.INTER_LINEAR, borderValue=0)

    def __getitem__(self, i: int):
        img = self.images[i]
        if self.augment:
            img = self._augment(img)
        x = torch.from_numpy(img.astype(np.float32) / 255.0).unsqueeze(0)
        return x, int(self.labels[i])


class LineDataset(Dataset):
    """Text-line images with transcriptions for CTC training.

    samples: list of (uint8 array (H, W) ink bright, text). Augmentation randomly
    stretches the width, which simulates different writing speeds / sizes.
    """

    def __init__(self, samples: list[tuple[np.ndarray, str]], codec: CharCodec, augment: bool = False,
                 seed: int = 0, max_width: int = 640):
        self.samples = [(im, t) for im, t in samples if t and codec.supports(t)]
        self.codec = codec
        self.augment = augment
        self.rng = np.random.default_rng(seed)
        self.max_width = max_width

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int):
        img, text = self.samples[i]
        if self.augment:
            h, w = img.shape
            nw = int(np.clip(w * self.rng.uniform(0.85, 1.15), 16, self.max_width))
            img = cv2.resize(img, (nw, h), interpolation=cv2.INTER_LINEAR)
            if self.rng.random() < 0.3:
                img = np.clip(img.astype(np.float32) * self.rng.uniform(0.7, 1.0), 0, 255).astype(np.uint8)
        elif img.shape[1] > self.max_width:
            img = cv2.resize(img, (self.max_width, img.shape[0]))
        x = torch.from_numpy(img.astype(np.float32) / 255.0).unsqueeze(0)
        return x, text


def make_ctc_collate(codec: CharCodec, width_multiple: int = 4):
    """Collate function: pad images to the widest in the batch, concatenate the targets."""

    def collate(batch):
        imgs, texts = zip(*batch)
        widths = torch.tensor([im.shape[2] for im in imgs], dtype=torch.long)
        maxw = int(widths.max())
        maxw = ((maxw + width_multiple - 1) // width_multiple) * width_multiple
        h = imgs[0].shape[1]
        padded = torch.zeros(len(imgs), 1, h, maxw)
        for i, im in enumerate(imgs):
            padded[i, :, :, :im.shape[2]] = im
        encoded = [torch.tensor(codec.encode(t), dtype=torch.long) for t in texts]
        target_lengths = torch.tensor([len(e) for e in encoded], dtype=torch.long)
        targets = torch.cat(encoded)
        return padded, widths, targets, target_lengths, list(texts)

    return collate
