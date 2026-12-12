"""MNIST / EMNIST loaders for the standard IDX binary format (optionally gzip-compressed).

These loaders do **not** download anything. Place the files yourself (see docs/DATASETS.md) or run
``python scripts/download_datasets.py --mnist --yes``.

MNIST   : data/mnist/{train,t10k}-{images-idx3,labels-idx1}-ubyte[.gz]
EMNIST  : data/emnist/emnist-<split>-{train,test}-{images-idx3,labels-idx1}-ubyte[.gz]
"""
from __future__ import annotations

import gzip
import struct
from pathlib import Path

import numpy as np

from handwriting_ai.config import PATHS
from handwriting_ai.utils.errors import DatasetNotFoundError


def _open(path: Path):
    return gzip.open(path, "rb") if path.suffix == ".gz" else open(path, "rb")


def read_idx_images(path: str | Path) -> np.ndarray:
    path = Path(path)
    with _open(path) as f:
        magic, n, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError(f"{path.name}: bad image magic number {magic}")
        data = np.frombuffer(f.read(n * rows * cols), dtype=np.uint8)
    return data.reshape(n, rows, cols)


def read_idx_labels(path: str | Path) -> np.ndarray:
    path = Path(path)
    with _open(path) as f:
        magic, n = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError(f"{path.name}: bad label magic number {magic}")
        data = np.frombuffer(f.read(n), dtype=np.uint8)
    return data.astype(np.int64)


def _find(directory: Path, stem: str) -> Path | None:
    for suffix in ("", ".gz"):
        p = directory / (stem + suffix)
        if p.exists():
            return p
    return None


def mnist_available(root: str | Path | None = None) -> bool:
    d = Path(root) if root else PATHS.data_dir / "mnist"
    return all(_find(d, s) for s in ("train-images-idx3-ubyte", "train-labels-idx1-ubyte",
                                     "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte"))


def emnist_available(split: str = "byclass", root: str | Path | None = None) -> bool:
    d = Path(root) if root else PATHS.data_dir / "emnist"
    return all(_find(d, f"emnist-{split}-{p}") for p in ("train-images-idx3-ubyte", "train-labels-idx1-ubyte",
                                                          "test-images-idx3-ubyte", "test-labels-idx1-ubyte"))


def load_mnist(train: bool = True, root: str | Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Returns (images uint8 (N,28,28), labels int64). Ink is bright, orientation is correct."""
    d = Path(root) if root else PATHS.data_dir / "mnist"
    prefix = "train" if train else "t10k"
    img = _find(d, f"{prefix}-images-idx3-ubyte")
    lab = _find(d, f"{prefix}-labels-idx1-ubyte")
    if img is None or lab is None:
        raise DatasetNotFoundError(
            f"MNIST files not found in '{d}'.\nPlace the four IDX files there or run:\n"
            f"    python scripts/download_datasets.py --mnist --yes\nSee docs/DATASETS.md.")
    return read_idx_images(img), read_idx_labels(lab)


def load_emnist(split: str = "byclass", train: bool = True, root: str | Path | None = None):
    """EMNIST images are stored transposed - this loader fixes the orientation.

    Label order for ``byclass`` is 0-9, A-Z, a-z which matches ``CHAR_CLASSES``.
    """
    d = Path(root) if root else PATHS.data_dir / "emnist"
    part = "train" if train else "test"
    img = _find(d, f"emnist-{split}-{part}-images-idx3-ubyte")
    lab = _find(d, f"emnist-{split}-{part}-labels-idx1-ubyte")
    if img is None or lab is None:
        raise DatasetNotFoundError(
            f"EMNIST '{split}' files not found in '{d}'.\nExtract the EMNIST 'gzip.zip' archive there or run:\n"
            f"    python scripts/download_datasets.py --emnist --yes\nSee docs/DATASETS.md.")
    return np.ascontiguousarray(read_idx_images(img).transpose(0, 2, 1)), read_idx_labels(lab)
