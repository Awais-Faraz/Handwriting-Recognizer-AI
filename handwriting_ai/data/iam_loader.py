"""IAM Handwriting Database (text-line level) loader.

IAM cannot be downloaded automatically: it requires a free registration at
https://fki.tic.unibe.ch/databases/iam-handwriting-database . After downloading the *lines* images
(``lines.tgz``) and the *ascii* annotations (``ascii.tgz``) extract them so that this structure exists::

    data/iam/ascii/lines.txt
    data/iam/lines/a01/a01-000u/a01-000u-00.png
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from handwriting_ai.config import PATHS
from handwriting_ai.preprocessing import image_ops as ops
from handwriting_ai.preprocessing.segmentation import prepare_line
from handwriting_ai.utils.errors import DatasetNotFoundError

from .charset import CharCodec


@dataclass
class IAMSample:
    line_id: str
    path: Path
    text: str


def iam_available(root: str | Path | None = None) -> bool:
    d = Path(root) if root else PATHS.data_dir / "iam"
    return (d / "ascii" / "lines.txt").exists() and (d / "lines").exists()


def parse_lines_txt(lines_txt: str | Path, lines_dir: str | Path) -> list[IAMSample]:
    """Parse IAM's lines.txt. Format: ``<id> ok|err <graylevel> <components> x y w h <transcription>``,
    where '|' separates the words of the transcription."""
    samples: list[IAMSample] = []
    for raw in Path(lines_txt).read_text(encoding="utf-8", errors="ignore").splitlines():
        if not raw or raw.startswith("#"):
            continue
        parts = raw.split(" ")
        if len(parts) < 9 or parts[1] != "ok":      # skip segmentation errors
            continue
        line_id = parts[0]
        text = " ".join(parts[8:]).replace("|", " ")
        form = "-".join(line_id.split("-")[:2])
        path = Path(lines_dir) / line_id.split("-")[0] / form / f"{line_id}.png"
        samples.append(IAMSample(line_id, path, text))
    return samples


def split_of(line_id: str) -> str:
    """Deterministic 80/10/10 split on the *form* so that one form never spans two splits.
    (The official IAM Aachen/Large-Writer-Independent splits can be used instead by supplying split files.)"""
    form = "-".join(line_id.split("-")[:2])
    h = int(hashlib.md5(form.encode()).hexdigest(), 16) % 100
    return "train" if h < 80 else "val" if h < 90 else "test"


def load_iam(split: str = "train", root: str | Path | None = None, codec: CharCodec | None = None,
             height: int = 32, limit: int | None = None) -> list[tuple[np.ndarray, str]]:
    """Return a list of (uint8 ink-bright line image of fixed height, text)."""
    d = Path(root) if root else PATHS.data_dir / "iam"
    lines_txt = d / "ascii" / "lines.txt"
    if not lines_txt.exists() or not (d / "lines").exists():
        raise DatasetNotFoundError(
            f"IAM database not found in '{d}'.\nIAM requires registration and cannot be downloaded automatically. "
            "Follow the steps in docs/DATASETS.md.")
    codec = codec or CharCodec()
    out: list[tuple[np.ndarray, str]] = []
    for s in parse_lines_txt(lines_txt, d / "lines"):
        if split_of(s.line_id) != split or not s.path.exists():
            continue
        text = codec.clean(s.text).strip()
        if not text:
            continue
        gray = ops.to_gray(ops.load_image(s.path))
        ink = 255 - gray if gray.mean() > 127 else gray          # IAM: dark ink on white paper -> ink bright
        _, ink = cv2.threshold(ink, 0, 255, cv2.THRESH_TOZERO + cv2.THRESH_OTSU)   # drop paper noise, keep strokes
        line = (prepare_line(ink, height=height) * 255).astype(np.uint8)
        out.append((line, text))
        if limit and len(out) >= limit:
            break
    return out
