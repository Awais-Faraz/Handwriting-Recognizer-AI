"""Handwritten line and glyph (character) segmentation."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .image_ops import ink_bbox, resize_to_height


@dataclass(frozen=True)
class Box:
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    def crop(self, img: np.ndarray) -> np.ndarray:
        return img[self.y0:self.y1, self.x0:self.x1]

    def as_tuple(self) -> tuple[int, int, int, int]:
        return self.x0, self.y0, self.x1, self.y1


# --------------------------------------------------------------------------- lines
def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Start/end (end exclusive) of consecutive True runs."""
    padded = np.concatenate([[False], mask, [False]])
    diff = np.diff(padded.astype(np.int8))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]
    return list(zip(starts.tolist(), ends.tolist()))


def segment_lines(ink: np.ndarray, min_height: int = 8, force_single: bool | None = None) -> list[Box]:
    """Detect text lines with a horizontal projection profile.

    * rows of the page are scored by their amount of ink,
    * consecutive "text" rows form a candidate line,
    * candidates separated by tiny gaps (accents, i-dots, descenders) are merged,
    * tiny candidates (specks) are discarded.

    If the image already looks like a single line (very wide and short) it is returned as one box.
    Touching / heavily overlapping lines are a known limitation of this classical method.
    """
    h, w = ink.shape[:2]
    binary = ink > 100
    full = ink_bbox(ink)
    if full is None:
        return []
    if force_single is None:
        force_single = h < 90 or (w / max(h, 1)) > 8
    if force_single:
        x0, y0, x1, y1 = full
        pad = max(2, int(0.1 * (y1 - y0)))
        return [Box(max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad))]

    profile = binary.sum(axis=1).astype(np.float32)
    k = max(3, h // 150) | 1
    smooth = np.convolve(profile, np.ones(k) / k, mode="same")
    nz = smooth[smooth > 0]
    if len(nz) == 0:
        return []
    thr = max(1.0, 0.08 * float(np.percentile(nz, 90)))
    runs = _runs(smooth > thr)
    if not runs:
        return []

    heights = [e - s for s, e in runs]
    med_h = float(np.median(heights))
    # merge runs separated by a gap much smaller than a typical line height
    merged: list[list[int]] = [list(runs[0])]
    for s, e in runs[1:]:
        if s - merged[-1][1] < 0.25 * med_h:
            merged[-1][1] = e
        else:
            merged.append([s, e])

    boxes: list[Box] = []
    for s, e in merged:
        if e - s < min_height:
            continue
        strip = binary[s:e]
        cols = np.where(strip.any(axis=0))[0]
        if len(cols) == 0:
            continue
        pad = max(2, int(0.15 * (e - s)))
        boxes.append(Box(max(0, int(cols.min()) - pad), max(0, s - pad),
                         min(w, int(cols.max()) + 1 + pad), min(h, e + pad)))
    return boxes


def prepare_line(ink_line: np.ndarray, height: int = 32, margin: int = 2, max_width: int = 1024) -> np.ndarray:
    """Normalise a line image for the CRNN: crop to ink, resize to a fixed height.
    Returns float32 in [0, 1] with shape (height, W)."""
    box = ink_bbox(ink_line)
    if box is None:
        return np.zeros((height, 16), dtype=np.float32)
    x0, y0, x1, y1 = box
    h, w = ink_line.shape[:2]
    crop = ink_line[max(0, y0 - margin):min(h, y1 + margin), max(0, x0 - margin):min(w, x1 + margin)]
    crop = resize_to_height(crop, height, min_width=16, max_width=max_width)
    return crop.astype(np.float32) / 255.0


# --------------------------------------------------------------------------- glyphs
def segment_glyphs(ink_line: np.ndarray, min_area: int = 8) -> list[Box]:
    """Split a line (or a single glyph) into character boxes ordered left -> right.

    Connected components are extracted; components that overlap horizontally
    (e.g. the dot of an 'i' or the two strokes of a split character) are merged.
    """
    binary = (ink_line > 100).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    comps = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area >= min_area:
            comps.append([int(x), int(y), int(x + w), int(y + h)])
    if not comps:
        return []
    comps.sort(key=lambda c: c[0])
    merged = [comps[0]]
    for c in comps[1:]:
        last = merged[-1]
        overlap = min(last[2], c[2]) - max(last[0], c[0])
        smaller = min(last[2] - last[0], c[2] - c[0])
        if overlap > 0.4 * max(smaller, 1):
            merged[-1] = [min(last[0], c[0]), min(last[1], c[1]), max(last[2], c[2]), max(last[3], c[3])]
        else:
            merged.append(c)
    return [Box(*m) for m in merged]


def word_gaps(boxes: list[Box]) -> list[bool]:
    """For each box, True when a space should be inserted BEFORE it (first box: False)."""
    if len(boxes) < 2:
        return [False] * len(boxes)
    gaps = np.array([boxes[i].x0 - boxes[i - 1].x1 for i in range(1, len(boxes))], dtype=np.float32)
    med_w = float(np.median([b.width for b in boxes]))
    thr = max(0.7 * med_w, 4.0)
    return [False] + [bool(g > thr) for g in gaps]


def prepare_glyph(ink_glyph: np.ndarray, size: int = 28, inner: int = 20) -> np.ndarray:
    """MNIST-style glyph normalisation.

    The glyph is cropped to its bounding box, scaled to fit a `inner` x `inner` box (aspect
    ratio preserved) and pasted into a `size` x `size` canvas so that its centre of mass is the
    canvas centre. Returns float32 in [0, 1], shape (size, size).
    """
    box = ink_bbox(ink_glyph)
    canvas = np.zeros((size, size), dtype=np.float32)
    if box is None:
        return canvas
    x0, y0, x1, y1 = box
    crop = ink_glyph[y0:y1, x0:x1]
    h, w = crop.shape[:2]
    s = inner / max(h, w)
    new_w, new_h = max(1, int(round(w * s))), max(1, int(round(h * s)))
    crop = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    crop = crop.astype(np.float32) / 255.0
    px, py = (size - new_w) // 2, (size - new_h) // 2
    canvas[py:py + new_h, px:px + new_w] = crop
    # shift to centre of mass
    total = canvas.sum()
    if total > 0:
        ys, xs = np.indices(canvas.shape)
        cy, cx = (ys * canvas).sum() / total, (xs * canvas).sum() / total
        shift = np.float32([[1, 0, size / 2 - 0.5 - cx], [0, 1, size / 2 - 0.5 - cy]])
        canvas = cv2.warpAffine(canvas, shift, (size, size), flags=cv2.INTER_LINEAR)
    return np.clip(canvas, 0.0, 1.0)
