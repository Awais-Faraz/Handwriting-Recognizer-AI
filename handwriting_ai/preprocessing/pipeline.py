"""End-to-end preprocessing pipeline producing the 'ink' image used by the models."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import image_ops as ops
from .quality import QualityReport, check_quality


@dataclass
class PreprocessOptions:
    denoise: bool = True
    enhance: bool = True
    remove_background: bool = True
    binarization: str = "otsu"      # otsu | adaptive | none
    deskew: bool = True
    max_side: int = 2000

    @classmethod
    def from_settings(cls, s) -> "PreprocessOptions":
        return cls(denoise=s.denoise, enhance=s.enhance, remove_background=s.remove_background,
                   binarization=s.binarization, deskew=s.deskew)


@dataclass
class PreprocessResult:
    original: np.ndarray                    # BGR (possibly down-scaled)
    gray: np.ndarray
    ink: np.ndarray                         # ink-bright processed image (uint8)
    quality: QualityReport
    skew_angle: float = 0.0
    steps: dict[str, np.ndarray] = field(default_factory=dict)   # intermediate images for the GUI


def preprocess_image(img: np.ndarray, options: PreprocessOptions | None = None) -> PreprocessResult:
    """Run the complete pipeline:

    colour -> grayscale -> quality check -> background flattening -> noise removal ->
    contrast enhancement -> thresholding -> polarity fix -> speck removal -> deskew -> soften
    """
    opt = options or PreprocessOptions()
    bgr = ops.limit_size(ops.ensure_bgr(img), opt.max_side)
    gray = ops.to_gray(bgr)
    quality = check_quality(gray)
    steps: dict[str, np.ndarray] = {"grayscale": gray}

    work = gray
    if opt.remove_background:
        work = ops.remove_background(work)
        steps["background removed"] = work
    if opt.denoise:
        work = ops.remove_noise(work)
        steps["denoised"] = work
    if opt.enhance:
        work = ops.enhance_contrast(work)
        steps["enhanced"] = work

    ink = ops.binarize(work, opt.binarization)
    ink = ops.ensure_ink_bright(ink)
    if opt.binarization != "none":
        ink = ops.remove_small_components(ink, min_area=max(4, int(gray.size * 2e-6)))
    steps["thresholded"] = ink

    angle = 0.0
    if opt.deskew:
        ink, angle = ops.deskew(ink)
        steps["deskewed"] = ink
    ink = ops.soften(ink)
    return PreprocessResult(original=bgr, gray=gray, ink=ink, quality=quality, skew_angle=angle, steps=steps)
