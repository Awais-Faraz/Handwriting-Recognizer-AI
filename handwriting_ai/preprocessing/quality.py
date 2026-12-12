"""Image quality checking - warns the user before a poor image gives poor results."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class QualityReport:
    width: int
    height: int
    sharpness: float          # variance of the Laplacian (higher = sharper)
    contrast: float           # 95th - 5th percentile of gray levels
    brightness: float         # mean gray level
    ink_ratio: float          # fraction of pixels classified as ink
    score: int                # 0..100
    level: str                # "good" | "fair" | "poor"
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> str:
        head = f"Quality: {self.level.upper()} ({self.score}/100)"
        return head if not self.warnings else head + "\n- " + "\n- ".join(self.warnings)


def check_quality(gray: np.ndarray) -> QualityReport:
    """Analyse a grayscale image and return a QualityReport."""
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    warnings: list[str] = []
    penalty = 0

    # sharpness is measured on a normalised size so it does not depend on resolution
    scale = 800.0 / max(h, w)
    ref = cv2.resize(gray, (max(8, int(w * scale)), max(8, int(h * scale))), interpolation=cv2.INTER_AREA) \
        if scale < 1 else gray
    sharp = float(cv2.Laplacian(ref, cv2.CV_64F).var())
    brightness = float(gray.mean())
    otsu_t, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # contrast = gap between mean paper level and mean ink level (robust when ink is sparse)
    ink_px, paper_px = gray[th > 0], gray[th == 0]
    if len(ink_px) and len(paper_px):
        contrast = abs(float(paper_px.mean()) - float(ink_px.mean()))
        if len(ink_px) > len(paper_px):          # polarity: ink is the minority class
            contrast = abs(float(ink_px.mean()) - float(paper_px.mean()))
    else:
        contrast = 0.0
    ink_ratio = float((th > 0).mean())
    if ink_ratio > 0.5:
        ink_ratio = 1.0 - ink_ratio
    if contrast < 20:                      # nothing distinguishable from the paper -> Otsu only splits noise
        ink_ratio = 0.0

    if min(h, w) < 24 or max(h, w) < 48:
        warnings.append("Image resolution is very low - use a larger / closer picture.")
        penalty += 35
    elif min(h, w) < 48:
        warnings.append("Image resolution is low; recognition may be inaccurate.")
        penalty += 15
    if sharp < 15:
        warnings.append("Image looks blurry - hold the camera steady and focus on the writing.")
        penalty += 25
    elif sharp < 40:
        warnings.append("Image is slightly blurry.")
        penalty += 10
    if contrast < 35:
        warnings.append("Contrast is very low - write with darker ink or improve the lighting.")
        penalty += 25
    elif contrast < 70:
        warnings.append("Contrast is low.")
        penalty += 10
    if brightness < 70:
        warnings.append("Image is too dark.")
        penalty += 15
    elif brightness > 240 and contrast < 60:
        warnings.append("Image is over-exposed / washed out.")
        penalty += 15
    if ink_ratio < 0.002:
        warnings.append("Almost no handwriting detected - is the image empty?")
        penalty += 30
    elif ink_ratio > 0.35:
        warnings.append("Large dark areas detected (shadows or very dense writing).")
        penalty += 15

    score = int(max(0, 100 - penalty))
    level = "good" if score >= 75 else "fair" if score >= 50 else "poor"
    return QualityReport(w, h, sharp, contrast, brightness, ink_ratio, score, level, warnings)
