"""Low level OpenCV image operations.

Convention used across the whole project: after binarisation / normalisation the
"ink" image has **bright strokes (255) on a dark background (0)** - the same
polarity as MNIST / EMNIST.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from handwriting_ai.utils.errors import ImageLoadError

SUPPORTED_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")


# --------------------------------------------------------------------------- loading
def load_image(path: str | Path) -> np.ndarray:
    """Load an image as BGR uint8. Works with non-ASCII paths (unlike cv2.imread)."""
    path = Path(path)
    if not path.exists():
        raise ImageLoadError(f"File not found: {path}")
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception as exc:  # pragma: no cover - defensive
        raise ImageLoadError(f"Could not read '{path.name}': {exc}") from exc
    if img is None:
        raise ImageLoadError(f"'{path.name}' is not a valid image file.")
    return img


def save_image(path: str | Path, img: np.ndarray) -> None:
    path = Path(path)
    ext = path.suffix or ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise ImageLoadError(f"Could not encode image as {ext}")
    buf.tofile(str(path))


def ensure_bgr(img: np.ndarray) -> np.ndarray:
    """Accept gray / BGRA / BGR arrays and return BGR uint8."""
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


# --------------------------------------------------------------------------- basics
def to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img.copy()
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def limit_size(img: np.ndarray, max_side: int = 2000) -> np.ndarray:
    """Downscale very large photos so the rest of the pipeline stays fast."""
    h, w = img.shape[:2]
    scale = max_side / max(h, w)
    if scale >= 1.0:
        return img
    return cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)


def remove_noise(gray: np.ndarray, strength: int = 7) -> np.ndarray:
    """Noise removal. Non-local means for small/medium images, Gaussian for huge ones."""
    if gray.size <= 1_500_000:
        return cv2.fastNlMeansDenoising(gray, None, h=strength, templateWindowSize=7, searchWindowSize=21)
    return cv2.GaussianBlur(gray, (3, 3), 0)


def remove_background(gray: np.ndarray) -> np.ndarray:
    """Flatten uneven illumination / shadows (typical for phone photos).

    The background is estimated with a large morphological closing + blur and divided out.
    """
    k = max(15, (min(gray.shape[:2]) // 8) | 1)
    k = min(k, 101) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    bg = cv2.GaussianBlur(bg, (k, k), 0)
    out = cv2.divide(gray, bg, scale=255)
    return out


def enhance_contrast(gray: np.ndarray, clip_limit: float = 2.0, tile: int = 8) -> np.ndarray:
    """Local contrast enhancement with CLAHE."""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile, tile))
    return clahe.apply(gray)


def binarize(gray: np.ndarray, method: str = "otsu") -> np.ndarray:
    """Threshold a gray image so that ink -> 255 and background -> 0.

    method: 'otsu' (global), 'adaptive' (local Gaussian) or 'none' (soft inversion).
    """
    method = (method or "otsu").lower()
    if method == "adaptive":
        block = max(15, (min(gray.shape[:2]) // 10) | 1)
        block = block if block % 2 == 1 else block + 1
        return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY_INV, block, 12)
    if method == "none":
        # keep grey-level information: stretch contrast then invert
        lo, hi = np.percentile(gray, (1, 99))
        if hi - lo < 1:
            return np.zeros_like(gray)
        stretched = np.clip((gray.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255)
        return (255 - stretched).astype(np.uint8)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return th


def ensure_ink_bright(ink: np.ndarray) -> np.ndarray:
    """Handwriting normally covers a minority of the page. If more than half of the
    pixels are 'ink' the polarity is wrong -> invert."""
    if (ink > 127).mean() > 0.5:
        return 255 - ink
    return ink


def remove_small_components(ink: np.ndarray, min_area: int = 6) -> np.ndarray:
    """Remove isolated specks smaller than min_area pixels."""
    binary = (ink > 127).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    keep = np.zeros(n, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    out = np.where(keep[labels], ink, 0).astype(np.uint8)
    return out


def soften(ink: np.ndarray, sigma: float = 0.7) -> np.ndarray:
    """Slight blur so binarised strokes look like anti-aliased pen strokes
    (matches the statistics of the training data)."""
    return cv2.GaussianBlur(ink, (0, 0), sigma)


# --------------------------------------------------------------------------- geometry
def rotate(img: np.ndarray, angle: float, border_value: int = 0) -> np.ndarray:
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=border_value)


def estimate_skew_angle(ink: np.ndarray, max_angle: float = 10.0, step: float = 0.5) -> float:
    """Projection-profile skew estimation.

    The page is rotated through a range of angles; the angle that maximises the variance
    of the horizontal projection (sharpest line peaks) is the skew of the writing.
    Returns the correction angle in degrees (pass it to :func:`rotate`).
    """
    h, w = ink.shape[:2]
    scale = 400.0 / max(h, w)
    small = cv2.resize(ink, (max(8, int(w * scale)), max(8, int(h * scale))), interpolation=cv2.INTER_AREA) \
        if scale < 1 else ink
    small = (small > 127).astype(np.float32)
    if small.sum() < 10:
        return 0.0
    best_angle, best_score = 0.0, -1.0
    for angle in np.arange(-max_angle, max_angle + 1e-6, step):
        rot = rotate(small, float(angle))
        profile = rot.sum(axis=1)
        score = float(np.var(np.diff(profile)))
        if score > best_score:
            best_score, best_angle = score, float(angle)
    return best_angle


def deskew(ink: np.ndarray, max_angle: float = 10.0) -> tuple[np.ndarray, float]:
    angle = estimate_skew_angle(ink, max_angle=max_angle)
    if abs(angle) < 0.25:
        return ink, 0.0
    return rotate(ink, angle, 0), angle


def ink_bbox(ink: np.ndarray, threshold: int = 40) -> tuple[int, int, int, int] | None:
    """Bounding box (x0, y0, x1, y1) of all ink, x1/y1 exclusive. None if the image is blank."""
    ys, xs = np.where(ink > threshold)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def crop_to_ink(ink: np.ndarray, margin: int = 0) -> np.ndarray:
    box = ink_bbox(ink)
    if box is None:
        return ink
    x0, y0, x1, y1 = box
    h, w = ink.shape[:2]
    return ink[max(0, y0 - margin):min(h, y1 + margin), max(0, x0 - margin):min(w, x1 + margin)]


def resize_to_height(img: np.ndarray, height: int, min_width: int = 8, max_width: int | None = None) -> np.ndarray:
    """Resize keeping the aspect ratio so that the result has the given height."""
    h, w = img.shape[:2]
    new_w = max(min_width, int(round(w * height / max(h, 1))))
    if max_width is not None:
        new_w = min(new_w, max_width)
    interp = cv2.INTER_AREA if height < h else cv2.INTER_LINEAR
    return cv2.resize(img, (new_w, height), interpolation=interp)


def resize_image(img: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Resize to exactly (width, height)."""
    w, h = size
    ih, iw = img.shape[:2]
    interp = cv2.INTER_AREA if (w < iw or h < ih) else cv2.INTER_LINEAR
    return cv2.resize(img, (w, h), interpolation=interp)


def fit_to_box(img: np.ndarray, max_w: int, max_h: int) -> np.ndarray:
    """Scale an image down (never up) to fit in a box - used for GUI previews."""
    h, w = img.shape[:2]
    s = min(max_w / w, max_h / h, 1.0)
    if s >= 1.0:
        return img
    return cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
