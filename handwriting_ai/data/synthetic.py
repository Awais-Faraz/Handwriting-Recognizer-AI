"""Synthetic demo data.

IMPORTANT: this is **not real handwriting**. Text is rendered with ordinary computer fonts and
then distorted (elastic warping, slant, rotation, stroke-width change, blur, noise) so that
the training / inference code can be exercised end-to-end without downloading any dataset.
Models trained only on this data will NOT generalise well to real human handwriting. Use MNIST,
EMNIST and IAM (see docs/DATASETS.md) for real training.
"""
from __future__ import annotations

import os
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from handwriting_ai.preprocessing.segmentation import prepare_glyph, prepare_line

_FONT_FILES = ["DejaVuSans.ttf", "DejaVuSans-Bold.ttf", "DejaVuSans-Oblique.ttf", "DejaVuSerif.ttf",
               "DejaVuSerif-Italic.ttf", "DejaVuSansMono.ttf", "DejaVuSerif-Bold.ttf",
               "DejaVuSansMono-Oblique.ttf"]
_FONT_CACHE: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}


def available_fonts() -> list[str]:
    """DejaVu fonts shipped with matplotlib (always installed) + any .ttf in data/fonts/."""
    import matplotlib
    paths = []
    base = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    for f in _FONT_FILES:
        if (base / f).exists():
            paths.append(str(base / f))
    extra = Path(os.environ.get("HWR_FONT_DIR", Path(__file__).resolve().parents[2] / "data" / "fonts"))
    if extra.exists():
        paths += [str(p) for p in sorted(extra.glob("*.ttf"))] + [str(p) for p in sorted(extra.glob("*.otf"))]
    if not paths:
        raise RuntimeError("No usable fonts found for synthetic data generation.")
    return paths


def _font(path: str, size: int) -> ImageFont.FreeTypeFont:
    key = (path, size)
    if key not in _FONT_CACHE:
        _FONT_CACHE[key] = ImageFont.truetype(path, size)
    return _FONT_CACHE[key]


# --------------------------------------------------------------------------- distortions
def elastic(img: np.ndarray, rng: np.random.Generator, alpha: float = 6.0, sigma: float = 4.0) -> np.ndarray:
    """Smooth random displacement field (makes strokes wobble like a hand)."""
    h, w = img.shape[:2]
    dx = cv2.GaussianBlur(rng.uniform(-1, 1, (h, w)).astype(np.float32), (0, 0), sigma) * alpha
    dy = cv2.GaussianBlur(rng.uniform(-1, 1, (h, w)).astype(np.float32), (0, 0), sigma) * alpha
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(img, xs + dx * 3, ys + dy * 3, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def _thickness(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    r = rng.random()
    k = np.ones((2, 2), np.uint8)
    if r < 0.30:
        return cv2.dilate(img, k)
    if r < 0.45:
        return cv2.erode(img, k)
    return img


def _affine(img: np.ndarray, rng: np.random.Generator, rot: float, shear: float, scale=(0.9, 1.1)) -> np.ndarray:
    h, w = img.shape[:2]
    a = np.deg2rad(rng.uniform(-rot, rot))
    sh = rng.uniform(-shear, shear)
    s = rng.uniform(*scale)
    m = np.array([[s * np.cos(a), -s * np.sin(a) + sh, 0], [s * np.sin(a), s * np.cos(a), 0]], dtype=np.float32)
    c = np.array([w / 2, h / 2])
    m[:, 2] = c - m[:, :2] @ c
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def _finish(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    img = cv2.GaussianBlur(img, (0, 0), float(rng.uniform(0.4, 1.0)))
    if rng.random() < 0.5:
        noise = rng.normal(0, rng.uniform(2, 10), img.shape)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return img


# --------------------------------------------------------------------------- glyphs
def render_glyph(char: str, rng: np.random.Generator, fonts: list[str]) -> np.ndarray:
    """One distorted character, normalised like MNIST: float32 28x28 in [0,1], ink bright."""
    size = int(rng.integers(36, 52))
    f = _font(fonts[int(rng.integers(len(fonts)))], size)
    canvas = Image.new("L", (96, 96), 0)
    d = ImageDraw.Draw(canvas)
    bb = d.textbbox((0, 0), char, font=f)
    d.text(((96 - (bb[2] - bb[0])) / 2 - bb[0], (96 - (bb[3] - bb[1])) / 2 - bb[1]), char, fill=255, font=f)
    img = np.asarray(canvas)
    img = _affine(img, rng, rot=15, shear=0.30, scale=(0.8, 1.1))
    img = elastic(img, rng, alpha=float(rng.uniform(1.5, 4.0)), sigma=float(rng.uniform(5, 8)))
    img = _thickness(img, rng)
    img = _finish(img, rng)
    return prepare_glyph(img)


def generate_glyph_arrays(classes: str, n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """n samples, classes cycled evenly. Returns (images uint8 (n,28,28), labels int64 (n,))."""
    rng = np.random.default_rng(seed)
    fonts = available_fonts()
    X = np.zeros((n, 28, 28), dtype=np.uint8)
    y = np.zeros(n, dtype=np.int64)
    order = np.arange(n) % len(classes)
    rng.shuffle(order)
    for i, c in enumerate(order):
        X[i] = (render_glyph(classes[c], rng, fonts) * 255).astype(np.uint8)
        y[i] = c
    return X, y


# --------------------------------------------------------------------------- text lines
WORDS = ("the of and to in is you that it he was for on are as with his they at be this from I have or by one had "
         "not but what all were when we there can an your which their said if do will each about how up out them "
         "then she many some so these would other into has her two like him see time could no make than first been "
         "its who now people my made over did down only way find use may water long little very after words called "
         "just where most know hand write read paper pen letter name number house tree green blue red day night "
         "hello world good morning thank please yes today school book home city river mountain garden summer winter").split()


def random_text(rng: random.Random, min_chars: int = 4, max_chars: int = 24) -> str:
    target = rng.randint(min_chars, max_chars)
    words: list[str] = []
    while sum(len(w) + 1 for w in words) < target:
        r = rng.random()
        if r < 0.08:
            w = str(rng.randint(0, 9999))
        elif r < 0.22:
            w = rng.choice(WORDS).capitalize()
        else:
            w = rng.choice(WORDS)
        if rng.random() < 0.08:
            w += rng.choice([".", ",", "!", "?", ";", ":"])
        words.append(w)
    text = " ".join(words)
    while len(text) > max_chars:                   # trim whole words first
        if " " in text:
            text = text.rsplit(" ", 1)[0]
        else:
            text = text[:max_chars]
    return text.rstrip(" ") or "a"


def render_text_line(text: str, rng: np.random.Generator, fonts: list[str], height: int = 32) -> np.ndarray:
    """Render one text line -> float32 (height, W) in [0,1], ink bright, normalised like real input."""
    size = int(rng.integers(34, 46))
    font = _font(fonts[int(rng.integers(len(fonts)))], size)
    jitter = int(rng.integers(0, 4))
    spacing = float(rng.uniform(-1.0, 3.0))
    pad = 16
    width = int(sum(font.getlength(c) + spacing for c in text)) + 2 * pad + 8
    canvas = Image.new("L", (max(width, 48), size * 2 + 8), 0)
    d = ImageDraw.Draw(canvas)
    x = float(pad)
    for ch in text:
        d.text((x, size * 0.3 + int(rng.integers(-jitter, jitter + 1))), ch, fill=255, font=font)
        x += font.getlength(ch) + spacing
    img = np.asarray(canvas)
    img = _affine(img, rng, rot=3, shear=0.25, scale=(0.95, 1.05))
    img = elastic(img, rng, alpha=float(rng.uniform(0.8, 2.0)), sigma=float(rng.uniform(6, 10)))
    img = _thickness(img, rng)
    img = _finish(img, rng)
    return prepare_line(img, height=height, margin=int(rng.integers(1, 4)))


def generate_line_samples(n: int, seed: int = 0, height: int = 32, max_chars: int = 22,
                          charset: str | None = None) -> list[tuple[np.ndarray, str]]:
    """List of (image uint8 (H,W), text)."""
    rng_py = random.Random(seed)
    rng = np.random.default_rng(seed)
    fonts = available_fonts()
    out = []
    while len(out) < n:
        text = random_text(rng_py, 3, max_chars)
        if charset is not None:
            text = "".join(c for c in text if c in charset).strip()
            if not text:
                continue
        img = (render_text_line(text, rng, fonts, height) * 255).astype(np.uint8)
        out.append((img, text))
    return out


# --------------------------------------------------------------------------- demo pages
def render_page(lines: list[str], seed: int = 0, size: tuple[int, int] = (900, 520), rotate: float = 1.5,
                paper_noise: float = 8.0) -> np.ndarray:
    """A 'photo of a sheet of paper' (dark ink on light paper, BGR) used for demos and tests."""
    rng = np.random.default_rng(seed)
    fonts = available_fonts()
    w, h = size
    page = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(page)
    y = 40
    for text in lines:
        f = _font(fonts[int(rng.integers(len(fonts)))], int(rng.integers(34, 42)))
        d.text((int(rng.integers(30, 60)), y), text, fill=255, font=f)
        y += int(rng.integers(95, 115))
    ink = np.asarray(page)
    ink = elastic(ink, rng, alpha=1.2, sigma=9)
    paper = np.full((h, w), 232, np.float32)
    paper += cv2.GaussianBlur(rng.normal(0, 14, (h, w)).astype(np.float32), (0, 0), 60) * 3   # uneven light
    paper += rng.normal(0, paper_noise, (h, w))
    out = paper - ink.astype(np.float32) * 0.75
    out = np.clip(out, 0, 255).astype(np.uint8)
    m = cv2.getRotationMatrix2D((w / 2, h / 2), rotate, 1.0)
    out = cv2.warpAffine(out, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
