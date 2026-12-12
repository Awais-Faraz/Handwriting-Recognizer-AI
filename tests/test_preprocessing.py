import cv2
import numpy as np
import pytest

from handwriting_ai.data import synthetic
from handwriting_ai.preprocessing import (PreprocessOptions, check_quality, load_image, prepare_glyph, prepare_line,
                                          preprocess_image, save_image, segment_glyphs, segment_lines, word_gaps)
from handwriting_ai.preprocessing import image_ops as ops
from handwriting_ai.utils.errors import ImageLoadError


@pytest.fixture(scope="module")
def page():
    return synthetic.render_page(["Hello world", "second line here", "third one"], seed=1)


def test_load_save_roundtrip_unicode_path(tmp_path, page):
    p = tmp_path / "bild_ü.png"
    save_image(p, page)
    assert load_image(p).shape == page.shape


def test_load_errors(tmp_path):
    with pytest.raises(ImageLoadError):
        load_image(tmp_path / "missing.png")
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not an image")
    with pytest.raises(ImageLoadError):
        load_image(bad)


def test_grayscale_and_ensure_bgr():
    g = np.random.randint(0, 255, (20, 30), np.uint8)
    assert ops.ensure_bgr(g).shape == (20, 30, 3)
    assert ops.to_gray(ops.ensure_bgr(g)).shape == (20, 30)
    assert ops.to_gray(np.dstack([g, g, g, g])).ndim == 2


def test_binarize_ink_is_bright(page):
    ink = ops.ensure_ink_bright(ops.binarize(ops.to_gray(page)))
    assert set(np.unique(ink)) <= {0, 255}
    assert (ink > 0).mean() < 0.5


def test_denoise_reduces_noise():
    rng = np.random.default_rng(0)
    clean = np.full((80, 80), 200, np.uint8)
    noisy = np.clip(clean + rng.normal(0, 15, clean.shape), 0, 255).astype(np.uint8)
    assert ops.remove_noise(noisy).std() < noisy.std()


def test_deskew_recovers_rotation():
    flat = synthetic.render_page(["Hello world", "second line here", "third one"], seed=1, rotate=0.0)
    ink = ops.ensure_ink_bright(ops.binarize(ops.to_gray(flat)))
    assert abs(ops.deskew(ink)[1]) <= 0.5                       # already straight -> (almost) no correction
    fixed, angle = ops.deskew(ops.rotate(ink, 5))
    assert abs(angle + 5) <= 1.0                                # a 5 degree skew is undone


def test_resize_helpers():
    img = np.zeros((100, 200), np.uint8)
    assert ops.resize_to_height(img, 32).shape == (32, 64)
    assert ops.resize_image(img, (50, 40)).shape == (40, 50)
    assert ops.fit_to_box(img, 100, 100).shape[1] <= 100


def test_pipeline_outputs(page):
    res = preprocess_image(page)
    assert res.ink.shape == res.gray.shape and res.ink.dtype == np.uint8
    assert "thresholded" in res.steps
    assert abs(res.skew_angle) <= 10


def test_pipeline_options_disable_steps(page):
    res = preprocess_image(page, PreprocessOptions(denoise=False, enhance=False, remove_background=False,
                                                   deskew=False, binarization="adaptive"))
    assert "denoised" not in res.steps and "deskewed" not in res.steps


def test_segment_lines_finds_three(page):
    res = preprocess_image(page)
    assert len(segment_lines(res.ink)) == 3


def test_segment_single_line_and_blank():
    line = (synthetic.render_text_line("hello", np.random.default_rng(0), synthetic.available_fonts()) * 255).astype(np.uint8)
    assert len(segment_lines(line)) == 1
    assert segment_lines(np.zeros((200, 300), np.uint8)) == []


def test_glyph_segmentation_and_spaces():
    canvas = np.zeros((40, 200), np.uint8)
    for x in (10, 30, 120):                      # two close glyphs (5 px gap), then a word gap
        cv2.rectangle(canvas, (x, 8), (x + 15, 32), 255, -1)
    boxes = segment_glyphs(canvas)
    assert len(boxes) == 3
    assert word_gaps(boxes) == [False, False, True]


def test_i_dot_is_merged():
    c = np.zeros((50, 30), np.uint8)
    cv2.rectangle(c, (12, 20), (16, 45), 255, -1)       # stem
    cv2.rectangle(c, (12, 8), (16, 12), 255, -1)        # dot
    assert len(segment_glyphs(c)) == 1


def test_prepare_glyph_and_line_shapes():
    g = np.zeros((60, 40), np.uint8)
    g[10:50, 15:25] = 255
    out = prepare_glyph(g)
    assert out.shape == (28, 28) and 0 <= out.min() and out.max() <= 1
    ys, xs = np.indices(out.shape)
    assert abs((xs * out).sum() / out.sum() - 13.5) < 1.0          # centred by mass
    assert prepare_line(np.zeros((50, 100), np.uint8)).shape[0] == 32


def test_quality_good_and_bad(page):
    assert check_quality(ops.to_gray(page)).level == "good"
    blank = np.full((300, 500), 200, np.uint8)
    assert any("handwriting" in w.lower() for w in check_quality(blank).warnings)
    blurry = cv2.GaussianBlur(ops.to_gray(page), (0, 0), 9)
    assert any("blurry" in w.lower() for w in check_quality(blurry).warnings)
    assert check_quality(np.zeros((10, 20), np.uint8)).level == "poor"
