"""GUI-independent recognition tests."""
from pathlib import Path

import numpy as np
import pytest

from handwriting_ai.config import PATHS, Settings
from handwriting_ai.data import synthetic
from handwriting_ai.evaluation import cer
from handwriting_ai.recognition import RecognitionEngine
from handwriting_ai.utils.errors import ModelNotAvailableError

SHIPPED = Path(__file__).resolve().parents[1] / "checkpoints"
LINES = ["Hello world 2026", "the quick river, please", "Thank you very much!"]


@pytest.fixture()
def engine(tiny_ckpt_dir):
    return RecognitionEngine(Settings(device="cpu"), tiny_ckpt_dir)


def test_all_modes_run_with_untrained_models(engine):
    page = synthetic.render_page(LINES, seed=1)
    for mode in ("text", "digit", "character"):
        r = engine.recognize(page, mode)
        assert isinstance(r.text, str) and 0.0 <= r.confidence <= 1.0
        assert r.elapsed_ms > 0 and r.preprocess.ink.shape[:2] == r.preprocess.gray.shape


def test_untrained_model_does_not_magically_read(engine):
    r = engine.recognize(synthetic.render_page(LINES, seed=1), "text")
    assert cer(["\n".join(LINES)], [r.text]) > 0.5          # proves the tests cannot pass by accident


def test_line_detection_and_bboxes(engine):
    r = engine.recognize(synthetic.render_page(LINES, seed=2), "digit")
    assert len(r.lines) == 3 and all(l.bbox[2] > l.bbox[0] for l in r.lines)


def test_beam_search_option(tiny_ckpt_dir):
    e = RecognitionEngine(Settings(device="cpu", use_beam_search=True, beam_width=4), tiny_ckpt_dir)
    assert isinstance(e.recognize(synthetic.render_page(LINES[:1], seed=1), "text").text, str)


def test_blank_image_gives_warning_not_crash(engine):
    r = engine.recognize(np.full((200, 400, 3), 230, np.uint8), "text")
    assert r.text == "" and any("No handwriting" in w or "handwriting" in w for w in r.warnings)


def test_recognize_from_path_and_batch_isolation(engine, tmp_path):
    from handwriting_ai.preprocessing import save_image
    good = tmp_path / "good.png"
    save_image(good, synthetic.render_page(LINES[:1], seed=1))
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"nope")
    seen = []
    out = engine.recognize_batch([good, bad, tmp_path / "missing.png"], "text", progress=lambda *a: seen.append(a[0]))
    assert [isinstance(r, Exception) for _, r in out] == [False, True, True] and seen == [1, 2, 3]


def test_invalid_mode(engine):
    with pytest.raises(ValueError):
        engine.recognize(np.zeros((50, 50, 3), np.uint8), "klingon")


def test_missing_model_message(tmp_path):
    with pytest.raises(ModelNotAvailableError, match="No trained 'text' model"):
        RecognitionEngine(Settings(device="cpu"), tmp_path).recognize(np.zeros((50, 50, 3), np.uint8), "text")


def test_active_checkpoint_selection(tiny_ckpt_dir):
    s = Settings(device="cpu")
    s.set_active_checkpoint("digit", "digit_cnn_untrained_best.pt")
    e = RecognitionEngine(s, tiny_ckpt_dir)
    assert e.get_model("digit")[2] == "digit_cnn_untrained_best.pt"


def test_settings_roundtrip_and_corrupt_file(tmp_path):
    s = Settings(theme="light", beam_width=7)
    s.save(tmp_path / "s.json")
    assert Settings.load(tmp_path / "s.json").beam_width == 7
    (tmp_path / "bad.json").write_text("{not json")
    assert Settings.load(tmp_path / "bad.json").theme == "dark"       # falls back to defaults


@pytest.mark.skipif(not (SHIPPED / "text_crnn_synthetic_best.pt").exists(), reason="shipped demo checkpoint not present")
def test_shipped_text_model_on_synthetic_page():
    """Measured check of the shipped demo model - on SYNTHETIC data only (not real handwriting)."""
    e = RecognitionEngine(Settings(device="cpu"), SHIPPED)
    refs, hyps = [], []
    for seed in range(4):
        r = e.recognize(synthetic.render_page(LINES, seed=seed), "text")
        refs.append("\n".join(LINES))
        hyps.append(r.text)
    assert cer(refs, hyps) < 0.15
