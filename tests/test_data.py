import gzip
import struct

import numpy as np
import pytest

from handwriting_ai.data import synthetic
from handwriting_ai.data.charset import CHAR_CLASSES, DIGIT_CLASSES, TEXT_CHARSET, CharCodec
from handwriting_ai.data.datasets import GlyphDataset, LineDataset, make_ctc_collate
from handwriting_ai.data.iam_loader import load_iam, parse_lines_txt, split_of
from handwriting_ai.data.idx_loader import load_emnist, load_mnist, mnist_available, read_idx_images, read_idx_labels
from handwriting_ai.utils.errors import DatasetNotFoundError


def _write_idx(path, images=None, labels=None, gz=False):
    if images is not None:
        payload = struct.pack(">IIII", 2051, *images.shape) + images.tobytes()
    else:
        payload = struct.pack(">II", 2049, len(labels)) + labels.astype(np.uint8).tobytes()
    with (gzip.open if gz else open)(path, "wb") as fh:
        fh.write(payload)


def test_charset_codec_roundtrip():
    c = CharCodec()
    assert c.num_classes == len(TEXT_CHARSET) + 1
    idx = c.encode("Hello, World 42!")
    assert 0 not in idx and c.decode(idx) == "Hello, World 42!"
    assert c.clean("héllo€") == "hllo"
    assert c.encode("é€") == []
    with pytest.raises(ValueError):
        c.encode("é", strict=True)
    with pytest.raises(ValueError):
        CharCodec("aab")


def test_class_orders_match_emnist():
    assert DIGIT_CLASSES == "0123456789" and CHAR_CLASSES[10] == "A" and CHAR_CLASSES[36] == "a" and len(CHAR_CLASSES) == 62


def test_synthetic_glyphs_deterministic_and_balanced():
    X1, y1 = synthetic.generate_glyph_arrays(DIGIT_CLASSES, 50, seed=3)
    X2, y2 = synthetic.generate_glyph_arrays(DIGIT_CLASSES, 50, seed=3)
    assert X1.shape == (50, 28, 28) and X1.dtype == np.uint8 and X1.max() > 100
    assert np.array_equal(X1, X2) and np.array_equal(y1, y2)
    assert set(np.bincount(y1)) == {5}


def test_synthetic_lines_use_valid_charset():
    samples = synthetic.generate_line_samples(20, seed=1, charset=TEXT_CHARSET)
    for img, text in samples:
        assert img.shape[0] == 32 and img.shape[1] >= 16
        assert text and CharCodec().supports(text)


def test_datasets_and_collate():
    X, y = synthetic.generate_glyph_arrays(DIGIT_CLASSES, 10, 0)
    ds = GlyphDataset(X, y, augment=True)
    x, lab = ds[0]
    assert x.shape == (1, 28, 28) and 0 <= x.min() and x.max() <= 1 and isinstance(lab, int)
    codec = CharCodec()
    ld = LineDataset(synthetic.generate_line_samples(6, 0, charset=TEXT_CHARSET), codec, augment=True)
    imgs, widths, targets, tlens, texts = make_ctc_collate(codec)([ld[i] for i in range(4)])
    assert imgs.shape[0] == 4 and imgs.shape[-1] % 4 == 0 and imgs.shape[-1] >= int(widths.max())
    assert targets.numel() == int(tlens.sum())


def test_idx_readers_plain_and_gzip(tmp_path):
    imgs = np.random.randint(0, 255, (5, 28, 28), dtype=np.uint8)
    labs = np.arange(5)
    _write_idx(tmp_path / "images", images=imgs)
    _write_idx(tmp_path / "labels.gz", labels=labs, gz=True)
    assert np.array_equal(read_idx_images(tmp_path / "images"), imgs)
    assert read_idx_labels(tmp_path / "labels.gz").tolist() == list(range(5))
    (tmp_path / "bad").write_bytes(struct.pack(">IIII", 1, 1, 1, 1))
    with pytest.raises(ValueError):
        read_idx_images(tmp_path / "bad")


def test_mnist_and_emnist_loaders(tmp_path):
    imgs = np.random.randint(0, 255, (6, 28, 28), dtype=np.uint8)
    labs = np.array([0, 1, 2, 3, 4, 5])
    for p in ("train", "t10k"):
        _write_idx(tmp_path / f"{p}-images-idx3-ubyte", images=imgs)
        _write_idx(tmp_path / f"{p}-labels-idx1-ubyte.gz", labels=labs, gz=True)
    assert mnist_available(tmp_path)
    X, y = load_mnist(True, tmp_path)
    assert X.shape == (6, 28, 28) and y.tolist() == labs.tolist()
    for p in ("train", "test"):
        _write_idx(tmp_path / f"emnist-byclass-{p}-images-idx3-ubyte", images=imgs)
        _write_idx(tmp_path / f"emnist-byclass-{p}-labels-idx1-ubyte", labels=labs)
    Xe, _ = load_emnist("byclass", True, tmp_path)
    assert np.array_equal(Xe[0], imgs[0].T)               # EMNIST orientation fix


def test_missing_datasets_give_helpful_errors(tmp_path):
    with pytest.raises(DatasetNotFoundError, match="docs/DATASETS.md"):
        load_mnist(True, tmp_path)
    with pytest.raises(DatasetNotFoundError, match="registration"):
        load_iam("train", tmp_path)


def test_iam_parsing_and_split(tmp_path):
    lt = tmp_path / "lines.txt"
    lt.write_text("# comment\na01-000u-00 ok 154 408 768 27 51 AT A|MOVE|to stop\n"
                  "a01-000u-01 err 154 408 768 27 51 BROKEN\n")
    s = parse_lines_txt(lt, tmp_path / "lines")
    assert len(s) == 1 and s[0].text == "A MOVE to stop"
    assert s[0].path == tmp_path / "lines" / "a01" / "a01-000u" / "a01-000u-00.png"
    assert split_of("a01-000u-00") == split_of("a01-000u-05") in ("train", "val", "test")
