import pytest
import torch

from handwriting_ai.data.charset import CHAR_CLASSES, TEXT_CHARSET
from handwriting_ai.models import (CRNN, CharCNN, DigitCNN, build_model, checkpoint_info, count_parameters,
                                   list_checkpoints, load_checkpoint, save_checkpoint)
from handwriting_ai.utils.errors import ModelNotAvailableError


def test_digit_cnn_shapes_and_probs():
    m = DigitCNN().eval()
    out = m(torch.rand(4, 1, 28, 28))
    assert out.shape == (4, 10)
    assert torch.allclose(torch.softmax(out, 1).sum(1), torch.ones(4), atol=1e-5)


def test_char_cnn_shape():
    assert CharCNN().eval()(torch.rand(3, 1, 28, 28)).shape == (3, len(CHAR_CLASSES))


def test_crnn_shapes_and_lengths():
    m = CRNN(num_classes=len(TEXT_CHARSET) + 1, base=8, rnn_hidden=16).eval()
    out = m(torch.rand(2, 1, 32, 128))
    assert out.shape == (32, 2, len(TEXT_CHARSET) + 1)                       # T = W // 4
    assert torch.allclose(out.exp().sum(-1), torch.ones(32, 2), atol=1e-4)    # log-softmax over classes
    assert CRNN.output_lengths(torch.tensor([128, 2])).tolist() == [32, 1]


def test_crnn_ctc_loss_backward():
    m = CRNN(num_classes=10, base=8, rnn_hidden=16)
    lp = m(torch.rand(2, 1, 32, 64))
    loss = torch.nn.CTCLoss(zero_infinity=True)(lp, torch.tensor([1, 2, 3, 4]), torch.tensor([16, 16]), torch.tensor([2, 2]))
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None for p in m.parameters())


def test_factory():
    assert count_parameters(build_model("digit_cnn")) > 1000
    with pytest.raises(KeyError):
        build_model("nope")


def test_untrained_model_is_not_accurate_by_construction():
    # sanity: a random model must not be confidently right on random noise
    m = DigitCNN().eval()
    p = torch.softmax(m(torch.rand(64, 1, 28, 28)), 1)
    assert p.max(1).values.mean() < 0.99


def test_checkpoint_roundtrip(tmp_path):
    m = build_model("digit_cnn")
    opt = torch.optim.AdamW(m.parameters())
    path = save_checkpoint(tmp_path / "a.pt", m, "digit_cnn", "0123456789", optimizer=opt, epoch=3,
                           metrics={"val_acc": 0.5}, meta={"data_source": "unit-test"})
    m2, ck = load_checkpoint(path)
    x = torch.rand(2, 1, 28, 28)
    assert torch.allclose(m.eval()(x), m2(x), atol=1e-6)
    assert ck["epoch"] == 3 and "optimizer_state" in ck
    info = checkpoint_info(path)
    assert info.task == "digit" and info.data_source == "unit-test" and info.params == count_parameters(m)
    assert [i.name for i in list_checkpoints(tmp_path, "digit")] == ["a.pt"]
    assert list_checkpoints(tmp_path, "text") == []


def test_checkpoint_errors(tmp_path):
    with pytest.raises(ModelNotAvailableError):
        load_checkpoint(tmp_path / "missing.pt")
    (tmp_path / "junk.pt").write_bytes(b"garbage")
    with pytest.raises(ModelNotAvailableError):
        load_checkpoint(tmp_path / "junk.pt")
    assert list_checkpoints(tmp_path) == []              # unreadable files are skipped, not fatal
