import threading

import numpy as np
import pytest

from handwriting_ai.models import load_checkpoint, read_checkpoint
from handwriting_ai.training import TrainConfig, run_training
from handwriting_ai.training.plots import save_history_plot
from handwriting_ai.utils.errors import DatasetNotFoundError, HandwritingAIError


def _cfg(tmp_path, **kw):
    base = dict(task="digit", epochs=2, batch_size=32, train_samples=160, val_samples=40, checkpoint_dir=str(tmp_path),
                device="cpu", run_name="t")
    base.update(kw)
    return TrainConfig(**base)


def test_digit_training_saves_checkpoints_and_metrics(tmp_path):
    seen = []
    res = run_training(_cfg(tmp_path), progress=lambda i: seen.append(i["epoch"]))
    assert seen == [1, 2] and (tmp_path / "t_last.pt").exists() and (tmp_path / "t_best.pt").exists()
    assert (tmp_path / "t_curves.png").stat().st_size > 1000
    assert 0.0 <= res["test_metrics"]["test_acc"] <= 1.0
    ck = read_checkpoint(tmp_path / "t_best.pt")
    assert ck["meta"]["synthetic"] is True and "test_acc" in ck["metrics"]


def test_training_actually_learns(tmp_path):
    res = run_training(_cfg(tmp_path, epochs=3, train_samples=600, val_samples=100, run_name="learn"))
    h = res["history"]["train_loss"]
    assert h[-1] < h[0]


def test_resume_continues_epoch_counter(tmp_path):
    run_training(_cfg(tmp_path, epochs=1))
    seen = []
    res = run_training(_cfg(tmp_path, epochs=3, resume=str(tmp_path / "t_last.pt")), progress=lambda i: seen.append(i["epoch"]))
    assert seen == [2, 3] and len(res["history"]["train_loss"]) == 3


def test_stop_event_stops_gracefully(tmp_path):
    ev = threading.Event()
    ev.set()
    res = run_training(_cfg(tmp_path, run_name="stopped"), stop_event=ev)
    assert res["stopped_early"] is True


def test_crnn_ctc_training_smoke(tmp_path):
    res = run_training(TrainConfig(task="text", epochs=1, batch_size=8, train_samples=24, val_samples=8, device="cpu",
                                   checkpoint_dir=str(tmp_path), run_name="c", model_config={"base": 8, "rnn_hidden": 16}))
    assert {"val_cer", "val_wer"} <= set(res["metrics"]) and "test_cer" in res["test_metrics"]
    model, ck = load_checkpoint(tmp_path / "c_best.pt")
    assert ck["task"] == "text"


def test_missing_real_dataset_is_reported(tmp_path):
    with pytest.raises(DatasetNotFoundError):
        run_training(_cfg(tmp_path, data_source="mnist"))
    with pytest.raises(HandwritingAIError):
        run_training(_cfg(tmp_path, data_source="iam"))        # wrong source for the digit task


def test_plot_written_for_both_layouts(tmp_path):
    h = {"train_loss": [1, .5], "val_loss": [1.1, .6], "train_acc": [.5, .8], "val_acc": [.4, .7], "val_cer": [.5, .2], "val_wer": [.9, .5]}
    assert save_history_plot(h, tmp_path / "a.png", "digit").exists()
    assert save_history_plot(h, tmp_path / "b.png", "text").exists()
    assert save_history_plot({}, tmp_path / "c.png", "digit").exists()        # empty history must not crash
