import os
import sys
import tempfile
from pathlib import Path

# Redirect all user data (settings, history db, corrections) to a temp dir BEFORE importing the package.
_TMP = tempfile.mkdtemp(prefix="hwr_test_")
os.environ["HWR_HOME"] = _TMP
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402
import torch  # noqa: E402

from handwriting_ai.data.charset import CHAR_CLASSES, DIGIT_CLASSES, TEXT_CHARSET  # noqa: E402
from handwriting_ai.models import build_model, save_checkpoint  # noqa: E402


@pytest.fixture(scope="session")
def tiny_ckpt_dir(tmp_path_factory):
    """Randomly initialised (UNTRAINED) checkpoints - used only to test plumbing, never accuracy."""
    d = tmp_path_factory.mktemp("ckpts")
    torch.manual_seed(0)
    for mt, cs, cfg in (("digit_cnn", DIGIT_CLASSES, {}), ("char_cnn", CHAR_CLASSES, {}),
                        ("crnn", TEXT_CHARSET, {"base": 8, "rnn_hidden": 16, "rnn_layers": 1})):
        n = len(cs) + (1 if mt == "crnn" else 0)
        m = build_model(mt, {"num_classes": n, **cfg})
        save_checkpoint(d / f"{mt}_untrained_best.pt", m, mt, cs, epoch=0, meta={"data_source": "none"})
    return d
