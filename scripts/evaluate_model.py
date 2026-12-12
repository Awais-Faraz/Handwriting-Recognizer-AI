#!/usr/bin/env python
"""Evaluate a checkpoint on a dataset and print MEASURED metrics.

Examples:
  python scripts/evaluate_model.py checkpoints/text_crnn_synthetic_best.pt --source synthetic --beam 10
  python scripts/evaluate_model.py my_digit_model.pt --source mnist
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from handwriting_ai.data.charset import CharCodec  # noqa: E402
from handwriting_ai.evaluation import evaluate_classifier, evaluate_ctc  # noqa: E402
from handwriting_ai.models import load_checkpoint  # noqa: E402
from handwriting_ai.training.runner import build_glyph_data, build_line_data  # noqa: E402
from handwriting_ai.training.trainer import TrainConfig  # noqa: E402
from handwriting_ai.utils.device import get_device  # noqa: E402
from handwriting_ai.utils.errors import HandwritingAIError  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("--source", default="synthetic", choices=["synthetic", "mnist", "emnist", "iam"])
    ap.add_argument("--samples", type=int, default=1000, help="synthetic test samples")
    ap.add_argument("--seed", type=int, default=999, help="synthetic data seed (different from training seeds)")
    ap.add_argument("--beam", type=int, default=0, help="CTC beam width (0 = greedy)")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    device = get_device(a.device)
    model, ck = load_checkpoint(a.checkpoint, device)
    cfg = TrainConfig(task=ck["task"], data_source=a.source, val_samples=a.samples, train_samples=8, seed=a.seed - 2,
                      batch_size=64)
    try:
        if ck["task"] == "text":
            codec = CharCodec(ck["charset"])
            *_, test, _ = build_line_data(cfg, codec)
            res = evaluate_ctc(model, test, codec, device, beam_width=a.beam)
        else:
            *_, test, classes, _ = build_glyph_data(cfg)
            res = evaluate_classifier(model, test, device, classes)
            res.pop("confusion_matrix", None)
    except HandwritingAIError as exc:
        print(f"ERROR: {exc}")
        return 1
    print(json.dumps({"checkpoint": a.checkpoint, "source": a.source, **res}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
