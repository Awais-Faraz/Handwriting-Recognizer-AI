"""Command line interface for training. Used by scripts/train*.py."""
from __future__ import annotations

import argparse
import json
import logging
import threading

from handwriting_ai.config import PATHS
from handwriting_ai.utils.errors import HandwritingAIError
from handwriting_ai.utils.logging_utils import setup_logging

from .runner import SOURCES, run_training
from .trainer import TrainConfig


def build_parser(default_task: str | None = None) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train a Handwriting Recognizer AI model.")
    p.add_argument("--task", choices=["digit", "char", "text"], default=default_task, required=default_task is None,
                   help="digit: MNIST-style CNN | char: EMNIST-style CNN | text: CNN+BiLSTM+CTC line model")
    p.add_argument("--source", default="synthetic", choices=["synthetic", "mnist", "emnist", "iam"],
                   help="Dataset. 'synthetic' needs no download (NOT real handwriting).")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--train-samples", type=int, default=6000, help="synthetic data only")
    p.add_argument("--val-samples", type=int, default=1000, help="synthetic data only")
    p.add_argument("--max-train-samples", type=int, default=0, help="cap real datasets (0 = all)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--run-name", default="")
    p.add_argument("--checkpoint-dir", default=str(PATHS.checkpoints_dir))
    p.add_argument("--resume", default="", help="path of a *_last.pt checkpoint to continue training from")
    p.add_argument("--base", type=int, default=0, help="CRNN: base channel width (default 16)")
    p.add_argument("--rnn-hidden", type=int, default=0, help="CRNN: LSTM hidden size (default 96)")
    p.add_argument("--time-budget", type=float, default=0,
                   help="stop gracefully after this many seconds (resume later with --resume)")
    return p


def main(argv: list[str] | None = None, default_task: str | None = None) -> int:
    args = build_parser(default_task).parse_args(argv)
    setup_logging(logging.INFO, to_file=False)
    if args.source not in SOURCES[args.task]:
        print(f"Task '{args.task}' supports sources: {', '.join(SOURCES[args.task])}")
        return 2
    mcfg = {}
    if args.task == "text":
        mcfg = {"base": args.base or 16, "rnn_hidden": args.rnn_hidden or 96}
    cfg = TrainConfig(task=args.task, data_source=args.source, epochs=args.epochs, batch_size=args.batch_size,
                      lr=args.lr, device=args.device, train_samples=args.train_samples, val_samples=args.val_samples,
                      max_train_samples=args.max_train_samples, seed=args.seed, run_name=args.run_name,
                      checkpoint_dir=args.checkpoint_dir, resume=args.resume, model_config=mcfg)
    stop = threading.Event()
    timer = None
    if args.time_budget > 0:
        timer = threading.Timer(args.time_budget, stop.set)
        timer.daemon = True
        timer.start()
    try:
        result = run_training(cfg, stop_event=stop)
    except HandwritingAIError as exc:
        print(f"\nERROR: {exc}")
        return 1
    finally:
        if timer:
            timer.cancel()
    summary = {k: result[k] for k in ("run_name", "best_score", "metrics", "test_metrics", "stopped_early",
                                      "best_checkpoint", "last_checkpoint", "seconds") if k in result}
    print("\n=== RESULT (measured) ===")
    print(json.dumps(summary, indent=2))
    if result["stopped_early"]:
        print("\nStopped before finishing all epochs. Continue with:\n"
              f"  --resume {result['last_checkpoint']} (same --epochs value)")
    return 0
