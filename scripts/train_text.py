#!/usr/bin/env python
"""Train the 'text' model.  Example:  python scripts/train_text.py --epochs 10 --source synthetic"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from handwriting_ai.training.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(default_task="text"))
