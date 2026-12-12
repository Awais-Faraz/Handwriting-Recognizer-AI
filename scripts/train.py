#!/usr/bin/env python
"""Generic training entry point:  python scripts/train.py --task digit|char|text [options]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from handwriting_ai.training.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
