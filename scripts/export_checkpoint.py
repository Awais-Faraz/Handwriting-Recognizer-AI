#!/usr/bin/env python
"""Make a small inference-only copy of a checkpoint (no optimizer state):  python scripts/export_checkpoint.py in.pt out.pt"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from handwriting_ai.models.checkpoint import strip_checkpoint  # noqa: E402

if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    out = strip_checkpoint(sys.argv[1], sys.argv[2])
    print(f"Wrote {out} ({out.stat().st_size / 1024:.0f} KB)")
