#!/usr/bin/env python
"""Launch Handwriting Recognizer AI.   Usage:  python main.py"""
import sys

try:
    from handwriting_ai.gui.app import run
except ImportError as exc:          # missing dependency -> friendly message
    print(f"Missing dependency: {exc}\nInstall everything with:  pip install -r requirements.txt")
    sys.exit(1)

if __name__ == "__main__":
    run()
