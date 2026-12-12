"""Logging setup shared by the CLI scripts and the GUI."""
from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler

from handwriting_ai.config import PATHS

_CONFIGURED = False


def setup_logging(level: int = logging.INFO, to_file: bool = True) -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return
    root = logging.getLogger()
    root.setLevel(level)
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    root.addHandler(sh)
    if to_file:
        try:
            PATHS.logs_dir.mkdir(parents=True, exist_ok=True)
            fh = RotatingFileHandler(PATHS.logs_dir / "app.log", maxBytes=1_000_000, backupCount=2,
                                     encoding="utf-8")
            fh.setFormatter(fmt)
            root.addHandler(fh)
        except OSError:
            pass
    _CONFIGURED = True
