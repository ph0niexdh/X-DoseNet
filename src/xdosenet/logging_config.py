"""Console and file logging."""
from __future__ import annotations

import logging
import sys
from datetime import datetime
from pathlib import Path

_LOGGER = "xdosenet"


def get_logger(name: str | None = None) -> logging.Logger:
    return logging.getLogger(f"{_LOGGER}.{name}" if name else _LOGGER)


def configure_logging(log_dir: Path, command: str, verbose: bool = False) -> Path:
    """Log to the terminal and to a timestamped file; returns the file path."""
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / f"{datetime.now():%Y%m%d_%H%M%S}_{command}.log"
    root = logging.getLogger(_LOGGER)
    root.setLevel(logging.DEBUG)
    for h in list(root.handlers):
        root.removeHandler(h)
        h.close()
    fh = logging.FileHandler(path, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.DEBUG if verbose else logging.INFO)
    ch.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)-7s %(message)s", "%H:%M:%S"))
    root.addHandler(fh)
    root.addHandler(ch)
    root.propagate = False
    return path
