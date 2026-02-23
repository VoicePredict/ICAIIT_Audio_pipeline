from __future__ import annotations

import logging
import sys
from typing import Optional


def setup_logging(
    level: str = "INFO",
    *,
    log_file: Optional[str] = None,
) -> None:
    """
    Configure root logger once. Call from CLI.
    Modules should use: log = logging.getLogger(__name__)
    """
    lvl = getattr(logging, level.upper(), logging.INFO)

    handlers: list[logging.Handler] = []

    # console
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(lvl)
    handlers.append(ch)

    # file (optional)
    if log_file:
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setLevel(lvl)
        handlers.append(fh)

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    for h in handlers:
        h.setFormatter(fmt)

    root = logging.getLogger()
    root.setLevel(lvl)

    # replace existing handlers (important if re-run in notebooks)
    root.handlers[:] = handlers