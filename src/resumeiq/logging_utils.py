from __future__ import annotations

import logging
import sys
from collections.abc import Iterator
from contextlib import contextmanager

_LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_DATE_FORMAT = "%H:%M:%S"
_ROOT_NAME = "resumeiq"


def _ensure_root_logger(level: int = logging.INFO) -> logging.Logger:
    root = logging.getLogger(_ROOT_NAME)
    if not root.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(fmt=_LOG_FORMAT, datefmt=_DATE_FORMAT))
        root.addHandler(handler)
    root.setLevel(level)
    root.propagate = False
    return root


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    _ensure_root_logger(level=level)
    logger = logging.getLogger(name)
    if name == _ROOT_NAME or name.startswith(f"{_ROOT_NAME}."):
        logger.setLevel(level)
        logger.propagate = True
        return logger

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(fmt=_LOG_FORMAT, datefmt=_DATE_FORMAT))
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger


class _ListLogHandler(logging.Handler):
    def __init__(self, sink: list[str]) -> None:
        super().__init__()
        self._sink = sink
        self.setFormatter(logging.Formatter(fmt=_LOG_FORMAT, datefmt=_DATE_FORMAT))

    def emit(self, record: logging.LogRecord) -> None:
        self._sink.append(self.format(record))


@contextmanager
def capture_pipeline_logs(level: int = logging.INFO) -> Iterator[list[str]]:
    """Capture structured resumeiq.* log lines into a list while preserving stdout output."""
    root = _ensure_root_logger(level=level)
    lines: list[str] = []
    handler = _ListLogHandler(lines)
    root.addHandler(handler)
    try:
        yield lines
    finally:
        root.removeHandler(handler)
