"""Logging: colored console output plus one log file per run.

All loggers live under the ``ai4s_sds`` namespace. Until ``configure_logging``
is called (the CLI does this), messages only go to the console.
"""
from __future__ import annotations

import logging
import sys
from datetime import datetime
from functools import wraps
from pathlib import Path

ROOT_LOGGER = "ai4s_sds"
_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
_DATEFMT = "%Y-%m-%d %H:%M:%S"


class _ColorFormatter(logging.Formatter):
    COLORS = {
        "DEBUG": "\033[36m",
        "INFO": "\033[32m",
        "WARNING": "\033[33m",
        "ERROR": "\033[31m",
        "CRITICAL": "\033[35m",
    }
    RESET = "\033[0m"

    def format(self, record: logging.LogRecord) -> str:
        msg = super().format(record)
        color = self.COLORS.get(record.levelname)
        return f"{color}{msg}{self.RESET}" if color else msg


def _root() -> logging.Logger:
    root = logging.getLogger(ROOT_LOGGER)
    if not root.handlers:
        handler = logging.StreamHandler(sys.stdout)
        fmt_cls = _ColorFormatter if sys.stdout.isatty() else logging.Formatter
        handler.setFormatter(fmt_cls(_FORMAT, _DATEFMT))
        root.addHandler(handler)
        root.setLevel(logging.INFO)
        root.propagate = False
    return root


def configure_logging(log_dir: Path | None = None, level: str = "INFO", run_name: str = "run") -> Path | None:
    """Set the level and, if ``log_dir`` is given, add a file handler for this run."""
    root = _root()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    for h in list(root.handlers):
        if isinstance(h, logging.FileHandler):
            root.removeHandler(h)
            h.close()
    if log_dir is None:
        return None
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"{run_name}_{datetime.now():%Y%m%d_%H%M%S}.log"
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(logging.Formatter(_FORMAT, _DATEFMT))
    root.addHandler(fh)
    return log_file


def get_logger(name: str) -> logging.Logger:
    _root()
    if name == ROOT_LOGGER or name.startswith(ROOT_LOGGER + "."):
        return logging.getLogger(name)
    return logging.getLogger(f"{ROOT_LOGGER}.{name}")


class ExecutionTracker:
    """Log the start, progress and duration of an operation."""

    def __init__(self, logger: logging.Logger):
        self.logger = logger
        self.start_time: datetime | None = None

    def _elapsed(self) -> str:
        if self.start_time is None:
            return ""
        return f" (耗时: {(datetime.now() - self.start_time).total_seconds():.2f}秒)"

    def start(self, operation: str) -> None:
        self.start_time = datetime.now()
        self.logger.info(f"开始执行: {operation}")

    def update(self, message: str) -> None:
        self.logger.info(message)

    def success(self, operation: str) -> None:
        self.logger.info(f"成功完成: {operation}{self._elapsed()}")

    def warning(self, message: str) -> None:
        self.logger.warning(message)

    def error(self, operation: str, error: Exception) -> None:
        self.logger.error(f"执行失败: {operation}{self._elapsed()}: {error}")


def get_tracker(name: str) -> ExecutionTracker:
    return ExecutionTracker(get_logger(name))


def log_execution(operation_name: str | None = None):
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            name = operation_name or func.__name__
            tracker = get_tracker(name)
            tracker.start(name)
            try:
                result = func(*args, **kwargs)
            except Exception as e:
                tracker.error(name, e)
                raise
            tracker.success(name)
            return result

        return wrapper

    return decorator
