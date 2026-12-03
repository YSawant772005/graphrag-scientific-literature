"""Idempotent logging setup for the :mod:`sci_graphrag` package."""

from __future__ import annotations

import json
import logging
import sys
from typing import Any

from sci_graphrag.config import Settings, get_settings

_PACKAGE_LOGGER_NAME = "sci_graphrag"
_handler: logging.Handler | None = None


class JsonFormatter(logging.Formatter):
    """Small dependency-free JSON formatter for structured logs."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": self.formatTime(record, self.datefmt),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def _build_formatter(log_format: str) -> logging.Formatter:
    if log_format == "json":
        return JsonFormatter()
    return logging.Formatter(
        fmt="%(asctime)s %(levelname)s %(name)s - %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )


def configure_logging(settings: Settings | None = None) -> logging.Logger:
    """Configure package logging once and return the package logger."""
    global _handler

    settings = settings or get_settings()
    logger = logging.getLogger(_PACKAGE_LOGGER_NAME)
    logger.setLevel(settings.app.log_level)
    logger.propagate = False

    if (
        _handler is None
        or _handler not in logger.handlers
        or getattr(_handler, "stream", None) is not sys.stdout
    ):
        if _handler is not None and _handler in logger.handlers:
            logger.removeHandler(_handler)
        handler = logging.StreamHandler(sys.stdout)
        _handler = handler
        logger.addHandler(handler)
    else:
        handler = _handler

    handler.setLevel(settings.app.log_level)
    handler.setFormatter(_build_formatter(settings.app.log_format))
    return logger


def get_logger(name: str | None = None) -> logging.Logger:
    """Return a logger under the package namespace."""
    if not name:
        return logging.getLogger(_PACKAGE_LOGGER_NAME)
    if name == _PACKAGE_LOGGER_NAME or name.startswith(f"{_PACKAGE_LOGGER_NAME}."):
        return logging.getLogger(name)
    return logging.getLogger(f"{_PACKAGE_LOGGER_NAME}.{name}")
