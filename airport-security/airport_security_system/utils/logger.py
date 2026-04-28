"""Logging helpers for the airport security system."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from typing import Optional

from utils.config import CONFIG, AppConfig


_LOGGER_INITIALIZED = False


def configure_logging(config: AppConfig = CONFIG, level: int = logging.INFO) -> None:
    """Configure root logging for console and file output."""
    global _LOGGER_INITIALIZED
    if _LOGGER_INITIALIZED:
        return

    config.ensure_directories()
    log_file = config.paths.logs_dir / "system.log"
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    root_logger.handlers.clear()

    file_handler = RotatingFileHandler(
        filename=log_file,
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    file_handler.setLevel(level)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    console_handler.setLevel(level)

    root_logger.addHandler(file_handler)
    root_logger.addHandler(console_handler)
    _LOGGER_INITIALIZED = True


def get_logger(name: Optional[str] = None) -> logging.Logger:
    """Return a configured logger instance."""
    configure_logging()
    return logging.getLogger(name if name else __name__)
