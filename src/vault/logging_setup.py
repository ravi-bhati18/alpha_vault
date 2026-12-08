"""Logging to console and logs/, with email addresses masked in every record."""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

from vault.credentials import mask_email

FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"


class RedactFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = mask_email(record.getMessage())
        record.args = None
        return True


def setup_logging(logs_dir: Path, verbose: bool = False) -> Path:
    """Configure the 'vault' logger; returns the log file path."""
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_file = logs_dir / f"vault_{datetime.now():%Y%m%d}.log"

    logger = logging.getLogger("vault")
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()
    logger.propagate = False

    redact = RedactFilter()
    formatter = logging.Formatter(FORMAT)

    console = logging.StreamHandler()
    console.setLevel(logging.DEBUG if verbose else logging.INFO)
    console.setFormatter(formatter)
    console.addFilter(redact)

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)
    file_handler.addFilter(redact)

    logger.addHandler(console)
    logger.addHandler(file_handler)
    return log_file
