"""Centralized logging configuration."""

import logging
import sys


def setup_logging(log_level: str = "INFO") -> None:
    """Configure consistent application-wide logging to stdout."""
    numeric_level = getattr(logging, log_level.upper(), logging.INFO)
    root_logger = logging.getLogger()

    if root_logger.handlers:
        root_logger.setLevel(numeric_level)
        return

    handler = logging.StreamHandler(sys.stdout)
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    handler.setFormatter(formatter)

    root_logger.setLevel(numeric_level)
    root_logger.addHandler(handler)

    # Reduce noise from verbose third-party libraries
    for noisy_logger in ("pymongo", "urllib3", "sentence_transformers", "httpx", "httpx2"):
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)
