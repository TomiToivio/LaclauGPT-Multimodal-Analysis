"""Logging setup shared by every Multimodal Social Semiotics step (issue #436).

The pipeline must be easy to monitor, so each step logs to **both** the console
and a rotating-ish file under the output directory. A researcher running

    python step_1_preprocess.py ...

sees progress live on screen and can re-read the same lines afterwards in
``social_semiotics/out/<step>.log``.

Level comes from ``--log-level`` (default ``INFO`` so the steps are chatty on
purpose) or ``LACLAUGPT_SOCIAL_SEMIOTICS_LOG_LEVEL``.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

DEFAULT_LOG_DIR = Path("social_semiotics/out")


def setup_logging(step: str, level: str | None = None, log_dir: Path | None = None) -> logging.Logger:
    """Configure console + file logging for one step and return its logger."""
    resolved = (level or os.getenv("LACLAUGPT_SOCIAL_SEMIOTICS_LOG_LEVEL") or "INFO").upper()
    numeric = getattr(logging, resolved, logging.INFO)

    directory = Path(log_dir or os.getenv("LACLAUGPT_SOCIAL_SEMIOTICS_OUT") or DEFAULT_LOG_DIR)
    directory.mkdir(parents=True, exist_ok=True)
    log_path = directory / f"{step}.log"

    logger = logging.getLogger(f"social_semiotics.{step}")
    logger.setLevel(numeric)
    logger.propagate = False
    # Re-configuration must not duplicate handlers across repeated calls (tests).
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(
        "%(asctime)s %(levelname)-7s %(name)s: %(message)s", datefmt="%H:%M:%S"
    )
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    logger.addHandler(console)

    try:
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    except OSError as exc:  # pragma: no cover - unwritable directory
        logger.warning("could not open log file %s: %s", log_path, exc)

    logger.debug("logging to console and %s", log_path)
    return logger