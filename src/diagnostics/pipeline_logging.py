"""Small, entry-point-owned logging helpers for chart pipeline runs."""

from __future__ import annotations

import logging
import uuid
from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")


def configure_pipeline_logging(logger: logging.Logger) -> None:
    """Configure only our logger, leaving dependency and root loggers alone."""
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False


class PipelineRunLog:
    def __init__(self, logger: logging.Logger, run_id: str | None = None):
        self.logger = logger
        self.run_id = run_id or str(uuid.uuid4())
        self.failure_logged = False

    def event(self, stage: str, outcome: str, *, detail: str = "",
              level: int = logging.INFO) -> None:
        suffix = f" detail={detail.replace(chr(10), ' ')[:240]}" if detail else ""
        self.logger.log(level, "[run %s] stage=%s outcome=%s%s",
                        self.run_id, stage, outcome, suffix)

    def stage(self, name: str, operation: Callable[[], T],
              *, blocked_errors: tuple[type[Exception], ...] = ()) -> T:
        self.event(name, "started")
        try:
            result = operation()
        except Exception as exc:
            self.failure_logged = True
            if isinstance(exc, blocked_errors):
                self.event(name, "blocked", detail=f"{type(exc).__name__}: {exc}",
                           level=logging.WARNING)
            else:
                self.logger.exception("[run %s] stage=%s outcome=failed",
                                      self.run_id, name)
            raise
        self.event(name, "succeeded")
        return result
