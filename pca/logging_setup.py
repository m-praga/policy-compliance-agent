"""Logging. Plain-text, grep-able, one line per event.

In a multi-step LLM pipeline the log is the primary observability surface: you must be able to
answer "which step, which case, which clause, how long, how many tokens" from one line.
"""

from __future__ import annotations

import logging
import os
import sys
import time
from contextlib import contextmanager
from typing import Any, Iterator

_FORMAT = "%(asctime)s %(levelname)-7s %(name)-22s %(message)s"
_DATEFMT = "%H:%M:%S"
_CONFIGURED = False


def setup_logging(level: str | int = "INFO", *, stream=sys.stderr) -> None:
    global _CONFIGURED
    resolved = logging.getLevelName(str(level).upper()) if isinstance(level, str) else level
    if not isinstance(resolved, int):
        resolved = logging.INFO
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter(_FORMAT, _DATEFMT))
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(resolved)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    if not _CONFIGURED:
        setup_logging(os.getenv("PCA_LOG_LEVEL", "INFO"))
    return logging.getLogger(name)


def kv(**parts: Any) -> str:
    """Render ``key=value`` pairs, dropping empties, quoting values with spaces."""
    chunks = []
    for key, value in parts.items():
        if value is None or value == "":
            continue
        text = str(value)
        if any(ch.isspace() for ch in text) or "=" in text:
            text = '"' + text.replace('"', "'") + '"'
        chunks.append(f"{key.replace('_', '-')}={text}")
    return " ".join(chunks)


@contextmanager
def timer(logger: logging.Logger, event: str, **fields: Any) -> Iterator[dict[str, Any]]:
    """``with timer(log, 'retrieve', case_id=...) as out: out['k']=6``."""
    started = time.perf_counter()
    collected: dict[str, Any] = dict(fields)
    try:
        yield collected
    except Exception as exc:
        logger.warning(
            "%s %s status=error error=%s", event, kv(**collected), exc.__class__.__name__
        )
        raise
    else:
        logger.info("%s %s status=ok", event, kv(duration_ms=(time.perf_counter() - started) * 1000, **collected))
