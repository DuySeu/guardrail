"""Central logging setup: one line per record (colored text, or JSON when ENVIRONMENT=production), with
per-request, per-job fields.

Usage in code:
    from core import setup_logging      # guardrail exports it from core/__init__.py
    setup_logging()                     # or setup_logging(level=settings.log_level)

    import logging
    logger = logging.getLogger(__name__)
    logger.info("reading input")

Terminal output (one colored line per record):
    17:23:31 | src/orchestration/orchestrator.py | INFO | reading input | request_id=f02c3056
    <time> | <file path from the working directory> | <LEVEL> | <message> | <log_context fields>

With ENVIRONMENT=production (read by ai-ops), one JSON object per line; "exc" only with an
exception, "ctx" only inside log_context:
    {"ts": "2026-11-30T10:23:31.042Z", "level": "ERROR", "logger": "service.worker.worker",
     "file": "src/service/worker/worker.py", "line": 88, "func": "run_job", "msg": "plan failed",
     "exc": "Traceback (most recent call last):\\n...", "ctx": {"job_id": "42"}}

Environment: LOG_LEVEL (default INFO), ENVIRONMENT (production -> JSON), NO_COLOR. Read from
os.environ only: load .env before calling setup_logging, or pass level in.
"""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType
from typing import Any

LOG_FORMAT = "%(asctime)s | %(relpath)s | %(levelname)s | %(message)s"
DATE_FORMAT = "%H:%M:%S"
# Coordinates in a query string (httpx request lines, uvicorn access lines) are never logged
_COORDINATE = re.compile(r"(?<![A-Za-z_])(lat|lon|latitude|longitude)=[^&\s\"]+")

_RESET = "\033[0m"
_LEVEL_COLORS = {
    logging.DEBUG: "\033[36m",  # cyan
    logging.INFO: "\033[32m",  # green
    logging.WARNING: "\033[33m",  # yellow
    logging.ERROR: "\033[31m",  # red
    logging.CRITICAL: "\033[1;31m",  # bold red
}

# Fields added to every line logged inside log_context (request_id, job_id, ...)
_context: ContextVar[Mapping[str, str]] = ContextVar(
    "log_context", default=MappingProxyType({})
)


# Shows the source file relative to `root`, appends the log_context fields to the first line
# and wraps the whole record in an ANSI color for its level
class ColorFormatter(logging.Formatter):
    def __init__(
        self,
        fmt: str = LOG_FORMAT,
        datefmt: str | None = DATE_FORMAT,
        use_color: bool = True,
        root: str | None = None,
    ) -> None:
        super().__init__(fmt, datefmt)
        self.use_color = use_color
        self.root = root or os.getcwd()

    # Render the record, colored when use_color is set; coordinates in query strings, in the line
    # and in any exception text below it, become "*"
    def format(self, record: logging.LogRecord) -> str:
        record.relpath = _relpath(record, self.root)
        line = _COORDINATE.sub(r"\1=*", super().format(record))
        if not self.use_color:
            return line
        color = _LEVEL_COLORS.get(record.levelno, "")
        return f"{color}{line}{_RESET}" if color else line

    # The first line of the record, before any exception text, with the context fields
    def formatMessage(self, record: logging.LogRecord) -> str:
        line = super().formatMessage(record)
        fields = _context.get()
        if not fields:
            return line
        return line + " | " + " ".join(f"{k}={v}" for k, v in fields.items())


# Renders a record as one JSON line (keys ts, level, logger, file, line, func, msg, exc, ctx) with
# the same file paths and coordinate redaction as ColorFormatter
class JsonFormatter(logging.Formatter):
    def __init__(self, root: str | None = None) -> None:
        super().__init__()
        self.root = root or os.getcwd()

    # One line: json.dumps escapes the newlines of a traceback; "exc" and "ctx" only when present
    def format(self, record: logging.LogRecord) -> str:
        ts = datetime.fromtimestamp(record.created, UTC).isoformat(
            timespec="milliseconds"
        )
        data: dict[str, object] = {
            "ts": ts.replace("+00:00", "Z"),
            "level": record.levelname,
            "logger": record.name,
            "file": _relpath(record, self.root),
            "line": record.lineno,
            "func": record.funcName,
            "msg": _COORDINATE.sub(r"\1=*", record.getMessage()),
        }
        if record.exc_info:
            data["exc"] = _COORDINATE.sub(
                r"\1=*", self.formatException(record.exc_info)
            )
        if fields := _context.get():
            data["ctx"] = dict(fields)
        return json.dumps(data, ensure_ascii=False, default=str)


# Send every record to stderr through one handler, JsonFormatter when ENVIRONMENT=production,
# else ColorFormatter (dev); level from `level`, else LOG_LEVEL (default INFO, unknown names fall
# back to INFO). Safe to call again: it replaces its own handler only, whichever formatter it had.
def setup_logging(
    fmt: str = LOG_FORMAT, datefmt: str = DATE_FORMAT, level: str | None = None
) -> None:
    level_name = (level or os.environ.get("LOG_LEVEL", "INFO")).upper()
    level_no = getattr(logging, level_name, logging.INFO)

    root = logging.getLogger()
    for old in [
        h
        for h in root.handlers
        if isinstance(h.formatter, ColorFormatter | JsonFormatter)
    ]:
        root.removeHandler(old)

    handler = logging.StreamHandler()
    if os.environ.get("ENVIRONMENT", "dev").strip().lower() == "production":
        handler.setFormatter(JsonFormatter(root=os.getcwd()))
    else:
        use_color = handler.stream.isatty() and os.environ.get("NO_COLOR") is None
        handler.setFormatter(
            ColorFormatter(fmt, datefmt, use_color=use_color, root=os.getcwd())
        )
    root.addHandler(handler)
    root.setLevel(level_no)

    # uvicorn installs its own handlers on these loggers; send their records to root instead
    for name in ("uvicorn", "uvicorn.access"):
        server_logger = logging.getLogger(name)
        server_logger.handlers.clear()
        server_logger.propagate = True


# Add fields to every log line written inside the block, on top of any outer block's fields
@contextmanager
def log_context(**fields: object) -> Iterator[None]:
    token = _context.set({**_context.get(), **{k: str(v) for k, v in fields.items()}})
    try:
        yield
    finally:
        _context.reset(token)


# Render a value for a log message:
# dict / list / tuple -> JSON (compact, or indented when pretty=True);
# anything with .to_string() (pandas DataFrame / Series) -> text table on new lines;
# everything else -> str(obj).
#     logger.info("input: %s", fmt(payload))
#     logger.info("frame:%s", fmt(df, pretty=True))
def fmt(obj: Any, *, pretty: bool = False) -> str:
    if isinstance(obj, (dict, list, tuple)):
        return json.dumps(
            obj, ensure_ascii=False, default=str, indent=2 if pretty else None
        )
    to_string = getattr(obj, "to_string", None)
    if callable(to_string):
        return "\n" + str(to_string())
    return str(obj)


# The record's source file relative to `root`; a library file (uvicorn in the venv) is named by its
# logger, not by a "../" path
def _relpath(record: logging.LogRecord, root: str) -> str:
    try:
        relpath = os.path.relpath(record.pathname, root)
    except ValueError:  # e.g. different drive on Windows
        relpath = record.pathname
    return record.name if relpath.startswith("..") else Path(relpath).as_posix()
