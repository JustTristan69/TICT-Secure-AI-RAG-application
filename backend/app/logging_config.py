"""Daily, per-day log files with retention.

Logs are written to ``<LOG_DIR>/<YYYY-MM-DD>/app.log`` (a dated sub-directory per
day). At startup and periodically, dated directories older than
``LOG_RETENTION_DAYS`` (default 30) are removed.

The security logger (``tict.security``) and the app logger (``tict``) both write to
these files (and stderr) so security events and application logs are retained
together, per day.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
from datetime import datetime, timedelta
from pathlib import Path

from app.config import settings

DATE_DIR_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})$")
LOG_FORMAT = "%(asctime)s %(levelname)-8s %(name)s [%(correlation_id)s] %(message)s"


class CorrelationFilter(logging.Filter):
    """Attach a correlation id (from contextvar or request state) to records."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.correlation_id = getattr(record, "correlation_id", "-")
        return True


class DailyFileHandler(logging.Handler):
    """Write records to ``logs/<today>/app.log``, creating the dated dir as needed."""

    def __init__(self, log_dir: Path, filename: str = "app.log"):
        super().__init__(level=logging.NOTSET)
        self.log_dir = log_dir
        self.filename = filename
        self._day: str | None = None
        self._stream = None
        self.setFormatter(logging.Formatter(LOG_FORMAT))

    def _current_day(self) -> str:
        return datetime.now().strftime("%Y-%m-%d")

    def _file_for_day(self, day: str) -> Path:
        day_dir = self.log_dir / day
        day_dir.mkdir(parents=True, exist_ok=True)
        return day_dir / self.filename

    def _open(self, day: str):
        if self._stream is not None and self._day == day:
            return self._stream
        self._close_stream()
        path = self._file_for_day(day)
        self._stream = open(path, "a", encoding="utf-8", errors="replace")
        self._day = day
        return self._stream

    def _close_stream(self):
        if self._stream is not None:
            try:
                self._stream.flush()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        self._day = None

    def emit(self, record: logging.LogRecord):
        try:
            day = self._current_day()
            stream = self._open(day)
            # Apply the correlation filter to add the id if missing.
            if not hasattr(record, "correlation_id"):
                record.correlation_id = "-"
            stream.write(self.format(record) + "\n")
            stream.flush()
        except Exception:
            self.handleError(record)

    def close(self):
        self._close_stream()
        super().close()


class DailyRetention:
    """Delete log directories older than ``retention_days``."""

    def __init__(self, log_dir: Path, retention_days: int):
        self.log_dir = log_dir
        self.retention_days = retention_days

    def cleanup(self) -> int:
        if not self.log_dir.exists():
            return 0
        cutoff = datetime.now() - timedelta(days=self.retention_days)
        removed = 0
        for entry in self.log_dir.iterdir():
            if not entry.is_dir():
                continue
            m = DATE_DIR_RE.match(entry.name)
            if not m:
                continue
            try:
                day = datetime.strptime(m.group(1), "%Y-%m-%d")
            except ValueError:
                continue
            if day < cutoff:
                try:
                    shutil.rmtree(entry)
                    removed += 1
                except OSError:
                    pass
        return removed


def configure_logging() -> DailyRetention:
    """Configure root/tict loggers to write daily files; returns retention helper."""
    log_dir = Path(settings.log_dir)
    if not log_dir.is_absolute():
        log_dir = (Path.cwd() / log_dir).resolve()
    log_dir.mkdir(parents=True, exist_ok=True)

    retention = DailyRetention(log_dir, settings.log_retention_days)

    file_handler = DailyFileHandler(log_dir)
    file_handler.setLevel(getattr(logging, settings.log_level.upper(), logging.INFO))
    file_handler.addFilter(CorrelationFilter())

    console_handler = logging.StreamHandler()
    console_handler.setLevel(getattr(logging, settings.log_level.upper(), logging.INFO))
    console_handler.addFilter(CorrelationFilter())
    console_handler.setFormatter(logging.Formatter(LOG_FORMAT))

    root = logging.getLogger()
    # Avoid duplicate handlers on repeated configure calls.
    if not any(isinstance(h, DailyFileHandler) for h in root.handlers):
        root.addHandler(file_handler)
        root.addHandler(console_handler)
    root.setLevel(getattr(logging, settings.log_level.upper(), logging.INFO))

    # Make the security logger emit through the same handlers.
    sec = logging.getLogger("tict.security")
    if not any(isinstance(h, DailyFileHandler) for h in sec.handlers):
        sec.addHandler(file_handler)
        sec.addHandler(console_handler)
    sec.setLevel(logging.DEBUG)

    return retention


def cleanup_old_logs(retention: DailyRetention) -> int:
    try:
        return retention.cleanup()
    except Exception:
        return 0