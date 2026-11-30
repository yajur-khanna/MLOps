"""JSON-lines logging for the ELK stack: one event per line, with typed fields.

The original lab wrote plain text ("2024-01-01 10:00:00 - INFO - F1 Score: 0.93") and asked Logstash to read it with
a JSON codec, so every line failed to parse and the numbers had to be dug out again with grok patterns. Here every
line is already a JSON object, and its numbers stay numbers, so Elasticsearch can chart them directly.

Each line holds:
  event_id     unique per event. Logstash uses it as the Elasticsearch document id, so reading a file twice never
               duplicates a document
  event_type   a machine-readable name: training_completed, batch_scored, alert, ...
  event_time   when it happened on the business timeline (the scored week); Kibana's time axis
  logged_at    when the line was written (wall clock)
  level, logger, message, run_id, stream, and the event's own fields
NaN and infinity become null, because JSON has no NaN and Logstash would refuse the line.

    log = get_logger("monitor", Path("/logs/monitoring.log"), stream="monitoring")
    log_event(log, "batch_scored", "week scored", event_time=week_start, mae=61.2, psi={"temp": 0.7})
"""

from __future__ import annotations

import json
import logging
import math
import sys
import uuid
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

RUN_ID = uuid.uuid4().hex[:12]           # one id per process: every event of a run carries it
BUSINESS_TZ = "America/New_York"         # the bike-share data is Washington DC local time
RESERVED = {"event_id", "event_type", "event_time", "logged_at", "level", "logger", "message", "run_id", "stream",
            "error",
            "event", "host", "log", "@timestamp", "@version", "tags"}   # Logstash and ECS use these names themselves


def clean(value: Any) -> Any:
    """A JSON-safe copy: NumPy and pandas scalars become Python values, NaN and infinity become None."""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [clean(v) for v in value]
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return iso_time(value)
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        value = value.item()                                        # numpy.float64 -> float, numpy.int64 -> int
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def iso_time(value: Any) -> str:
    """ISO 8601 with a UTC offset. A time with no zone is read as Washington DC local time."""
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize(BUSINESS_TZ)
    return stamp.isoformat()


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class JsonFormatter(logging.Formatter):
    """One JSON object per record. The event's fields come from extra={"fields": {...}}."""

    def __init__(self, stream: str):
        super().__init__()
        self.stream = stream

    def format(self, record: logging.LogRecord) -> str:
        logged_at = now_utc()
        fields = getattr(record, "fields", None) or {}
        clash = set(fields) & RESERVED
        if clash:
            raise ValueError(f"event fields use reserved names: {sorted(clash)}")
        doc = {
            "event_id": uuid.uuid4().hex,
            "event_type": getattr(record, "event_type", "log"),
            "event_time": getattr(record, "event_time", None) or logged_at,
            "logged_at": logged_at,
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "run_id": RUN_ID,
            "stream": self.stream,
            **fields,
        }
        if record.exc_info:
            doc["error"] = self.formatException(record.exc_info)
        return json.dumps(clean(doc), allow_nan=False, default=str)


class ConsoleFormatter(logging.Formatter):
    """A short human-readable line for `docker compose logs`."""

    def format(self, record: logging.LogRecord) -> str:
        return f"{now_utc()[:19]} {record.levelname:7} {getattr(record, 'event_type', 'log'):20} {record.getMessage()}"


def get_logger(name: str, path: Path | None, stream: str, console: bool = True) -> logging.Logger:
    """A logger that writes JSON lines to `path` (when given) and short lines to stdout."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.handlers.clear()                       # safe to call again (Lab 1)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(path, encoding="utf-8")
        file_handler.setFormatter(JsonFormatter(stream))
        logger.addHandler(file_handler)
    if console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(ConsoleFormatter())
        logger.addHandler(console_handler)
    if not logger.handlers:
        logger.addHandler(logging.NullHandler())
    return logger


def log_event(logger: logging.Logger, event_type: str, message: str, *, level: int = logging.INFO,
              event_time: Any = None, **fields: Any) -> None:
    """Log one structured event. `fields` become top-level JSON fields."""
    logger.log(level, message, extra={"event_type": event_type,
                                      "event_time": None if event_time is None else iso_time(event_time),
                                      "fields": fields})
