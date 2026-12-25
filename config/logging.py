"""Logging setup with secret redaction."""

from __future__ import annotations

import json
import logging
import re
from datetime import UTC, datetime

from config.settings import Settings

_TOKEN_SHAPES = re.compile(
    r"(?i)(bearer\s+)[\w.\-]{8,}|\b(?:sk|tvly|pk)-[\w\-]{8,}|((?:api_key|token|key)=)[^&\s\"']{6,}"
)


def redact(text: str, secrets: list[str] | tuple[str, ...] = ()) -> str:
    for secret in secrets:
        text = text.replace(secret, "[redacted]")
    return _TOKEN_SHAPES.sub(lambda m: f"{m.group(1) or m.group(2) or ''}[redacted]", text)


class RedactingFormatter(logging.Formatter):
    """Redacts the finished line, so tracebacks are covered as well as messages."""

    def __init__(self, fmt: str, secrets: list[str]):
        super().__init__(fmt)
        self._secrets = secrets

    def format(self, record: logging.LogRecord) -> str:
        return redact(super().format(record), self._secrets)


class JsonFormatter(RedactingFormatter):
    """One JSON object per line, including the fields given as ``extra``."""

    _standard = frozenset(vars(logging.makeLogRecord({}))) | {"message", "asctime", "taskName"}

    def __init__(self, secrets: list[str]):
        super().__init__("%(message)s", secrets)

    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        entry |= {k: v for k, v in vars(record).items() if k not in self._standard}
        if record.exc_info:
            entry["error"] = self.formatException(record.exc_info)
        # Each value is redacted on its own, so that the line stays valid JSON.
        return json.dumps(
            {k: redact(v, self._secrets) if isinstance(v, str) else v for k, v in entry.items()}, default=str
        )


def configure_logging(settings: Settings) -> None:
    handler = logging.StreamHandler()
    if settings.log_format == "json":
        handler.setFormatter(JsonFormatter(settings.secret_values()))
    else:
        layout = "%(asctime)s %(levelname)-8s %(name)s: %(message)s"
        handler.setFormatter(RedactingFormatter(layout, settings.secret_values()))
    root = logging.getLogger("tueswarm")
    root.handlers = [handler]
    root.setLevel(settings.log_level)
    root.propagate = False
    # httpx logs full request URLs, which can carry API keys in the query string.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("LiteLLM").setLevel(logging.WARNING)
