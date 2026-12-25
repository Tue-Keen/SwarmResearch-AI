"""Logging setup with secret redaction."""

from __future__ import annotations

import logging
import re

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


def configure_logging(settings: Settings) -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(
        RedactingFormatter("%(asctime)s %(levelname)-8s %(name)s: %(message)s", settings.secret_values())
    )
    root = logging.getLogger("swarmresearch")
    root.handlers = [handler]
    root.setLevel(settings.log_level)
    root.propagate = False
    # httpx logs full request URLs, which can carry API keys in the query string.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("LiteLLM").setLevel(logging.WARNING)
