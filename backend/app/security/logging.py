"""Structured security logging with correlation IDs and secret/PII redaction."""

from __future__ import annotations

import json
import logging
import re
import uuid
from typing import Any

import httpx
from fastapi import Request

logger = logging.getLogger("tict.security")

CORRELATION_ID_HEADER = "x-correlation-id"

_REDACT_PATTERNS: list[re.Pattern] = []


def _register_redaction() -> None:
    if _REDACT_PATTERNS:
        return
    patterns = (
        r"(?i)(bearer|token|api[_-]?key|secret|password|passwd)\s*[:=]\s*\S+",
        r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{8,}",
        r"\beyJ[\w-]{10,}\.[\w-]{10,}\.[\w-]{10,}\b",
        r"\bAKIA[0-9A-Z]{16}\b",
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
        r"(?<![\d.])[0-9]{3}[.\-]?[0-9]{3}[.\-]?[0-9]{4}(?![\d.])",
    )
    _REDACT_PATTERNS.extend(re.compile(p) for p in patterns)


_SENSITIVE_KEYS = ("token", "secret", "password", "passwd", "api_key", "apikey", "authorization", "cookie", "session")


def _redact_value(key: str, value: Any) -> Any:
    if key.casefold().replace("-", "_") in _SENSITIVE_KEYS and isinstance(value, str):
        return "[redacted]"
    return value


def redact(value: Any) -> str:
    """Redact secrets/PII from a string before logging."""
    text = value if isinstance(value, str) else str(value)
    for pattern in _REDACT_PATTERNS:
        text = pattern.sub("[redacted]", text)
    return text


def new_correlation_id(request: Request | None = None) -> str:
    if request is not None:
        supplied = request.headers.get(CORRELATION_ID_HEADER)
        if supplied and 8 <= len(supplied) <= 128:
            return supplied
    return uuid.uuid4().hex


def bind_correlation_id(request: Request) -> str:
    """Return (or create) the correlation id for a request."""
    return new_correlation_id(request)


def log_security_event(
    event: str,
    *,
    level: int = logging.INFO,
    correlation_id: str | None = None,
    **fields: Any,
) -> None:
    """Emit a single-line structured security event, redacting secrets/PII."""
    _register_redaction()
    safe: dict[str, Any] = {}
    for key, value in fields.items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            safe[key] = redact(_redact_value(key, value))
        else:
            safe[key] = redact(json.dumps(value, default=str))
    record = {"event": event, "correlation_id": correlation_id or "-"}
    record.update(safe)
    logger.log(level, "security_event %s", json.dumps(record, default=str))


def attach_correlation_id_middleware(app):
    """ASGI middleware: read/assign x-correlation-id and log start/finish events."""

    async def middleware(scope, receive, send):
        if scope["type"] != "http":
            await app(scope, receive, send)
            return

        headers = {name.decode("latin-1").lower(): value.decode("latin-1") for name, value in scope.get("headers", [])}
        correlation_id = headers.get(CORRELATION_ID_HEADER) or uuid.uuid4().hex
        scope.setdefault("state", {})["correlation_id"] = correlation_id

        async def send_with_id(message):
            if message["type"] == "http.response.start":
                existing = [(k, v) for k, v in message.get("headers", []) if k.lower().replace(b"-", b"_") != b"x_correlation_id"]
                existing.append((CORRELATION_ID_HEADER.encode(), correlation_id.encode()))
                message["headers"] = existing
            await send(message)

        try:
            await app(scope, receive, send_with_id)
        except Exception:
            log_security_event(
                "request_error",
                level=logging.ERROR,
                correlation_id=correlation_id,
                method=scope.get("method"),
                path=scope.get("path"),
            )
            raise
        log_security_event(
            "request_completed",
            correlation_id=correlation_id,
            method=scope.get("method"),
            path=scope.get("path"),
        )

    return middleware