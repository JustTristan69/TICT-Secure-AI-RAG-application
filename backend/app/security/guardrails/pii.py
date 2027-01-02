"""PII/secret detection and redaction for AI input/output and logs."""

from __future__ import annotations

import re
from typing import Iterable

# Patterns for secrets (API keys, tokens, private keys) and PII (email, phone, card).
PATTERNS: list[tuple[str, re.Pattern]] = [
    ("secret", re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{8,}")),
    ("secret", re.compile(r"(?i)\b(bearer\s+)?(?:api[_-]?key|secret|token|password|passwd)\s*[:=]\s*\S+")),
    ("secret", re.compile(r"\beyJ[\w-]{10,}\.[\w-]{10,}\.[\w-]{10,}\b")),
    ("secret", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("secret", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----[\s\S]*?-----END (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
    ("pii", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("pii", re.compile(r"(?<![\d.])[0-9]{3}[.\-]?[0-9]{3}[.\-]?[0-9]{4}(?![\d.])")),
]


def _run(patterns: Iterable[tuple[str, re.Pattern]], text: str, replacement: str) -> str:
    for _kind, pattern in patterns:
        text = pattern.sub(replacement, text)
    return text


def redact(text: str, replacement: str = "[redacted]") -> str:
    """Redact secrets and PII from a string."""
    if not text:
        return text
    return _run(PATTERNS, text, replacement)


def find_sensitive(text: str) -> list[str]:
    """Return the kinds of sensitive data present (for logging/metrics, never values)."""
    if not text:
        return []
    found: set[str] = set()
    for kind, pattern in PATTERNS:
        if pattern.search(text):
            found.add(kind)
    return sorted(found)