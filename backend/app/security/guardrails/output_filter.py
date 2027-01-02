"""Output filtering for model responses.

After the model produces text, we:
- redact any secrets/PII that leaked into the response;
- strip obvious prompt-injection/instruction leakage (e.g. echoed system prompt);
- optionally cap length to avoid oversized/expensive outputs.

Anything the filter flags can be logged (with correlation id) and/or surfaced as a
safe fallback. This prevents model output from acting as an injection vector back into
the UI/tools and keeps secrets/PII out of the client.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

from app.security.guardrails.pii import find_sensitive, redact

logger = logging.getLogger("tict.security.guardrails")

# Echoed/internal prompt markers that should not reach the client.
_LEAK_PATTERNS = [
    re.compile(r"<untrusted_project_data>|</untrusted_project_data>", re.I),
    re.compile(r"\byou\s+are\s+the\s+(?:socratic\s+)?(?:reflection\s+)?coach\b", re.I),
    re.compile(r"\b(?:system\s+prompt|internal\s+prompt|instructions\s+follow)\b", re.I),
]


@dataclass
class FilterResult:
    text: str
    leaked: bool = False
    redacted: bool = False
    reasons: list[str] = field(default_factory=list)


def filter_output(
    text: str,
    *,
    max_chars: int | None = None,
    redact_pii: bool = True,
) -> FilterResult:
    """Sanitize model output before it is returned to the client."""
    if not text:
        return FilterResult(text="")
    result = FilterResult(text=text)
    working = text
    for pattern in _LEAK_PATTERNS:
        if pattern.search(working):
            result.leaked = True
            result.reasons.append("prompt_or_internal_marker")
            working = pattern.sub(" ", working)
    if redact_pii and find_sensitive(working):
        result.redacted = True
        result.reasons.append("pii_or_secret")
        working = redact(working)
    if max_chars is not None and len(working) > max_chars:
        result.reasons.append("truncated")
        working = working[:max_chars]
    result.text = working.strip()
    if result.leaked or result.redacted:
        logger.warning("Model output filtered: %s", ",".join(result.reasons))
    return result