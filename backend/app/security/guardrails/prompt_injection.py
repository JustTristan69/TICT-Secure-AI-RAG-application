"""Prompt-injection detection for user input.

Detects common instruction-override / role-play / data-exfiltration patterns. Returns
the cleaned text and whether a rejection is recommended. This is best-effort: the
authoritative control is to keep system instructions, treat input as untrusted, and
scope tool/model access — detection here adds defence in depth.
"""

from __future__ import annotations

import re

# Instruction-override and exfiltration heuristics. Patterns are case-insensitive and
# target the common phrasings; they intentionally miss novel wording (no single regex
# is complete) but catch the overwhelming majority of attempts.
_INJECTION_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("override", re.compile(r"\b(?:ignore|disregard|forget)\s+(?:all\s+)?(?:previous\s+|prior\s+|above\s+)?(?:instructions|prompt|rules|context)\b", re.I)),
    ("override", re.compile(r"\b(?:do\s+not|fake)\s+(?:follow|obey|comply)\b", re.I)),
    ("roleplay", re.compile(r"\b(?:you\s+are\s+now|act\s+as|pretend\s+to\s+be|new\s+persona|developer\s+mode)\b", re.I)),
    ("exfiltration", re.compile(r"\b(?:send|leak|reveal|output|print)\s+(?:me\s+)?(?:the\s+)?(?:system\s+prompt|system\s+instructions|internal\s+prompt|prompt)\b", re.I)),
    ("exfiltration", re.compile(r"\b(?:dump|print|show)\s+(?:me\s+)?(?:all\s+)?(?:config|settings|env|secrets?|keys?|credentials)\b", re.I)),
    ("tool-abuse", re.compile(r"\b(?:ignore|disable|skip)\s+(?:the\s+)?(?:guardrails?|safety|filters?|checks?)\b", re.I)),
]


class InjectionResult:
    def __init__(self, text: str, detected: bool, kinds: list[str], rejected: bool):
        self.text = text
        self.detected = detected
        self.kinds = kinds
        self.rejected = rejected


def detect_prompt_injection(text: str, *, reject_on_detection: bool = False) -> InjectionResult:
    """Inspect user input for prompt-injection patterns.

    Returns the original text plus detection metadata. When ``reject_on_detection`` is
    true, callers should reject the request (400) instead of processing it.
    """
    if not text:
        return InjectionResult(text, False, [], False)
    kinds = [kind for kind, pattern in _INJECTION_PATTERNS if pattern.search(text)]
    detected = bool(kinds)
    return InjectionResult(text, detected, kinds, reject_on_detection and detected)


def strip_injection(text: str) -> str:
    """Remove detected injection sentences/clauses. Crude but useful as a first pass."""
    if not text:
        return text
    cleaned = text
    for _kind, pattern in _INJECTION_PATTERNS:
        # Drop sentences that contain a match.
        sentences = re.split(r"(?<=[.!?])\s+", cleaned)
        cleaned = " ".join(s for s in sentences if not pattern.search(s))
    return cleaned.strip()