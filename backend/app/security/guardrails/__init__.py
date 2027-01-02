"""AI guardrails package: input injection checks and output filtering.

Fail-closed policy:
- Injected input is rejected (not sent to the model) by default.
- Model output is always filtered (PII/secret redaction, prompt-marker removal, length cap).
- Filtering is logged with a correlation id but never echoes sensitive values.
"""

from app.security.guardrails.guard import GuardReport, GuardrailPipeline
from app.security.guardrails.output_filter import FilterResult, filter_output
from app.security.guardrails.pii import find_sensitive, redact
from app.security.guardrails.prompt_injection import (
    InjectionResult,
    detect_prompt_injection,
    strip_injection,
)

__all__ = [
    "GuardReport",
    "GuardrailPipeline",
    "FilterResult",
    "filter_output",
    "find_sensitive",
    "redact",
    "InjectionResult",
    "detect_prompt_injection",
    "strip_injection",
]