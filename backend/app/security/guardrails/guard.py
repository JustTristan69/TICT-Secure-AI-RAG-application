"""Composable AI guardrails: inspect input, run the model, filter output.

Usage::

    from app.security.guardrails import GuardrailPipeline

    guard = GuardrailPipeline(max_output_chars=4000)
    safe_input = guard.check_input(user_message)   # raises/sets on injection
    answer = await model_call(safe_input)
    safe_output = guard.filter_output(answer)       # redacted, length-capped

Fail-closed: rejected input is not sent to the model; output is always filtered.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from app.security.guardrails.output_filter import FilterResult, filter_output
from app.security.guardrails.prompt_injection import InjectionResult, detect_prompt_injection

logger = logging.getLogger("tict.security.guardrails")


@dataclass
class GuardReport:
    input_rejected: bool = False
    injection_kinds: list[str] = field(default_factory=list)
    output_filtered: bool = False
    output_reasons: list[str] = field(default_factory=list)


class GuardrailPipeline:
    def __init__(
        self,
        *,
        reject_on_injection: bool = True,
        max_output_chars: int | None = 4000,
        redact_pii: bool = True,
    ) -> None:
        self.reject_on_injection = reject_on_injection
        self.max_output_chars = max_output_chars
        self.redact_pii = redact_pii

    def check_input(self, text: str) -> tuple[str, GuardReport]:
        """Sanitize/validate user input. Returns (safe_text, report)."""
        result: InjectionResult = detect_prompt_injection(text, reject_on_detection=False)
        report = GuardReport(injection_kinds=result.kinds)
        if result.detected:
            logger.warning("Prompt injection detected: %s", result.kinds)
            if self.reject_on_injection:
                report.input_rejected = True
                # Do not process rejected input; return the cleaned text for logging only.
                return "", report
            # Otherwise strip detected sentences and continue.
            from app.security.guardrails.prompt_injection import strip_injection

            return strip_injection(text), report
        return text, report

    def filter_output(self, text: str) -> tuple[str, FilterResult]:
        """Sanitize model output before returning it to the client."""
        filtered: FilterResult = filter_output(text, max_chars=self.max_output_chars, redact_pii=self.redact_pii)
        return filtered.text, filtered