import json
import logging
import re

import httpx

from app.config import settings

logger = logging.getLogger("tict.ai")

# Patterns for secrets and personal data that must never leave the process or reach logs.
_SECRET_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{12,}\b"),
    re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"),
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bglpat-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{12,}"),
    re.compile(r"(?i)\b(?:api[_-]?key|secret|password|passwd|access[_-]?token|auth[_-]?token|client[_-]?secret)\s*[:=]\s*['\"]?[^\s'\"]{4,}"),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----[\s\S]*?(?:-----END (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|$)"),
)
_PII_PATTERNS = (
    re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    # Dutch BSN: 9 digits, optionally with dots/dashes, not part of a longer number.
    re.compile(r"(?<![\d.])[0-9]{3}[.\-]?[0-9]{3}[.\-]?[0-9]{3}(?![\d.])"),
    re.compile(r"(?<![\d+])(?:\+31|0)6[-\s]?[0-9]{8}(?!\d)"),
    re.compile(r"(?<!\d)\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}(?!\d)"),
)

REDACTED = "[redacted]"
# Hard caps: requests never send more than these, regardless of caller arguments.
MAX_TEXT_CHARS = 24000
MAX_MESSAGES = 64
MAX_MESSAGE_CHARS = 20000
MAX_OUTPUT_TOKENS_CEILING = 2048
DEFAULT_MAX_OUTPUT_LENGTH = 800


def redact_sensitive(text: str) -> str:
    """Remove secrets and personal data (API keys, tokens, e-mail, BSN-like numbers)."""
    if not isinstance(text, str) or not text:
        return "" if text is None else str(text)
    cleaned = text
    for pattern in _SECRET_PATTERNS:
        cleaned = pattern.sub(REDACTED, cleaned)
    for pattern in _PII_PATTERNS:
        cleaned = pattern.sub(REDACTED, cleaned)
    return cleaned


def _redact_messages(messages) -> list[dict]:
    redacted = []
    for message in list(messages or [])[:MAX_MESSAGES]:
        if not isinstance(message, dict):
            continue
        role = str(message.get("role") or "user")
        content = redact_sensitive(str(message.get("content") or ""))[:MAX_MESSAGE_CHARS]
        redacted.append({"role": role, "content": content})
    return redacted


def _clamp_output_length(value, configured: int) -> int:
    try:
        requested = int(value if value is not None else configured)
    except (TypeError, ValueError):
        requested = int(configured)
    return max(1, min(requested, MAX_OUTPUT_TOKENS_CEILING))


class ChatClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        timeout: int,
        max_output_length: int,
        context_length: int = 4096,
        think: bool = False,
        default_model: str | None = None,
        analysis_model: str | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.default_model = default_model or model
        self.analysis_model = analysis_model or model
        self.timeout = float(timeout)
        self.connect_timeout = min(10.0, self.timeout)
        self.max_output_length = _clamp_output_length(max_output_length, DEFAULT_MAX_OUTPUT_LENGTH)
        self.context_length = context_length
        self.think = think
        self.keep_alive = settings.ollama_keep_alive

    def _hard_timeout(self) -> httpx.Timeout:
        return httpx.Timeout(
            timeout=self.timeout,
            connect=self.connect_timeout,
            read=self.timeout,
            write=self.connect_timeout,
            pool=self.connect_timeout,
        )

    def _base_payload(
        self, messages: list[dict], stream: bool, output_length: int, context_length: int | None = None
    ) -> dict:
        return {
            "model": self.default_model,
            "messages": messages,
            "stream": stream,
            "think": self.think,
            "options": {
                "num_predict": output_length,
                "num_ctx": context_length or self.context_length,
            },
        }

    async def generate(
        self,
        system: str,
        prompt: str,
        max_output_length: int | None = None,
        model: str | None = None,
        format: str | dict | None = "json",
        context_length: int | None = None,
        keep_alive: str | int | None = None,
    ) -> str:
        output_length = _clamp_output_length(max_output_length, self.max_output_length)
        safe_system = redact_sensitive(str(system or ""))[:MAX_TEXT_CHARS]
        safe_prompt = redact_sensitive(str(prompt or ""))[:MAX_TEXT_CHARS]
        payload = self._base_payload(
            [
                {"role": "system", "content": safe_system},
                {"role": "user", "content": safe_prompt},
            ],
            stream=False,
            output_length=output_length,
            context_length=context_length,
        )
        payload["model"] = model or self.default_model
        if format:
            payload["format"] = format
        payload["keep_alive"] = keep_alive if keep_alive is not None else self.keep_alive
        async with httpx.AsyncClient(timeout=None) as client:
            response = await client.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=self._hard_timeout(),
            )
            response.raise_for_status()
            try:
                content = response.json().get("message", {}).get("content")
            except (ValueError, AttributeError):
                raise RuntimeError("Ollama returned an unreadable response") from None
            if not isinstance(content, str) or not content.strip():
                raise RuntimeError("Ollama returned an empty analysis")
            return content

    async def generate_stream(self, messages: list[dict[str, str]]):
        safe_messages = _redact_messages(messages)
        payload = self._base_payload(
            safe_messages, stream=True, output_length=self.max_output_length
        )
        payload["keep_alive"] = self.keep_alive
        async with httpx.AsyncClient(timeout=None) as client:
            async with client.stream(
                "POST",
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=self._hard_timeout(),
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                    except ValueError:
                        continue
                    if data.get("error"):
                        raise RuntimeError("Ollama generation failed")
                    message = data.get("message") or {}
                    content = message.get("content")
                    if content:
                        yield str(content)

    async def warm_up(self) -> bool:
        """Load the model into memory and keep it loaded, so later calls skip the load cost."""
        try:
            async with httpx.AsyncClient(timeout=None) as client:
                response = await client.post(
                    f"{self.base_url}/api/chat",
                    json={
                        "model": self.default_model,
                        "messages": [{"role": "user", "content": "ok"}],
                        "stream": False,
                        "keep_alive": self.keep_alive,
                        "options": {"num_predict": 1, "num_ctx": 512},
                    },
                    timeout=httpx.Timeout(240.0, connect=10.0),
                )
                response.raise_for_status()
                return True
        except Exception as exc:
            logger.warning("Ollama warm-up failed (%s)", type(exc).__name__)
            return False

    async def health(self) -> dict:
        try:
            async with httpx.AsyncClient(timeout=3) as client:
                response = await client.get(f"{self.base_url}/api/tags")
                response.raise_for_status()
                names = {model["name"] for model in response.json().get("models", [])}
                return {
                    "ollama": True,
                    "chat_model": self.default_model in names,
                    "analysis_model": self.analysis_model in names,
                }
        except Exception:
            return {"ollama": False, "chat_model": False, "analysis_model": False}
