import json

import httpx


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
        self.timeout = timeout
        self.max_output_length = max_output_length
        self.context_length = context_length
        self.think = think

    async def generate(
        self,
        system: str,
        prompt: str,
        max_output_length: int | None = None,
        model: str | None = None,
    ) -> str:
        output_length = max_output_length or self.max_output_length
        async with httpx.AsyncClient(timeout=None) as client:
            response = await client.post(
                f"{self.base_url}/api/chat",
                json={
                    "model": model or self.default_model,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": prompt},
                    ],
                    "stream": False,
                    "think": self.think,
                    "format": "json",
                    "options": {
                        "num_predict": output_length,
                        "num_ctx": self.context_length,
                    },
                },
                timeout=self.timeout,
            )
            response.raise_for_status()
            content = response.json().get("message", {}).get("content")
            if not isinstance(content, str) or not content.strip():
                raise RuntimeError("Ollama returned an empty analysis")
            return content

    async def generate_stream(self, messages: list[dict[str, str]]):
        async with httpx.AsyncClient(timeout=None) as client:
            async with client.stream(
                "POST",
                f"{self.base_url}/api/chat",
                json={
                    "model": self.default_model,
                    "messages": messages,
                    "stream": True,
                    "think": self.think,
                    "options": {
                        "num_predict": self.max_output_length,
                        "num_ctx": self.context_length,
                    },
                },
                timeout=self.timeout,
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line:
                        continue
                    data = json.loads(line)
                    if data.get("error"):
                        raise RuntimeError("Ollama generation failed")
                    message = data.get("message") or {}
                    content = message.get("content")
                    if content:
                        yield content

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
