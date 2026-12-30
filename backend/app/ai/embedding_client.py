import logging
import math

import httpx

from app.ai.chat_client import MAX_TEXT_CHARS, redact_sensitive

logger = logging.getLogger("tict.ai")

# Hard caps on embedding input: never send unbounded text or thousands of items.
MAX_INPUT_CHARS = 8000
MAX_BATCH_SIZE = 128


class EmbeddingClient:
    def __init__(self, base_url: str, model: str, timeout: int):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = float(timeout)
        self.connect_timeout = min(10.0, self.timeout)
        self._client = httpx.AsyncClient(
            timeout=self._hard_timeout(),
            limits=httpx.Limits(max_keepalive_connections=10, keepalive_expiry=60),
        )

    def _hard_timeout(self) -> httpx.Timeout:
        return httpx.Timeout(
            timeout=self.timeout,
            connect=self.connect_timeout,
            read=self.timeout,
            write=self.connect_timeout,
            pool=self.connect_timeout,
        )

    @staticmethod
    def _redact_input(text) -> str:
        return redact_sensitive(str(text if text is not None else ""))[: min(MAX_INPUT_CHARS, MAX_TEXT_CHARS)]

    @staticmethod
    def _normalize(vector: list[float]) -> list[float]:
        values = [float(value) for value in vector]
        norm = math.sqrt(sum(value * value for value in values))
        if not values or not math.isfinite(norm) or norm == 0:
            raise RuntimeError("Ollama returned an invalid embedding vector")
        return [value / norm for value in values]

    async def embed(self, text: str) -> list[float]:
        response = await self._client.post(
            f"{self.base_url}/api/embed",
            json={"model": self.model, "input": self._redact_input(text)},
            timeout=self._hard_timeout(),
        )
        response.raise_for_status()
        vectors = response.json().get("embeddings")
        if not vectors:
            raise RuntimeError("Ollama returned no embedding")
        return self._normalize(vectors[0])

    async def embed_many(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        outputs: list[list[float]] = []
        for start in range(0, len(texts), MAX_BATCH_SIZE):
            batch = texts[start:start + MAX_BATCH_SIZE]
            response = await self._client.post(
                f"{self.base_url}/api/embed",
                json={"model": self.model, "input": [self._redact_input(text) for text in batch]},
                timeout=self._hard_timeout(),
            )
            response.raise_for_status()
            vectors = response.json().get("embeddings")
            if not vectors or len(vectors) != len(batch):
                raise RuntimeError("Ollama returned incomplete embeddings")
            outputs.extend(self._normalize(vector) for vector in vectors)
        return outputs

    async def close(self) -> None:
        await self._client.aclose()

    async def model_version(self) -> str:
        async with httpx.AsyncClient(timeout=3) as client:
            response = await client.get(f"{self.base_url}/api/tags")
            response.raise_for_status()
            models = response.json().get("models", [])
            model = next((item for item in models if item.get("name") == self.model), None)
            if not model or not model.get("digest"):
                raise RuntimeError(f"Ollama model or digest unavailable: {self.model}")
            return model["digest"]

    async def health(self) -> dict:
        try:
            async with httpx.AsyncClient(timeout=3) as client:
                response = await client.get(f"{self.base_url}/api/tags")
                response.raise_for_status()
                names = {model["name"] for model in response.json().get("models", [])}
                return {"ollama": True, "embedding_model": self.model in names}
        except Exception:
            return {"ollama": False, "embedding_model": False}
