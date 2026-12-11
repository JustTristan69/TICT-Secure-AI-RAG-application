import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

from app.config import PROJECT_ROOT, settings

MANUAL_MODEL_TAG = "manual-hashing-tfidf:token-ngram-v1"
MANUAL_VECTOR_DIMENSION = 1024
TOKEN_PATTERN = re.compile(r"[a-z0-9]+", re.IGNORECASE)


def term_counts(text: str) -> Counter[str]:
    words = [word.casefold() for word in TOKEN_PATTERN.findall(text)]
    terms = Counter(words)
    terms.update(f"{left}_{right}" for left, right in zip(words, words[1:]))
    return terms


def calculate_idf(texts) -> dict[str, float]:
    document_frequencies: Counter[str] = Counter()
    document_count = 0
    for text in texts:
        document_frequencies.update(term_counts(text).keys())
        document_count += 1
    total_documents = max(1, document_count)
    return {
        term: math.log(1.0 + total_documents / (1.0 + count)) + 1.0
        for term, count in document_frequencies.items()
    }


def manual_vector(text: str, idf: dict[str, float]) -> list[float]:
    vector = [0.0] * MANUAL_VECTOR_DIMENSION
    for term, count in term_counts(text).items():
        digest = hashlib.blake2b(term.encode("utf-8"), digest_size=8).digest()
        slot = int.from_bytes(digest[:4], "little") % MANUAL_VECTOR_DIMENSION
        sign = 1.0 if digest[4] & 1 else -1.0
        vector[slot] += sign * (1.0 + math.log(count)) * idf.get(term, 1.0)
    norm = math.sqrt(sum(value * value for value in vector))
    if norm:
        vector = [value / norm for value in vector]
    return vector


class ManualVectorizer:
    def __init__(self, path: str | Path | None = None):
        configured_path = path or settings.manual_vectorizer_path
        self.path = Path(configured_path)
        if not self.path.is_absolute():
            self.path = PROJECT_ROOT / self.path
        if not self.path.is_file():
            raise RuntimeError(f"Manual vectorizer model file not found: {self.path}")

        model = json.loads(self.path.read_text(encoding="utf-8"))
        if model.get("model") != MANUAL_MODEL_TAG:
            raise RuntimeError("Manual vectorizer model tag is incompatible")
        if model.get("dimension") != MANUAL_VECTOR_DIMENSION:
            raise RuntimeError("Manual vectorizer dimension is incompatible")
        if not isinstance(model.get("idf"), dict) or not model["idf"]:
            raise RuntimeError("Manual vectorizer IDF vocabulary is missing")

        self.idf: dict[str, float] = model["idf"]
        self.manifest = model
        self.version = MANUAL_MODEL_TAG
        self.dataset_version = model.get("dataset_version")
        self.training_texts: list[str] = model.get("training_texts", [])
        self.training_vectors: list[list[float]] | None = model.get("training_vectors")
        if self.training_vectors is None and self.training_texts:
            self.training_vectors = [manual_vector(text, self.idf) for text in self.training_texts]
        if self.training_vectors is None:
            raise RuntimeError(
                "Manual vectorizer is missing training texts. Rebuild the selected "
                "collection with the current vector_db_builder."
            )
        if len(self.training_vectors) != len(self.training_texts):
            raise RuntimeError("Manual vectorizer training vectors do not match training texts")
        if any(len(vector) != MANUAL_VECTOR_DIMENSION for vector in self.training_vectors):
            raise RuntimeError("Manual vectorizer training vector dimension is incompatible")

        self.term_index: dict[str, list[int]] = {}
        for index, training_text in enumerate(self.training_texts):
            for term in term_counts(training_text):
                self.term_index.setdefault(term, []).append(index)
        self._query_cache: dict[str, list[float]] = {}

    async def embed(self, text: str) -> list[float]:
        cache_key = text
        cached = self._query_cache.get(cache_key)
        if cached is not None:
            return cached

        query_vector = manual_vector(text, self.idf)
        self._query_cache[cache_key] = query_vector
        if len(self._query_cache) > 256:
            self._query_cache.pop(next(iter(self._query_cache)))
        return query_vector

    async def embed_many(self, texts: list[str]) -> list[list[float]]:
        return [await self.embed(text) for text in texts]

    async def model_version(self) -> str:
        return self.version

    async def health(self) -> dict[str, bool]:
        return {"ollama": False, "embedding_model": True}

    async def close(self) -> None:
        return None
