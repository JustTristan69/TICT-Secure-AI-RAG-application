import hashlib
import json
import logging
import math
import re
from collections import Counter
from pathlib import Path

from app.config import PROJECT_ROOT, settings

logger = logging.getLogger("tict.manual_vector")

MANUAL_MODEL_TAG = "manual-hashing-tfidf:token-ngram-v1"
MANUAL_VECTOR_DIMENSION = 1024
TOKEN_PATTERN = re.compile(r"[a-z0-9]+", re.IGNORECASE)

# Metadata every embedding match must expose; a record without it is never returned.
REQUIRED_METADATA_FIELDS = ("source_id", "source_hash", "tenant_id", "access_scope", "sensitivity")
REQUIRED_SCOPE_FIELDS = ("tenant_id", "access_scope")


def filter_scoped_metadata(
    metadata: dict | None,
    *,
    tenant_id: str | None,
    access_scope: str | None,
    required_fields: tuple[str, ...] = REQUIRED_METADATA_FIELDS,
) -> bool:
    """Fail-closed metadata gate for manual-vector matches.

    Returns False when the caller did not supply a tenant/access scope or when the matched
    record is missing required metadata, so no unscoped result is ever surfaced.
    """
    if not isinstance(metadata, dict):
        return False
    if not (isinstance(tenant_id, str) and tenant_id.strip()):
        return False
    if not (isinstance(access_scope, str) and access_scope.strip()):
        return False
    if any(not str(metadata.get(field) or "").strip() for field in required_fields):
        return False
    if str(metadata.get("tenant_id")) != str(tenant_id):
        return False
    if str(metadata.get("access_scope")) != str(access_scope):
        return False
    return True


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
        self.manifest_hash = self._expected_manifest_hash(model)
        stored_hash = model.get("model_hash")
        if stored_hash is not None and stored_hash != self.manifest_hash:
            logger.warning(
                "Manual vectorizer model hash mismatch: file=%s expected=%s",
                self.path, stored_hash,
            )
            raise RuntimeError("Manual vectorizer model hash does not match its contents")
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

    @staticmethod
    def _expected_manifest_hash(model: dict) -> str:
        body = {
            key: model.get(key)
            for key in ("model", "dimension", "dataset_version", "idf")
        }
        payload = json.dumps(body, sort_keys=True, separators=(",", ":"), default=str)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def search_index(
        self,
        query: str,
        *,
        tenant_id: str | None,
        access_scope: str | None,
        limit: int = 8,
        metadata: list[dict] | None = None,
    ) -> list[dict]:
        """Fail-closed manual search: requires scope and metadata before returning matches.

        Without tenant_id/access_scope, or without per-record metadata, returns an empty list
        instead of exposing unscoped vectors.
        """
        if not (isinstance(tenant_id, str) and tenant_id.strip()):
            logger.warning("Manual vector search denied: missing tenant_id")
            return []
        if not (isinstance(access_scope, str) and access_scope.strip()):
            logger.warning("Manual vector search denied: missing access_scope")
            return []
        vector = manual_vector(query, self.idf)
        if not vector or not any(vector) or not self.training_vectors:
            return []
        if not isinstance(metadata, list) or len(metadata) != len(self.training_vectors):
            logger.warning("Manual vector search denied: missing per-chunk metadata")
            return []
        scores = []
        for index, training_vector in enumerate(self.training_vectors):
            record_meta = metadata[index]
            if not filter_scoped_metadata(
                record_meta, tenant_id=tenant_id, access_scope=access_scope
            ):
                continue
            score = sum(left * right for left, right in zip(vector, training_vector))
            scores.append((score, index, record_meta))
        scores.sort(key=lambda item: item[0], reverse=True)
        return [
            {"score": score, "index": index, "metadata": record_meta}
            for score, index, record_meta in scores[: max(0, limit)]
        ]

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
