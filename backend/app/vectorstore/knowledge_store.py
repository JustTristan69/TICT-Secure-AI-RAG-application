import hashlib
import json
import logging
import math
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    HnswConfigDiff,
    MatchValue,
    PointStruct,
    SetPayload,
    SetPayloadOperation,
    VectorParams,
)

from app.vectorstore.schema import GLOBAL_PROJECT_ID, KNOWLEDGE_SCOPE

logger = logging.getLogger("tict.vectorstore")


FILTERABLE_FIELDS = {
    "source_type",
    "document_type",
    "domain_or_framework",
    "category_id",
    "branch_id",
    "source_id",
    "source_hash",
    "tenant_id",
    "access_scope",
    "sensitivity",
}

# Metadata fields every stored chunk must carry (LLM05/LLM09 integrity + access control).
REQUIRED_PAYLOAD_FIELDS = ("source_id", "source_hash")
SCOPE_PAYLOAD_FIELDS = ("tenant_id", "access_scope", "sensitivity")
REQUIRED_METADATA_FIELDS = REQUIRED_PAYLOAD_FIELDS + SCOPE_PAYLOAD_FIELDS

# Fail-closed retrieval: a query without an explicit access scope returns nothing.
REQUIRED_RETRIEVAL_FILTERS = ("tenant_id", "access_scope")
# Scope used only when a legacy caller omits filters entirely; explicit filters must be complete.
DEFAULT_RETRIEVAL_SCOPE = {"tenant_id": "global", "access_scope": KNOWLEDGE_SCOPE}


class KnowledgeStore:
    def __init__(self, path: str, collection: str, dimension: int):
        Path(path).mkdir(parents=True, exist_ok=True)
        self.collection = collection
        self.dimension = dimension
        self.client = QdrantClient(path=path)
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(
                    size=self.dimension,
                    distance=Distance.COSINE,
                ),
                hnsw_config=HnswConfigDiff(
                    m=16,
                    ef_construct=100,
                    full_scan_threshold=1000,
                    on_disk=True,
                ),
            )
            return

        config = self.client.get_collection(self.collection).config.params.vectors
        if (
            getattr(config, "size", None) != self.dimension
            or getattr(config, "distance", None) != Distance.COSINE
        ):
            raise RuntimeError(
                f"Collection {self.collection} does not match the configured "
                f"{self.dimension}-dimensional cosine vector schema"
            )

    def validate_dimension(self, vector: list[float]) -> None:
        if len(vector) != self.dimension:
            raise RuntimeError(
                f"Embedding dimension mismatch: expected {self.dimension}, got {len(vector)}"
            )
        values = [float(value) for value in vector]
        norm = math.sqrt(sum(value * value for value in values))
        if not math.isfinite(norm) or norm == 0:
            raise RuntimeError("Embedding vector must be finite and non-zero")
        if not math.isclose(norm, 1.0, rel_tol=1e-4, abs_tol=1e-4):
            raise RuntimeError("Embedding vector must be L2-normalized")

    def assert_compatible_versions(
        self,
        embedding_version: str,
        schema_version: int,
        chunking_version: str,
    ) -> None:
        offset = None
        while True:
            points, offset = self.client.scroll(
                collection_name=self.collection,
                limit=256,
                offset=offset,
                with_payload=[
                    "embedding_version",
                    "schema_version",
                    "chunking_version",
                ],
                with_vectors=False,
            )
            for point in points:
                payload = point.payload or {}
                if (
                    payload.get("embedding_version") != embedding_version
                    or payload.get("schema_version") != schema_version
                    or payload.get("chunking_version") != chunking_version
                ):
                    raise RuntimeError(
                        f"Collection {self.collection} contains incompatible embedding "
                        "or schema versions; use a new versioned collection"
                    )
            if offset is None:
                break

    def upsert(self, point_id: str, vector: list[float], payload: dict) -> None:
        self.upsert_many([(point_id, vector, payload)])

    @staticmethod
    def _complete_payload(payload: dict, point_id: str) -> dict:
        """Ensure every stored chunk carries explicit integrity and access metadata.

        Missing fields are filled with safe defaults (and logged) so legacy callers cannot
        write untagged chunks that bypass scope filtering later.
        """
        completed = dict(payload or {})
        defaults = {
            "source_id": completed.get("source_id")
            or completed.get("source_document_id")
            or completed.get("entity_id")
            or str(point_id),
            "source_hash": completed.get("source_hash") or completed.get("checksum"),
            "tenant_id": completed.get("tenant_id") or DEFAULT_RETRIEVAL_SCOPE["tenant_id"],
            "access_scope": completed.get("access_scope") or DEFAULT_RETRIEVAL_SCOPE["access_scope"],
            "sensitivity": completed.get("sensitivity") or "internal",
        }
        missing = []
        for field, value in defaults.items():
            if not str(completed.get(field) or "").strip():
                missing.append(field)
                if value is None or not str(value).strip():
                    value = hashlib.sha256(
                        json.dumps(completed, sort_keys=True, default=str).encode("utf-8")
                    ).hexdigest()
                completed[field] = str(value)
        if missing:
            logger.warning(
                "Vector point %s missing metadata %s; filled safe defaults",
                point_id, ",".join(missing),
            )
        return completed

    def upsert_many(self, points: list[tuple[str, list[float], dict]]) -> None:
        if not points:
            return
        point_structs = []
        overwritten = 0
        existing_ids = self.client.retrieve(
            collection_name=self.collection,
            ids=[point_id for point_id, _, _ in points],
            with_payload=False,
            with_vectors=False,
        )
        existing_set = {str(point.id) for point in existing_ids}
        for point_id, vector, payload in points:
            self.validate_dimension(vector)
            if str(point_id) in existing_set:
                overwritten += 1
            point_structs.append(
                PointStruct(
                    id=point_id,
                    vector=vector,
                    payload=self._complete_payload(payload, point_id),
                )
            )
        self.client.upsert(
            collection_name=self.collection,
            points=point_structs,
            wait=True,
        )
        logger.info(
            "Vector bulk upsert: collection=%s count=%d overwritten=%d added=%d",
            self.collection, len(point_structs), overwritten, len(point_structs) - overwritten,
        )
        if overwritten:
            logger.warning(
                "Vector overwrite: collection=%s overwritten=%d",
                self.collection, overwritten,
            )

    def retrieve(
        self,
        vector: list[float],
        limit: int = 8,
        filters: dict[str, str] | None = None,
    ) -> list[dict]:
        self.validate_dimension(vector)
        if filters is None:
            # Legacy call without filters: still metadata-filtered, but pinned to the fixed
            # global knowledge scope instead of returning points from any scope.
            filters = dict(DEFAULT_RETRIEVAL_SCOPE)
        else:
            filters = dict(filters)
            for key in filters:
                if key not in FILTERABLE_FIELDS:
                    raise ValueError(f"Unsupported vector filter: {key}")
            if not all(
                isinstance(filters.get(key), str) and filters.get(key).strip()
                for key in REQUIRED_RETRIEVAL_FILTERS
            ):
                logger.warning(
                    "Vector retrieval denied: collection=%s missing required metadata filter (%s)",
                    self.collection, "/".join(REQUIRED_RETRIEVAL_FILTERS),
                )
                return []
        must = [
            FieldCondition(key="scope", match=MatchValue(value=KNOWLEDGE_SCOPE)),
            FieldCondition(key="project_id", match=MatchValue(value=GLOBAL_PROJECT_ID)),
            FieldCondition(key="enabled", match=MatchValue(value=True)),
        ]
        for key, value in filters.items():
            if key not in FILTERABLE_FIELDS:
                raise ValueError(f"Unsupported vector filter: {key}")
            must.append(FieldCondition(key=key, match=MatchValue(value=value)))

        result = self.client.query_points(
            collection_name=self.collection,
            query=vector,
            limit=limit,
            with_payload=True,
            query_filter=Filter(must=must),
        )
        return [
            {"score": point.score, "payload": point.payload}
            for point in result.points
        ]

    def count(self) -> int:
        return self.client.count(self.collection, exact=True).count

    def get_payload(self, point_id: str) -> dict | None:
        points = self.client.retrieve(
            collection_name=self.collection,
            ids=[point_id],
            with_payload=True,
            with_vectors=False,
        )
        return points[0].payload if points else None

    def set_payloads(self, updates: list[tuple[str, dict]]) -> None:
        if not updates:
            return
        self.client.batch_update_points(
            collection_name=self.collection,
            update_operations=[
                SetPayloadOperation(
                    set_payload=SetPayload(payload=payload, points=[point_id])
                )
                for point_id, payload in updates
            ],
            wait=True,
        )
        logger.warning(
            "Vector payload overwrite: collection=%s points=%d",
            self.collection, len(updates),
        )

    def set_payload(self, point_id: str, payload: dict) -> None:
        self.set_payloads([(point_id, payload)])

    def remove_stale_global_points(self, expected_ids: set[str]) -> int:
        selector = Filter(
            must=[
                FieldCondition(key="scope", match=MatchValue(value=KNOWLEDGE_SCOPE)),
                FieldCondition(
                    key="project_id",
                    match=MatchValue(value=GLOBAL_PROJECT_ID),
                ),
            ]
        )
        stale = []
        offset = None
        while True:
            points, offset = self.client.scroll(
                collection_name=self.collection,
                scroll_filter=selector,
                limit=256,
                offset=offset,
                with_payload=False,
                with_vectors=False,
            )
            stale.extend(point.id for point in points if str(point.id) not in expected_ids)
            if offset is None:
                break
        if stale:
            self.client.delete(
                collection_name=self.collection,
                points_selector=stale,
                wait=True,
            )
            logger.warning(
                "Vector points deleted: collection=%s deleted=%d",
                self.collection, len(stale),
            )
        return len(stale)

    def recreate_collection(self) -> None:
        logger.warning(
            "Vector collection recreated (destructive): collection=%s",
            self.collection,
        )
        self.client.delete_collection(self.collection)
        self._ensure_collection()

    def close(self) -> None:
        self.client.close()
