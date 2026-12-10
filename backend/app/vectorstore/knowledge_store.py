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


FILTERABLE_FIELDS = {
    "source_type",
    "document_type",
    "domain_or_framework",
    "category_id",
    "branch_id",
}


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

    def upsert_many(self, points: list[tuple[str, list[float], dict]]) -> None:
        if not points:
            return
        point_structs = []
        for point_id, vector, payload in points:
            self.validate_dimension(vector)
            point_structs.append(
                PointStruct(id=point_id, vector=vector, payload=payload)
            )
        self.client.upsert(
            collection_name=self.collection,
            points=point_structs,
            wait=False,
        )

    def retrieve(
        self,
        vector: list[float],
        limit: int = 8,
        filters: dict[str, str] | None = None,
    ) -> list[dict]:
        self.validate_dimension(vector)
        must = [
            FieldCondition(key="scope", match=MatchValue(value=KNOWLEDGE_SCOPE)),
            FieldCondition(key="project_id", match=MatchValue(value=GLOBAL_PROJECT_ID)),
            FieldCondition(key="enabled", match=MatchValue(value=True)),
        ]
        for key, value in (filters or {}).items():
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
        return len(stale)

    def recreate_collection(self) -> None:
        self.client.delete_collection(self.collection)
        self._ensure_collection()

    def close(self) -> None:
        self.client.close()
