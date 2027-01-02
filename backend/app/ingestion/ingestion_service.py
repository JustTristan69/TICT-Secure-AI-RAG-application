import hashlib
import json
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from app.config import settings
from app.ai.embedding_client import EmbeddingClient
from app.ingestion.chunker import CHUNKING_VERSION, chunk_document
from app.ingestion.html_parser import clean_html
from app.vectorstore.knowledge_store import KnowledgeStore
from app.vectorstore.schema import GLOBAL_PROJECT_ID, KNOWLEDGE_SCOPE, VECTOR_SCHEMA_VERSION

logger = logging.getLogger("tict.ingestion")

DEFAULT_TENANT_ID = "global"
DEFAULT_ACCESS_SCOPE = KNOWLEDGE_SCOPE
DEFAULT_SENSITIVITY = "internal"
MANIFEST_FILENAME = "ingestion_manifest.json"
MANIFEST_HISTORY_FILENAME = "ingestion_manifest_history.jsonl"


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def canonical_json(value) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)


def build_source_manifest_entry(document: dict, chunk_count: int, point_ids: list[str]) -> dict:
    return {
        "source_id": str(document.get("source_id") or document.get("entity_id") or ""),
        "entity_id": str(document.get("entity_id") or ""),
        "source_collection": str(document.get("source_collection") or ""),
        "source_file": str(document.get("source_file") or ""),
        "source_hash": str(document.get("source_hash") or ""),
        "chunk_count": int(chunk_count),
        "point_ids": list(point_ids),
    }


def compute_manifest_hash(manifest: dict) -> str:
    body = {
        "dataset_version": manifest.get("dataset_version"),
        "embedding_version": manifest.get("embedding_version"),
        "collection": manifest.get("collection"),
        "sources": [
            {
                "source_id": entry.get("source_id"),
                "source_collection": entry.get("source_collection"),
                "source_hash": entry.get("source_hash"),
                "chunk_count": entry.get("chunk_count"),
            }
            for entry in sorted(
                manifest.get("sources", []),
                key=lambda item: (str(item.get("source_collection")), str(item.get("source_id"))),
            )
        ],
    }
    return sha256_text(canonical_json(body))


def compare_manifests(previous: dict | None, current: dict) -> dict:
    if not isinstance(previous, dict):
        return {
            "previous_run_hash": None,
            "mutation_detected": False,
            "added_sources": [],
            "removed_sources": [],
            "changed_sources": [],
        }

    def index(manifest: dict) -> dict[str, str]:
        return {
            f"{entry.get('source_collection')}:{entry.get('source_id')}": str(entry.get("source_hash") or "")
            for entry in manifest.get("sources", [])
            if isinstance(entry, dict)
        }

    old = index(previous)
    new = index(current)
    added = sorted(set(new) - set(old))
    removed = sorted(set(old) - set(new))
    changed = sorted(key for key in set(old) & set(new) if old[key] != new[key])
    return {
        "previous_run_hash": previous.get("run_hash"),
        "mutation_detected": bool(added or removed or changed),
        "added_sources": added,
        "removed_sources": removed,
        "changed_sources": changed,
    }


def stable_uuid(value: str) -> str:
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()
    return str(uuid.UUID(hex=digest[:32]))


def stable_chunk_id(
    scope: str,
    source_file: str,
    entity_id: str,
    chunk_index: int,
    content_checksum: str,
    embedding_checksum: str,
) -> str:
    identity = "\x1f".join((
        scope,
        source_file,
        entity_id,
        str(chunk_index),
        content_checksum,
        embedding_checksum,
        CHUNKING_VERSION,
    ))
    return stable_uuid(identity)


def record_key(record: dict) -> str:
    value = record.get("_key") or record.get("id") or record.get("_id")
    return "" if value is None else str(value).split("/", 1)[-1]


def relation_key(value) -> str | None:
    return None if value is None else str(value).split("/", 1)[-1]


class IngestionService:
    COLLECTION_FILES = {
        "branches": "branches.json",
        "categories": "categories.json",
        "courses": "courses.json",
        "coursesSections": "coursesSections.json",
        "questions": "questions.json",
        "sources": None,
    }

    def __init__(self, embedding: EmbeddingClient | None, store: KnowledgeStore, root: Path,
                 mongo_database=None, tenant_id: str = DEFAULT_TENANT_ID,
                 access_scope: str = DEFAULT_ACCESS_SCOPE,
                 sensitivity: str = DEFAULT_SENSITIVITY,
                 manifest_dir: Path | None = None):
        self.embedding = embedding
        self.store = store
        self.root = root
        self.mongo_database = mongo_database
        self.tenant_id = str(tenant_id or DEFAULT_TENANT_ID)
        self.access_scope = str(access_scope or DEFAULT_ACCESS_SCOPE)
        self.sensitivity = str(sensitivity or DEFAULT_SENSITIVITY)
        self.manifest_dir = Path(manifest_dir) if manifest_dir is not None else Path(self.root)
        self.report = {
            "files_discovered": 0,
            "records_processed": 0,
            "chunks_created": 0,
            "embeddings_generated": 0,
            "duplicates_detected": 0,
            "deleted_records_excluded": 0,
            "invalid_records": 0,
            "missing_relationships": 0,
            "failed_documents": [],
            "dataset_version": None,
            "embedding_version": None,
            "schema_version": VECTOR_SCHEMA_VERSION,
            "chunking_version": CHUNKING_VERSION,
            "run_id": None,
            "run_hash": None,
            "source_hashes": {},
            "manifest": None,
            "manifest_changes": None,
        }

    def load_json(self, name: str) -> list[dict]:
        path = self.root / name
        if not path.exists():
            raise RuntimeError(f"Missing required knowledge file: {name}")
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise RuntimeError(f"{name} must contain a JSON array")
        return data

    async def run(self) -> dict:
        if self.embedding is None:
            raise RuntimeError("Embedding client is required for ingestion")

        branches = self._load_records("branches")
        categories = self._load_records("categories")
        courses = self._load_records("courses")
        sections = self._load_records("coursesSections")
        questions = self._load_records("questions")
        source_records = self._load_records("sources")
        self.report["files_discovered"] = sum(
            1 for name in self.COLLECTION_FILES.values()
            if name and (self.root / name).exists()
        ) + int((self.root / "knowledge_items.json").exists()) + len(
            list((self.root / "sources").glob("*.txt"))
        )
        self.report["dataset_version"] = self._dataset_version(
            branches, categories, courses, sections, questions, source_records,
        )
        self.report["embedding_version"] = await self.embedding.model_version()
        self.store.assert_compatible_versions(
            self.report["embedding_version"],
            VECTOR_SCHEMA_VERSION,
            CHUNKING_VERSION,
        )

        course_map = {record_key(record): record for record in courses}
        category_map = {record_key(record): record for record in categories}
        seen_entity_ids: set[tuple[str, str]] = set()

        documents: list[dict] = []
        documents += self._branches(branches)
        documents += self._categories(categories)
        documents += self._courses(courses)
        documents += self._sections(sections, course_map)
        documents += self._questions(questions, category_map)
        documents += self._sources(source_records)
        documents = self._enrich_documents(documents, branches, categories, courses)

        expected_point_ids: set[str] = set()
        pending: list[tuple[str, int, str, str, dict]] = []
        manifest_sources: list[dict] = []
        for document in documents:
            entity_id = document["entity_id"]
            identity = (document["source_collection"], entity_id)
            if identity in seen_entity_ids:
                self.report["duplicates_detected"] += 1
                continue
            seen_entity_ids.add(identity)
            source_hash = sha256_text(canonical_json({
                "source_id": document.get("source_id"),
                "source_collection": document.get("source_collection"),
                "source_file": document.get("source_file"),
                "title": document.get("title"),
                "content": document.get("content"),
                "heading_path": document.get("heading_path"),
            }))
            document["source_hash"] = source_hash
            chunks = chunk_document(
                document["content"],
                settings.chunk_size,
                settings.chunk_overlap,
                document["heading_path"],
            )
            if not chunks:
                self.report["invalid_records"] += 1
                continue
            self.report["records_processed"] += 1
            self.report["chunks_created"] += len(chunks)
            source_point_ids: list[str] = []
            for index, chunk in enumerate(chunks):
                checksum = hashlib.sha256(chunk.content.encode("utf-8")).hexdigest()
                heading_path = chunk.heading_path or document["heading_path"]
                embedding_text = self._embedding_text(document, chunk.content, heading_path)
                embedding_checksum = hashlib.sha256(
                    embedding_text.encode("utf-8")
                ).hexdigest()
                point_id = stable_chunk_id(
                    KNOWLEDGE_SCOPE,
                    document["source_file"],
                    entity_id,
                    index,
                    checksum,
                    embedding_checksum,
                )
                expected_point_ids.add(point_id)
                source_point_ids.append(point_id)
                payload = {
                    **document,
                    "chunk_id": point_id,
                    "chunk_index": index,
                    "content": chunk.content,
                    "heading_path": heading_path,
                    "section_or_symbol": " > ".join(heading_path),
                    "checksum": checksum,
                    "embedding_checksum": embedding_checksum,
                    "embedding_model": settings.ollama_embedding_model,
                    "embedding_version": self.report["embedding_version"],
                    "schema_version": VECTOR_SCHEMA_VERSION,
                    "chunking_version": CHUNKING_VERSION,
                    "dataset_version": self.report["dataset_version"],
                    "source_hash": source_hash,
                    "tenant_id": self.tenant_id,
                    "access_scope": self.access_scope,
                    "sensitivity": self.sensitivity,
                    "scope": KNOWLEDGE_SCOPE,
                    "project_id": GLOBAL_PROJECT_ID,
                    "enabled": True,
                    "ingested_at": datetime.now(timezone.utc).isoformat(),
                }
                pending.append((entity_id, index, embedding_text, point_id, payload))
            manifest_sources.append(
                build_source_manifest_entry(document, len(chunks), source_point_ids)
            )
            self.report["source_hashes"][str(document.get("source_id") or entity_id)] = source_hash

        batch_size = settings.embedding_batch_size
        if batch_size <= 0:
            raise RuntimeError("Embedding batch size must be positive")
        for batch_start in range(0, len(pending), batch_size):
            batch = pending[batch_start:batch_start + batch_size]
            existing_points = self.store.client.retrieve(
                collection_name=self.store.collection,
                ids=[item[3] for item in batch],
                with_payload=True,
                with_vectors=False,
            )
            existing_payloads = {
                str(point.id): point.payload or {} for point in existing_points
            }
            candidates = []
            metadata_updates = []
            for entity_id, index, embedding_text, point_id, payload in batch:
                existing = existing_payloads.get(point_id)
                if existing is not None:
                    payload["ingested_at"] = existing.get(
                        "ingested_at", payload["ingested_at"]
                    )
                    if payload != existing:
                        metadata_updates.append((point_id, payload))
                    self.report["duplicates_detected"] += 1
                    continue
                candidates.append((entity_id, index, embedding_text, point_id, payload))
            if metadata_updates:
                self.store.set_payloads(metadata_updates)
            if not candidates:
                continue
            try:
                vectors = await self.embedding.embed_many(
                    [item[2] for item in candidates]
                )
            except Exception as exc:
                for entity_id, index, _, _, _ in candidates:
                    self.report["failed_documents"].append({
                        "entity_id": entity_id,
                        "chunk_index": index,
                        "error": type(exc).__name__,
                    })
                continue
            points = [
                (candidate[3], vector, candidate[4])
                for candidate, vector in zip(candidates, vectors)
            ]
            try:
                self.store.upsert_many(points)
                self.report["embeddings_generated"] += len(points)
            except Exception:
                # Preserve per-point failure reporting if a bulk write fails.
                for candidate, point in zip(candidates, points):
                    try:
                        self.store.upsert(*point)
                        self.report["embeddings_generated"] += 1
                    except Exception as exc:
                        self.report["failed_documents"].append({
                            "entity_id": candidate[0],
                            "chunk_index": candidate[1],
                            "error": type(exc).__name__,
                        })
        stale_removed = 0
        if documents and not self.report["failed_documents"]:
            stale_removed = self.store.remove_stale_global_points(expected_point_ids)
        self.report["stale_points_removed"] = stale_removed
        self.report["run_id"] = str(uuid.uuid4())
        manifest = self.write_manifest(manifest_sources, self.report["run_id"])
        self.report["manifest"] = manifest
        return self.report

    def write_manifest(self, manifest_sources: list[dict], run_id: str) -> dict:
        """Persist a per-run manifest with a SHA-256 per source document and a run hash.

        The manifest enables mutation detection (compare with the previous run) and rollback
        (the previous manifest names every source hash and point id that was live).
        """
        manifest_path = self.manifest_dir / MANIFEST_FILENAME
        previous = None
        try:
            if manifest_path.exists():
                previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            logger.warning("Could not read previous ingestion manifest; starting fresh")
            previous = None

        manifest = {
            "run_id": run_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "dataset_version": self.report.get("dataset_version"),
            "embedding_version": self.report.get("embedding_version"),
            "collection": getattr(self.store, "collection", None),
            "tenant_id": self.tenant_id,
            "access_scope": self.access_scope,
            "sensitivity": self.sensitivity,
            "point_count": self.report.get("embeddings_generated", 0),
            "stale_points_removed": self.report.get("stale_points_removed", 0),
            "failed_documents": len(self.report.get("failed_documents", [])),
            "sources": sorted(
                manifest_sources,
                key=lambda item: (str(item.get("source_collection")), str(item.get("source_id"))),
            ),
        }
        changes = compare_manifests(previous, manifest)
        manifest["previous_run_hash"] = changes["previous_run_hash"]
        manifest["run_hash"] = compute_manifest_hash(manifest)
        self.report["run_hash"] = manifest["run_hash"]
        self.report["manifest_changes"] = changes

        try:
            self.manifest_dir.mkdir(parents=True, exist_ok=True)
            temporary_path = manifest_path.with_suffix(".json.tmp")
            temporary_path.write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            temporary_path.replace(manifest_path)
            history_path = self.manifest_dir / MANIFEST_HISTORY_FILENAME
            with history_path.open("a", encoding="utf-8") as history:
                history.write(
                    json.dumps({
                        "run_id": run_id,
                        "created_at": manifest["created_at"],
                        "run_hash": manifest["run_hash"],
                        "previous_run_hash": changes["previous_run_hash"],
                        "dataset_version": manifest["dataset_version"],
                        "sources": len(manifest["sources"]),
                        "mutation_detected": changes["mutation_detected"],
                    }, ensure_ascii=False) + "\n"
                )
        except OSError:
            logger.warning("Could not persist ingestion manifest to %s", self.manifest_dir)

        if changes["mutation_detected"]:
            logger.warning(
                "Ingestion mutation detected (run %s): %d added, %d removed, %d changed sources",
                run_id,
                len(changes["added_sources"]),
                len(changes["removed_sources"]),
                len(changes["changed_sources"]),
            )
        logger.info(
            "Ingestion manifest written: run_id=%s run_hash=%s sources=%d",
            run_id, manifest["run_hash"], len(manifest["sources"]),
        )
        return {
            "run_id": run_id,
            "run_hash": manifest["run_hash"],
            "previous_run_hash": changes["previous_run_hash"],
            "path": str(manifest_path),
            "source_count": len(manifest["sources"]),
            "mutation_detected": changes["mutation_detected"],
            "added_sources": changes["added_sources"],
            "removed_sources": changes["removed_sources"],
            "changed_sources": changes["changed_sources"],
        }

    @classmethod
    def load_manifest(cls, root: Path) -> dict | None:
        """Load the last written manifest; used to verify or roll back a run."""
        path = Path(root) / MANIFEST_FILENAME
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    @staticmethod
    def verify_manifest(manifest: dict) -> bool:
        """Recompute the run hash and report whether the manifest is intact."""
        if not isinstance(manifest, dict) or not manifest.get("run_hash"):
            return False
        return compute_manifest_hash(manifest) == manifest.get("run_hash")

    @staticmethod
    def _enrich_documents(
        documents: list[dict],
        branches: list[dict],
        categories: list[dict],
        courses: list[dict],
    ) -> list[dict]:
        """Fill the relation titles and normalized IDs every document carries."""
        category_titles = {
            str(record_key(record)): record.get("title") or record.get("name")
            for record in categories
        }
        branch_titles = {
            str(record_key(record)): record.get("title") or record.get("name")
            for record in branches
        }
        course_titles = {
            str(record_key(record)): record.get("title")
            for record in courses
        }
        for document in documents:
            for key in ("category_id", "branch_id", "course_id"):
                document[key] = relation_key(document.get(key))
            document["category_title"] = category_titles.get(str(document.get("category_id", "")))
            document["branch_title"] = branch_titles.get(str(document.get("branch_id", "")))
            document["course_title"] = course_titles.get(str(document.get("course_id", "")))
            document["domain_or_framework"] = (
                document.get("domain_or_framework")
                or document.get("category_title")
                or document.get("branch_title")
            )
            document["category_or_branch"] = (
                document.get("category_title")
                or document.get("branch_title")
                or document.get("category_or_branch")
            )
            for key in (
                "entity_id", "source_id", "source_collection", "source_file",
                "original_record_id", "source_document_id", "document_type",
                "source_type", "domain_or_framework", "category_or_branch",
                "category_id", "branch_id", "course_id", "section_id",
                "question_id", "category_title", "branch_title", "course_title",
            ):
                if document.get(key) is not None:
                    document[key] = str(document[key])
        return documents

    @staticmethod
    def _embedding_text(document: dict, content: str, heading_path: list[str]) -> str:
        context = [
            f"Knowledge scope: {KNOWLEDGE_SCOPE}",
            f"Source file: {document['source_file']}",
            f"Source type: {document['source_type']}",
            f"Document type: {document['document_type']}",
            f"Record ID: {document['entity_id']}",
            f"Title: {document['title']}",
        ]
        for label, key in (
            ("Domain or framework", "domain_or_framework"),
            ("Category or branch", "category_or_branch"),
            ("Category ID", "category_id"),
            ("Category", "category_title"),
            ("Branch ID", "branch_id"),
            ("Branch", "branch_title"),
            ("Course ID", "course_id"),
            ("Course", "course_title"),
        ):
            value = document.get(key)
            if value:
                context.append(f"{label}: {value}")
        if heading_path:
            context.append(f"Section path: {' > '.join(heading_path)}")
        return "\n".join(context) + "\n\n" + content

    def _load_records(self, collection_name: str) -> list[dict]:
        if self.mongo_database is not None:
            collection = self.mongo_database[collection_name]
            records = list(collection.find({}))
            if records:
                return records
        filename = self.COLLECTION_FILES[collection_name]
        if filename:
            return self.load_json(filename)
        if collection_name == "sources":
            combined_path = self.root / "knowledge_items.json"
            if combined_path.exists():
                records = json.loads(combined_path.read_text(encoding="utf-8"))
                if not isinstance(records, list):
                    raise RuntimeError("knowledge_items.json must contain a JSON array")
                return [
                    record for record in records
                    if record.get("target_collection") == "sources"
                ]
        return []

    def sync_existing_payload_metadata(self) -> dict:
        records_by_type = {
            "branch": self._load_records("branches"),
            "category": self._load_records("categories"),
            "course": self._load_records("courses"),
            "course_section": self._load_records("coursesSections"),
            "question": self._load_records("questions"),
            "source": self._load_records("sources"),
        }
        collection_by_type = {
            "branch": "branches",
            "category": "categories",
            "course": "courses",
            "course_section": "coursesSections",
            "question": "questions",
            "source": "sources",
        }
        indexes = {}
        for document_type, records in records_by_type.items():
            index = {}
            for record in records:
                for key in ("_key", "id", "_id", "source_id"):
                    value = record.get(key)
                    if value is not None:
                        index[str(value).split("/", 1)[-1]] = record
            indexes[document_type] = index

        updated = 0
        unresolved = 0
        offset = None
        while True:
            points, offset = self.store.client.scroll(
                collection_name=self.store.collection,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for point in points:
                payload = point.payload or {}
                document_type = payload.get("document_type") or payload.get("source_type")
                if document_type not in indexes:
                    unresolved += 1
                    continue
                entity_id = str(payload.get("entity_id", "")).split("/", 1)[-1]
                record = indexes[document_type].get(entity_id)
                if not record:
                    unresolved += 1
                    continue
                course_id = record.get("course") if document_type == "course_section" else (
                    record.get("_key") or record.get("_id")
                    if document_type == "course" else payload.get("course_id")
                )
                category_id = record.get("category") or payload.get("category_id")
                if document_type == "course_section":
                    parent = indexes["course"].get(
                        relation_key(record.get("course")) or ""
                    )
                    if parent:
                        category_id = parent.get("category") or category_id
                metadata = {
                    "chunk_id": str(point.id),
                    "source_collection": collection_by_type[document_type],
                    "original_record_id": str(record.get("_id") or entity_id),
                    "source_document_id": str(
                        record.get("source_id") or record.get("_id") or entity_id
                    ),
                    "document_type": document_type,
                    "title": record.get("title") or record.get("name") or payload.get("title"),
                    "heading_path": payload.get("heading_path") or [
                        record.get("title") or record.get("name") or payload.get("title", "")
                    ],
                    "original_url": record.get("url") or payload.get("url"),
                    "url": record.get("url") or payload.get("url"),
                    "source_id": str(record.get("source_id") or entity_id),
                    "category_id": category_id,
                    "branch_id": (
                        record.get("branch") or record.get("branch_id")
                        or payload.get("branch_id")
                    ),
                    "course_id": course_id,
                    "section_id": (
                        entity_id if document_type == "course_section"
                        else payload.get("section_id")
                    ),
                    "question_id": (
                        entity_id if document_type == "question"
                        else payload.get("question_id")
                    ),
                    "dataset_version": payload.get("dataset_version") or self._zip_version(),
                    "source_hash": payload.get("source_hash") or sha256_text(
                        canonical_json(record)
                    ),
                    "tenant_id": payload.get("tenant_id") or self.tenant_id,
                    "access_scope": payload.get("access_scope") or self.access_scope,
                    "sensitivity": payload.get("sensitivity") or self.sensitivity,
                    "scope": KNOWLEDGE_SCOPE,
                    "project_id": GLOBAL_PROJECT_ID,
                    "schema_version": payload.get("schema_version", VECTOR_SCHEMA_VERSION),
                    "chunking_version": payload.get("chunking_version", CHUNKING_VERSION),
                    "enabled": record.get("enabled", payload.get("enabled", True)),
                }
                self.store.set_payload(str(point.id), metadata)
                updated += 1
            if offset is None:
                break
        return {"points_updated": updated, "unresolved_points": unresolved}

    def _zip_version(self) -> str:
        manifest_path = self.root / "export_manifest.json"
        if not manifest_path.exists():
            return self._dataset_version()
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        return str(manifest.get("exported_at") or self._dataset_version())

    def _dataset_version(self, *record_groups: list[dict]) -> str:
        manifest_path = self.root / "export_manifest.json"
        digest = hashlib.sha256()
        for records in record_groups:
            for record in sorted(records, key=lambda item: str(item.get("_id") or item.get("id"))):
                digest.update(json.dumps(record, sort_keys=True, default=str).encode("utf-8"))
        sources_dir = self.root / "sources"
        if sources_dir.exists():
            for path in sorted(sources_dir.glob("*.txt")):
                digest.update(path.relative_to(self.root).as_posix().encode("utf-8"))
                digest.update(path.read_bytes())
        version = digest.hexdigest()
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            exported_at = manifest.get("exported_at")
            if exported_at:
                return f"{exported_at}:{version[:16]}"
        return version

    def _branches(self, records: Iterable[dict]) -> list[dict]:
        output = []
        for record in records:
            title = record.get("title") or record.get("name")
            if not title:
                self.report["invalid_records"] += 1
                continue
            content = "\n".join(filter(None, [
                title,
                clean_html(record.get("description", "")),
                clean_html(record.get("instructions", "")),
            ]))
            output.append(self._document(record, "branch", title, content))
        return output

    def _categories(self, records: Iterable[dict]) -> list[dict]:
        output = []
        for record in records:
            title = record.get("title") or record.get("name")
            if not title:
                self.report["invalid_records"] += 1
                continue
            links = []
            for group in record.get("links") or []:
                for link in group.get("links") or []:
                    if link.get("title") and link.get("href"):
                        links.append(f"{link['title']}: {link['href']}")
            content = "\n".join(filter(None, [
                title,
                clean_html(record.get("introduction", "") or ""),
                clean_html(record.get("description", "") or ""),
                "\n".join(links),
            ]))
            doc = self._document(record, "category", title, content)
            doc["branch_id"] = record.get("branch") or "default"
            doc["category_id"] = record.get("_key") or record_key(record)
            output.append(doc)
        return output

    def _courses(self, records: Iterable[dict]) -> list[dict]:
        output = []
        for record in records:
            title = record.get("title")
            if not title:
                self.report["invalid_records"] += 1
                continue
            content = "\n".join(filter(None, [
                title,
                clean_html(record.get("description", "") or ""),
                clean_html(record.get("body", "") or ""),
            ]))
            doc = self._document(record, "course", title, content)
            doc["course_id"] = record_key(record)
            doc["category_id"] = record.get("category")
            doc["url"] = record.get("url")
            output.append(doc)
        return output

    def _sections(self, records: Iterable[dict], course_map: dict) -> list[dict]:
        output = []
        for record in records:
            title = record.get("title")
            course_key = relation_key(record.get("course"))
            course = course_map.get(course_key)
            if not title or not course:
                self.report["missing_relationships"] += 1
                continue
            content = "\n".join(filter(None, [
                course.get("title", ""),
                title,
                clean_html(record.get("description", "") or ""),
                clean_html(record.get("body", "") or ""),
            ]))
            doc = self._document(record, "course_section", title, content)
            doc["course_id"] = course_key
            doc["section_id"] = record_key(record)
            doc["category_id"] = course.get("category")
            doc["url"] = record.get("url")
            output.append(doc)
        return output

    def _questions(self, records: Iterable[dict], category_map: dict) -> list[dict]:
        output = []
        for record in records:
            if record.get("deleted"):
                self.report["deleted_records_excluded"] += 1
                continue
            title = record.get("title")
            category_key = relation_key(record.get("category"))
            if not title:
                self.report["invalid_records"] += 1
                continue
            if category_key not in category_map:
                self.report["missing_relationships"] += 1
            content = f"{title}\n{clean_html(record.get('description', '') or '')}"
            doc = self._document(record, "question", title, content)
            doc["category_id"] = category_key
            doc["question_id"] = record_key(record)
            output.append(doc)
        return output

    def _sources(self, records: Iterable[dict]) -> list[dict]:
        output = []
        sources_dir = self.root / "sources"
        source_files = list(sources_dir.glob("*.txt"))
        for record in records:
            source_id = record.get("source_id") or record.get("id") or record.get("_id")
            source_id = str(source_id).split("/", 1)[-1] if source_id is not None else ""
            source_id_matches = [
                path for path in source_files
                if source_id and source_id in path.stem
            ]
            record_title = record.get("title") or record.get("name")
            title_matches = [
                path for path in source_files
                if record_title and path.stem.casefold().startswith(str(record_title).casefold())
            ]
            matches = source_id_matches or title_matches
            if not matches:
                self.report["missing_relationships"] += 1
                continue
            text = matches[0].read_text(encoding="utf-8", errors="replace")
            title = record.get("title") or record.get("name") or matches[0].stem
            content = "\n".join(filter(None, [
                title,
                record.get("summary", "") or "",
                text,
            ]))
            doc = self._document(record, "source", title, content)
            doc["source_file"] = matches[0].relative_to(self.root).as_posix()
            doc["domain_or_framework"] = record.get("domain") or record.get("framework") or title
            doc["source_id"] = source_id
            doc["branch_id"] = record.get("branch_id")
            doc["category_id"] = record.get("category_id")
            doc["url"] = record.get("url")
            output.append(doc)
        return output

    def _document(self, record: dict, source_type: str, title: str, content: str) -> dict:
        entity_id = record.get("_key") or record.get("id") or record.get("_id")
        if isinstance(entity_id, str) and "/" in entity_id:
            entity_id = entity_id.split("/", 1)[-1]
        mongo_id = record.get("_id")
        source_collection = {
            "branch": "branches",
            "category": "categories",
            "course": "courses",
            "course_section": "coursesSections",
            "question": "questions",
            "source": "sources",
        }[source_type]
        source_files = {
            "branches": "branches.json",
            "categories": "categories.json",
            "courses": "courses.json",
            "coursesSections": "coursesSections.json",
            "questions": "questions.json",
            "sources": "sources",
        }
        if not entity_id:
            entity_id = stable_uuid(title)
        entity_id = str(entity_id)
        return {
            "entity_id": entity_id,
            "source_id": str(record.get("source_id") or entity_id),
            "source_collection": source_collection,
            "source_file": source_files[source_collection],
            "original_record_id": str(mongo_id or entity_id),
            "source_document_id": str(record.get("source_id") or mongo_id or entity_id),
            "document_type": source_type,
            "source_type": "kb_source_doc" if source_type == "source" else "kb_json",
            "title": title,
            "content": content,
            "heading_path": [title],
            "domain_or_framework": (
                record.get("domain") or record.get("framework") or title
                if source_type == "source"
                else record.get("domain") or record.get("framework")
            ),
            "category_or_branch": (
                record.get("category") or record.get("branch") or record.get("branch_id")
            ),
            "url": record.get("url"),
            "original_url": record.get("url"),
            "language": "en",
            "branch_id": record.get("branch") or record.get("branch_id"),
            "category_id": record.get("category"),
            "course_id": None,
            "section_id": None,
            "question_id": None,
        }
