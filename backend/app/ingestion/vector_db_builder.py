import argparse
import hashlib
import json
import re
import shutil
import unicodedata
import uuid
from pathlib import Path

from app.config import PROJECT_ROOT, settings
from app.ingestion.chunker import CHUNKING_VERSION, chunk_document
from app.ingestion.cli import _extract_archive
from app.ingestion.ingestion_service import (
    DEFAULT_ACCESS_SCOPE,
    DEFAULT_SENSITIVITY,
    DEFAULT_TENANT_ID,
    IngestionService,
    build_source_manifest_entry,
    canonical_json,
    sha256_text,
    stable_chunk_id,
)
from app.vectorstore.knowledge_store import KnowledgeStore
from app.vectorstore.manual_vector import (
    MANUAL_MODEL_TAG,
    MANUAL_VECTOR_DIMENSION,
    calculate_idf,
    manual_vector,
)
from app.vectorstore.schema import GLOBAL_PROJECT_ID, KNOWLEDGE_SCOPE, VECTOR_SCHEMA_VERSION


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a versioned Qdrant Local vector database without an embedding model."
    )
    parser.add_argument(
        "--archive",
        help="Knowledge-base ZIP archive to extract and index, e.g. ../KnowledgeBase/knowledge-database-V4.zip",
    )
    parser.add_argument(
        "--source-dir",
        help="Index an existing extracted knowledge-base directory without modifying its source files.",
    )
    parser.add_argument(
        "--version", required=True,
        help="Dataset version used in names, e.g. v4 or v5",
    )
    parser.add_argument(
        "--exclude-source-prefix", action="append", default=[],
        help="Exclude TXT sources whose filename starts with this prefix; repeat as needed.",
    )
    parser.add_argument(
        "--confirm-rebuild", action="store_true",
        help="Required to replace an existing collection for this version.",
    )
    return parser.parse_args()


def record_key(record: dict) -> str:
    return str(record.get("_key") or record.get("id") or record.get("_id") or "").split("/", 1)[-1]


def normalized_source_name(value: str) -> str:
    value = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]", "", value.casefold())


def collect_records(
    service: IngestionService,
    excluded_source_prefixes: tuple[str, ...] = (),
) -> tuple[list[dict], dict[str, list[dict]]]:
    groups = {
        name: service._load_records(name)
        for name in ("branches", "categories", "courses", "coursesSections", "questions", "sources")
    }
    excluded_prefixes = tuple(prefix.casefold() for prefix in excluded_source_prefixes)
    excluded_source_records = 0
    if excluded_prefixes:
        records_before_exclusion = list(groups["sources"])
        sources_dir = service.root / "sources"
        matching_files = [
            path for path in sources_dir.glob("*.txt")
            if path.stem.casefold().startswith(excluded_prefixes)
        ]
        matching_titles = [
            record for record in records_before_exclusion
            if any(
                str(record.get("title") or record.get("name") or "").casefold().startswith(prefix)
                for prefix in excluded_prefixes
            )
        ]
        excluded_titles = {
            str(record.get("title") or record.get("name") or "").casefold()
            for record in matching_titles
        }
        excluded_ids = {
            str(record.get("source_id") or record.get("id") or record.get("_id") or "").split("/", 1)[-1].casefold()
            for record in matching_titles
        }
        matching_file_uuids = {
            uuid_text.casefold()
            for path in matching_files
            for uuid_text in re.findall(
                r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}",
                path.stem,
                re.IGNORECASE,
            )
        }
        excluded_ids.update(matching_file_uuids)
        groups["sources"] = [
            record for record in records_before_exclusion
            if str(record.get("title") or record.get("name") or "").casefold() not in excluded_titles
            and record_key(record).casefold() not in excluded_ids
            and str(record.get("source_id") or record.get("id") or record.get("_id") or "").split("/", 1)[-1].casefold() not in excluded_ids
        ]
        excluded_source_records = len(records_before_exclusion) - len(groups["sources"])
    courses = groups["courses"]
    categories = groups["categories"]
    documents = [
        *service._branches(groups["branches"]),
        *service._categories(categories),
        *service._courses(courses),
    ]
    course_map = {record_key(record): record for record in courses}
    category_map = {record_key(record): record for record in categories}
    documents.extend(service._sections(groups["coursesSections"], course_map))
    documents.extend(service._questions(groups["questions"], category_map))
    documents.extend(service._sources(groups["sources"]))

    category_titles = {record_key(record): record.get("title") or record.get("name") for record in categories}
    branch_titles = {record_key(record): record.get("title") or record.get("name") for record in groups["branches"]}
    course_titles = {record_key(record): record.get("title") for record in courses}
    for document in documents:
        for key in ("category_id", "branch_id", "course_id"):
            value = document.get(key)
            if value is not None:
                document[key] = str(value).split("/", 1)[-1]
        document["category_title"] = category_titles.get(str(document.get("category_id", "")))
        document["branch_title"] = branch_titles.get(str(document.get("branch_id", "")))
        document["course_title"] = course_titles.get(str(document.get("course_id", "")))
        document["domain_or_framework"] = document.get("domain_or_framework") or document.get("category_title") or document.get("branch_title")
        document["category_or_branch"] = document.get("category_title") or document.get("branch_title") or document.get("category_or_branch")
    return documents, groups


def build_vector_db(
    archive: Path | None,
    version: str,
    confirm_rebuild: bool,
    excluded_source_prefixes: tuple[str, ...] = (),
    source_dir: Path | None = None,
) -> dict:
    version_label = version.strip().lower().replace(" ", "-")
    if not version_label or not re.fullmatch(r"[a-z0-9][a-z0-9._-]*", version_label):
        raise ValueError("Version must contain only letters, numbers, dots, underscores or hyphens")
    if (archive is None) == (source_dir is None):
        raise ValueError("Provide exactly one of archive or source_dir")
    if archive is not None:
        archive = archive.resolve()
        if not archive.is_file():
            raise FileNotFoundError(f"Knowledge archive not found: {archive}")
        knowledge_root = PROJECT_ROOT / "data" / f"knowledge_base_{version_label}"
    else:
        knowledge_root = source_dir.resolve()
        if not knowledge_root.is_dir():
            raise FileNotFoundError(f"Knowledge source directory not found: {knowledge_root}")

    collection = f"tict_knowledge_{version_label}"
    run_id = str(uuid.uuid4())
    vector_path = PROJECT_ROOT / "data" / "vector_db"
    if archive is not None:
        if knowledge_root.exists():
            shutil.rmtree(knowledge_root)
        _extract_archive(archive, knowledge_root)

    settings.embedding_dimension = MANUAL_VECTOR_DIMENSION
    store = KnowledgeStore(str(vector_path), collection, MANUAL_VECTOR_DIMENSION)
    try:
        if store.count() and not confirm_rebuild:
            raise RuntimeError(
                f"Collection {collection} already has {store.count()} points; "
                "rerun with --confirm-rebuild to replace it."
            )
        store.recreate_collection()
        service = IngestionService(None, store, knowledge_root, mongo_database=None)
        documents, groups = collect_records(service, excluded_source_prefixes)
        excluded_source_records = (
            len(service._load_records("sources")) - len(groups["sources"])
        )

        prepared = []
        manifest_sources = []
        seen: set[tuple[str, str]] = set()
        for document in documents:
            identity = (document["source_collection"], document["entity_id"])
            if identity in seen:
                service.report["duplicates_detected"] += 1
                continue
            seen.add(identity)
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
                document["content"], settings.chunk_size, settings.chunk_overlap,
                document["heading_path"],
            )
            if not chunks:
                service.report["invalid_records"] += 1
                continue
            service.report["records_processed"] += 1
            service.report["chunks_created"] += len(chunks)
            source_point_ids: list[str] = []
            for index, chunk in enumerate(chunks):
                heading_path = chunk.heading_path or document["heading_path"]
                embedding_text = service._embedding_text(document, chunk.content, heading_path)
                content_checksum = hashlib.sha256(chunk.content.encode("utf-8")).hexdigest()
                embedding_checksum = hashlib.sha256(embedding_text.encode("utf-8")).hexdigest()
                source_point_ids.append(
                    stable_chunk_id(
                        KNOWLEDGE_SCOPE, document["source_file"], document["entity_id"],
                        index, content_checksum, embedding_checksum,
                    )
                )
                prepared.append((document, index, chunk.content, heading_path, embedding_text, content_checksum, embedding_checksum))
            manifest_sources.append(
                build_source_manifest_entry(document, len(chunks), source_point_ids)
            )

        idf = calculate_idf(item[4] for item in prepared)
        dataset_version = service._dataset_version(*(groups[name] for name in groups))
        model_training_vectors = [
            manual_vector(item[4], idf) for item in prepared
        ]
        model_directory = vector_path / "manual_models"
        model_directory.mkdir(parents=True, exist_ok=True)
        model_path = model_directory / f"{collection}.json"
        model_body = {
            "model": MANUAL_MODEL_TAG,
            "dimension": MANUAL_VECTOR_DIMENSION,
            "dataset_version": dataset_version,
            "document_count": len(prepared),
            "idf": idf,
            "training_texts": [item[4] for item in prepared],
            "training_vectors": model_training_vectors,
        }
        model_hash = hashlib.sha256(
            json.dumps(
                {
                    key: model_body.get(key)
                    for key in ("model", "dimension", "dataset_version", "idf")
                },
                sort_keys=True, separators=(",", ":"), default=str,
            ).encode("utf-8")
        ).hexdigest()
        model_body["model_hash"] = model_hash
        model_path.write_text(
            json.dumps(model_body, separators=(",", ":")),
            encoding="utf-8",
        )

        points = []
        for document, index, content, heading_path, embedding_text, checksum, embedding_checksum in prepared:
            point_id = stable_chunk_id(
                KNOWLEDGE_SCOPE, document["source_file"], document["entity_id"],
                index, checksum, embedding_checksum,
            )
            payload = {
                **document,
                "chunk_id": point_id,
                "chunk_index": index,
                "content": content,
                "heading_path": heading_path,
                "section_or_symbol": " > ".join(heading_path),
                "checksum": checksum,
                "embedding_checksum": embedding_checksum,
                "embedding_model": MANUAL_MODEL_TAG,
                "embedding_version": MANUAL_MODEL_TAG,
                "schema_version": VECTOR_SCHEMA_VERSION,
                "chunking_version": CHUNKING_VERSION,
                "dataset_version": dataset_version,
                "source_hash": document.get("source_hash"),
                "tenant_id": DEFAULT_TENANT_ID,
                "access_scope": DEFAULT_ACCESS_SCOPE,
                "sensitivity": DEFAULT_SENSITIVITY,
                "scope": KNOWLEDGE_SCOPE,
                "project_id": GLOBAL_PROJECT_ID,
                "enabled": True,
            }
            points.append((point_id, model_training_vectors[len(points)], payload))
        store.upsert_many(points)
        stale_points_removed = store.remove_stale_global_points(
            {point_id for point_id, _, _ in points}
        )

        service.report.update({
            "dataset_version": dataset_version,
            "embedding_version": MANUAL_MODEL_TAG,
            "embedding_model": "manual-local-tfidf-feature-hashing",
            "embedding_dimension": MANUAL_VECTOR_DIMENSION,
            "embeddings_generated": len(points),
            "manual_vector_method": "signed token-and-bigram feature hashing with dataset IDF; L2 normalized",
            "collection": collection,
            "vector_path": str(vector_path),
            "vectorizer_path": str(model_path),
            "knowledge_archive": str(archive) if archive is not None else None,
            "knowledge_source_dir": str(knowledge_root) if source_dir is not None else None,
            "excluded_source_prefixes": list(excluded_source_prefixes),
            "excluded_source_records": excluded_source_records,
            "stale_points_removed": stale_points_removed,
            "point_count": store.count(),
            "run_id": run_id,
        })
        manifest = service.write_manifest(manifest_sources, run_id)
        service.report["manifest"] = manifest
        service.report["run_hash"] = manifest["run_hash"]
        return service.report
    finally:
        store.close()


def main() -> None:
    args = parse_args()
    if bool(args.archive) == bool(args.source_dir):
        raise SystemExit("Provide exactly one of --archive or --source-dir")
    print(json.dumps(build_vector_db(
        Path(args.archive) if args.archive else None,
        args.version,
        args.confirm_rebuild,
        tuple(args.exclude_source_prefix),
        Path(args.source_dir) if args.source_dir else None,
    ), indent=2))


if __name__ == "__main__":
    main()
