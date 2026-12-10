import argparse
import asyncio
import json
import zipfile
from pathlib import Path, PurePosixPath

from qdrant_client import QdrantClient

from app.config import settings
from app.ai.embedding_client import EmbeddingClient
from app.database.mongo_repository import MongoRepository
from app.vectorstore.knowledge_store import KnowledgeStore
from app.ingestion.ingestion_service import IngestionService
from app.ingestion.archive_validator import validate_archive


COLLECTIONS = ("branches", "categories", "courses", "coursesSections", "questions", "sources")


def _extract_archive(archive_path: Path, target: Path) -> None:
    validate_archive(archive_path)
    target.mkdir(parents=True, exist_ok=True)
    resolved_target = target.resolve()
    with zipfile.ZipFile(archive_path, "r") as archive:
        for info in archive.infolist():
            path = PurePosixPath(info.filename.replace("\\", "/"))
            destination = (resolved_target / Path(*path.parts)).resolve()
            if not destination.is_relative_to(resolved_target):
                raise RuntimeError("Archive entry resolves outside the extraction directory")
            if info.is_dir():
                destination.mkdir(parents=True, exist_ok=True)
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as source, destination.open("wb") as output:
                output.write(source.read())


def _source_records(database, root: Path) -> list[dict]:
    records = list(database["sources"].find({}))
    if records:
        return records
    sources = []
    combined_path = root / "knowledge_items.json"
    if combined_path.exists():
        sources = [
            item for item in json.loads(combined_path.read_text(encoding="utf-8"))
            if item.get("target_collection") == "sources"
        ]
    return sources


def validate_dataset(database, root: Path) -> dict:
    manifest_path = root / "export_manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.exists()
        else {}
    )
    for collection in COLLECTIONS:
        mongo_count = database[collection].count_documents({})
        filename = IngestionService.COLLECTION_FILES[collection]
        if mongo_count == 0 and filename and not (root / filename).exists():
            raise RuntimeError(f"No MongoDB records or ZIP fallback for {collection}")
    sources = _source_records(database, root)
    source_files = list((root / "sources").glob("*.txt"))
    missing_sources = [
        record.get("source_id") or record.get("id") or str(record.get("_id", ""))
        for record in sources
        if not any(
            (record.get("source_id") or record.get("id") or str(record.get("_id", "")))
            in path.stem
            for path in source_files
        )
    ]
    return {
        "status": "valid" if not missing_sources else "valid_with_missing_source_text",
        "database": settings.mongodb_database,
        "collection_counts": {
            name: database[name].count_documents({}) for name in COLLECTIONS
        },
        "manifest_exported_at": manifest.get("exported_at"),
        "source_text_files": len(source_files),
        "source_records_without_text_fallback": missing_sources,
    }


async def ingest(database, repository: MongoRepository, root: Path, rebuild: bool) -> dict:
    validation = validate_dataset(database, root)
    if rebuild:
        print("Recreating Qdrant collection after explicit rebuild confirmation.")

    version = str(validation.get("manifest_exported_at") or "mongo-current")
    run_id = repository.start_ingestion_run(version, settings.ollama_embedding_model)
    store = None
    embedding = None
    empty_report = {
        "records_processed": 0,
        "chunks_created": 0,
        "embeddings_generated": 0,
        "failed_documents": [],
    }
    try:
        store = KnowledgeStore(
            settings.qdrant_path,
            settings.qdrant_collection,
            settings.embedding_dimension,
        )
        if rebuild:
            store.recreate_collection()
        embedding = EmbeddingClient(
            settings.ollama_base_url,
            settings.ollama_embedding_model,
            settings.embedding_timeout,
        )
        service = IngestionService(embedding, store, root, database)
        report = await service.run()
        status = "completed" if not report["failed_documents"] else "completed_with_failures"
        repository.finish_ingestion_run(run_id, report, status)
        return {"run_id": run_id, **report}
    except Exception as exc:
        repository.finish_ingestion_run(
            run_id,
            {**empty_report, "error_type": type(exc).__name__},
            "failed",
        )
        raise
    finally:
        if embedding is not None:
            await embedding.close()
        if store is not None:
            store.close()


def main():
    parser = argparse.ArgumentParser(description="Manage TICT knowledge ingestion")
    parser.add_argument(
        "command",
        nargs="?",
        choices=("validate", "ingest", "status", "sync-metadata", "rebuild"),
        default="ingest",
    )
    parser.add_argument("--archive", help="Validate and extract this ZIP before processing")
    parser.add_argument("--confirm-rebuild", action="store_true")
    args = parser.parse_args()

    root = Path(settings.knowledge_base_dir)
    if args.archive:
        _extract_archive(Path(args.archive).resolve(), root)

    repository = MongoRepository(settings.mongodb_uri, settings.mongodb_database)
    try:
        if args.command == "validate":
            result = validate_dataset(repository.database, root)
        elif args.command == "status":
            qdrant = QdrantClient(path=settings.qdrant_path)
            try:
                exists = qdrant.collection_exists(settings.qdrant_collection)
                vector_store: dict[str, object] = {
                    "collection": settings.qdrant_collection,
                    "exists": exists,
                    "points": (
                        qdrant.count(
                            collection_name=settings.qdrant_collection,
                            exact=True,
                        ).count
                        if exists else 0
                    ),
                }
                if exists:
                    info = qdrant.get_collection(settings.qdrant_collection)
                    vector_store["dimension"] = getattr(
                        info.config.params.vectors, "size", None
                    )
                    vector_store["distance"] = str(
                        getattr(info.config.params.vectors, "distance", None)
                    )
            finally:
                qdrant.close()
            result = {
                "database": settings.mongodb_database,
                "collection_counts": {
                    name: repository.database[name].count_documents({})
                    for name in COLLECTIONS
                },
                "vector_store": vector_store,
                "latest_ingestion_run": repository.latest_ingestion_run(),
            }
        elif args.command == "sync-metadata":
            store = KnowledgeStore(
                settings.qdrant_path,
                settings.qdrant_collection,
                settings.embedding_dimension,
            )
            try:
                service = IngestionService(
                    None,
                    store,
                    root,
                    repository.database,
                )
                result = service.sync_existing_payload_metadata()
            finally:
                store.close()
        elif args.command == "rebuild":
            if not args.confirm_rebuild:
                parser.error("rebuild requires --confirm-rebuild")
            result = asyncio.run(ingest(repository.database, repository, root, rebuild=True))
        else:
            result = asyncio.run(ingest(repository.database, repository, root, rebuild=False))
        print(json.dumps(result, indent=2, default=str))
    finally:
        repository.close()


if __name__ == "__main__":
    main()
