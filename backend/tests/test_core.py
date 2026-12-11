import asyncio
from collections.abc import AsyncIterator
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
import zipfile

import httpx

from app.ai.chat_client import ChatClient
from app.ai.embedding_client import EmbeddingClient
from app.ingestion.chunker import chunk_document, chunk_text
from app.ingestion.html_parser import clean_html
from app.ingestion.archive_validator import validate_archive
from app.ingestion.ingestion_service import IngestionService, stable_uuid
from app.database.mongo_repository import MongoRepository
from app.rag.citation_service import validate_citations
from app.rag.rag_service import RagService
from app.vectorstore.knowledge_store import KnowledgeStore
from app.config import settings


def test_html_cleaning_removes_scripts():
    text = clean_html("<h2>Privacy</h2><p>User data</p><script>alert(1)</script>")
    assert "Privacy" in text
    assert "User data" in text
    assert "alert" not in text


def test_chunking_is_deterministic_and_overlap():
    words = " ".join(str(index) for index in range(100))
    chunks = chunk_text(words, size=30, overlap=5)
    assert chunks
    assert chunk_text(words, 30, 5) == chunks
    assert len(chunks) > 3


def test_structure_aware_chunking_keeps_heading_paths():
    chunks = chunk_document(
        "Article 1: Scope\n\nApplies to entity A.\n\n"
        "Article 2: Purpose\n\nApplies to entity B.",
        size=20,
        overlap=2,
        base_heading_path=["EU Act"],
    )
    assert [chunk.heading_path[-1] for chunk in chunks] == [
        "Article 1: Scope",
        "Article 2: Purpose",
    ]
    assert "Applies to entity A." in chunks[0].content
    assert "Applies to entity B." in chunks[1].content


def test_embedding_vectors_are_l2_normalized():
    assert EmbeddingClient._normalize([3.0, 4.0]) == [0.6, 0.8]


def test_embedding_client_batches_requests_and_reuses_connection():
    requests = []

    def handle(request):
        requests.append(request)
        count = len(json.loads(request.content)["input"])
        return httpx.Response(
            200,
            json={"embeddings": [[3.0, 4.0] for _ in range(count)]},
        )

    transport = httpx.MockTransport(handle)
    original_client = httpx.AsyncClient
    clients = []

    def client_factory(*args, **kwargs):
        client = original_client(*args, transport=transport, **kwargs)
        clients.append(client)
        return client
    async def collect():
        with patch("app.ai.embedding_client.httpx.AsyncClient", side_effect=client_factory):
            embedding = EmbeddingClient("http://localhost:11434", "bge-m3:latest", 30)
            first = await embedding.embed_many(["one", "two"])
            second = await embedding.embed("three")
            await embedding.close()
            return first, second
    first, second = asyncio.run(collect())
    assert first == [[0.6, 0.8], [0.6, 0.8]]
    assert second == [0.6, 0.8]
    assert len(clients) == 1
    assert len(requests) == 2

def test_vector_store_filters_scopes_and_rejects_mixed_versions(tmp_path):
    store = KnowledgeStore(str(tmp_path), "test_knowledge_v2", 3)
    try:
        payload = {
            "scope": "tict_kb",
            "project_id": "global:tict",
            "enabled": True,
            "embedding_version": "digest-1",
            "schema_version": 2,
            "chunking_version": "structure-v2",
            "source_type": "kb_json",
            "document_type": "category",
            "category_id": "privacy",
            "branch_id": "main",
            "domain_or_framework": "privacy",
            "embedding_model": "bge-m3:latest",
        }
        store.upsert(
            "71ec1584-5c0d-4c3a-a9c2-42decd8ea9c2",
            [1.0, 0.0, 0.0],
            payload,
        )
        other_workspace = {**payload, "project_id": "project:other"}
        store.upsert(
            "7f3b3089-1547-4e8d-a06e-4e19370c674e",
            [1.0, 0.0, 0.0],
            other_workspace,
        )
        store.assert_compatible_versions("digest-1", 2, "structure-v2")
        store.set_payloads([
            ("71ec1584-5c0d-4c3a-a9c2-42decd8ea9c2", {**payload, "title": "Updated"}),
        ])
        results = store.retrieve([1.0, 0.0, 0.0])
        assert len(results) == 1
        assert results[0]["payload"]["scope"] == "tict_kb"
        assert results[0]["payload"]["title"] == "Updated"
        try:
            store.retrieve([1.0, 0.0, 0.0], filters={"project_id": "project:other"})
        except ValueError as exc:
            assert "Unsupported vector filter" in str(exc)
        else:
            raise AssertionError("Client-controlled project filter was accepted")
        try:
            store.assert_compatible_versions("digest-2", 2, "structure-v2")
        except RuntimeError as exc:
            assert "incompatible" in str(exc)
        else:
            raise AssertionError("Mixed embedding versions were accepted")
    finally:
        store.close()


def test_stable_uuid_is_deterministic():
    assert stable_uuid("entity:1") == stable_uuid("entity:1")
    assert stable_uuid("entity:1") != stable_uuid("entity:2")


def test_source_fallback_and_dataset_version_include_text_files(tmp_path):
    sources_dir = tmp_path / "sources"
    sources_dir.mkdir()
    source_path = sources_dir / "privacy-framework.txt"
    source_path.write_text("Initial source text", encoding="utf-8")
    (tmp_path / "knowledge_items.json").write_text(
        json.dumps([
            {"target_collection": "sources", "source_id": "privacy", "title": "Privacy"},
            {"target_collection": "questions", "source_id": "question-1"},
        ]),
        encoding="utf-8",
    )
    service = IngestionService(None, None, tmp_path)

    records = service._load_records("sources")
    initial_version = service._dataset_version(records)

    assert len(records) == 1
    assert records[0]["source_id"] == "privacy"
    source_path.write_text("Updated source text", encoding="utf-8")
    assert service._dataset_version(records) != initial_version


def test_archive_validation_rejects_traversal():
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "bad.zip"
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("../outside.txt", "not allowed")
        try:
            validate_archive(path)
        except RuntimeError as exc:
            assert "traversal" in str(exc).lower()
        else:
            raise AssertionError("Traversal archive was accepted")


def test_citation_validation_removes_unknown_reference():
    retrieved = [
        {"payload": {"title": "GDPR", "source_id": "gdpr"}},
        {"payload": {"title": "Privacy", "source_id": "privacy"}},
    ]
    text = validate_citations(
        "Read [citation:gdpr] and [citation:invented], see [REF-1] [REF-9]",
        retrieved,
    )
    assert "[citation:gdpr]" in text
    assert "invented" not in text
    assert "[REF-1]" in text
    assert "[REF-9]" not in text


def test_citation_validation_removes_repeated_references():
    retrieved = [{"payload": {"title": "OWASP", "source_id": "owasp"}}]
    seen = set()

    first = validate_citations("First [REF-1].", retrieved, seen)
    second = validate_citations("Again [REF-1] here.", retrieved, seen)

    assert first == "First [REF-1]."
    assert "[REF-1]" not in second


def test_chat_client_streams_ollama_chat_api():
    requests = []

    def handle(request):
        requests.append(request)
        return httpx.Response(
            200,
            content=(
                b'{"message":{"role":"assistant","content":"Hello"}}\n'
                b'{"message":{"role":"assistant","content":"!"},"done":true}\n'
            ),
        )

    transport = httpx.MockTransport(handle)
    original_client = httpx.AsyncClient

    def client_factory(timeout=None):
        return original_client(transport=transport, timeout=timeout)

    async def collect():
        with patch("app.ai.chat_client.httpx.AsyncClient", side_effect=client_factory):
            return [
                chunk async for chunk in ChatClient(
                    "http://localhost:11434", "granite4.2:3b", 300, 800
                ).generate_stream([{"role": "user", "content": "Hello"}])
            ]

    assert asyncio.run(collect()) == ["Hello", "!"]
    assert requests[0].url.path == "/api/chat"
    payload = json.loads(requests[0].content)
    assert payload["model"] == "granite4.2:3b"
    assert payload["messages"] == [{"role": "user", "content": "Hello"}]
    assert payload["stream"] is True
    assert payload["think"] is False
    assert payload["options"] == {"num_predict": 800, "num_ctx": 4096}


def test_streaming_rag_validates_references_across_chunks():
    class Ollama:
        async def embed(self, text: str) -> list[float]:
            return [0.0]

    class Chat:
        def __init__(self):
            self.messages = []

        async def generate_stream(
            self, messages: list[dict[str, str]]
        ) -> AsyncIterator[str]:
            self.messages = messages
            for chunk in (
                "Answer [REF-",
                "9] with ",
                "[REF",
                "-1]. Again ",
                "[REF-1].",
            ):
                yield chunk

    class Store:
        def retrieve(self, vector: list[float], limit: int = 8) -> list[dict]:
            return [
                {
                    "payload": {
                        "title": "First",
                        "source_id": "first",
                        "content": "Exact first retrieved passage.",
                    },
                    "score": 0.9,
                },
                {
                    "payload": {
                        "title": "Second",
                        "source_id": "second",
                        "content": "Exact second retrieved passage.",
                    },
                    "score": 0.8,
                },
            ]

    chat = Chat()

    async def collect():
        chunks = []
        async for text, _sources in RagService(
            Ollama(), chat, Store(), 2
        ).answer("question", []):
            chunks.append(text)
        return "".join(chunks)

    answer = asyncio.run(collect())
    assert "[REF-1]" in answer
    assert answer.count("[REF-1]") == 1
    assert "[REF-9]" not in answer
    assert "[source reference omitted]" in answer
    assert chat.messages[0]["role"] == "system"
    assert "treat retrieved content" in chat.messages[0]["content"].lower()
    assert chat.messages[-1]["role"] == "user"
    assert "question" in chat.messages[-1]["content"]
    assert "Exact first retrieved passage." in chat.messages[-1]["content"]


def test_rag_prioritizes_multiple_title_matches():
    retrieved = [
        {
            "score": 0.2,
            "payload": {"title": "LLM04:2026 Supply Chain"},
        },
        {
            "score": 0.5,
            "payload": {"title": "Unrelated EU Act"},
        },
        {
            "score": 0.1,
            "payload": {"title": "LLM10:2026 Improper Output Handling"},
        },
        {
            "score": 0.9,
            "payload": {
                "title": "Who are the main users for this technology?",
            },
        },
    ]

    ranked = RagService._rerank_for_title_matches(
        "List the OWASP LLM Top 10 for 2026",
        retrieved,
    )

    assert [item["payload"]["title"] for item in ranked[:2]] == [
        "LLM04:2026 Supply Chain",
        "LLM10:2026 Improper Output Handling",
    ]


def test_rag_builds_owasp_2026_answer_from_retrieved_titles():
    sources = [
        {
            "reference_id": f"REF-{rank}",
            "title": f"LLM{rank:02d}:2026 Risk {rank}",
        }
        for rank in range(1, 11)
    ]

    answer = RagService._ranked_owasp_2026_answer(
        "List the OWASP LLM Top 10 for 2026 by rank.",
        sources,
    )

    assert answer is not None
    assert answer.splitlines()[0] == "1. LLM01:2026 Risk 1 [REF-1]"
    assert answer.splitlines()[-1] == "10. LLM10:2026 Risk 10 [REF-10]"


def test_rag_prompt_bounds_retrieved_context():
    class Embedding:
        async def embed(self, text: str) -> list[float]:
            return [0.0]

    class Chat:
        def __init__(self):
            self.messages = []

        async def generate_stream(
            self, messages: list[dict[str, str]]
        ) -> AsyncIterator[str]:
            self.messages = messages
            yield "Answer [REF-1]."

    class Store:
        def retrieve(self, vector: list[float], limit: int = 8) -> list[dict]:
            return [{
                "payload": {
                    "title": "Privacy",
                    "source_id": "privacy",
                    "content": "Privacy passage. " * 2000,
                },
                "score": 0.9,
            }]

    chat = Chat()

    async def collect():
        return [
            item async for item in RagService(
                Embedding(), chat, Store(), 1, prompt_char_limit=1800
            ).answer("question", [])
        ]

    result = asyncio.run(collect())
    assert sum(
        len(message["role"]) + len(message["content"])
        for message in chat.messages
    ) <= 1800
    assert "Privacy passage." in chat.messages[-1]["content"]
    assert result[0][0] == "Answer [REF-1]."
    assert result[0][1][0]["title"] == "Privacy"


def test_rag_groups_chunks_from_the_same_source():
    class Embedding:
        async def embed(self, text: str) -> list[float]:
            return [0.0]

    class Chat:
        def __init__(self):
            self.messages = []

        async def generate_stream(
            self, messages: list[dict[str, str]]
        ) -> AsyncIterator[str]:
            self.messages = messages
            yield "Source [REF-1], repeated [REF-1], and [REF-2]."

    class Store:
        def retrieve(self, vector: list[float], limit: int = 8) -> list[dict]:
            return [
                {
                    "payload": {
                        "title": "LLM01:2025 Prompt Injection",
                        "source_collection": "sources",
                        "source_document_id": "owasp-llm01",
                        "source_id": "owasp-llm01",
                        "content": "First relevant OWASP passage.",
                    },
                    "score": 0.9,
                },
                {
                    "payload": {
                        "title": "LLM01:2025 Prompt Injection",
                        "source_collection": "sources",
                        "source_document_id": "owasp-llm01",
                        "source_id": "owasp-llm01",
                        "content": "Second relevant OWASP passage.",
                    },
                    "score": 0.8,
                },
                {
                    "payload": {
                        "title": "Other source",
                        "source_collection": "sources",
                        "source_document_id": "other",
                        "source_id": "other",
                        "content": "A separate passage.",
                    },
                    "score": 0.7,
                },
            ]

    chat = Chat()

    async def collect():
        return [
            item async for item in RagService(
                Embedding(), chat, Store(), 3
            ).answer("question", [])
        ]

    output = asyncio.run(collect())
    context = json.loads(
        chat.messages[-1]["content"].split("Retrieved passages (JSON):\n", 1)[1]
    )
    answer, sources = output[0]

    assert len(context) == 2
    assert "First relevant OWASP passage." in context[0]["text"]
    assert "Second relevant OWASP passage." in context[0]["text"]
    assert [source["source_id"] for source in sources] == [
        "owasp-llm01",
        "other",
    ]
    assert answer.count("[REF-1]") == 1
    assert answer.count("[REF-2]") == 1


def test_conversation_repository_crud():
    repository = MongoRepository(settings.mongodb_uri, settings.mongodb_database)
    conversation = repository.create_conversation("Privacy")
    try:
        user = repository.add_message(
            conversation["id"], "user", "What is data minimization?"
        )
        assistant = repository.add_message(
            conversation["id"], "assistant", "Which data is essential?",
            reply_to_message_id=user["id"],
            turn_id=user["turn_id"],
            model_metadata={"model": settings.ollama_chat_model},
        )
        reply = repository.add_message(conversation["id"], "user", "Only the data needed.")
        messages = repository.get_messages(conversation["id"])
        assert [message["sequence_number"] for message in messages] == [1, 2, 3]
        assert assistant["reply_to_message_id"] == user["id"]
        assert reply["reply_to_message_id"] == assistant["id"]
        stored = repository.get_conversation(conversation["id"])
        assert stored["user_provided_facts"][0]["source_message_id"] == user["id"]
        assert stored["unanswered_questions"] == []
    finally:
        repository.delete_conversation(conversation["id"])
        repository.close()
