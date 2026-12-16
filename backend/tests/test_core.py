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
from app.analysis.project_analyzer import analyse_project, extract_project, format_analysis, _normalize_checklist
from app.analysis.tict_checklist import TICT_CHECKLIST, QUESTION_LOOKUP
from app.analysis.analysis_store import save_analysis
from app.analysis.reflection_coach import ReflectionCoach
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
    assert "citation:" not in text
    assert "invented" not in text
    assert "[REF-" not in text


def test_citation_validation_removes_repeated_references():
    retrieved = [{"payload": {"title": "OWASP", "source_id": "owasp"}}]
    seen = set()

    first = validate_citations("First [REF-1].", retrieved, seen)
    second = validate_citations("Again [REF-1] here.", retrieved, seen)

    assert first == "First."
    assert "[REF-1]" not in second





def test_chat_client_uses_selected_model_without_changing_stream_model():
    requests = []

    def handle(request):
        requests.append(request)
        if json.loads(request.content).get("stream") is not True:
            return httpx.Response(200, json={"message": {"role": "assistant", "content": "Hello"}})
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
            client = ChatClient(
                "http://localhost:11434", "granite4.2:8b", 300, 800,
                default_model="granite4.2:3b",
            )
            generated = await client.generate("system", "analysis", model="granite4.2:8b")
            streamed = [
                chunk async for chunk in client.generate_stream([{"role": "user", "content": "Hello"}])
            ]
            return generated, streamed
    generated, streamed = asyncio.run(collect())
    assert generated == "Hello"
    assert streamed == ["Hello", "!"]
    assert json.loads(requests[0].content)["model"] == "granite4.2:8b"
    assert json.loads(requests[1].content)["model"] == "granite4.2:3b"
    assert requests[0].url.path == "/api/chat"
    payload = json.loads(requests[1].content)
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
    assert "[REF-" not in answer
    assert "source reference" not in answer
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
    assert answer.splitlines()[0] == "1. LLM01:2026 Risk 1"
    assert answer.splitlines()[-1] == "10. LLM10:2026 Risk 10"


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
    assert result[0][0] == "Answer."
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
    assert "[REF-" not in answer


def test_project_analysis_ranks_and_asks_question_when_output_truncated():
    class FakeChat:
        model = "granite4.2:3b"

        async def generate(self, system, prompt, max_output_length=None, model=None):
            assert max_output_length == 1024
            assert model == "granite4.2:3b"
            assert "14-topic, 69-question Technology Impact Cycle Tool" in prompt
            assert '"humanity"' in prompt and '"future"' in prompt
            assert '"checklist"' in prompt
            assert "MUST name one concrete project-specific component" not in prompt
            assert "The server creates a grounded Socratic question" not in prompt
            assert "MUST name one concrete project-specific component" not in prompt
            assert "keep reasoning and evidence short" not in prompt
            return json.dumps({
                "checklist": [
                    {
                        "topic_id": "privacy", "score": 5, "confidence": 4,
                        "reasoning": "Data retention is not described.",
                        "answered_ids": ["privacy.01"],
                        "evidence": {"privacy.01": "The system stores account data."},
                    },
                    {
                        "topic_id": "future", "score": 1, "confidence": 5,
                        "reasoning": "Future scenarios are not described.",
                        "answered_ids": [], "evidence": {},
                    },
                ],
                "priority_order": ["future", "humanity"],
                "top_priority": "future",
                "priority_reasoning": "Model-supplied ranking should not control the result.",
                "first_question": "Does the technology register personal data?",
            })

    result = asyncio.run(analyse_project(FakeChat(), [("project.txt", "class StudentProfileExporter: pass\nApplication")]))
    assert result["top_priority"] == "privacy"
    assert result["priority_order"][0] == "privacy"
    assert result["priority_reasoning"].startswith("Privacy ranks highest from checklist coverage and risk")
    assert "risk score 5/5" in result["priority_reasoning"]
    assert "checklist gap score 4.17" in result["priority_reasoning"]
    privacy = next(topic for topic in result["tict_checklist"] if topic["topic_id"] == "privacy")
    assert privacy["score"] == 5
    assert privacy["questions"][0]["answered"] is True
    assert privacy["answered_count"] == 1
    assert privacy["coverage_gap"] == round(5 / 6, 4)
    assert privacy["checklist_gap_score"] == round(5 * 5 / 6, 4)
    question = result["first_question"]
    sentences = [part for part in question.split(". ") if part]
    assert "StudentProfileExporter" in question
    assert "privacy" in question.lower()
    assert "evidence would help you reason" in question
    assert question.endswith("?")
    assert len(question.split()) < 45
    assert len(sentences) == 1
    assert question.startswith("How ")
    assert "your implementation" in question
    assert format_analysis(result) == question
    assert question.startswith(("How ", "In what way ", "What assumptions "))
    assert "your implementation" in question
    assert "what if" not in question.lower()
    assert len(question.split()) < 45


def test_tict_checklist_has_canonical_14_topics_and_69_questions():
    assert len(TICT_CHECKLIST) == 14
    assert sum(len(topic.questions) for topic in TICT_CHECKLIST) == 69
    assert len(QUESTION_LOOKUP) == 69


def test_tict_checklist_priority_uses_risk_and_unanswered_fraction():
    from app.analysis.project_analyzer import _normalize_priority_order

    checklist = _normalize_checklist([
        {"topic_id": "privacy", "score": 5, "answered_ids": [f"privacy.{i:02d}" for i in range(1, 6)]},
        {"topic_id": "future", "score": 4, "answered_ids": []},
    ])
    order = _normalize_priority_order(checklist)

    assert order[0] == "future"
    future = next(topic for topic in checklist if topic["topic_id"] == "future")
    assert future["answered_count"] == 0
    assert future["coverage_gap"] == 1.0
    assert future["checklist_gap_score"] == 4.0


def test_tict_checklist_normalizes_only_recognized_question_ids():
    checklist = _normalize_checklist([{
        "topic_id": "privacy",
        "score": 5,
        "confidence": 4,
        "reasoning": "Retention is not addressed.",
        "answered_ids": ["privacy.01"],
        "evidence": {"privacy.01": "User data is stored."},
        "questions": [{"id": "invented.99", "answered": True, "evidence": "fabricated"}],
    }])
    privacy = next(topic for topic in checklist if topic["topic_id"] == "privacy")
    assert privacy["score"] == 5
    assert privacy["confidence"] == 4
    assert privacy["answered_count"] == 1
    assert privacy["questions"][0]["answered"] is True
    assert all(question["id"] != "invented.99" for question in privacy["questions"])


def test_project_analysis_saved_as_structured_json(tmp_path):
    result = {
        "assessments": [{
            "aspect": "security", "status": "risk", "severity": 5,
            "likelihood": 4, "reach": 3, "confidence": 2,
            "reasoning": "Potential unauthorized access.",
            "mitigation": "Review access controls.",
        }],
        "first_question": "Who could be affected if access controls fail?",
    }
    path = save_analysis(result, conversation_id="conv-123", filenames=["C:\\private\\project.zip"], limited=True, directory=tmp_path)
    stored = json.loads(path.read_text(encoding="utf-8"))
    assert stored["uploaded_filenames"] == ["project.zip"]
    assert stored["top_priority"]["priority_score"] == 60
    assert stored["assessments"][0]["rank"] == 1


def test_project_analysis_recovers_truncated_ai_json_and_persists_scores(tmp_path):
    from app.analysis.project_analyzer import _parse_analysis_response

    raw = '{"assessments":[{"aspect":"security","status":"risk","severity":5,"likelihood":4,"reach":3,"confidence":3,"reasoning":"Weak token validation","mitigation":"Strengthen validation"'
    parsed = _parse_analysis_response(raw)
    assert len(parsed["assessments"]) == 1
    assert parsed["assessments"][0]["aspect"] == "security"

    result = {
        "assessments": [{
            "aspect": "security", "status": "risk", "severity": 5,
            "likelihood": 4, "reach": 3, "confidence": 3,
            "reasoning": "Weak token validation", "mitigation": "Strengthen validation",
        }],
        "first_question": "Who could be affected if validation fails?",
    }
    path = save_analysis(
        result, conversation_id="conv-123", filenames=["C:\\private\\project.zip"],
        limited=False, directory=tmp_path,
    )
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["top_priority"]["priority_score"] == 60
    assert saved["uploaded_filenames"] == ["project.zip"]


def test_project_analysis_uses_only_question_as_chat_response():
    question = "How does your implementation handle account access, and what assumptions shape its consequences for affected people?"
    assert format_analysis({"first_question": question}) == question


def test_reflection_coach_stays_on_priority_for_incomplete_answers():
    class Chat:
        async def generate(self, system, prompt, max_output_length=None):
            return json.dumps({
                "addressed": False,
                "next_question": "How does your implementation handle consent, and whose perspective could still be missing?",
                "checklist_updates": [],
            })

    state = {
        "active_priority_index": 0,
        "completed_priority_indexes": [],
        "priority_order": ["privacy", "security"],
        "priority_assessments": [{"aspect": "privacy", "reasoning": "Consent and retention", "mitigation": "Check user expectations"}],
        "tict_checklist": [{"topic_id": "privacy", "question_count": 2, "answered_count": 0, "questions": [
            {"id": "privacy.01", "question": "Does the technology register personal data?", "answered": False, "evidence": ""},
            {"id": "privacy.02", "question": "Does the technology invade privacy?", "answered": False, "evidence": ""},
        ]}],
        "turns_on_current_priority": 0,
    }
    question, updated = asyncio.run(ReflectionCoach(Chat()).respond(state, [], "We added a checkbox."))

    assert "consent" in question.lower()
    assert updated["active_priority_index"] == 0
    assert updated["completed_priority_indexes"] == []
    assert updated["last_completion_check"]["addressed"] is False
    assert updated["tict_checklist"][0]["answered_count"] == 0


def test_reflection_coach_advances_only_when_ai_marks_priority_addressed():
    from app.analysis.tict_checklist import checked_template
    checklist = checked_template()
    privacy = next(topic for topic in checklist if topic["topic_id"] == "privacy")
    privacy["questions"] = privacy["questions"][:1]
    privacy["question_count"] = 1

    class Chat:
        default_model = "granite4.2:3b"
        model = "granite4.2:3b"

        async def generate(self, system, prompt, max_output_length=None, model=None):
            assert model == "granite4.2:3b"
            assert "Do not mark every checklist question answered just because the student gives a thoughtful generic reflection" in prompt
            return json.dumps({
                "addressed": True,
                "next_question": "How does your implementation handle privacy, and what evidence matters?",
                "checklist_updates": [{"topic_id": "privacy", "question_id": privacy["questions"][0]["id"], "answered": True, "evidence": "Consent is recorded and users can revoke it."}],
            })

    state = {
        "active_priority_index": 0,
        "completed_priority_indexes": [],
        "priority_order": ["privacy", "security"],
        "priority_assessments": [
            {"aspect": "privacy", "reasoning": "Consent and retention", "mitigation": "Check user expectations"},
            {"aspect": "security", "reasoning": "Token validation", "mitigation": "Test authentication"},
        ],
        "tict_checklist": checklist,
        "turns_on_current_priority": 1,
    }
    question, updated = asyncio.run(ReflectionCoach(Chat()).respond(
        state, [], "Users decide what to share, we delete data after use, and users can report misuse."
    ))

    assert updated["active_priority_index"] == 1
    assert updated["completed_priority_indexes"] == [0]
    assert "security" in question.lower()
    assert updated["tict_checklist"][1]["questions"][0]["question"] in question or "security" in question.lower()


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
