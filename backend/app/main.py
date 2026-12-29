import logging
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from app.config import settings
from app.database.mongo_repository import MongoRepository
from app.ai.chat_client import ChatClient
from app.ai.embedding_client import EmbeddingClient
from app.vectorstore.manual_vector import ManualVectorizer
from app.vectorstore.knowledge_store import KnowledgeStore
from app.rag.rag_service import RagService
from app.api.conversations import configure as configure_conversations
from app.api.chat import configure as configure_chat
from app.api.health import configure as configure_health
from app.api.project_analysis import configure as configure_project_analysis
from app.analysis.reflection_coach import ReflectionCoach
from app.ingestion.chunker import CHUNKING_VERSION
from app.vectorstore.schema import VECTOR_SCHEMA_VERSION


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("tict")

repository = MongoRepository(settings.mongodb_uri, settings.mongodb_database)
if settings.embedding_mode == "manual":
    embedding = ManualVectorizer()
elif settings.embedding_mode == "ollama":
    embedding = EmbeddingClient(
        settings.ollama_base_url,
        settings.ollama_embedding_model,
        settings.embedding_timeout,
    )
else:
    raise RuntimeError("EMBEDDING_MODE must be either 'ollama' or 'manual'")
chat = ChatClient(
    settings.ollama_base_url,
    settings.ollama_chat_model,
    settings.generation_timeout,
    settings.max_output_length,
    settings.ollama_context_length,
    settings.ollama_think,
)
analysis_chat = ChatClient(
    settings.ollama_base_url,
    settings.ollama_analysis_model,
    max(settings.generation_timeout, 300),
    settings.max_output_length,
    settings.ollama_context_length,
    settings.ollama_think,
    default_model=settings.ollama_chat_model,
)
store = KnowledgeStore(
    settings.qdrant_path,
    settings.qdrant_collection,
    settings.embedding_dimension,
)
rag = RagService(
    embedding,
    chat,
    store,
    settings.retrieval_top_k,
    settings.rag_prompt_char_limit,
    settings.rag_history_char_limit,
)

app = FastAPI(title="TICT Socratic Knowledge Assistant", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:8000", "http://localhost:8000"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type"],
)


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; script-src 'self'; style-src 'self'; "
        "img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'"
    )
    return response


app.include_router(configure_conversations(repository))
reflection_coach = ReflectionCoach(chat)
app.include_router(configure_chat(
    repository,
    rag,
    settings.rate_limit_per_minute,
    settings.max_input_length,
    settings.ollama_chat_model,
    reflection_coach,
))
app.include_router(configure_health(
    embedding, chat, store, repository, settings.embedding_mode
))
app.include_router(configure_project_analysis(repository, analysis_chat))

frontend = Path(__file__).resolve().parents[2] / "frontend"
app.mount("/static", StaticFiles(directory=frontend), name="static")


@app.get("/")
async def index():
    return FileResponse(frontend / "index.html")


@app.on_event("startup")
async def startup():
    embedding_version = await embedding.model_version()
    store.assert_compatible_versions(
        embedding_version,
        VECTOR_SCHEMA_VERSION,
        CHUNKING_VERSION,
    )
    expected_vectorizer_tag = (
        settings.manual_embedding_version
        if settings.embedding_mode == "manual"
        else embedding_version
    )
    point, _ = store.client.scroll(
        collection_name=settings.qdrant_collection,
        limit=1,
        with_payload=["embedding_version"],
        with_vectors=False,
    )
    if point and (point[0].payload or {}).get("embedding_version") != expected_vectorizer_tag:
        raise RuntimeError(
            f"QDRANT_COLLECTION={settings.qdrant_collection} does not match "
            f"EMBEDDING_MODE={settings.embedding_mode}; vectorizer tags differ."
        )
    if (
        settings.embedding_mode == "manual"
        and embedding_version != settings.manual_embedding_version
    ):
        raise RuntimeError(
            "Selected vectorizer and Qdrant collection do not use the same vector space"
        )
    logger.info("TICT backend started")
    logger.info("Qdrant collection: %s", settings.qdrant_collection)


@app.on_event("shutdown")
async def shutdown():
    await embedding.close()
    store.close()
    repository.close()
