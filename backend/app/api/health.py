from fastapi import APIRouter
from app.ai.chat_client import ChatClient
from app.ai.embedding_client import EmbeddingClient
from app.vectorstore.knowledge_store import KnowledgeStore
from app.database.mongo_repository import MongoRepository


def configure(embedding: EmbeddingClient, chat: ChatClient, store: KnowledgeStore,
              repository: MongoRepository) -> APIRouter:
    router = APIRouter(prefix="/api", tags=["health"])

    @router.get("/health")
    async def health():
        embedding_status = await embedding.health()
        chat_status = await chat.health()
        try:
            repository.client.admin.command("ping")
            mongo = True
        except Exception:
            mongo = False
        try:
            count = store.count()
            qdrant = True
        except Exception:
            count = 0
            qdrant = False
        return {
            "backend": True,
            "ollama": embedding_status["ollama"] or chat_status["ollama"],
            "embedding_model": embedding_status["embedding_model"],
            "chat_model": chat_status["chat_model"],
            "qdrant": qdrant,
            "mongodb": mongo,
            "knowledge_chunks": count,
            "knowledge_ingested": count > 0,
        }

    return router
