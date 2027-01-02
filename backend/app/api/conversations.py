import logging

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from app.database.mongo_repository import MongoRepository, mask_sensitive_fields
from app.security import authenticate_request, bind_correlation_id, log_security_event, require_scope

logger = logging.getLogger("tict.conversations")

router = APIRouter(prefix="/api/conversations", tags=["conversations"])


class ConversationCreate(BaseModel):
    title: str = Field(default="New conversation", max_length=120)


async def _owner_scope(request: Request) -> str:
    """Authenticate (fail-closed) and return the verified scope for this request."""
    principal = authenticate_request(request)
    correlation_id = bind_correlation_id(request)
    log_security_event(
        "conversation_access",
        correlation_id=correlation_id,
        subject=principal["subject"],
        method=request.method,
        path=request.url.path,
    )
    return principal["scope"]


async def resolve_owner_id(request: Request) -> str:
    """FastAPI dependency: authenticated scope (fail-closed)."""
    return await _owner_scope(request)


async def current_owner(request: Request) -> dict:
    """Full authenticated principal for handlers that need more than the scope."""
    return authenticate_request(request)


def configure(repository: MongoRepository) -> APIRouter:
    @router.post("")
    def create(request: ConversationCreate, owner_id: str = Depends(resolve_owner_id)):
        logger.info("Conversation created for scope=%s", mask_sensitive_fields(owner_id))
        return repository.create_conversation(request.title, owner_id=owner_id)

    @router.get("")
    def list_all(owner_id: str = Depends(resolve_owner_id)):
        return {"conversations": repository.list_conversations(owner_id=owner_id)}

    @router.get("/{conversation_id}")
    def get(conversation_id: str, owner_id: str = Depends(resolve_owner_id)):
        conversation = repository.get_conversation(conversation_id, owner_id=owner_id)
        if not conversation:
            raise HTTPException(404, "Conversation not found")
        messages = repository.get_messages(conversation_id, owner_id=owner_id)
        return {"conversation": conversation, "messages": messages}

    @router.delete("/{conversation_id}")
    def delete(conversation_id: str, owner_id: str = Depends(resolve_owner_id)):
        if not repository.delete_conversation(conversation_id, owner_id=owner_id):
            raise HTTPException(404, "Conversation not found")
        logger.info("Conversation deleted for scope=%s", mask_sensitive_fields(owner_id))
        return {"deleted": True}

    return router
