import logging
import re

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from app.database.mongo_repository import MongoRepository, mask_sensitive_fields

logger = logging.getLogger("tict.conversations")

router = APIRouter(prefix="/api/conversations", tags=["conversations"])

_SESSION_TOKEN_RE = re.compile(r"^[A-Za-z0-9._~-]{8,200}$")
_ALLOWED_SCOPES_HEADER = "x-user-scope"


class ConversationCreate(BaseModel):
    title: str = Field(default="New conversation", max_length=120)


def _resolve_owner_id(request: Request) -> str:
    """Derive the verified request scope used to isolate conversation access.

    Priority: an explicit, well-formed authenticated user/session identifier supplied by a
    trusted upstream header, otherwise a stable per-client scope. The value is never
    taken from an untrusted query parameter or request body.
    """
    header_value = (request.headers.get(_ALLOWED_SCOPES_HEADER) or "").strip()
    if header_value and _SESSION_TOKEN_RE.fullmatch(header_value):
        return f"user:{header_value}"
    client = getattr(request, "client", None)
    host = getattr(client, "host", None) or "unknown"
    return f"client:{host}"


resolve_owner_id = _resolve_owner_id


def configure(repository: MongoRepository) -> APIRouter:
    @router.post("")
    def create(request: ConversationCreate, http_request: Request):
        owner_id = _resolve_owner_id(http_request)
        logger.info("Conversation created for scope=%s", mask_sensitive_fields(owner_id))
        return repository.create_conversation(request.title, owner_id=owner_id)

    @router.get("")
    def list_all(http_request: Request):
        owner_id = _resolve_owner_id(http_request)
        return {"conversations": repository.list_conversations(owner_id=owner_id)}

    @router.get("/{conversation_id}")
    def get(conversation_id: str, http_request: Request):
        owner_id = _resolve_owner_id(http_request)
        conversation = repository.get_conversation(conversation_id, owner_id=owner_id)
        if not conversation:
            raise HTTPException(404, "Conversation not found")
        messages = repository.get_messages(conversation_id, owner_id=owner_id)
        return {"conversation": conversation, "messages": messages}

    @router.delete("/{conversation_id}")
    def delete(conversation_id: str, http_request: Request):
        owner_id = _resolve_owner_id(http_request)
        if not repository.delete_conversation(conversation_id, owner_id=owner_id):
            raise HTTPException(404, "Conversation not found")
        logger.info("Conversation deleted for scope=%s", mask_sensitive_fields(owner_id))
        return {"deleted": True}

    return router
