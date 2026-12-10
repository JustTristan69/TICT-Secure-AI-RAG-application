from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from app.database.mongo_repository import MongoRepository


router = APIRouter(prefix="/api/conversations", tags=["conversations"])


class ConversationCreate(BaseModel):
    title: str = Field(default="New conversation", max_length=120)


def configure(repository: MongoRepository) -> APIRouter:
    @router.post("")
    def create(request: ConversationCreate):
        return repository.create_conversation(request.title)

    @router.get("")
    def list_all():
        return {"conversations": repository.list_conversations()}

    @router.get("/{conversation_id}")
    def get(conversation_id: str):
        conversation = repository.get_conversation(conversation_id)
        if not conversation:
            raise HTTPException(404, "Conversation not found")
        messages = repository.get_messages(conversation_id)
        return {"conversation": conversation, "messages": messages}

    @router.delete("/{conversation_id}")
    def delete(conversation_id: str):
        if not repository.delete_conversation(conversation_id):
            raise HTTPException(404, "Conversation not found")
        return {"deleted": True}

    return router
