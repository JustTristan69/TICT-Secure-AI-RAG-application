import logging
import json
import time
from collections import defaultdict
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from app.config import settings
from app.database.mongo_repository import MongoRepository
from app.security import bind_correlation_id, log_security_event, require_scope
from app.security.guardrails import GuardrailPipeline
from app.analysis.reflection_coach import ReflectionCoach
from app.rag.rag_service import RagService

logger = logging.getLogger("tict.chat")


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


class ChatRequest(BaseModel):
    conversation_id: str = Field(min_length=1, max_length=100)
    message: str = Field(min_length=1, max_length=4000)
    reply_to_message_id: str | None = Field(default=None, max_length=100)


def configure(repository: MongoRepository, rag: RagService,
              rate_limit: int, max_input_length: int, chat_model: str,
              reflection_coach: ReflectionCoach | None = None) -> APIRouter:
    router = APIRouter(prefix="/api", tags=["chat"])
    buckets = defaultdict(list)
    guardrails = GuardrailPipeline(reject_on_injection=True, max_output_chars=settings.max_output_length * 4)

    @router.post("/chat/stream")
    async def chat(request: Request, body: ChatRequest, principal: dict = Depends(require_scope())):
        correlation_id = bind_correlation_id(request)
        if len(body.message) > max_input_length:
            raise HTTPException(413, "Message too long")
        now = time.monotonic()
        key = request.client.host if request.client else "unknown"
        window = max(1, settings.rate_limit_window_seconds)
        buckets[key] = [stamp for stamp in buckets[key] if now - stamp < window]
        if len(buckets[key]) >= rate_limit:
            log_security_event("rate_limited", correlation_id=correlation_id, subject=principal["subject"], path=request.url.path)
            raise HTTPException(429, "Rate limit exceeded")
        buckets[key].append(now)

        safe_message, guard_report = guardrails.check_input(body.message)
        if guard_report.input_rejected:
            log_security_event("prompt_injection_blocked", correlation_id=correlation_id, subject=principal["subject"], kinds=guard_report.injection_kinds)
            raise HTTPException(400, "Message contains a disallowed instruction pattern")

        owner_id = principal["scope"]
        conversation = repository.get_conversation(body.conversation_id, owner_id=owner_id)
        if not conversation:
            raise HTTPException(404, "Conversation not found")
        history = repository.get_messages(body.conversation_id, owner_id=owner_id)
        if not safe_message.strip():
            raise HTTPException(422, "Message is required")
        user_message = repository.add_message(
            body.conversation_id,
            "user",
            safe_message,
            reply_to_message_id=body.reply_to_message_id,
            message_type="user_input",
            owner_id=owner_id,
        )
        if len(history) == 0:
            title = safe_message.strip()[:60]
            repository.update_title(body.conversation_id, title, owner_id=owner_id)
        reflection_state = conversation.get("reflection_state")
        if reflection_state and reflection_coach is None:
            raise HTTPException(503, "Project reflection is temporarily unavailable")
        repository.update_conversation_state(body.conversation_id, "reflecting", owner_id=owner_id)

        async def event_stream():
            full_response: list[str] = []
            sources: list[dict] = []
            updated_reflection_state = reflection_state
            try:
                if reflection_state and reflection_coach:
                    yield _sse({"progress": {"stage": "reviewing", "message": "Reading your answer and checking it against open TICT questions"}})
                    response_text, updated_reflection_state = await reflection_coach.respond(
                        reflection_state, history, safe_message
                    )
                    response_text, filtered = guardrails.filter_output(response_text)
                    full_response.append(response_text)
                    repository.update_reflection_state(
                        body.conversation_id, updated_reflection_state, owner_id=owner_id
                    )
                    yield _sse({"token": response_text})
                else:
                    yield _sse({"progress": {"stage": "searching", "message": "Finding relevant TICT guidance for your question"}})
                    async for chunk, chunk_sources in rag.answer(safe_message, history):
                        sources = chunk_sources
                        filtered_chunk, _chunk_filter = guardrails.filter_output(chunk)
                        full_response.append(filtered_chunk)
                        yield _sse({"token": filtered_chunk})
                full_response_text, final_filter = guardrails.filter_output("".join(full_response))
                full_response = [full_response_text]
                repository.add_message(
                    body.conversation_id,
                    "assistant",
                    "".join(full_response),
                    sources,
                    reply_to_message_id=user_message["id"],
                    turn_id=user_message["turn_id"],
                    message_type="guiding_response",
                    model_metadata={"provider": "ollama", "model": chat_model},
                    owner_id=owner_id,
                )
                if reflection_state:
                    updated_reflection_state["last_reflection_turn"] = {
                        "student_answer": safe_message,
                        "assistant_question": "".join(full_response),
                    }
                    repository.update_reflection_state(
                        body.conversation_id, updated_reflection_state, owner_id=owner_id
                    )
                else:
                    repository.update_conversation_state(
                        body.conversation_id, "awaiting_user_reflection", sources, owner_id=owner_id
                    )
                yield _sse({"done": True, "sources": sources})
            except Exception as exc:
                logger.error(
                    "Assistant generation failed (%s): %s",
                    type(exc).__name__,
                    exc,
                    exc_info=True,
                )
                response_text = "".join(full_response)
                message_type = "generation_error" if not response_text else "partial_response_error"
                if not response_text:
                    response_text = (
                        "I could not complete that response. Your message has been saved; "
                        "please try again."
                    )
                repository.add_message(
                    body.conversation_id,
                    "assistant",
                    response_text,
                    reply_to_message_id=user_message["id"],
                    turn_id=user_message["turn_id"],
                    message_type=message_type,
                    model_metadata={
                        "provider": "ollama",
                        "model": chat_model,
                        "generation_status": "failed",
                    },
                    owner_id=owner_id,
                )
                yield _sse({"error": "The assistant could not complete the response."})

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    return router
