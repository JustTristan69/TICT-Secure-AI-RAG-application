import logging
import json
import time
from collections import defaultdict
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from app.database.mongo_repository import MongoRepository
from app.analysis.reflection_coach import ReflectionCoach
from app.rag.rag_service import RagService

logger = logging.getLogger("tict.chat")


class ChatRequest(BaseModel):
    conversation_id: str = Field(min_length=1, max_length=100)
    message: str = Field(min_length=1, max_length=4000)
    reply_to_message_id: str | None = Field(default=None, max_length=100)


def configure(repository: MongoRepository, rag: RagService,
              rate_limit: int, max_input_length: int, chat_model: str,
              reflection_coach: ReflectionCoach | None = None) -> APIRouter:
    router = APIRouter(prefix="/api", tags=["chat"])
    buckets = defaultdict(list)

    @router.post("/chat/stream")
    async def chat(request: Request, body: ChatRequest):
        if len(body.message) > max_input_length:
            raise HTTPException(413, "Message too long")
        now = time.monotonic()
        key = request.client.host if request.client else "unknown"
        buckets[key] = [stamp for stamp in buckets[key] if now - stamp < 60]
        if len(buckets[key]) >= rate_limit:
            raise HTTPException(429, "Rate limit exceeded")
        buckets[key].append(now)

        conversation = repository.get_conversation(body.conversation_id)
        if not conversation:
            raise HTTPException(404, "Conversation not found")
        history = repository.get_messages(body.conversation_id)
        if not body.message.strip():
            raise HTTPException(422, "Message is required")
        user_message = repository.add_message(
            body.conversation_id,
            "user",
            body.message,
            reply_to_message_id=body.reply_to_message_id,
            message_type="user_input",
        )
        if len(history) == 0:
            title = body.message.strip()[:60]
            repository.update_title(body.conversation_id, title)
        reflection_state = conversation.get("reflection_state")
        if not reflection_state and conversation.get("awaiting_user_reflection"):
            from app.analysis.analysis_store import DEFAULT_ANALYSIS_DIR
            candidates = sorted(DEFAULT_ANALYSIS_DIR.glob(f"*_{body.conversation_id}.json"))
            if candidates:
                try:
                    saved_analysis = json.loads(candidates[-1].read_text(encoding="utf-8"))
                    reflection_state = saved_analysis.get("reflection_state")
                    if reflection_state:
                        repository.update_reflection_state(body.conversation_id, reflection_state)
                except (OSError, ValueError):
                    reflection_state = None
        if reflection_state and reflection_coach is None:
            raise HTTPException(503, "Project reflection is temporarily unavailable")
        repository.update_conversation_state(body.conversation_id, "reflecting")

        async def event_stream():
            full_response = []
            sources = []
            try:
                if reflection_state and reflection_coach:
                    yield f"data: {json.dumps({'progress': {'stage': 'reviewing', 'message': 'Reading your answer and checking it against open TICT questions'}})}\n\n"
                    response_text, updated_reflection_state = await reflection_coach.respond(
                        reflection_state, history, body.message
                    )
                    full_response.append(response_text)
                    repository.update_reflection_state(
                        body.conversation_id, updated_reflection_state
                    )
                    yield f"data: {json.dumps({'token': response_text}, ensure_ascii=False)}\n\n"
                else:
                    yield f"data: {json.dumps({'progress': {'stage': 'searching', 'message': 'Finding relevant TICT guidance for your question'}})}\n\n"
                    async for chunk, chunk_sources in rag.answer(body.message, history):
                        sources = chunk_sources
                        full_response.append(chunk)
                        yield f"data: {json.dumps({'token': chunk}, ensure_ascii=False)}\n\n"
                repository.add_message(
                    body.conversation_id,
                    "assistant",
                    "".join(full_response),
                    sources,
                    reply_to_message_id=user_message["id"],
                    turn_id=user_message["turn_id"],
                    message_type="guiding_response",
                    model_metadata={"provider": "ollama", "model": chat_model},
                )
                if reflection_state:
                    updated_reflection_state["last_reflection_turn"] = {
                        "student_answer": body.message,
                        "assistant_question": "".join(full_response),
                    }
                    repository.update_reflection_state(
                        body.conversation_id, updated_reflection_state
                    )
                    from app.analysis.analysis_store import save_analysis
                    try:
                        save_analysis(
                            {
                                "assessments": updated_reflection_state.get("priority_assessments", []),
                                "first_question": "",
                                "reflection_state": updated_reflection_state,
                                "tict_checklist": updated_reflection_state.get("tict_checklist", []),
                                "priority_order": updated_reflection_state.get("priority_order", []),
                                "priority_reasoning": updated_reflection_state.get("priority_reasoning", ""),
                            },
                            conversation_id=body.conversation_id,
                            filenames=[],
                            limited=False,
                        )
                    except OSError:
                        logger.warning("Could not persist reflection progress for conversation %s", body.conversation_id)
                else:
                    repository.update_conversation_state(
                        body.conversation_id, "awaiting_user_reflection", sources
                    )
                yield f"data: {json.dumps({'done': True, 'sources': sources}, ensure_ascii=False)}\n\n"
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
                )
                yield f"data: {json.dumps({'error': 'The assistant could not complete the response.'})}\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    return router
