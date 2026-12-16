import asyncio
import json
import logging
import httpx
from fastapi.responses import StreamingResponse
from fastapi import APIRouter, File, HTTPException, UploadFile
from app.analysis.project_analyzer import (
    MAX_PROJECT_CHARS,
    MAX_PROJECT_FILES,
    MAX_UPLOAD_BYTES,
    analyse_project,
    extract_project,
    format_analysis,
)
from app.analysis.analysis_store import save_analysis
from app.database.mongo_repository import MongoRepository
logger = logging.getLogger("tict.project_analysis")

def configure(repository: MongoRepository, chat) -> APIRouter:
    router = APIRouter(prefix="/api", tags=["project-analysis"])

    @router.post("/projects/analyse")
    async def analyse(files: list[UploadFile] = File(...)):
        if not files:
            raise HTTPException(400, "Select at least one document to analyse")

        # Read all upload contents eagerly into memory before returning the
        # StreamingResponse. FastAPI closes UploadFile files via AsyncExitStack
        # as soon as the endpoint handler returns (before the lazy stream
        # generator runs), so reading lazily inside the stream fails with
        # "I/O operation on closed file".
        filenames = [uploaded_file.filename or "project-upload" for uploaded_file in files]
        project_files = []
        limited = False
        total_bytes = 0
        try:
            for file_index, uploaded_file in enumerate(files, start=1):
                content = await uploaded_file.read(MAX_UPLOAD_BYTES + 1)
                total_bytes += len(content)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(413, "Combined uploads exceed the 30 MB limit")
                extracted, file_limited = extract_project(filenames[file_index - 1], content)
                for path, text in extracted:
                    if len(project_files) >= MAX_PROJECT_FILES:
                        limited = True
                        break
                    remaining = MAX_PROJECT_CHARS - sum(len(value) for _, value in project_files)
                    if remaining <= 0:
                        limited = True
                        break
                    project_files.append((path, text[:remaining]))
                    limited |= len(text) > remaining
                limited |= file_limited
                if len(project_files) >= MAX_PROJECT_FILES or sum(len(value) for _, value in project_files) >= MAX_PROJECT_CHARS:
                    limited = True
                    break
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        if not project_files:
            raise HTTPException(400, "No readable text was found in the uploads")

        async def progress_stream():
            try:
                yield _event({"progress": {"stage": "reading", "message": "Reading and extracting uploaded project files"}})
                yield _event({"progress": {"stage": "reading", "message": f"Read {len(files)} file(s)"}})
                yield _event({"progress": {"stage": "checklist", "message": "Comparing project evidence with TICT checklist gaps"}})
                analysis_task = asyncio.create_task(analyse_project(chat, project_files))
                analysis_started = asyncio.get_running_loop().time()
                analysis_phases = [
                    (0.0, "reasoning", "Assessing checklist coverage and project impacts"),
                    (12.0, "reasoning", "Reviewing how the project handles its highest-priority topic"),
                    (28.0, "reasoning", "Checking which checklist gaps are supported by concrete evidence"),
                    (48.0, "reasoning", "Ranking unanswered checklist questions and their impact"),
                ]
                for elapsed, phase, message in analysis_phases:
                    remaining = max(0.0, elapsed - (asyncio.get_running_loop().time() - analysis_started))
                    if remaining:
                        try:
                            await asyncio.wait_for(asyncio.shield(analysis_task), timeout=remaining)
                            break
                        except asyncio.TimeoutError:
                            if analysis_task.done():
                                break
                            yield _event({"progress": {"stage": phase, "message": message}})
                    elif not analysis_task.done():
                        yield _event({"progress": {"stage": phase, "message": message}})
                result = await analysis_task
                yield _event({"progress": {"stage": "question", "message": "Preparing a specific question that leaves the reasoning to you"}})
                conversation = repository.create_conversation("Project reflection")
                result["priority_order"] = result["reflection_state"]["priority_order"]
                try:
                    save_analysis(
                        result,
                        conversation_id=conversation["id"],
                        filenames=filenames,
                        limited=limited,
                    )
                except OSError as exc:
                    raise RuntimeError("The analysis could not be saved for later review") from exc
                response_text = format_analysis(result, limited)
                message = repository.add_message(
                    conversation["id"],
                    "assistant",
                    response_text,
                    message_type="project_analysis",
                    model_metadata={"provider": "ollama", "model": chat.model},
                )
                repository.update_reflection_state(
                    conversation["id"], result["reflection_state"]
                )
                yield _event({"progress": {"stage": "done", "message": "Your project reflection is ready"}})
                yield _event({"result": {
                    "conversation": conversation,
                    "message": message,
                    "analysis": result,
                    "limited": limited,
                }})
            except HTTPException as exc:
                yield _event({"error": exc.detail, "status": exc.status_code})
            except httpx.HTTPStatusError as exc:
                upstream_status = exc.response.status_code if exc.response is not None else "unknown"
                upstream_detail = ""
                if exc.response is not None:
                    try:
                        upstream_detail = exc.response.json().get("error", "")
                    except (ValueError, AttributeError):
                        upstream_detail = ""
                detail = f"The AI service could not complete the analysis (upstream HTTP {upstream_status})"
                if upstream_detail:
                    detail += f": {upstream_detail[:240]}"
                logger.warning("Project analysis upstream HTTP %s (%s)", upstream_status, type(exc).__name__)
                yield _event({"error": detail, "status": 502})
            except httpx.RequestError as exc:
                logger.warning("Project analysis connection failed: %s", type(exc).__name__)
                yield _event({"error": "The AI service is unavailable. Check that Ollama is running and the configured analysis model is installed.", "status": 502})
            except ValueError as exc:
                yield _event({"error": str(exc), "status": 400})
            except RuntimeError as exc:
                yield _event({"error": str(exc), "status": 502})
            except Exception as exc:
                logger.exception("Project analysis failed unexpectedly")
                yield _event({"error": "The project could not be analysed", "status": 500})

        return StreamingResponse(progress_stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    return router

def _event(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
