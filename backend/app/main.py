from __future__ import annotations

import asyncio
import logging
import time
from collections import defaultdict
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.config import settings
from app.security.logging import attach_correlation_id_middleware
from app.database.mongo_repository import MongoRepository
from app.ai.chat_client import ChatClient
from app.ai.embedding_client import EmbeddingClient
from app.vectorstore.manual_vector import ManualVectorizer
from app.vectorstore.knowledge_store import KnowledgeStore
from app.rag.rag_service import RagService
from app.api.auth import configure as configure_auth
from app.api.conversations import configure as configure_conversations
from app.api.chat import configure as configure_chat
from app.api.health import configure as configure_health
from app.api.project_analysis import configure as configure_project_analysis
from app.analysis.reflection_coach import ReflectionCoach
from app.analysis.analysis_store import cleanup_stale_analyses
from app.ingestion.chunker import CHUNKING_VERSION
from app.vectorstore.schema import VECTOR_SCHEMA_VERSION


from app.logging_config import cleanup_old_logs, configure_logging
from app.security.logging import attach_correlation_id_middleware, log_security_event

# Configure daily log files (<LOG_DIR>/<YYYY-MM-DD>/app.log) + 30-day retention.
_retention = configure_logging()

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
    settings.analysis_timeout_seconds,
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

app = FastAPI(
    title="TICT Socratic Knowledge Assistant",
    version="1.0",
    debug=False,
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)

# Strict, fail-closed CSP applied to every response (including errors and static files).
_CONTENT_SECURITY_POLICY = (
    "default-src 'none'; "
    "script-src 'self'; "
    "style-src 'self'; "
    "img-src 'self' data:; "
    "font-src 'self'; "
    "connect-src 'self'; "
    "object-src 'none'; "
    "base-uri 'none'; "
    "form-action 'self'; "
    "frame-ancestors 'none'"
)
_PERMISSIONS_POLICY = (
    "accelerometer=(), camera=(), display-capture=(), geolocation=(), gyroscope=(), "
    "magnetometer=(), microphone=(), payment=(), usb=()"
)
_SECURITY_HEADERS = (
    (b"x-content-type-options", b"nosniff"),
    (b"x-frame-options", b"DENY"),
    (b"referrer-policy", b"no-referrer"),
    (b"permissions-policy", _PERMISSIONS_POLICY.encode("latin-1")),
    (b"cross-origin-opener-policy", b"same-origin"),
    (b"cross-origin-resource-policy", b"same-origin"),
    (b"content-security-policy", _CONTENT_SECURITY_POLICY.encode("latin-1")),
    (b"cache-control", b"no-store"),
    (b"server", b"tict"),
)


def _apply_security_headers(response):
    for name, value in _SECURITY_HEADERS:
        key = name.decode("latin-1")
        response.headers.setdefault(key, value.decode("latin-1"))
    return response


class _BodyTooLarge(Exception):
    pass


class SecurityHeadersMiddleware:
    """Pure ASGI middleware: adds security headers to every HTTP response, even errors."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                headers = list(message.get("headers") or [])
                present = {name.lower() for name, _ in headers}
                for name, value in _SECURITY_HEADERS:
                    if name not in present:
                        headers.append((name, value))
                message["headers"] = headers
            await send(message)

        await self.app(scope, receive, send_with_headers)


class BodySizeLimitMiddleware:
    """Reject oversized request bodies (Content-Length and streamed) for LLM06."""

    _UPLOAD_PATHS = ("/api/projects/analyse", "/api/projects/analyse-repo")

    def __init__(self, app, max_bytes: int | None = None):
        self.app = app
        self.max_bytes = settings.max_request_body_bytes if max_bytes is None else max_bytes

    def _limit_for(self, path: str) -> int:
        if any(path == upload or path.startswith(upload + "/") for upload in self._UPLOAD_PATHS):
            return max(self.max_bytes, settings.max_project_upload_bytes)
        return self.max_bytes

    @staticmethod
    async def _reject(scope, receive, send):
        response = JSONResponse({"detail": "Request body exceeds the allowed size"}, status_code=413)
        await response(scope, receive, send)

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        limit = self._limit_for(scope.get("path", ""))
        headers = {name.lower(): value for name, value in scope.get("headers", [])}
        content_length = headers.get(b"content-length")
        if content_length is not None:
            try:
                declared = int(content_length)
            except (TypeError, ValueError):
                await self._reject(scope, receive, send)
                return
            if declared < 0 or declared > limit:
                await self._reject(scope, receive, send)
                return

        received = 0

        async def limited_receive():
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b"") or b"")
                if received > limit:
                    raise _BodyTooLarge()
            return message

        try:
            await self.app(scope, limited_receive, send)
        except _BodyTooLarge:
            await self._reject(scope, receive, send)


class SimpleRateLimitMiddleware:
    """Per-IP sliding-window rate limiting on the public surface (LLM06)."""

    _UNTHROTTLED_PATHS = {"/", "/api/health"}

    def __init__(self, app):
        self.app = app
        self.buckets: dict[str, list[float]] = defaultdict(list)
        self.analysis_buckets: dict[str, list[float]] = defaultdict(list)

    @staticmethod
    def _client_key(scope) -> str:
        headers = {name.lower(): value for name, value in scope.get("headers", [])}
        if settings.trust_proxy_headers:
            forwarded = headers.get(b"x-forwarded-for", b"").decode("latin-1")
            if forwarded:
                return forwarded.split(",")[0].strip()
        client = scope.get("client")
        if client and client[0]:
            return str(client[0])
        return "unknown"

    @staticmethod
    def _allow(buckets, key: str, limit: int) -> tuple[bool, int]:
        now = time.monotonic()
        window = max(1, settings.rate_limit_window_seconds)
        entries = [stamp for stamp in buckets[key] if now - stamp < window]
        buckets[key] = entries
        if len(entries) >= limit:
            retry_after = max(1, int(window - (now - entries[0]))) if entries else window
            return False, retry_after
        entries.append(now)
        return True, 0

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        method = scope.get("method", "GET").upper()
        path = scope.get("path", "")
        if method == "OPTIONS" or path in self._UNTHROTTLED_PATHS:
            await self.app(scope, receive, send)
            return
        key = self._client_key(scope)
        allowed, retry_after = True, 0
        if path.endswith("/analyse") or path.endswith("/analyse-repo"):
            allowed, retry_after = self._allow(
                self.analysis_buckets, key, settings.rate_limit_analysis_per_minute
            )
        if allowed:
            allowed, retry_after = self._allow(
                self.buckets, key, settings.rate_limit_per_minute
            )
        if not allowed:
            response = JSONResponse(
                {"detail": "Too many requests. Please slow down and try again."},
                status_code=429,
            )
            response.headers["Retry-After"] = str(retry_after)
            await response(scope, receive, send)
            return
        await self.app(scope, receive, send)


# Middleware stack: last added runs first. CORS must be outermost so preflight and
# error responses still carry CORS headers.
app.add_middleware(BodySizeLimitMiddleware, max_bytes=settings.max_request_body_bytes)
app.add_middleware(SimpleRateLimitMiddleware)
app.add_middleware(SecurityHeadersMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=settings.cors_allow_credentials,
    allow_methods=settings.cors_methods,
    allow_headers=settings.cors_headers,
    max_age=600,
)
app.add_middleware(attach_correlation_id_middleware)


# ---------------------------------------------------------------------------
# Exception handling: never return tracebacks, stack frames or server paths.
# ---------------------------------------------------------------------------
def _safe_detail(detail) -> str:
    if not isinstance(detail, str):
        return "Request failed"
    lowered = detail.lower()
    if "traceback" in lowered or "\\" in detail or "/" in detail and detail.count("/") > 2:
        return "Request failed"
    return detail[:300]


def _error_response(status_code: int, detail: str) -> JSONResponse:
    return _apply_security_headers(JSONResponse({"detail": detail}, status_code=status_code))


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    response = _error_response(exc.status_code, _safe_detail(exc.detail))
    if exc.headers:
        for name, value in exc.headers.items():
            response.headers[name] = value
    return response


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    correlation_id = getattr(getattr(request, "state", None), "correlation_id", None)
    log_security_event(
        "unhandled_exception",
        level=logging.ERROR,
        correlation_id=correlation_id,
        method=request.method,
        path=request.url.path,
        error_type=type(exc).__name__,
    )
    logger.error(
        "Unhandled error on %s %s (%s)", request.method, request.url.path, type(exc).__name__
    )
    return _error_response(500, "Internal server error")


app.include_router(configure_conversations(repository))
app.include_router(configure_auth())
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


async def _warm_up_models() -> None:
    """Load the local models once at boot so the first analysis does not pay the load time."""
    warmed_models: set[str] = set()
    for client in (chat, analysis_chat):
        if client.default_model in warmed_models:
            continue
        warmed_models.add(client.default_model)
        warmed = await client.warm_up()
        logger.info("Model warm-up %s for %s", "succeeded" if warmed else "skipped", client.default_model)


def _schedule_warm_up() -> None:
    """Start the model warm-up in the background so the API is ready right away."""
    try:
        asyncio.create_task(_warm_up_models())
    except RuntimeError:
        logger.debug("No running loop; skipping model warm-up")


@app.on_event("startup")
async def startup():
    # Provision auth secrets on first boot so the app runs authenticated without
    # manual key entry. Existing secrets are never overwritten.
    try:
        from app.security.provision import ensure_auth_secrets

        ensure_auth_secrets()
    except Exception as exc:  # provisioning must never block startup silently
        logger.error("Auth secret provisioning failed: %s", exc)
    # Daily logs: prune dated folders older than the retention window (default 30 days),
    # and log immediately so logs/<YYYY-MM-DD>/ exists as soon as the app starts.
    try:
        removed_logs = cleanup_old_logs(_retention)
        if removed_logs:
            logger.info("Removed %d old log folder(s) beyond retention", removed_logs)
    except Exception as exc:
        logger.warning("Log retention cleanup failed: %s", exc)
    logger.info("Application logging ready: daily logs under %s/<YYYY-MM-DD>/app.log", settings.log_dir)
    removed = cleanup_stale_analyses()
    if removed:
        logger.info("Removed %d stale project analysis file(s)", removed)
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
    if settings.ollama_warm_on_startup:
        _schedule_warm_up()


@app.on_event("shutdown")
async def shutdown():
    await embedding.close()
    store.close()
    repository.close()
