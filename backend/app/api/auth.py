"""Token issuance (A07/A01): exchange a shared client credential for a short-lived
signed session token, and return the current principal.

The login endpoint is intentionally unauthenticated but requires the shared client
credential (``TICT_BROWSER_API_KEY``) and is rate-limited by the global limiter. It
issues HMAC tokens signed with TICT_AUTH_SECRET; if neither the browser key nor the
auth secret is configured, issuance is disabled (fail closed).
"""

from __future__ import annotations

import logging
import time

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from app.config import settings
from app.security.auth import (
    _auth_secret,
    _encode_token,
    authenticate_request,
    log_security_event,
    require_scope,
)

logger = logging.getLogger("tict.auth")

TOKEN_TTL_SECONDS = 8 * 60 * 60  # 8 hours


class LoginRequest(BaseModel):
    api_key: str = Field(min_length=1, max_length=512)


def configure() -> APIRouter:
    router = APIRouter(prefix="/api/auth", tags=["auth"])

    def _secret() -> bytes | None:
        return _auth_secret()

    @router.post("/login")
    async def login(request: Request, body: LoginRequest):
        correlation_id = request.headers.get("x-correlation-id")
        browser_key = (settings.browser_api_key or "").strip()
        if not browser_key:
            log_security_event("login_unavailable", level=logging.ERROR, correlation_id=correlation_id)
            raise HTTPException(503, "Token issuance is not configured")
        secret = _secret()
        if secret is None:
            log_security_event("login_unavailable", level=logging.ERROR, correlation_id=correlation_id)
            raise HTTPException(503, "Authentication is not configured")

        supplied = (body.api_key or "").strip()
        # Constant-time compare to avoid leaking the key via timing.
        import hmac

        if not hmac.compare_digest(supplied.encode("utf-8"), browser_key.encode("utf-8")):
            log_security_event("login_failed", level=logging.WARNING, correlation_id=correlation_id)
            raise HTTPException(401, "Invalid client credentials")

        subject = "browser"
        scope = "user:browser"
        token = _encode_token(subject, scope, TOKEN_TTL_SECONDS, secret)
        log_security_event("login_success", correlation_id=correlation_id, subject=subject, scope=scope)
        return {"token": token, "token_type": "Bearer", "expires_in": TOKEN_TTL_SECONDS, "scope": scope}

    @router.get("/me")
    async def me(principal: dict = Depends(require_scope())):
        return {"subject": principal["subject"], "scope": principal["scope"]}

    @router.post("/auto-login")
    async def auto_login(request: Request):
        """Mint a session token without user interaction (single-user local UI).

        Enabled by default (TICT_AUTO_LOGIN=1). Disabled (403) when set to 0 for
        multi-user/prod deployments; then use /api/auth/login or OIDC instead.
        """
        correlation_id = request.headers.get("x-correlation-id")
        if not settings.auto_login:
            log_security_event("auto_login_disabled", level=logging.WARNING, correlation_id=correlation_id)
            raise HTTPException(403, "Auto-login is disabled")
        secret = _secret()
        if secret is None:
            log_security_event("auto_login_no_secret", level=logging.ERROR, correlation_id=correlation_id)
            raise HTTPException(503, "Authentication is not configured")
        token = _encode_token("browser", "user:browser", TOKEN_TTL_SECONDS, secret)
        log_security_event("auto_login_success", correlation_id=correlation_id, subject="browser", scope="user:browser")
        return {"token": token, "token_type": "Bearer", "expires_in": TOKEN_TTL_SECONDS, "scope": "user:browser"}

    return router