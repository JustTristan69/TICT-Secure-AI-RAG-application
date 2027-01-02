"""Authentication (A07): signed, expiring tokens; fail-closed verification.

Tokens are HMAC-SHA256 signed: ``<payload_b64>.<sig_b64>`` where payload is
``{"sub": <subject>, "scope": <scope>, "exp": <unix ts>}``. The signing key comes
from ``TICT_AUTH_SECRET``. If it is not configured, all protected requests are
rejected (fail closed) rather than allowing anonymous access.

The legacy ``x-user-scope`` header is never sufficient on its own; ownership is
derived only from a verified credential.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import time
from typing import Callable

from fastapi import HTTPException, Request

from app.security.logging import log_security_event

logger = logging.getLogger("tict.security.auth")

AUTH_SECRET_ENV = "TICT_AUTH_SECRET"
LEGACY_SCOPE_HEADER = "x-user-scope"


def _auth_secret() -> bytes | None:
    # Prefer a value injected by the app settings (configured via TICT_AUTH_SECRET),
    # fall back to the environment so the module also works standalone in tests/tools.
    try:
        from app.config import settings

        secret = getattr(settings, "auth_secret", None)
        if secret:
            return secret.encode("utf-8")
    except Exception:
        pass
    secret = os.environ.get(AUTH_SECRET_ENV)
    if not secret:
        return None
    return secret.encode("utf-8")


def auth_enabled() -> bool:
    return _auth_secret() is not None or _oidc_configured()


def _oidc_configured() -> bool:
    try:
        from app.config import settings

        return bool(getattr(settings, "oidc_issuer", None) or getattr(settings, "oidc_jwt_secret", None))
    except Exception:
        return False


def _settings():
    try:
        from app.config import settings

        return settings
    except Exception:
        return None


def _jwt_material() -> tuple[dict, str | None, str | None]:
    """Return (jwks_or_None, audience, secret) for OIDC verification."""
    s = _settings()
    if s is None:
        return {}, None, None
    audience = getattr(s, "oidc_audience", None)
    secret = getattr(s, "oidc_jwt_secret", None)
    return {}, audience, secret


def _b64_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _b64_decode(text: str) -> bytes:
    padding = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(text + padding)


def _encode_token(subject: str, scope: str, expires_in: int, secret: bytes) -> str:
    payload = json.dumps(
        {"sub": subject, "scope": scope, "exp": int(time.time()) + expires_in},
        separators=(",", ":"),
    ).encode("utf-8")
    payload_b64 = _b64_encode(payload)
    sig = hmac.new(secret, payload_b64.encode("ascii"), hashlib.sha256).digest()
    return f"{payload_b64}.{_b64_encode(sig)}"


def _verify_token(token: str, secret: bytes) -> dict:
    try:
        payload_b64, sig_b64 = token.rsplit(".", 1)
        sig = _b64_decode(sig_b64)
        expected = hmac.new(secret, payload_b64.encode("ascii"), hashlib.sha256).digest()
        if not hmac.compare_digest(sig, expected):
            raise ValueError("bad signature")
        payload = json.loads(_b64_decode(payload_b64))
        if int(payload.get("exp", 0)) < int(time.time()):
            raise ValueError("expired")
        if not payload.get("sub"):
            raise ValueError("missing subject")
        return payload
    except (ValueError, json.JSONDecodeError) as exc:
        raise ValueError("invalid token") from exc


def _looks_like_jwt(token: str) -> bool:
    parts = token.split(".")
    return len(parts) == 3 and all(len(p) > 0 for p in parts)


def _verify_oidc_jwt(token: str) -> dict:
    """Verify an OIDC/ID bearer JWT (issuer, audience, exp, signature via JWKS or HS256 secret).

    Uses PyJWT. Requires PyJWT (installed). Keys are fetched from the issuer's
    /.well-known/jwks.json (cached per process) or validated with OIDC_JWT_SECRET (HS256).
    """
    import jwt
    from jwt import PyJWKClient, PyJWTError

    s = _settings()
    issuer = getattr(s, "oidc_issuer", None) if s else None
    audience, secret = _jwt_material()[1], _jwt_material()[2]

    if not issuer and not secret:
        raise ValueError("no OIDC issuer or secret configured")

    options = {"verify_exp": True, "verify_aud": bool(audience)}
    decode_kwargs: dict = {"options": options}
    if issuer:
        decode_kwargs["issuer"] = issuer
    if audience:
        decode_kwargs["audience"] = audience

    if secret:
        # HS256 shared-secret JWT (or a JWT signed with that secret).
        try:
            return jwt.decode(token, secret, algorithms=["HS256"], **decode_kwargs)
        except PyJWTError as exc:
            raise ValueError(f"invalid jwt: {exc}") from exc

    # RS256/ES256 via JWKS from the issuer.
    jwks_url = getattr(s, "jwt_jwks_url", None) or (issuer.rstrip("/") + "/.well-known/jwks.json")
    client = PyJWKClient(jwks_url, cache_keys=True)
    signing_key = client.get_signing_key_from_jwt(token)
    try:
        return jwt.decode(token, signing_key.key, algorithms=["RS256", "ES256"], **decode_kwargs)
    except PyJWTError as exc:
        raise ValueError(f"invalid jwt: {exc}") from exc


def authenticate_request(request: Request) -> dict:
    """Return the verified principal or raise 401/503. Fail-closed.

    Accepts, in priority:
      1. OIDC/ID bearer JWT (verified against the issuer JWKS or OIDC_JWT_SECRET),
      2. HMAC-signed session token (TICT_AUTH_SECRET).
    The legacy x-user-scope header is never sufficient on its own.
    """
    secret = _auth_secret()
    header = request.headers.get("authorization", "")
    token = header[7:].strip() if header.lower().startswith("bearer ") else ""
    if not token:
        token = request.cookies.get("session") or ""

    if not token:
        log_security_event("auth_missing_credentials", level=logging.WARNING)
        raise HTTPException(401, "Authentication required")

    # Path 1: OIDC JWT (if OIDC is configured or the token is clearly a JWT).
    if _looks_like_jwt(token) and (_oidc_configured() or _settings() and getattr(_settings(), "oidc_jwt_secret", None)):
        try:
            claims = _verify_oidc_jwt(token)
        except ValueError as exc:
            log_security_event("auth_invalid_jwt", level=logging.WARNING, reason=str(exc)[:200])
            raise HTTPException(401, "Invalid or expired token")
        except Exception as exc:  # network/JWKS/other verification failures fail closed
            log_security_event("auth_jwt_verification_error", level=logging.WARNING, error_type=type(exc).__name__)
            raise HTTPException(401, "Invalid or expired token")
        subject = claims.get("sub") or claims.get("client_id") or claims.get("username")
        if not subject:
            log_security_event("auth_jwt_missing_subject", level=logging.WARNING)
            raise HTTPException(401, "Token missing subject")
        scope = claims.get("scope") or claims.get("scp") or claims.get("roles") or f"user:{subject}"
        if isinstance(scope, list):
            scope = " ".join(scope)
        return {"subject": subject, "scope": scope, "claims": claims, "auth_method": "oidc"}

    # Path 2: HMAC-signed session/token.
    if secret is None:
        log_security_event("auth_not_configured", level=logging.ERROR)
        raise HTTPException(503, "Authentication is not configured")
    try:
        claims = _verify_token(token, secret)
    except ValueError:
        log_security_event("auth_invalid_token", level=logging.WARNING)
        raise HTTPException(401, "Invalid or expired credentials")

    subject = claims["sub"]
    scope = claims.get("scope") or f"user:{subject}"
    return {"subject": subject, "scope": scope, "claims": claims, "auth_method": "hmac"}


def require_scope(required: str | None = None) -> Callable[[Request], dict]:
    """FastAPI dependency: authenticate and optionally require a scope prefix."""

    def dependency(request: Request) -> dict:
        principal = authenticate_request(request)
        if required is not None:
            granted = principal["scope"].casefold()
            required_norm = required.casefold().rstrip(":")
            if not (granted == required_norm or granted.startswith(required_norm + ":")):
                log_security_event("auth_insufficient_scope", level=logging.WARNING, required_scope=required)
                raise HTTPException(403, "Insufficient scope")
        return principal

    return dependency