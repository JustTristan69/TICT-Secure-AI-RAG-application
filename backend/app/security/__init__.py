"""Security controls: authentication, SSRF protection, structured security logging,
and AI guardrails (prompt-injection defence, output filtering, PII/secret handling).

Fail-closed by design: protected endpoints reject unauthenticated/unauthorized requests
and outbound fetches to non-public addresses.
"""

from app.security.auth import (
    AUTH_SECRET_ENV,
    LEGACY_SCOPE_HEADER,
    authenticate_request,
    auth_enabled,
    require_scope,
)
from app.security.logging import (
    CORRELATION_ID_HEADER,
    bind_correlation_id,
    log_security_event,
    redact,
)
from app.security.ssrf import (
    _is_public_ip,
    validate_outbound_url,
    validate_redirect,
)

__all__ = [
    "AUTH_SECRET_ENV",
    "LEGACY_SCOPE_HEADER",
    "CORRELATION_ID_HEADER",
    "authenticate_request",
    "auth_enabled",
    "require_scope",
    "bind_correlation_id",
    "log_security_event",
    "redact",
    "validate_outbound_url",
    "validate_redirect",
    "_is_public_ip",
]