"""Automatic provisioning of authentication secrets (A07).

On startup, if the required auth secrets are not present in the environment/.env,
this generates strong random values and persists them to the project ``.env`` so the
application can run authenticated out of the box. Existing values are never
overwritten (idempotent). If an external OIDC issuer is configured, the HS256 OIDC
secret is not required and is left alone.

This is the "no manual key entry" path: the first boot provisions secrets, logs
where they were written, and the app continues with authentication enabled.
"""

from __future__ import annotations

import logging
import os
import secrets
from pathlib import Path

logger = logging.getLogger("tict.security.provision")

# Keys we manage automatically.
_MANAGED = ("TICT_AUTH_SECRET", "TICT_BROWSER_API_KEY", "OIDC_JWT_SECRET")


def _env_file() -> Path:
    # Settings loads <PROJECT_ROOT>/.env; mirror that path.
    try:
        from app.config import PROJECT_ROOT

        return Path(PROJECT_ROOT) / ".env"
    except Exception:
        return Path.cwd() / ".env"


def _read_env(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        values[key.strip()] = value.strip()
    return values


def _ensure_key_in_text(text: str, key: str, value: str) -> str:
    """Set key=value in the .env text, replacing an existing key or appending.

    Preserves all other lines/comments.
    """
    lines = text.splitlines(keepends=True)
    found = False
    out: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in line:
            current_key = line.split("=", 1)[0].strip()
            if current_key == key:
                out.append(f"{key}={value}\n")
                found = True
                continue
        out.append(line)
    if not found:
        if out and not out[-1].endswith("\n"):
            out[-1] += "\n"
        out.append(f"{key}={value}\n")
    return "".join(out)


def ensure_auth_secrets() -> dict[str, str]:
    """Ensure auth secrets exist, generating and persisting them if missing.

    Existing values (env or .env) are never overwritten. Idempotent.
    """
    env_path = _env_file()
    current = _read_env(env_path)
    text = env_path.read_text() if env_path.exists() else ""

    def get(key: str) -> str | None:
        return os.environ.get(key) or current.get(key)

    created: dict[str, str] = {}

    auth_secret = get("TICT_AUTH_SECRET")
    if not auth_secret:
        auth_secret = secrets.token_urlsafe(48)
        created["TICT_AUTH_SECRET"] = auth_secret

    browser_key = get("TICT_BROWSER_API_KEY")
    if not browser_key:
        browser_key = secrets.token_urlsafe(32)
        created["TICT_BROWSER_API_KEY"] = browser_key

    oidc_issuer = get("OIDC_ISSUER")
    oidc_secret = get("OIDC_JWT_SECRET")
    if not oidc_issuer and not oidc_secret:
        oidc_secret = secrets.token_urlsafe(48)
        created["OIDC_JWT_SECRET"] = oidc_secret

    if created:
        for key, value in created.items():
            os.environ[key] = value
        # Reflect newly provisioned values into the live settings object so the
        # running process (and auth._auth_secret/settings.browser_api_key) sees them.
        try:
            from app.config import settings

            mapping = {
                "TICT_AUTH_SECRET": "auth_secret",
                "TICT_BROWSER_API_KEY": "browser_api_key",
                "OIDC_JWT_SECRET": "oidc_jwt_secret",
            }
            for env_key, attr in mapping.items():
                if env_key in created:
                    setattr(settings, attr, created[env_key])
        except Exception:
            pass
        # Update in place (preserves comments/other keys).
        for key, value in created.items():
            text = _ensure_key_in_text(text, key, value)
        if not env_path.exists() or not text:
            env_path.parent.mkdir(parents=True, exist_ok=True)
        env_path.write_text(text)
        logger.warning(
            "Generated missing auth secrets and wrote them to %s: %s",
            env_path,
            ", ".join(sorted(created)),
        )

    return created