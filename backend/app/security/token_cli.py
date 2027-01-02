"""Mint an auth token for local/testing use.

Usage:
    python -m app.security.token_cli --subject alice --scope user:1 --ttl 3600

Prints a signed bearer token to stdout. In production, issue tokens through a
trusted identity provider; this helper exists so operators/clients can obtain a
token against the configured TICT_AUTH_SECRET.
"""

from __future__ import annotations

import argparse
import sys

from app.security.auth import _auth_secret, _encode_token


def main() -> int:
    parser = argparse.ArgumentParser(description="Mint a signed API token (local tooling).")
    parser.add_argument("--subject", default="local", help="subject/user identifier")
    parser.add_argument("--scope", default="user:local", help="authorization scope")
    parser.add_argument("--ttl", type=int, default=3600, help="token lifetime in seconds")
    args = parser.parse_args()

    secret = _auth_secret()
    if secret is None:
        print("error: TICT_AUTH_SECRET is not set; cannot mint a token", file=sys.stderr)
        return 2
    token = _encode_token(args.subject, args.scope, args.ttl, secret)
    print(token)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())