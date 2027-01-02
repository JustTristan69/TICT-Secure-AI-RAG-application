"""SSRF protection (A01): only HTTPS to allowlisted hosts whose resolved IPs are public.

Every redirect hop is re-validated so a public URL cannot redirect to 169.254.169.254 or
an internal address. Fail closed: any non-public target is rejected.
"""

from __future__ import annotations

import ipaddress
import logging
import socket

import httpx
from fastapi import HTTPException

from app.security.logging import log_security_event

logger = logging.getLogger("tict.security.ssrf")

_ALLOWED_SCHEMES = {"https"}
_PRIVATE_NETS = [
    ipaddress.ip_network(n)
    for n in (
        "0.0.0.0/8", "10.0.0.0/8", "100.64.0.0/10", "127.0.0.0/8", "169.254.0.0/16",
        "172.16.0.0/12", "192.0.0.0/24", "192.0.2.0/24", "192.168.0.0/16",
        "198.18.0.0/15", "198.51.100.0/24", "203.0.113.0/24", "224.0.0.0/4",
        "240.0.0.0/4", "::/128", "::1/128", "fc00::/7", "fe80::/10", "ff00::/8",
        "2001:db8::/32",
    )
]


def _is_public_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved:
        return False
    if ip.is_unspecified:
        return False
    for network in _PRIVATE_NETS:
        try:
            if ip.version == network.version and ip in network:
                return False
        except ValueError:
            continue
    return True


def validate_outbound_url(url: str, allowed_hosts: set[str] | None = None) -> str:
    """Validate an outbound URL for SSRF; returns it unchanged when allowed."""
    parsed = httpx.URL(url)
    if parsed.scheme not in _ALLOWED_SCHEMES:
        raise HTTPException(400, "Only HTTPS outbound requests are allowed")
    host = parsed.host or ""
    if allowed_hosts is not None and host.lower() not in {h.lower() for h in allowed_hosts}:
        raise HTTPException(400, f"Host '{host}' is not allowed")
    try:
        infos = socket.getaddrinfo(host, parsed.port or 443, proto=socket.IPPROTO_TCP)
    except socket.gaierror as exc:
        raise HTTPException(502, "Could not resolve outbound host") from exc
    addresses = {info[4][0] for info in infos}
    for raw in addresses:
        try:
            ip = ipaddress.ip_address(raw)
        except ValueError:
            continue
        if not _is_public_ip(ip):
            log_security_event("ssrf_blocked_ip", level=logging.WARNING, host=host, ip=str(ip))
            raise HTTPException(400, "Outbound host resolves to a non-public address")
    return url


def validate_redirect(url: str, allowed_hosts: set[str] | None = None) -> str:
    """Re-validate a redirect target (each hop must be safe)."""
    return validate_outbound_url(url, allowed_hosts=allowed_hosts)