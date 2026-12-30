import logging
import re

logger = logging.getLogger("tict.citations")


# Markers that must never reach the user-facing response.
_REFERENCE_PATTERNS = (
    re.compile(r"\[citation:[^\]]+\]", re.IGNORECASE),
    re.compile(r"\[(?:REF-\d+|source reference omitted|citation omitted)\]", re.IGNORECASE),
    re.compile(r"\[(?:source|chunk|document)\s*[:#]\s*[^\]]+\]", re.IGNORECASE),
)

# Internal metadata tokens/keys that may be echoed by the model and must be stripped.
_INTERNAL_METADATA_PATTERNS = (
    re.compile(
        r"(?i)\b(?:source_id|source_hash|chunk_id|embedding_checksum|content_checksum|checksum|"
        r"entity_id|original_record_id|source_document_id|dataset_version|embedding_version|"
        r"schema_version|chunking_version|tenant_id|access_scope|sensitivity|project_id|scope)\s*[:=]\s*[^\s,;)]+"
    ),
    re.compile(r"(?i)\bREF-\d+\b"),
    re.compile(r"(?i)</?untrusted_context>"),
    re.compile(r"(?i)\bkb_source_doc\b|\bkb_json\b"),
)


def _grounded(citation_body: str, retrieved: list[dict]) -> bool:
    """True when the citation can be tied to a retrieved chunk (by index, id or title)."""
    body = (citation_body or "").strip().casefold()
    if not body:
        return False
    index_match = re.fullmatch(r"(?:ref-?)?(\d+)", body)
    if index_match:
        index = int(index_match.group(1))
        return 1 <= index <= len(retrieved or [])
    for item in retrieved or []:
        if not isinstance(item, dict):
            continue
        payload = item.get("payload")
        if not isinstance(payload, dict):
            continue
        for key in ("title", "source_id", "entity_id", "source_document_id", "original_record_id", "url"):
            value = payload.get(key)
            if value and str(value).strip().casefold() == body:
                return True
    return False


def validate_citations(
    text: str,
    retrieved: list[dict],
    seen_references: set[str] | None = None,
) -> str:
    # Sources remain available internally for retrieval and conversation metadata,
    # but must never appear as citations or reference markers in user-facing text.
    if not isinstance(text, str):
        return ""
    if seen_references is None:
        seen_references = set()

    def strip_reference(match: re.Match) -> str:
        body = match.group(0)[1:-1]
        identifier = body.split(":", 1)[1].strip() if ":" in body else body.strip()
        if _grounded(identifier, retrieved):
            seen_references.add(identifier.casefold())
        else:
            logger.warning("Removed ungrounded citation from model output")
        return ""

    for pattern in _REFERENCE_PATTERNS:
        text = pattern.sub(strip_reference, text)
    for pattern in _INTERNAL_METADATA_PATTERNS:
        text = pattern.sub("", text)
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()
