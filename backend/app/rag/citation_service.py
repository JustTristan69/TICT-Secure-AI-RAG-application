import re


def validate_citations(
    text: str,
    retrieved: list[dict],
    seen_references: set[str] | None = None,
) -> str:
    # Sources remain available internally for retrieval and conversation metadata,
    # but must never appear as citations or reference markers in user-facing text.
    del retrieved, seen_references
    text = re.sub(r"\[citation:[^\]]+\]", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\[(?:REF-\d+|source reference omitted|citation omitted)\]", "", text, flags=re.IGNORECASE)
    return re.sub(r"\s+([,.!?;:])", r"\1", text)
