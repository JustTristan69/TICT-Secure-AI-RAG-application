import re


def validate_citations(
    text: str,
    retrieved: list[dict],
    seen_references: set[str] | None = None,
) -> str:
    allowed = {str(item["payload"].get("title", "")) for item in retrieved}
    allowed.update(str(item["payload"].get("source_id", "")) for item in retrieved)
    allowed_references = {f"REF-{index}" for index in range(1, len(retrieved) + 1)}
    seen = seen_references if seen_references is not None else set()
    citation_pattern = re.compile(r"\[citation:([^\]]+)\]")
    reference_pattern = re.compile(r"\[(REF-\d+)\]")
    text = citation_pattern.sub(
        lambda match: match.group(0) if match.group(1) in allowed else "[citation omitted]",
        text,
    )

    def validate_reference(match: re.Match[str]) -> str:
        reference = match.group(1)
        if reference not in allowed_references:
            return "[source reference omitted]"
        if reference in seen:
            return ""
        seen.add(reference)
        return match.group(0)

    return reference_pattern.sub(validate_reference, text)
