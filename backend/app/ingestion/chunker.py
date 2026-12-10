import re
from dataclasses import dataclass


CHUNKING_VERSION = "structure-v2"
_MARKDOWN_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_NUMBERED_HEADING = re.compile(
    r"^(Article|Chapter|Section|Part|Annex|Appendix)\s+"
    r"([\w.-]+)(?:\s*[:.)\-]?\s*(.*))?$",
    re.IGNORECASE,
)
_HIERARCHICAL_HEADING = re.compile(r"^(\d+(?:\.\d+)*\.?)\s+(.+)$")
_CLAUSE_HEADING = re.compile(r"^§\s*([\w.-]+)(?:\s*[:.)\-]?\s*(.*))?$")


@dataclass(frozen=True)
class TextChunk:
    content: str
    heading_path: list[str]


def _heading(line: str) -> tuple[int, str] | None:
    markdown = _MARKDOWN_HEADING.match(line)
    if markdown:
        return len(markdown.group(1)), markdown.group(2).strip()

    numbered = _NUMBERED_HEADING.match(line)
    if numbered:
        kind, number, title = numbered.groups()
        level = 1 if kind.lower() in {"chapter", "part", "annex", "appendix"} else 2
        heading = f"{kind.title()} {number}"
        if title:
            heading = f"{heading}: {title.strip()}"
        return level, heading

    hierarchical = _HIERARCHICAL_HEADING.match(line)
    if hierarchical and any(character.isalpha() for character in hierarchical.group(2)):
        number, title = hierarchical.groups()
        level = number.rstrip(".").count(".") + 1
        return level, f"{number} {title.strip()}"

    clause = _CLAUSE_HEADING.match(line)
    if clause:
        number, title = clause.groups()
        return 3, f"Section {number}" + (f": {title.strip()}" if title else "")

    if len(line) <= 120 and line.isupper() and any(character.isalpha() for character in line):
        return 2, line.title()
    return None


def _split_words(words: list[str], size: int, overlap: int) -> list[list[str]]:
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + size, len(words))
        chunks.append(words[start:end])
        if end == len(words):
            break
        start = max(end - overlap, start + 1)
    return chunks


def chunk_document(
    text: str,
    size: int = 700,
    overlap: int = 100,
    base_heading_path: list[str] | None = None,
) -> list[TextChunk]:
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("Chunk size must be positive and overlap must be smaller than size")

    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return []

    base_path = [part for part in (base_heading_path or []) if part]
    heading_stack: list[tuple[int, str]] = []
    sections: list[tuple[list[str], list[list[str]]]] = []
    paragraph: list[str] = []

    def flush_paragraph() -> None:
        if paragraph:
            words = " ".join(paragraph).split()
            if words:
                path = base_path + [heading for _, heading in heading_stack]
                if sections and sections[-1][0] == path:
                    sections[-1][1].append(words)
                else:
                    sections.append((path, [words]))
            paragraph.clear()

    for raw_line in text.split("\n"):
        line = raw_line.strip()
        if not line:
            flush_paragraph()
            continue
        heading = _heading(line)
        if heading:
            flush_paragraph()
            level, title = heading
            if not (not heading_stack and base_path and title.casefold() == base_path[-1].casefold()):
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, title))
            continue
        paragraph.append(line)
    flush_paragraph()

    chunks: list[TextChunk] = []
    for path, paragraphs in sections:
        current: list[str] = []

        def flush_chunk() -> list[str]:
            if current:
                chunks.append(TextChunk(" ".join(current), path))
                tail = current[-overlap:] if overlap else []
                current.clear()
                return tail
            return []

        for words in paragraphs:
            if len(words) > size:
                flush_chunk()
                chunks.extend(
                    TextChunk(" ".join(part), path)
                    for part in _split_words(words, size, overlap)
                )
                continue
            if current and len(current) + len(words) > size:
                tail = flush_chunk()
                if len(tail) + len(words) <= size:
                    current.extend(tail)
            current.extend(words)
        flush_chunk()

    return chunks


def chunk_text(text: str, size: int = 700, overlap: int = 100) -> list[str]:
    return [chunk.content for chunk in chunk_document(text, size, overlap)]
