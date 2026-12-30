from collections import Counter
import io
import json
import logging
import os
import random
import re
import stat
import zipfile
from pathlib import Path, PurePosixPath

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from app.analysis.tict_checklist import as_prompt_data, checked_template
from app.ingestion.archive_validator import (
    MAX_ARCHIVE_BYTES,
    MAX_FILES,
    MAX_UNCOMPRESSED_BYTES,
)
from app.ingestion.html_parser import clean_html

logger = logging.getLogger(__name__)

ALLOWED_ASSESSMENT_STATUSES = frozenset({"risk", "review", "no_issue_seen"})
_ALLOWED_TOPIC_IDS = frozenset(topic["id"] for topic in as_prompt_data())
_ALLOWED_QUESTION_IDS = frozenset(
    question["id"]
    for topic in as_prompt_data()
    for question in topic["questions"]
)


def _allowed_aspect_ids() -> frozenset[str]:
    return frozenset(aspect_id for aspect_id, _ in ASPECTS)

# Sensitive patterns masked before anything is logged or placed in audit events.
_LOG_SECRET_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{12,}\b"),
    re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"),
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bglpat-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{12,}"),
    re.compile(r"(?i)\b(?:api[_-]?key|secret|password|passwd|access[_-]?token|auth[_-]?token|client[_-]?secret)\s*[:=]\s*['\"]?[^\s'\"]{4,}"),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----[\s\S]*?(?:-----END (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|$)"),
    re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    re.compile(r"(?<![\d.])[0-9]{3}[.\-]?[0-9]{3}[.\-]?[0-9]{3}(?![\d.])"),
    re.compile(r"(?<![\d+])(?:\+31|0)6[-\s]?[0-9]{8}(?!\d)"),
)


def mask_sensitive_for_logging(value) -> str:
    """Mask secrets and personal data before a value is written to logs or audit trails."""
    text = value if isinstance(value, str) else str(value)
    for pattern in _LOG_SECRET_PATTERNS:
        text = pattern.sub("[redacted]", text)
    return text


class ChecklistAssessmentModel(BaseModel):
    """Strict allowlist for one checklist topic returned by the model."""

    # Allowlist: only declared fields survive validation; unknown keys are ignored.
    model_config = ConfigDict(extra="ignore")

    topic_id: str
    score: int = Field(default=3, ge=1, le=5)
    confidence: int = Field(default=1, ge=1, le=5)
    answered_ids: list[str] = Field(default_factory=list)

    @field_validator("score", "confidence", mode="before")
    @classmethod
    def _coerce_score(cls, value):
        try:
            return max(1, min(5, int(value)))
        except (TypeError, ValueError):
            return 3 if value is None else value

    @field_validator("topic_id")
    @classmethod
    def _known_topic(cls, value: str) -> str:
        if value not in _ALLOWED_TOPIC_IDS:
            raise ValueError("unknown topic_id")
        return value

    @field_validator("answered_ids", mode="before")
    @classmethod
    def _known_questions(cls, values) -> list[str]:
        if not isinstance(values, (list, tuple, set)):
            return []
        return [
            value for value in values
            if isinstance(value, str) and value in _ALLOWED_QUESTION_IDS
        ]


class AspectAssessmentModel(BaseModel):
    """Strict allowlist for one aspect assessment returned by the model."""

    model_config = ConfigDict(extra="ignore")

    aspect: str
    status: str = "review"
    severity: int = Field(default=2, ge=1, le=5)
    likelihood: int = Field(default=2, ge=1, le=5)
    reach: int = Field(default=2, ge=1, le=5)
    confidence: int = Field(default=1, ge=1, le=5)
    mitigation: str = "Gather relevant evidence and review this area."

    @field_validator("severity", "likelihood", "reach", "confidence", mode="before")
    @classmethod
    def _coerce_score(cls, value):
        try:
            return max(1, min(5, int(value)))
        except (TypeError, ValueError):
            return 2 if value is None else value

    @field_validator("aspect")
    @classmethod
    def _known_aspect(cls, value: str) -> str:
        if value not in _allowed_aspect_ids():
            raise ValueError("unknown aspect")
        return value

    @field_validator("status")
    @classmethod
    def _known_status(cls, value: str) -> str:
        if value not in ALLOWED_ASSESSMENT_STATUSES:
            raise ValueError("unknown status")
        return value

    @field_validator("mitigation", mode="before")
    @classmethod
    def _bounded_mitigation(cls, value) -> str:
        return str(value)[:500] if value is not None else ""


class AnalysisOutputModel(BaseModel):
    """Strict allowlist for the model's analysis payload."""

    model_config = ConfigDict(extra="ignore")

    checklist: list[ChecklistAssessmentModel] = Field(default_factory=list)
    assessments: list[AspectAssessmentModel] = Field(default_factory=list)
    first_question: str = Field(default="")

    @field_validator("first_question", mode="before")
    @classmethod
    def _bounded_question(cls, value) -> str:
        return str(value)[:2000] if value is not None else ""


def validate_analysis_output(payload: dict) -> AnalysisOutputModel | None:
    """Validate model output against the strict allowlist schema; None when invalid.

    Model output is never executed, written to disk or used to build URLs/paths; callers only
    consume validated primitive fields from the returned model.
    """
    if not isinstance(payload, dict):
        return None
    try:
        return AnalysisOutputModel.model_validate(payload)
    except ValidationError:
        return None

MAX_UPLOAD_BYTES = 30 * 1024 * 1024
MAX_PROJECT_CHARS = 2_000
MAX_FILE_CHARS = 2_500
MAX_PROJECT_FILES = 80
MAX_COMPRESSION_RATIO = 100

ASPECTS = (
    ("legal", "privacy, intellectual property, licensing, regulatory obligations, and jurisdiction"),
    ("security", "authentication, authorization, secrets, dependencies, attack surface, and secure defaults"),
    ("privacy", "personal data, consent, minimization, retention, transparency, and data-subject rights"),
    ("safety", "physical or psychological harm, misuse, failure consequences, and safeguards"),
    ("accessibility", "inclusive design, assistive technology, language, and accessibility standards"),
    ("sustainability", "energy, compute, materials, lifecycle, repairability, and environmental impact"),
    ("social_and_ethical", "fairness, bias, inclusion, power, affected communities, and unintended consequences"),
    ("operational_and_governance", "reliability, monitoring, accountability, human oversight, and incident response"),
)

TEXT_EXTENSIONS = {
    ".txt", ".md", ".rst", ".html", ".htm", ".csv", ".json", ".yaml", ".yml",
    ".toml", ".ini", ".cfg", ".xml", ".sql", ".py", ".js", ".jsx", ".ts", ".tsx",
    ".java", ".kt", ".go", ".rs", ".cs", ".php", ".rb", ".swift", ".c", ".h",
    ".cpp", ".sh", ".ps1", ".css", ".scss", ".vue", ".svelte", ".dockerfile",
    ".tf", ".gradle", ".properties", ".ipynb", ".log",
}
SKIP_PARTS = {
    ".git", ".venv", "venv", "node_modules", "__pycache__", ".next", "dist", "build",
    "target", "vendor", "coverage", ".idea", ".vscode", "data", "uploads",
}
BLOCKED_FILENAMES = {".env", "secrets.json", "credentials.json"}
SECRET_PATTERNS = (
    re.compile(r"(?im)^\s*(?:export\s+)?(?:password|passwd|secret|api[_-]?key|access[_-]?token|auth[_-]?token|client[_-]?secret)\s*[:=]\s*(['\"]?)[^\s'\"]+\1"),
    re.compile(r"(?i)(?:api[_-]?key|secret|password|token)\s*[:=]\s*(['\"])[^'\"]{6,}\1"),
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{12,}"),
    re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----[\s\S]*?-----END (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
)
_LIBRARY_NAMES = {
    "pymupdf", "pypdf", "python-docx", "docx", "fastapi", "httpx", "ollama",
    "qdrant", "starlette", "uvicorn", "requests", "flask", "django", "numpy",
    "pandas", "sklearn", "tensorflow", "torch", "pytest", "unittest",
    "python", "javascript", "typescript", "java", "kotlin", "golang", "rust",
    "sql", "html", "css", "json", "yaml", "toml", "docker", "langchain",
}
_STOP_WORDS = {
    "the", "and", "for", "with", "from", "that", "this", "into", "your", "are",
    "use", "using", "used", "return", "def", "class", "import", "async", "await",
    "none", "true", "false", "dict", "list", "str", "int", "path", "file", "files",
    "data", "text", "item", "items", "value", "values", "config", "error",
    "python", "javascript", "typescript", "module", "function", "method", "script",
}
_META_OPENING_RE = re.compile(
    r"^(?:one\s+(?:concrete\s+)?(?:system\s+)?component\s+is|the\s+component\b|the\s+(?:system\s+)?component\s+is|here\s+is\s+(?:a|the)\s+socratic\s+question)\b",
    re.IGNORECASE,
)
_FORBIDDEN_PHRASES_RE = re.compile(
    r"\b(?:unaddressed\s+tension|runtime\s+dependencies|libraries|the\s+gap\s+is|category\s+label|priority\s+label)\b",
    re.IGNORECASE,
)
_BOLTED_ACCOUNTABILITY_RE = re.compile(
    r"\band\s+who\s+is\s+accountable\s+for\s+verifying\b",
    re.IGNORECASE,
)

# Rotating frames for the opening question so consecutive generations differ in angle,
# not just wording. Each entry names a lens, gives a short worked example, and lists a
# free-form closing that should feel native to the context instead of a fixed phrase.
_QUESTION_ANGLES = (
    (
        "the moment it goes wrong in production",
        "lead with what the system does today and the check it skips, then follow one realistic "
        "production incident. Example: 'In your document upload step, the project accepts zipped "
        "folders without checking how large they unpack, so one crafted archive could fill the "
        "server's memory. When that happens, which part of your upload process are you least "
        "willing to defend and who carries the cost?'",
    ),
    (
        "the person on the receiving end",
        "open with who is actually affected and why, then ask what they would need to feel safe. "
        "Example: 'Your moderation loop flags harmful posts only after users report them, which "
        "leaves the first person who saw the post to absorb the harm. If that person later asks "
        "you to prove the response was timely, what would you point to - and who really owns "
        "that wait?'",
    ),
    (
        "the hidden trade-off",
        "frame the current setup as a trade-off that was never written down, then ask which side "
        "of it the builder would give up under pressure. Example: 'Your login step trades strong "
        "password checks for a fast sign-in, and nothing records who agreed to that balance. If a "
        "support request forces you to loosen it further next week, which side of that trade-off "
        "are you least willing to defend and who pays for it?'",
    ),
    (
        "the question the user would ask",
        "borrow the voice of a real user or auditor and ask it directly, without a template. "
        "Example: 'A new user uploads their first file and asks where it lives and who else can "
        "open it - your project describes the upload but never says. What would you honestly "
        "answer them, and what would you avoid saying?'",
    ),
    (
        "the missing decision record",
        "focus on the choice nobody documented, rather than a failure scenario. Example: 'Your "
        "data store keeps every session's messages forever, and no note explains who decided that "
        "was acceptable. If a reviewer asked you to sign off on that decision today, which part "
        "would you refuse to put your name on?'",
    ),
    (
        "the boundary of responsibility",
        "frame it as where your responsibility stops and someone else's begins. Example: 'Your "
        "export feature bundles user records without tracking what happens to the file after it "
        "leaves your system. Once that file is out, where does your responsibility end - and "
        "could you defend that line to the people whose data it holds?'",
    ),
)

# Concrete ways to hand the decision back to the builder without a fixed closing phrase.
# Chosen per generation and matched to the active lens so the ending follows from the context.
_DYNAMIC_CLOSERS = (
    "What would you say to the person who ends up on the losing side of that, and would you say it "
    "the same way to their face?",
    "If this happened tomorrow and you had to explain it in plain words, which part of the story "
    "would you least want to tell?",
    "Where exactly does your responsibility for this stop, and who would you expect to pick it up "
    "from there?",
    "Which side of this would you stand behind under pressure, and which side would you quietly "
    "hope nobody asks about?",
    "If a new teammate joined and read this as-is, what would you have to warn them they were "
    "taking on?",
    "When this goes wrong, who is the first person who notices, and did they ever agree to be in "
    "that position?",
)


def _pick_question_angle() -> tuple[str, str]:
    return random.choice(_QUESTION_ANGLES)


def _pick_question_closer() -> str:
    return random.choice(_DYNAMIC_CLOSERS)
_EXPLICIT_IMPLICATION_RE = re.compile(
    r"\b(?:the\s+implication\s+is|this\s+means\b|which\s+could\s+lead\s+to|as\s+a\s+result\s+of\s+this\s+the\s+implication)\b",
    re.IGNORECASE,
)
# Brands, technologies and code-like identifiers the opening question must not mention.
_CODE_LEVEL_RE = re.compile(
    r"\b(?:collections?|functions?|classes?|modules?|methods?|snake_case)\b",
    re.IGNORECASE,
)
_TECH_NAMES_RE = re.compile(
    r"\b(?:mongodb|mongo|postgres(?:ql)?|mysql|sqlite|redis|qdrant|fastapi|starlette|"
    r"uvicorn|httpx|ollama|langchain|qdrant|azure|aws|gcp|docker|kubernetes|k8s|nginx|"
    r"react|vue|next\.js|node\.js|python|javascript|typescript|java|kotlin|golang|rust|"
    r"pytest|unittest|numpy|pandas|langchain|pymupdf|pypdf|docx)\b",
    re.IGNORECASE,
)
_CODE_IDENTIFIER_RE = re.compile(
    r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b|\b[a-z]+[A-Z][A-Za-z0-9]*\b|`[^`]+`",
)
# The old fixed closing phrase must not appear verbatim; the closing should fit the context.
_FIXED_CLOSER_RE = re.compile(r"\bare\s+you\s+least\s+willing\s+to\s+defend\s+and\s+who\s+carries\s+the\s+cost\b", re.IGNORECASE)


def _normalize_typographic_punctuation(text: str) -> str:
    return (
        text.replace("\u2011", "-")
        .replace("\u2010", "-")
        .replace("\u2012", "-")
        .replace("\u2013", "-")
        .replace("\u2014", "-")
        .replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
    )


def _validate_zip_limits(archive: zipfile.ZipFile) -> list[zipfile.ZipInfo]:
    infos = archive.infolist()
    if len(infos) > MAX_FILES:
        raise ValueError("ZIP contains too many files")
    total_uncompressed = 0
    for item in infos:
        total_uncompressed += max(0, item.file_size)
        if total_uncompressed > MAX_UNCOMPRESSED_BYTES:
            raise ValueError("ZIP exceeds the uncompressed size limit")
        if item.compress_size > 0 and (item.file_size / item.compress_size) > MAX_COMPRESSION_RATIO:
            raise ValueError("ZIP contains a suspiciously high compression ratio")
    return infos


def _read_zip_member_bounded(archive: zipfile.ZipFile, item: zipfile.ZipInfo, cap: int) -> tuple[bytes, bool]:
    chunks = []
    read_total = 0
    truncated = False
    with archive.open(item) as stream:
        while read_total <= cap:
            to_read = min(65536, (cap + 1) - read_total)
            block = stream.read(to_read)
            if not block:
                break
            chunks.append(block)
            read_total += len(block)
            if read_total > cap:
                truncated = True
                break
    raw = b"".join(chunks)
    if len(raw) > cap:
        raw = raw[:cap]
        truncated = True
    return raw, truncated


def _safe_zip_texts(content: bytes) -> tuple[list[tuple[str, str]], bool]:
    if len(content) > MAX_ARCHIVE_BYTES:
        raise ValueError("ZIP upload exceeds the archive size limit")
    try:
        archive = zipfile.ZipFile(io.BytesIO(content))
    except (zipfile.BadZipFile, OSError) as exc:
        raise ValueError("The uploaded ZIP file is invalid") from exc
    with archive:
        infos = _validate_zip_limits(archive)
        candidates = []
        for item in infos:
            normalized = item.filename.replace("\\", "/")
            path = PurePosixPath(normalized)
            mode = item.external_attr >> 16
            if path.is_absolute() or ".." in path.parts or (path.parts and ":" in path.parts[0]):
                raise ValueError("ZIP contains an unsafe path")
            if stat.S_ISLNK(mode):
                raise ValueError("ZIP contains a symbolic link")
            if item.is_dir() or not path.parts or any(part.lower() in SKIP_PARTS for part in path.parts):
                continue
            if path.name.lower() in BLOCKED_FILENAMES:
                continue
            suffix = path.suffix.lower()
            if suffix not in TEXT_EXTENSIONS:
                continue
            candidates.append((item, normalized, suffix))
        candidates.sort(key=lambda pair: (_file_priority(pair[1]), pair[1]))
        results = []
        consumed = 0
        truncated = len(candidates) > MAX_PROJECT_FILES
        for item, name, _suffix in candidates[:MAX_PROJECT_FILES]:
            remaining = MAX_PROJECT_CHARS - consumed
            if remaining <= 0:
                truncated = True
                break
            cap = min(MAX_FILE_CHARS, remaining)
            raw, member_truncated = _read_zip_member_bounded(archive, item, cap)
            if member_truncated:
                truncated = True
            text = _decode_text(raw)
            if not text.strip():
                continue
            results.append((name, text))
            consumed += len(text)
            if consumed >= MAX_PROJECT_CHARS:
                truncated = True
                break
        if not results:
            raise ValueError("ZIP has no supported text or source files to analyse")
        return results, truncated


def _file_priority(path: str) -> tuple[int, str]:
    name = path.lower()
    base = Path(name).name
    if base.startswith("readme") or base in {"pyproject.toml", "package.json", "requirements.txt", "dockerfile"}:
        return (0, name)
    if any(part in name for part in ("src/", "app/", "backend/", "frontend/")):
        return (1, name)
    if any(part in name for part in ("test", "spec")):
        return (2, name)
    return (3, name)


def _decode_text(data: bytes) -> str:
    return data.decode("utf-8-sig", errors="replace").replace("\x00", "")


def _redact_text(text: str) -> tuple[str, bool]:
    redacted = False
    for pattern in SECRET_PATTERNS:
        text, count = pattern.subn("[REDACTED SECRET]", text)
        redacted |= count > 0
    return text, redacted


def _bound_and_redact(files: list[tuple[str, str]], already_limited: bool = False) -> tuple[list[tuple[str, str]], bool]:
    bounded, clipped = _collect_uploaded_files(files, already_limited)
    redacted = False
    sanitized = []
    for path, text in bounded:
        clean_text, hit = _redact_text(text)
        redacted |= hit
        sanitized.append((path, clean_text))
    return sanitized, redacted or clipped


def _extract_file_text(content: bytes, suffix: str) -> str:
    text = _decode_text(content)
    if suffix in {".html", ".htm"}:
        text = clean_html(text)
    return text


def extract_directory_texts(directory: str | Path) -> tuple[list[tuple[str, str]], bool]:
    directory = Path(directory)
    raw_files = []
    for root, dirs, files in os.walk(directory):
        dirs[:] = [d for d in dirs if d.lower() not in SKIP_PARTS and not d.startswith(".")]
        for filename in files:
            file_path = Path(root) / filename
            relative_path = file_path.relative_to(directory).as_posix()
            if filename.lower() in BLOCKED_FILENAMES:
                continue
            suffix = Path(filename).suffix.lower()
            if suffix not in TEXT_EXTENSIONS:
                continue
            try:
                content = file_path.read_bytes()
            except OSError:
                continue
            if len(content) > MAX_UPLOAD_BYTES:
                continue
            text = _extract_file_text(content, suffix)
            if text.strip():
                raw_files.append((relative_path, text))
    return _bound_and_redact(raw_files)


def _collect_uploaded_files(files: list[tuple[str, str]], limited: bool) -> tuple[list[tuple[str, str]], bool]:
    files = [(path, text[:MAX_FILE_CHARS]) for path, text in files if text.strip()]
    if not files:
        raise ValueError("No readable text was found")
    clipped = limited
    bounded = []
    used = 0
    for path, text in files:
        remaining = MAX_PROJECT_CHARS - used
        if remaining <= 0:
            clipped = True
            break
        bounded.append((path, text[:remaining]))
        clipped |= len(text) > remaining
        used += min(len(text), remaining)
    return bounded, clipped


def extract_project(filename: str, content: bytes) -> tuple[list[tuple[str, str]], bool]:
    if len(content) > MAX_UPLOAD_BYTES:
        max_mb = MAX_UPLOAD_BYTES // (1024 * 1024)
        raise ValueError(f"Upload exceeds the {max_mb} MB limit")
    name = Path(filename or "upload").name
    suffix = Path(name).suffix.lower()
    archive_limited = False
    if suffix == ".zip":
        files, archive_limited = _safe_zip_texts(content)
    elif suffix == ".pdf":
        try:
            from pypdf import PdfReader

            reader = PdfReader(io.BytesIO(content))
            if len(reader.pages) > 150:
                raise ValueError("PDF exceeds the 150-page analysis limit")
            pages = []
            total_chars = 0
            for page in reader.pages:
                extracted = page.extract_text() or ""
                if total_chars + len(extracted) > MAX_PROJECT_CHARS:
                    pages.append(extracted[: max(0, MAX_PROJECT_CHARS - total_chars)])
                    archive_limited = True
                    break
                pages.append(extracted)
                total_chars += len(extracted)
            files = [(name, "\n".join(pages))]
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError("Could not read this PDF. Check that it contains selectable text and is not encrypted.") from exc
    elif suffix == ".docx":
        try:
            with zipfile.ZipFile(io.BytesIO(content)) as package:
                _validate_zip_limits(package)
            from docx import Document

            document = Document(io.BytesIO(content))
            files = [(name, "\n".join(paragraph.text for paragraph in document.paragraphs))]
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError("Could not read this Word document") from exc
    elif suffix in TEXT_EXTENSIONS:
        text = _extract_file_text(content, suffix)
        files = [(name, text)]
    else:
        raise ValueError("Upload a ZIP, PDF, DOCX, or supported text/source document")
    return _bound_and_redact(files, archive_limited)


def _escape_data_tags(text: str) -> str:
    return re.sub(
        r"</?untrusted_project_data\b[^>]*>",
        "[tag-removed]",
        text,
        flags=re.IGNORECASE,
    )


def format_analysis(result: dict | None, limited: bool = False) -> str:
    if not isinstance(result, dict):
        return ""
    question = result.get("first_question")
    if isinstance(question, str) and question.strip():
        return question.strip()
    top_priority = result.get("top_priority") or "the active topic"
    checklist = result.get("tict_checklist") or []
    total = sum(int(t.get("question_count") or 0) for t in checklist if isinstance(t, dict))
    answered = sum(int(t.get("answered_count") or 0) for t in checklist if isinstance(t, dict))
    parts = [f"Top priority: {top_priority}."]
    if total:
        parts.append(f"{answered} of {total} checklist questions are addressed.")
    if limited:
        parts.append("Some project files were left out due to size limits.")
    return " ".join(parts)


def _analysis_prompt(files: list[tuple[str, str]], angle: tuple[str, str] | None = None) -> str:
    project = "\n".join(
        f"[FILE {idx + 1}]\n{_escape_data_tags(text)}"
        for idx, (_path, text) in enumerate(files)
    )
    compact = [{"id": item["id"], "q": [q["id"] for q in item["questions"]]} for item in as_prompt_data()]
    checklist = json.dumps(compact, ensure_ascii=False, separators=(",", ":"))
    lens, example = angle or _pick_question_angle()
    closer = _pick_question_closer()
    return (
        "TASK: Evaluate the project against the checklist topics using only concrete evidence in "
        "<untrusted_project_data>, and formulate one Socratic opening question targeting the "
        "most pressing unresolved area in this specific project.\n"
        "CONSTRAINTS:\n"
        "- Ground scores and answered_ids strictly in observed evidence; never infer from silence.\n"
        "- Omit all reasoning fields.\n"
        "- For first_question, write 2-3 sentences (max 85 words, one '?') in whatever natural shape "
        "fits THIS project - do not follow a fixed sentence template. Replace every <...> "
        "placeholder with concrete content from the project; never output '<' or '>' or keep "
        "placeholder text. Speak at the level of whole system parts the owners recognise (e.g. "
        "upload step, user data store, access rules, moderation loop, affected people), never at "
        "code level: NO product or vendor names, NO table/collection/file/function/field names, "
        "NO configuration flags or jargon identifiers.\n"
        f"  This time, frame the question through the lens of {lens}. {example}\n"
        "  Whatever shape you pick, it must: (a) say plainly what the project actually does today "
        "and the gap that leaves, (b) hint at a realistic consequence of that exact gap without "
        "announcing it (no 'the implication is', 'this means', 'which could lead to'), and "
        "(c) end with one honest question that makes the builder think about what they would stand "
        "by and who carries the cost. Do NOT reuse the same closing wording every time - let the "
        f"ending grow out of this specific gap, for example like this: {closer}\n"
        "- No meta-openings and no jargon terms ('unaddressed tension', 'libraries', 'runtime "
        "dependencies').\n"
        f"CHECKLIST_IDS:{checklist}\n"
        "OUTPUT_FORMAT (compact JSON only):\n"
        '{"checklist":[{"topic_id":"<id>","score":3,"confidence":1,"answered_ids":["<q_id>"]}],'
        '"first_question":"<reflection question>"}\n'
        "<untrusted_project_data>\n"
        f"{project}\n"
        "</untrusted_project_data>"
    )


def _strip_code_fences(response: str) -> str:
    cleaned = response.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


def _recover_partial_checklist(cleaned: str) -> dict:
    match = re.search(r'"(checklist|assessments)"\s*:\s*\[', cleaned)
    if not match:
        return {}
    list_name = match.group(1)
    decoder = json.JSONDecoder()
    cursor = match.end()
    items = []
    while cursor < len(cleaned):
        while cursor < len(cleaned) and cleaned[cursor] in " \t\r\n,":
            cursor += 1
        if cursor >= len(cleaned) or cleaned[cursor] == "]":
            break
        try:
            item, cursor = decoder.raw_decode(cleaned, cursor)
        except json.JSONDecodeError:
            remainder = cleaned[cursor:].rstrip()
            item = None
            for candidate_str in (remainder, remainder.rstrip(",")):
                for closing_count in range(1, 4):
                    try:
                        parsed = json.loads(candidate_str + ("}" * closing_count))
                        if isinstance(parsed, dict):
                            item = parsed
                            break
                    except json.JSONDecodeError:
                        continue
                if item is not None:
                    break
            if not isinstance(item, dict):
                break
            cursor = len(cleaned)
        if isinstance(item, dict):
            items.append(item)
    question_match = re.search(r'"first_question"\s*:\s*("(?:\\.|[^"\\])*")', cleaned)
    question = ""
    if question_match:
        try:
            question = json.loads(question_match.group(1))
        except json.JSONDecodeError:
            question = ""
    return {list_name: items, "first_question": question} if items else {}


def _parse_analysis_response(response: str) -> dict:
    cleaned = _strip_code_fences(response)
    try:
        payload = json.loads(cleaned)
        return payload if isinstance(payload, dict) else {}
    except (TypeError, json.JSONDecodeError):
        return _recover_partial_checklist(cleaned)


def _is_context_limit_error(exc: httpx.HTTPStatusError) -> bool:
    response = exc.response
    if response is None or response.status_code != 400:
        return False
    try:
        body = response.text.lower()
    except Exception:
        body = ""
    message = str(exc).lower()
    return any(token in f"{message} {body}" for token in ("context", "token", "num_ctx"))


def _find_topic(tict_checklist: list[dict], topic_id: str) -> dict:
    return next(
        (topic for topic in tict_checklist if topic.get("topic_id") == topic_id),
        tict_checklist[0],
    )


async def _call_chat_generate(
    chat,
    system: str,
    prompt: str,
    max_output_length: int,
    model: str | None = None,
    format: str | None = "json",
) -> str:
    kwargs = {"max_output_length": max_output_length, "format": format}
    if model is not None:
        kwargs["model"] = model
    try:
        return await chat.generate(system, prompt, **kwargs)
    except TypeError as exc:
        err = str(exc)
        for key in ("model", "max_output_length", "format"):
            if key in kwargs and key in err:
                kwargs.pop(key)
                try:
                    return await chat.generate(system, prompt, **kwargs)
                except TypeError:
                    pass
        raise


async def analyse_project(chat, files: list[tuple[str, str]]) -> dict:
    system = "Return compact valid JSON only."
    model = getattr(chat, "analysis_model", getattr(chat, "model", None))

    async def generate(project_files: list[tuple[str, str]]) -> str:
        return await _call_chat_generate(chat, system, _analysis_prompt(project_files), 960, model=model)

    try:
        response = await generate(files)
    except httpx.HTTPStatusError as exc:
        if not _is_context_limit_error(exc):
            raise
        trimmed = [(path, text) for path, text in files if text.strip()]
        response = None
        for attempt in range(2):
            trimmed = [
                (path, text[: max(1, len(text) // 2)])
                for path, text in trimmed
                if text.strip()
            ]
            if not trimmed:
                break
            logger.warning("Context limit hit during analysis; retrying trimmed input (attempt %d)", attempt + 1)
            try:
                response = await generate(trimmed)
                break
            except httpx.HTTPStatusError as retry_exc:
                if not _is_context_limit_error(retry_exc):
                    raise
        if response is None:
            raise RuntimeError(
                "The document is too large to analyse within the model context window."
            ) from exc

    payload = _parse_analysis_response(response)
    if not isinstance(payload, dict) or not payload:
        raise RuntimeError("The AI returned an unreadable analysis. Please try again.")

    validated = validate_analysis_output(payload)
    if validated is None:
        logger.warning("Rejected analysis output that failed the strict schema allowlist")
        raise RuntimeError("The AI returned an unreadable analysis. Please try again.")

    raw_assessments = [item.model_dump() for item in validated.assessments]
    tict_checklist = _normalize_checklist(
        [item.model_dump() for item in validated.checklist] or None
    )
    checklist_order = _normalize_priority_order(tict_checklist)

    aspect_ids = {aspect for aspect, _description in ASPECTS}
    if not raw_assessments:
        raw_assessments = [
            {
                "aspect": topic["topic_id"],
                "status": "review",
                "severity": topic.get("score", 2),
                "likelihood": topic.get("score", 2),
                "reach": topic.get("score", 2),
                "confidence": topic.get("confidence", 1),
                "mitigation": "Gather relevant evidence and review this area.",
            }
            for topic in tict_checklist
            if topic["topic_id"] in aspect_ids
        ]

    supplied = {item.get("aspect"): item for item in raw_assessments if isinstance(item, dict)}
    ordered_items = [item for item in raw_assessments if isinstance(item, dict)]
    assessments = []
    for aspect_index, (aspect, _description) in enumerate(ASPECTS):
        item = supplied.get(aspect)
        if item is None and aspect_index < len(ordered_items):
            candidate = ordered_items[aspect_index]
            if not candidate.get("aspect"):
                item = candidate
        if item is None:
            item = {}
        status = item.get("status") if item.get("status") in {"risk", "review", "no_issue_seen"} else "review"
        assessments.append({
            "aspect": aspect,
            "status": status,
            "severity": _bounded_score(item.get("severity"), 2),
            "likelihood": _bounded_score(item.get("likelihood"), 2),
            "reach": _bounded_score(item.get("reach"), 2),
            "confidence": _bounded_score(item.get("confidence"), 1),
            "mitigation": str(item.get("mitigation") or "Gather relevant evidence and review this area.")[:500],
        })

    top_priority = checklist_order[0]
    top_topic = _find_topic(tict_checklist, top_priority)
    assessments.sort(
        key=lambda item: (item["severity"] * item["likelihood"] * item["reach"], item["confidence"]),
        reverse=True,
    )
    unanswered = [item for item in top_topic.get("questions", []) if not item.get("answered")]

    raw_inline = str(validated.first_question or "")
    inline_question = _clean_initial_question(raw_inline)
    if inline_question:
        question = inline_question
        logger.debug("Using inline first_question from analysis payload")
    else:
        if raw_inline.strip():
            logger.info("Inline first_question rejected; reshaping via LLM")
        question = await _shape_initial_question_llm(chat, files, top_topic, unanswered)
        if not question:
            raise RuntimeError("The AI did not return a valid opening reflection question.")
        logger.debug("Using reshaped first_question from _shape_initial_question_llm")

    return {
        "assessments": assessments,
        "first_question": question,
        "tict_checklist": tict_checklist,
        "top_priority": top_priority,
        "priority_order": checklist_order,
        "reflection_state": {
            "active_priority_index": 0,
            "completed_priority_indexes": [],
            "priority_order": checklist_order,
            "turns_on_current_priority": 0,
            "last_completion_check": None,
            "priority_assessments": assessments,
            "tict_checklist": tict_checklist,
        },
    }


def _normalize_checklist(raw_checklist) -> list[dict]:
    template = checked_template()
    raw_topics = (
        {item.get("topic_id"): item for item in raw_checklist if isinstance(item, dict)}
        if isinstance(raw_checklist, list)
        else {}
    )
    for topic in template:
        raw_topic = raw_topics.get(topic["topic_id"], {})
        raw_questions = {
            item.get("id"): item
            for item in raw_topic.get("questions", [])
            if isinstance(item, dict)
        }
        if "questions" in raw_topic and isinstance(raw_topic["questions"], list):
            for question in topic["questions"]:
                question["answered"] = False
                question["evidence"] = ""
        answered_ids = set(raw_topic.get("answered_ids", [])) if isinstance(raw_topic.get("answered_ids", []), list) else set()
        evidence_by_id = raw_topic.get("evidence", {}) if isinstance(raw_topic.get("evidence", {}), dict) else {}
        topic["score"] = _bounded_score(raw_topic.get("score"), 3)
        topic["confidence"] = _bounded_score(raw_topic.get("confidence"), 1)
        for question in topic["questions"]:
            raw_question = raw_questions.get(question["id"], {})
            question["answered"] = (
                question["answered"]
                or question["id"] in answered_ids
                or bool(raw_question.get("answered", False))
            )
            question["evidence"] = str(evidence_by_id.get(question["id"]) or raw_question.get("evidence") or "")[:240]
            if not question["answered"]:
                question["evidence"] = ""
        topic["answered_count"] = sum(question["answered"] for question in topic["questions"])
        topic["question_count"] = len(topic["questions"])
    return template


def _bounded_score(value, fallback: int) -> int:
    try:
        return max(1, min(5, int(value)))
    except (TypeError, ValueError):
        return fallback


def _normalize_priority_order(checklist: list[dict]) -> list[str]:
    def checklist_gap_score(topic: dict) -> float:
        question_count = max(1, int(topic.get("question_count", 0)))
        unanswered = max(0, question_count - int(topic.get("answered_count", 0)))
        coverage_gap = unanswered / question_count
        topic["coverage_gap"] = round(coverage_gap, 4)
        topic["checklist_gap_score"] = round(topic.get("score", 3) * coverage_gap, 4)
        return topic["checklist_gap_score"]

    ranked = sorted(
        checklist,
        key=lambda topic: (
            checklist_gap_score(topic),
            topic.get("score", 3),
            -topic.get("confidence", 1),
        ),
        reverse=True,
    )
    return [topic["topic_id"] for topic in ranked]


def _clean_anchor(anchor: str) -> str | None:
    lower = anchor.casefold()
    if lower in _LIBRARY_NAMES or lower in _STOP_WORDS:
        return None
    if "." in anchor or anchor.isupper() or len(anchor) <= 2:
        return None
    return anchor


def _project_anchors(files: list[tuple[str, str]]) -> list[str]:
    anchors = []
    for path, text in files:
        anchors.append(Path(path).stem)
        anchors.extend(re.findall(r"\b[a-zA-Z_][a-zA-Z0-9_]{2,}\b", text[:1000]))
    return anchors


def _extract_text_keywords(files: list[tuple[str, str]] | None, limit: int = 12) -> list[str]:
    if not files:
        return []
    counts: Counter[str] = Counter()
    for path, text in files[:5]:
        raw_tokens = [Path(path).stem, *re.findall(r"\b[a-zA-Z][a-zA-Z0-9_-]{2,}\b", text[:2000])]
        for raw in raw_tokens:
            if raw.isupper() and len(raw) > 2:
                continue
            split_camel = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", raw)
            for part in re.split(r"[_-]+|\s+", split_camel):
                token = part.casefold().strip()
                if len(token) < 3 or token in _LIBRARY_NAMES or token in _STOP_WORDS:
                    continue
                counts[token] += 1
    return [word for word, _count in counts.most_common(limit)]


def _detect_subsystem(files: list[tuple[str, str]] | None) -> tuple[str, str]:
    keywords = _extract_text_keywords(files)
    if keywords:
        terms = [re.sub(r"[_-]+", " ", token).strip() for token in keywords[:2] if token]
        if len(terms) == 2:
            return (
                f"{terms[0]} and {terms[1]}",
                f"coordinates {terms[0]} and {terms[1]}",
            )
        if terms:
            return (
                terms[0],
                f"handles {terms[0]}",
            )

    if files:
        for anchor in _project_anchors(files):
            cleaned = _clean_anchor(anchor)
            if cleaned:
                label = re.sub(r"[_-]+", " ", cleaned).strip().lower()
                return (label, f"processes {label}")

    return ("system pipeline", "moves information through the project")


def _component_focus(topic: dict, files: list[tuple[str, str]] | None) -> str:
    subsystem_label, _action = _detect_subsystem(files)
    if subsystem_label and subsystem_label != "system pipeline":
        return subsystem_label
    topic_label = str(topic.get("topic") or topic.get("topic_id") or "").replace("_", " ").strip().lower()
    return topic_label or "system pipeline"


def _gap_phrase(topic: dict, unanswered: list[dict]) -> str:
    if unanswered:
        raw = str(unanswered[0].get("question") or "").strip().rstrip("?")
        raw = re.sub(r"\s+in your institution\b", "", raw, flags=re.IGNORECASE).strip()
        if raw:
            return raw[0].lower() + raw[1:]
    topic_id = str(topic.get("topic_id") or "").replace("_", " ").strip().lower()
    aspect_desc = dict(ASPECTS).get(topic_id, "")
    return aspect_desc or "unresolved operational trade-offs"


def _evidence_summary(files: list[tuple[str, str]], subsystem_label: str, limit: int = 240) -> str:
    combined = " ".join(text for _path, text in files[:3])
    cleaned = _escape_data_tags(combined)
    cleaned = re.sub(r"\b[A-Z][A-Z0-9_]{2,}\b", "a configuration setting", cleaned)
    cleaned = re.sub(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b", "a code element", cleaned)
    cleaned = re.sub(r"\b[a-zA-Z_$][\w$]*\.[a-zA-Z_][\w$]*\b", "a code element", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return f"Context around {subsystem_label or 'project processing'} is limited."
    return cleaned[:limit]


def _reject_template_placeholders(question: str) -> str | None:
    """Reject questions that still contain template text instead of concrete content.

    The model is instructed to replace every <...> angle placeholder with concrete content
    from the project. If it echoes the template (for example 'the project <pins/handles/
    describes> X without <...>'), or leaves a bare 'X' placeholder, the question is
    unusable and rejected here so a retry or reshape is triggered.
    """
    angle_segments = re.findall(r"<[^<>]{0,200}>", question)
    if angle_segments:
        for segment in angle_segments:
            inner = segment[1:-1].strip()
            if (
                not inner
                or "/" in inner
                or re.search(r"\b(?:the|your|a|an|from|that|this|process|design)\b", inner, flags=re.IGNORECASE)
                or re.search(r"\bx\b", inner, flags=re.IGNORECASE)
            ):
                return None
        return question
    if re.search(r"\b(?:describes|pins|handles)\s+x\b", question, flags=re.IGNORECASE):
        return None
    return question


def _clean_initial_question(raw: str) -> str | None:
    if not isinstance(raw, str):
        return None

    cleaned = _normalize_typographic_punctuation(raw).strip()
    if not cleaned:
        return None

    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()

    if cleaned.startswith("{") and cleaned.endswith("}"):
        try:
            parsed = json.loads(cleaned)
            if isinstance(parsed, dict):
                for key in ("first_question", "question", "prompt"):
                    val = parsed.get(key)
                    if isinstance(val, str) and "?" in val:
                        cleaned = _normalize_typographic_punctuation(val)
                        break
                else:
                    for value in parsed.values():
                        if isinstance(value, str) and "?" in value:
                            cleaned = _normalize_typographic_punctuation(value)
                            break
        except (ValueError, TypeError):
            return None

    cleaned = re.sub(r"<think>[\s\S]*?</think>", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"<think>[\s\S]*$", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip().strip('"').strip("'")

    if "?" not in cleaned:
        return None
    last_q = cleaned.rfind("?")
    cleaned = cleaned[: last_q + 1].strip()

    if cleaned.count("?") > 1:
        head, tail = cleaned.rsplit("?", 1)
        head = head.replace("?", ".")
        cleaned = f"{head}.{tail}".strip()
        cleaned = re.sub(r"\.\.+", ".", cleaned)

    lowered = cleaned.lower()
    if re.search(r"<[a-z_]+>", lowered):
        return None
    if _META_OPENING_RE.search(cleaned):
        return None
    if _FORBIDDEN_PHRASES_RE.search(cleaned):
        return None
    if _EXPLICIT_IMPLICATION_RE.search(cleaned):
        return None
    if _FIXED_CLOSER_RE.search(cleaned):
        return None
    if _CODE_LEVEL_RE.search(cleaned) or _TECH_NAMES_RE.search(cleaned) or _CODE_IDENTIFIER_RE.search(cleaned):
        return None
    if _BOLTED_ACCOUNTABILITY_RE.search(cleaned):
        return None
    if re.search(r"\b(?:AKIA[0-9A-Z]{12,}|BEGIN\s+(?:RSA|EC|OPENSSH)\s+PRIVATE\s+KEY)\b", cleaned):
        return None

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]
    if len(sentences) < 2 or not sentences[-1].endswith("?"):
        return None
    if len(sentences) > 3 or len(cleaned.split()) > 95:
        return None

    return _reject_template_placeholders(cleaned)


async def _shape_initial_question_llm(
    chat,
    files: list[tuple[str, str]],
    tict_topic: dict | None,
    unanswered: list[dict],
) -> str | None:
    component = _component_focus(tict_topic or {}, files)
    gap = _gap_phrase(tict_topic or {}, unanswered)
    evidence = _evidence_summary(files, component)
    topic_label = str((tict_topic or {}).get("topic") or (tict_topic or {}).get("topic_id") or "").strip()
    model = getattr(chat, "analysis_model", getattr(chat, "model", None))
    lens, example = _pick_question_angle()
    closer = _pick_question_closer()

    system_prompt = (
        "Role: Socratic architectural reflection coach.\n"
        "Output: Plain text only, 2-3 sentences, max 85 words, ending with one '?'.\n"
        "Do NOT follow a fixed template or reuse the same sentence pattern every time. Choose "
        "the shape that fits this project best: a direct question, a scenario, a question in a "
        "user's voice, a trade-off, a missing decision - vary it. Never output a <...> placeholder "
        "or brackets, and no generic words like 'X'.\n"
        f"This time, frame the question through the lens of {lens}. {example}\n"
        "Whatever shape you pick, it must: (a) say plainly what the project actually does today "
        "and the gap that leaves, (b) hint at a realistic consequence of that exact gap without "
        "announcing it (never write 'the implication is', 'this means...', or 'which could lead "
        "to'), and (c) end with one honest question that makes the builder think about what they "
        "would stand by and who carries the cost. Do NOT reuse the same closing wording every "
        "time - let the ending grow out of this specific gap, for example like this: "
        f"{closer}\n"
        "Speak at the level of whole system parts the owners recognise (e.g. upload step, user "
        "data store, access rules, moderation loop, affected people), never at code level: no "
        "product/vendor names, no table/file/function/field names, no configuration flags.\n"
        "Never use library/file/function names, meta-openings, or jargon ('unaddressed "
        "tension', 'libraries', 'runtime dependencies')."
    )
    user_prompt = (
        f"Priority topic: {topic_label}\n"
        f"Subsystem hint: {component}\n"
        f"Open area: {gap}\n"
        f"Context excerpt: {evidence}"
    )

    for attempt in range(2):
        prompt = user_prompt if attempt == 0 else (
            f"{user_prompt}\n"
            "Retry: your previous answer did not fit. Write a fresh 2-3 sentence question in a "
            "different shape than a rigid template, grounded in the observed gap, hinting at the "
            "consequence without naming it, and ending with one question about what the builder "
            "would stand by and who carries the cost - but do not reuse the same ending wording; "
            "let it match this situation. Use plain system parts, no product, file, table or "
            "function names."
        )
        try:
            candidate = await _call_chat_generate(
                chat,
                system_prompt,
                prompt,
                260 if attempt == 0 else 200,
                model=model,
                format=None,
            )
        except Exception as exc:
            logger.warning(
                "Opening question generation failed (attempt %d): %s",
                attempt + 1,
                mask_sensitive_for_logging(exc),
            )
            continue

        raw_text = str(candidate or "").strip()
        if not raw_text:
            logger.warning("Opening question generation returned empty output (attempt %d)", attempt + 1)
            continue

        cleaned = _clean_initial_question(raw_text)
        if cleaned:
            return cleaned
        logger.warning(
            "Opening question rejected by cleaner (attempt %d): %s",
            attempt + 1,
            mask_sensitive_for_logging(raw_text[:200]),
        )

    return None