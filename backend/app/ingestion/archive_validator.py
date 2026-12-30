import posixpath
import stat
import zipfile
from pathlib import Path

from app.config import settings


# Backward-compatible module-level limits (re-exported by project_analyzer).
MAX_ARCHIVE_BYTES = settings.max_zip_bytes
MAX_UNCOMPRESSED_BYTES = settings.max_zip_uncompressed_bytes
MAX_FILES = settings.max_zip_entries
MAX_COMPRESSION_RATIO = settings.max_zip_ratio
MAX_SINGLE_MEMBER_BYTES = settings.max_zip_single_member_bytes

# Extensions permitted inside a knowledge-base archive.
ALLOWED_ARCHIVE_EXTENSIONS = frozenset({
    ".json", ".txt", ".md", ".csv", ".tsv",
    ".html", ".htm", ".xml", ".yaml", ".yml",
})


def _normalized_member_path(filename: str) -> str:
    return filename.replace("\\", "/")


def _is_unsafe_member_path(member: str) -> bool:
    """Return True when the entry could escape the extraction directory or is malformed."""
    if not member or "\x00" in member:
        return True
    if member.startswith("/"):
        return True
    # Windows drive letters / UNC paths.
    if len(member) >= 2 and member[1] == ":":
        return True
    if member.startswith("//"):
        return True
    parts = [part for part in member.split("/") if part not in {"", "."}]
    if ".." in parts:
        return True
    normalized = posixpath.normpath("/".join(parts))
    if normalized in {"", ".", ".."} or normalized.startswith("../"):
        return True
    return False


def _member_has_allowed_extension(member: str) -> bool:
    suffix = Path(member).suffix.lower()
    return suffix in ALLOWED_ARCHIVE_EXTENSIONS


def _entry_mode(info: zipfile.ZipInfo) -> int:
    mode = info.external_attr >> 16
    # Some tools store only permission bits; treat any non-zero file type bits as
    # authoritative for symlink detection.
    return mode


def validate_archive(
    path: Path,
    *,
    max_bytes: int | None = None,
    max_uncompressed: int | None = None,
    max_files: int | None = None,
    max_ratio: float | None = None,
    max_single_member: int | None = None,
    allowed_extensions: frozenset[str] | None = ALLOWED_ARCHIVE_EXTENSIONS,
) -> None:
    max_bytes = MAX_ARCHIVE_BYTES if max_bytes is None else max_bytes
    max_uncompressed = MAX_UNCOMPRESSED_BYTES if max_uncompressed is None else max_uncompressed
    max_files = MAX_FILES if max_files is None else max_files
    max_ratio = MAX_COMPRESSION_RATIO if max_ratio is None else max_ratio
    max_single_member = MAX_SINGLE_MEMBER_BYTES if max_single_member is None else max_single_member

    if not path.exists():
        raise RuntimeError("Knowledge archive does not exist")
    if not path.is_file():
        raise RuntimeError("Knowledge archive is not a regular file")
    if path.stat().st_size > max_bytes:
        raise RuntimeError("Knowledge archive exceeds size limit")
    if not zipfile.is_zipfile(path):
        raise RuntimeError("Knowledge archive is not a valid ZIP file")

    with zipfile.ZipFile(path, "r") as archive:
        infos = archive.infolist()
        if len(infos) > max_files:
            raise RuntimeError("Knowledge archive contains too many files")
        total = 0
        seen_names: set[str] = set()
        for info in infos:
            member = _normalized_member_path(info.filename)
            if _is_unsafe_member_path(member):
                raise RuntimeError("Archive contains a path traversal entry")
            mode = _entry_mode(info)
            if stat.S_ISLNK(mode):
                raise RuntimeError("Archive contains a symbolic link")
            if stat.S_ISCHR(mode) or stat.S_ISBLK(mode) or stat.S_ISFIFO(mode) or stat.S_ISSOCK(mode):
                raise RuntimeError("Archive contains a special file")
            if info.is_dir():
                continue
            if member in seen_names:
                raise RuntimeError("Archive contains duplicate entries")
            seen_names.add(member)
            if allowed_extensions is not None and not _member_has_allowed_extension(member):
                raise RuntimeError("Archive contains a disallowed file type")
            if info.file_size < 0 or info.compress_size < 0:
                raise RuntimeError("Archive entry has an invalid size")
            if info.file_size > max_single_member:
                raise RuntimeError("Archive entry exceeds the per-file size limit")
            if info.compress_size > 0 and (info.file_size / info.compress_size) > max_ratio:
                raise RuntimeError("Archive contains a suspiciously high compression ratio")
            total += info.file_size
            if total > max_uncompressed:
                raise RuntimeError("Knowledge archive exceeds uncompressed size limit")
