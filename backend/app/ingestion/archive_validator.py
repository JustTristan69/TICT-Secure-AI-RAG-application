import zipfile
import stat
from pathlib import Path
from pathlib import PurePosixPath


MAX_ARCHIVE_BYTES = 500 * 1024 * 1024
MAX_UNCOMPRESSED_BYTES = 2 * 1024 * 1024 * 1024
MAX_FILES = 500


def validate_archive(path: Path) -> None:
    if not path.exists():
        raise RuntimeError("Knowledge archive does not exist")
    if path.stat().st_size > MAX_ARCHIVE_BYTES:
        raise RuntimeError("Knowledge archive exceeds size limit")
    with zipfile.ZipFile(path, "r") as archive:
        infos = archive.infolist()
        if len(infos) > MAX_FILES:
            raise RuntimeError("Knowledge archive contains too many files")
        total = sum(info.file_size for info in infos)
        if total > MAX_UNCOMPRESSED_BYTES:
            raise RuntimeError("Knowledge archive exceeds uncompressed size limit")
        for info in infos:
            normalized = info.filename.replace("\\", "/")
            member = PurePosixPath(normalized)
            mode = info.external_attr >> 16
            if member.is_absolute() or ".." in member.parts or (member.parts and ":" in member.parts[0]):
                raise RuntimeError("Archive contains a path traversal entry")
            if stat.S_ISLNK(mode):
                raise RuntimeError("Archive contains a symbolic link")
