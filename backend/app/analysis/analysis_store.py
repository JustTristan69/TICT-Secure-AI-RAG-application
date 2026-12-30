import json
import re
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


DEFAULT_ANALYSIS_DIR = Path(__file__).resolve().parents[3] / "data" / "project_analyses"
# Keep the on-disk history bounded: only the most recent analyses are retained.
MAX_SAVED_ANALYSES = 25
# Files that have not been touched for this long are removed on startup.
MAX_ANALYSIS_AGE_HOURS = 24


def _strip_reasoning(value):
    if isinstance(value, list):
        return [_strip_reasoning(item) for item in value]
    if isinstance(value, dict):
        return {
            key: _strip_reasoning(item)
            for key, item in value.items()
            if key not in {"reasoning", "priority_reasoning"}
        }
    return value


def save_analysis(
    result: dict,
    *,
    conversation_id: str,
    filenames: list[str],
    limited: bool,
    directory: Path = DEFAULT_ANALYSIS_DIR,
) -> Path:
    """Persist structured project-review output for later offline analysis."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    safe_id = re.sub(r"[^A-Za-z0-9_-]", "_", conversation_id)[:80] or str(uuid4())
    now = datetime.now(timezone.utc)
    timestamp = now.isoformat()

    ranked_assessments = []
    for rank, item in enumerate(result.get("assessments", []), start=1):
        assessment = _strip_reasoning(dict(item))
        assessment["rank"] = rank
        assessment["priority_score"] = (
            assessment.get("severity", 0)
            * assessment.get("likelihood", 0)
            * assessment.get("reach", 0)
        )
        ranked_assessments.append(assessment)

    reflection_state = _strip_reasoning(result.get("reflection_state", {}))
    tict_checklist = _strip_reasoning(
        result.get("tict_checklist", reflection_state.get("tict_checklist", []))
    )
    priority_order = result.get("priority_order", reflection_state.get("priority_order", []))

    record = {
        "analysis_id": str(uuid4()),
        "conversation_id": conversation_id,
        "created_at": timestamp,
        "uploaded_filenames": [Path(name).name for name in filenames],
        "content_limited_or_redacted": limited,
        "priority_method": "TICT checklist gap score = topic risk score (1–5) × unanswered-question fraction; ties are broken by risk score, then confidence",
        "assessments": ranked_assessments,
        "top_priority": result.get("top_priority") or (ranked_assessments[0] if ranked_assessments else None),
        "top_priority_method": "TICT checklist coverage and topic risk",
        "tict_checklist": tict_checklist,
        "priority_order": priority_order,
        "first_question": result.get("first_question", ""),
        "reflection_state": reflection_state,
    }

    path = directory / f"{now.strftime('%Y%m%dT%H%M%S%fZ')}_{safe_id}.json"
    temporary_path = path.with_suffix(".json.tmp")
    temporary_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary_path.replace(path)
    # Keep the folder tidy: drop previous snapshots for the same conversation and
    # anything past the age/size limits so old analyses never pile up.
    for previous in directory.glob(f"*_{safe_id}.json"):
        if previous != path:
            try:
                previous.unlink()
            except OSError:
                continue
    cleanup_stale_analyses(directory)
    return path


def cleanup_stale_analyses(
    directory: Path = DEFAULT_ANALYSIS_DIR,
    max_age_hours: float = MAX_ANALYSIS_AGE_HOURS,
    keep: int = MAX_SAVED_ANALYSES,
) -> int:
    """Remove saved analyses that are no longer useful.

    Runs at startup: files older than ``max_age_hours`` (by modification time) are deleted,
    along with leftover temporary files, and the remaining list is capped at ``keep``.
    Returns the number of files removed. Safe to call when the directory does not exist.
    """
    directory = Path(directory)
    if not directory.is_dir():
        return 0
    import time

    cutoff = time.time() - max_age_hours * 3600
    removed = 0
    try:
        entries = list(directory.glob("*.json")) + list(directory.glob("*.json.tmp"))
    except OSError:
        return 0
    for entry in entries:
        try:
            if entry.suffix == ".tmp" or entry.stat().st_mtime < cutoff:
                entry.unlink()
                removed += 1
        except OSError:
            continue
    try:
        remaining = sorted(directory.glob("*.json"), key=lambda p: p.name)
        for stale in remaining[:-keep] if keep > 0 else remaining:
            try:
                stale.unlink()
                removed += 1
            except OSError:
                continue
    except OSError:
        pass
    return removed