import asyncio
import base64
import json
import logging
import urllib.parse
from pathlib import Path
import httpx
from fastapi.responses import StreamingResponse
from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel
from app.analysis.project_analyzer import (
    MAX_PROJECT_CHARS,
    MAX_PROJECT_FILES,
    MAX_UPLOAD_BYTES,
    MAX_FILE_CHARS,
    TEXT_EXTENSIONS,
    SKIP_PARTS,
    _decode_text,
    _bound_and_redact,
    _collect_uploaded_files,
    analyse_project,
    extract_project,
    format_analysis,
)
from app.analysis.analysis_store import save_analysis
from app.database.mongo_repository import MongoRepository
from app.ingestion.html_parser import clean_html
logger = logging.getLogger("tict.project_analysis")

GITHUB_API = "https://api.github.com"
GITLAB_API = "https://gitlab.com/api/v4"

# Self-hosted GitLab instances (e.g. Fontys' git.fhict.nl) that we also accept.
# They expose the same GitLab v4 API at https://<host>/api/v4.
GITLAB_HOSTS = {"gitlab.com", "www.gitlab.com", "git.fhict.nl"}
GITHUB_HOSTS = {"github.com", "www.github.com"}
SUPPORTED_GIT_HOSTS = GITHUB_HOSTS | GITLAB_HOSTS


def _gitlab_api_base(host: str) -> str:
    lowered = (host or "").lower()
    if lowered in {"gitlab.com", "www.gitlab.com"}:
        return GITLAB_API
    return f"https://{lowered}/api/v4"


def _repository_path(url: str, expected_host: str) -> list[str]:
    candidate = url.strip()
    parsed = urllib.parse.urlsplit(candidate if "://" in candidate else f"https://{candidate}")
    host = (parsed.hostname or "").lower()
    allowed = {expected_host, f"www.{expected_host}"}
    if expected_host in GITLAB_HOSTS:
        allowed = GITLAB_HOSTS
    elif expected_host in GITHUB_HOSTS:
        allowed = GITHUB_HOSTS
    if parsed.scheme not in {"http", "https"} or host not in allowed:
        raise HTTPException(400, f"Only {expected_host} repositories are supported")
    path = urllib.parse.unquote(parsed.path).strip("/")
    if path.endswith(".git"):
        path = path[:-4]
    parts = path.split("/") if path else []
    # Trim GitHub's /tree/<branch> and GitLab's /-/tree/<branch> URL suffixes.
    if "-" in parts and (expected_host in GITLAB_HOSTS):
        parts = parts[:parts.index("-")]
    if expected_host in GITHUB_HOSTS:
        parts = parts[:2]
    return [part for part in parts if part]


class RepoAnalyseRequest(BaseModel):
    repo_url: str
    branch: str | None = None
    access_token: str | None = None


def _parse_github_url(url: str) -> tuple[str, str]:
    parts = _repository_path(url, "github.com")
    if len(parts) < 2:
        raise HTTPException(400, "Invalid GitHub repository URL")
    return parts[0], parts[1]


def _parse_gitlab_url(url: str) -> str:
    parts = _repository_path(url, "gitlab.com")
    if len(parts) < 2:
        raise HTTPException(400, "Invalid GitLab repository URL")
    return urllib.parse.quote("/".join(parts), safe="")


def _is_supported_repo_file(path: str) -> bool:
    name = Path(path).name.lower()
    if name in {".env", "secrets.json", "credentials.json"}:
        return False
    if Path(path).suffix.lower() not in TEXT_EXTENSIONS:
        return False
    if any(part.lower() in SKIP_PARTS for part in Path(path).parts):
        return False
    return True


def _sort_repo_paths(paths: list[str]) -> list[str]:
    def priority(path: str) -> tuple[int, str]:
        name = path.lower()
        p = Path(name).name
        if p.startswith("readme") or p in {"pyproject.toml", "package.json", "requirements.txt", "dockerfile"}:
            return (0, name)
        if any(part in name for part in ("src/", "app/", "backend/", "frontend/")):
            return (1, name)
        if any(part in name for part in ("test", "spec")):
            return (2, name)
        return (3, name)
    return sorted(paths, key=priority)


async def _fetch_github_files(
    client: httpx.AsyncClient,
    owner: str,
    repo: str,
    branch: str | None,
    token: str | None,
) -> list[tuple[str, str]]:
    headers = {"Accept": "application/vnd.github+json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    try:
        repo_resp = await client.get(f"{GITHUB_API}/repos/{owner}/{repo}", headers=headers)
        if repo_resp.status_code == 404:
            raise HTTPException(400, "GitHub repository not found")
        if repo_resp.status_code == 401:
            raise HTTPException(401, "GitHub authentication failed")
        repo_resp.raise_for_status()
        default_branch = repo_resp.json().get("default_branch", branch)
    except HTTPException:
        raise
    except httpx.HTTPStatusError as exc:
        raise HTTPException(400, f"GitHub API error: {exc.response.status_code}") from exc
    except httpx.RequestError as exc:
        raise HTTPException(502, "Could not reach GitHub API") from exc

    ref = branch or default_branch
    if not ref:
        raise HTTPException(400, "GitHub repository has no default branch; specify a branch")
    try:
        tree_resp = await client.get(
            f"{GITHUB_API}/repos/{owner}/{repo}/git/trees/{urllib.parse.quote(ref, safe='')}?recursive=1",
            headers=headers,
        )
        if tree_resp.status_code == 404:
            raise HTTPException(400, f"GitHub branch '{ref}' not found")
        if tree_resp.status_code == 401:
            raise HTTPException(401, "GitHub authentication failed")
        tree_resp.raise_for_status()
    except HTTPException:
        raise
    except httpx.HTTPStatusError as exc:
        raise HTTPException(400, f"GitHub API error: {exc.response.status_code}") from exc
    except httpx.RequestError as exc:
        raise HTTPException(502, "Could not reach GitHub API") from exc

    tree = tree_resp.json()
    paths = [
        item["path"]
        for item in tree.get("tree", [])
        if item.get("type") == "blob" and _is_supported_repo_file(item["path"])
    ]
    paths = _sort_repo_paths(paths)

    files: list[tuple[str, str]] = []
    for path in paths[:MAX_PROJECT_FILES]:
        try:
            enc_path = urllib.parse.quote(path, safe="")
            content_resp = await client.get(
                f"{GITHUB_API}/repos/{owner}/{repo}/contents/{enc_path}",
                headers=headers,
                params={"ref": ref},
            )
            if content_resp.status_code != 200:
                continue
            data = content_resp.json()
            if data.get("encoding") == "base64":
                raw = base64.b64decode(data["content"])
            else:
                raw = data.get("content", "").encode("utf-8")
            if len(raw) > MAX_UPLOAD_BYTES:
                continue
            text = _decode_text(raw)
            suffix = Path(path).suffix.lower()
            if suffix in {".html", ".htm"}:
                text = clean_html(text)
            if text.strip():
                files.append((path, text))
        except Exception:
            continue

    return files


async def _fetch_gitlab_files(
    client: httpx.AsyncClient,
    project_path: str,
    branch: str | None,
    token: str | None,
    api_base: str = GITLAB_API,
) -> list[tuple[str, str]]:
    headers = {}
    if token:
        headers["PRIVATE-TOKEN"] = token

    try:
        project_resp = await client.get(f"{api_base}/projects/{project_path}", headers=headers)
        if project_resp.status_code == 404:
            if not token:
                raise HTTPException(
                    400,
                    "GitLab project not found. If the repository is private, enter a personal access token.",
                )
            raise HTTPException(400, "GitLab project not found")
        if project_resp.status_code == 401:
            raise HTTPException(401, "GitLab authentication failed")
        project_resp.raise_for_status()
        default_branch = project_resp.json().get("default_branch", branch)
    except HTTPException:
        raise
    except httpx.HTTPStatusError as exc:
        raise HTTPException(400, f"GitLab API error: {exc.response.status_code}") from exc
    except httpx.RequestError as exc:
        raise HTTPException(502, "Could not reach GitLab API") from exc

    ref = branch or default_branch

    all_items: list[dict] = []
    page = 1
    while True:
        try:
            tree_resp = await client.get(
                f"{api_base}/projects/{project_path}/repository/tree",
                headers=headers,
                params={"ref": ref, "recursive": "true", "per_page": "100", "page": str(page)},
            )
            if tree_resp.status_code == 404:
                raise HTTPException(400, f"GitLab branch '{ref}' not found")
            if tree_resp.status_code == 401:
                raise HTTPException(401, "GitLab authentication failed")
            tree_resp.raise_for_status()
        except HTTPException:
            raise
        except httpx.HTTPStatusError as exc:
            raise HTTPException(400, f"GitLab API error: {exc.response.status_code}") from exc
        except httpx.RequestError as exc:
            raise HTTPException(502, "Could not reach GitLab API") from exc

        items = tree_resp.json()
        if not items:
            break
        all_items.extend(items)
        if len(items) < 100:
            break
        page += 1

    paths = [
        item["path"]
        for item in all_items
        if item.get("type") == "blob" and _is_supported_repo_file(item["path"])
    ]
    paths = _sort_repo_paths(paths)

    files: list[tuple[str, str]] = []
    for path in paths[:MAX_PROJECT_FILES]:
        try:
            enc_path = urllib.parse.quote(path, safe="")
            content_resp = await client.get(
                f"{api_base}/projects/{project_path}/repository/files/{enc_path}/raw",
                headers=headers,
                params={"ref": ref},
            )
            if content_resp.status_code != 200:
                continue
            raw = content_resp.content
            if len(raw) > MAX_UPLOAD_BYTES:
                continue
            text = _decode_text(raw)
            suffix = Path(path).suffix.lower()
            if suffix in {".html", ".htm"}:
                text = clean_html(text)
            if text.strip():
                files.append((path, text))
        except Exception:
            continue

    return files


def configure(repository: MongoRepository, chat) -> APIRouter:
    router = APIRouter(prefix="/api", tags=["project-analysis"])

    async def _run_analysis_stream(project_files: list[tuple[str, str]], filenames: list[str], limited: bool):
        async def progress_stream():
            try:
                yield _event({"progress": {"stage": "reading", "message": "Reading and extracting project files"}})
                yield _event({"progress": {"stage": "reading", "message": f"Read {len(project_files)} file(s)"}})
                yield _event({"progress": {"stage": "checklist", "message": "Comparing project evidence with TICT checklist gaps"}})
                analysis_task = asyncio.create_task(analyse_project(chat, project_files))
                analysis_started = asyncio.get_running_loop().time()
                analysis_phases = [
                    (0.0, "reasoning", "Assessing checklist coverage and project impacts"),
                    (6.0, "reasoning", "Reviewing how the project handles its highest-priority topic"),
                    (15.0, "reasoning", "Checking which checklist gaps are supported by concrete evidence"),
                    (28.0, "reasoning", "Ranking unanswered checklist questions and their impact"),
                ]
                for elapsed, phase, message in analysis_phases:
                    remaining = max(0.0, elapsed - (asyncio.get_running_loop().time() - analysis_started))
                    if remaining:
                        try:
                            await asyncio.wait_for(asyncio.shield(analysis_task), timeout=remaining)
                            break
                        except asyncio.TimeoutError:
                            if analysis_task.done():
                                break
                            yield _event({"progress": {"stage": phase, "message": message}})
                    elif not analysis_task.done():
                        yield _event({"progress": {"stage": phase, "message": message}})
                result = await analysis_task
                yield _event({"progress": {"stage": "question", "message": "Preparing a specific question that leaves the reasoning to you"}})
                conversation = repository.create_conversation("Project reflection")
                result["priority_order"] = result["reflection_state"]["priority_order"]
                try:
                    save_analysis(
                        result,
                        conversation_id=conversation["id"],
                        filenames=filenames,
                        limited=limited,
                    )
                except OSError as exc:
                    raise RuntimeError("The analysis could not be saved for later review") from exc
                response_text = format_analysis(result, limited)
                message = repository.add_message(
                    conversation["id"],
                    "assistant",
                    response_text,
                    message_type="project_analysis",
                    model_metadata={"provider": "ollama", "model": chat.model},
                )
                repository.update_reflection_state(
                    conversation["id"], result["reflection_state"]
                )
                yield _event({"progress": {"stage": "done", "message": "Your project reflection is ready"}})
                yield _event({"result": {
                    "conversation": conversation,
                    "message": message,
                    "analysis": result,
                    "limited": limited,
                }})
            except HTTPException as exc:
                yield _event({"error": exc.detail, "status": exc.status_code})
            except httpx.HTTPStatusError as exc:
                upstream_status = exc.response.status_code if exc.response is not None else "unknown"
                upstream_detail = ""
                if exc.response is not None:
                    try:
                        upstream_detail = exc.response.json().get("error", "")
                    except (ValueError, AttributeError):
                        upstream_detail = ""
                detail = f"The AI service could not complete the analysis (upstream HTTP {upstream_status})"
                if upstream_detail:
                    detail += f": {upstream_detail[:240]}"
                logger.warning("Project analysis upstream HTTP %s (%s)", upstream_status, type(exc).__name__)
                yield _event({"error": detail, "status": 502})
            except httpx.RequestError as exc:
                if isinstance(exc, (httpx.ReadTimeout, httpx.WriteTimeout, httpx.PoolTimeout)):
                    logger.warning("Project analysis timed out: %s", type(exc).__name__)
                    yield _event({"error": "The AI did not respond in time. The analysis may take a little longer on larger projects; please try again.", "status": 504})
                else:
                    logger.warning("Project analysis connection failed: %s", type(exc).__name__)
                    yield _event({"error": "The AI service is unavailable. Check that Ollama is running and the configured analysis model is installed.", "status": 502})
            except ValueError as exc:
                yield _event({"error": str(exc), "status": 400})
            except RuntimeError as exc:
                yield _event({"error": str(exc), "status": 502})
            except Exception as exc:
                logger.exception("Project analysis failed unexpectedly")
                yield _event({"error": "The project could not be analysed", "status": 500})

        return StreamingResponse(progress_stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @router.post("/projects/analyse")
    async def analyse(files: list[UploadFile] = File(...)):
        if not files:
            raise HTTPException(400, "Select at least one document to analyse")

        filenames = [uploaded_file.filename or "project-upload" for uploaded_file in files]
        collected: list[tuple[str, str]] = []
        limited = False
        total_bytes = 0
        try:
            for file_index, uploaded_file in enumerate(files, start=1):
                content = await uploaded_file.read(MAX_UPLOAD_BYTES + 1)
                total_bytes += len(content)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(413, "Combined uploads exceed the 30 MB limit")
                extracted, file_limited = extract_project(filenames[file_index - 1], content)
                collected.extend(extracted)
                limited |= file_limited
                if len(collected) >= MAX_PROJECT_FILES or sum(len(text) for _, text in collected) >= MAX_PROJECT_CHARS:
                    limited = True
                    break
            project_files, limited = _collect_uploaded_files(collected, limited)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        if not project_files:
            raise HTTPException(400, "No readable text was found in the uploads")

        return await _run_analysis_stream(project_files, filenames, limited)

    @router.post("/projects/analyse-repo")
    async def analyse_repo(request: RepoAnalyseRequest):
        parsed_url = urllib.parse.urlsplit(
            request.repo_url.strip() if "://" in request.repo_url else f"https://{request.repo_url.strip()}"
        )
        host = (parsed_url.hostname or "").lower()
        if host not in SUPPORTED_GIT_HOSTS:
            raise HTTPException(400, "Only GitHub and GitLab repositories are supported")

        is_github = host in GITHUB_HOSTS
        token = request.access_token

        timeout = httpx.Timeout(30.0, connect=10.0)
        async with httpx.AsyncClient(timeout=timeout) as client:
            if is_github:
                owner, repo = _parse_github_url(request.repo_url)
                files = await _fetch_github_files(client, owner, repo, request.branch, token)
                provider_label = "GitHub"
            else:
                project_path = _parse_gitlab_url(request.repo_url)
                files = await _fetch_gitlab_files(
                    client, project_path, request.branch, token, _gitlab_api_base(host)
                )
                provider_label = "GitLab"

        if not files:
            raise HTTPException(400, f"No readable text or source files found in the {provider_label} repository")

        bounded, limited = _bound_and_redact(files)

        filenames = [f"{provider_label}:{path}" for path, _ in bounded]
        return await _run_analysis_stream(bounded, filenames, limited)

    return router


def _event(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"