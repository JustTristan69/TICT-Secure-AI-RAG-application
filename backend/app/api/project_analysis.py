import asyncio
import io
import json
import logging
import tarfile
import urllib.parse
from pathlib import Path
from typing import Callable

import httpx
from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from app.security import (
    bind_correlation_id,
    log_security_event,
    require_scope,
    validate_outbound_url,
)
from app.analysis.project_analyzer import (
    MAX_PROJECT_CHARS,
    MAX_PROJECT_FILES,
    MAX_UPLOAD_BYTES,
    SKIP_PARTS,
    TEXT_EXTENSIONS,
    _bound_and_redact,
    _collect_uploaded_files,
    _decode_text,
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
MAX_REPO_ARCHIVE_BYTES = 200 * 1024 * 1024
MAX_REPO_ARCHIVE_MEMBERS = 20000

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


def _decode_repo_file(path: str, raw: bytes) -> tuple[str, str] | None:
    """Return (path, text) for a repository blob, or None when it cannot be used."""
    if not raw or len(raw) > MAX_UPLOAD_BYTES:
        return None
    text = _decode_text(raw)
    if Path(path).suffix.lower() in {".html", ".htm"}:
        text = clean_html(text)
    if not text.strip():
        return None
    return path, text


def _provider_error(provider: str) -> HTTPException:
    return HTTPException(502, f"Could not reach {provider} API")


async def _get_json(
    client: httpx.AsyncClient,
    url: str,
    *,
    provider: str,
    headers: dict,
    not_found: str,
    unauthorized: str,
    params: dict | None = None,
    not_found_detail: Callable[[httpx.Response], str] | None = None,
) -> httpx.Response:
    """Perform a provider GET and translate transport/status errors into API errors."""
    # SSRF guard: only allow the known provider API hosts over HTTPS.
    try:
        validate_outbound_url(url, allowed_hosts=SUPPORTED_GIT_HOSTS | {"codeload.github.com", "api.github.com"})
    except HTTPException:
        raise
    try:
        response = await client.get(url, headers=headers, params=params, follow_redirects=False)
        if response.is_redirect:
            location = response.headers.get("Location")
            if not location:
                raise HTTPException(502, f"Could not follow the {provider} redirect")
            redirect_url = httpx.URL(location)
            if not redirect_url.is_absolute_url:
                raise HTTPException(400, "Unsafe repository redirect")
            # Re-validate the redirect target per hop (SSRF: no private/link-local).
            validate_outbound_url(str(redirect_url), allowed_hosts=SUPPORTED_GIT_HOSTS | {"codeload.github.com"})
            response = await client.get(redirect_url, headers=headers, params=params, follow_redirects=False)
        if response.status_code == 404:
            detail = not_found
            if not_found_detail is not None:
                try:
                    extra = not_found_detail(response)
                except Exception:
                    extra = ""
                if extra:
                    detail = f"{not_found} {extra}"
            raise HTTPException(400, detail)
        if response.status_code == 401:
            raise HTTPException(401, unauthorized)
        if response.status_code == 403:
            raise HTTPException(
                403,
                f"{provider} refused the request (HTTP 403). Check that your access token has "
                "read access to this repository, or try again later if a rate limit was hit.",
            )
        response.raise_for_status()
        return response
    except HTTPException:
        raise
    except httpx.HTTPStatusError as exc:
        raise HTTPException(400, f"{provider} API error: {exc.response.status_code}") from exc
    except httpx.RequestError as exc:
        raise _provider_error(provider) from exc


def _github_token_diagnostic(response: httpx.Response) -> str:
    """Explain a GitHub 404-for-private-repo in terms of the token's observed permissions."""
    scopes = (response.headers.get("x-oauth-scopes") or "").strip()
    accepted_scopes = (response.headers.get("x-accepted-oauth-scopes") or "").strip()
    accepted_permissions = (response.headers.get("x-accepted-github-permissions") or "").strip()
    hints: list[str] = []
    if scopes:
        hints.append(f"your token scopes: {scopes}")
    if accepted_scopes:
        hints.append(f"required scope: {accepted_scopes}")
    if accepted_permissions:
        hints.append(f"required fine-grained permission: {accepted_permissions}")
    if hints:
        return (
            "GitHub accepted the token but still reports the repository as not found; "
            "grant the token access to this repository (" + "; ".join(hints) + ")."
        )
    return (
        "If this is a private repository, make sure the token grants 'Contents: Read' access to it "
        "(fine-grained token) or the 'repo' scope (classic token)."
    )


def _extract_repo_archive(
    archive_bytes: bytes,
    provider: str,
) -> list[tuple[str, str]]:
    """Read every supported text file from a provider .tar.gz repository archive.

    The archive is read in memory; member names are reduced to relative POSIX paths so a
    path can never escape a directory. Size and member counts are bounded against zip-bombs.
    """
    if len(archive_bytes) > MAX_REPO_ARCHIVE_BYTES:
        raise HTTPException(413, f"The {provider} repository archive is too large to analyse")
    candidates: list[tuple[str, str]] = []
    try:
        with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:gz") as archive:
            members = archive.getmembers()
            if len(members) > MAX_REPO_ARCHIVE_MEMBERS:
                raise HTTPException(413, f"The {provider} repository contains too many files")
            for member in members:
                if not member.isfile():
                    continue
                parts = Path(member.name.replace("\\", "/")).parts
                # Providers prefix the archive with a top-level <repo>-<sha>/ folder.
                if len(parts) < 2:
                    continue
                relative = "/".join(parts[1:])
                if not _is_supported_repo_file(relative):
                    continue
                if member.size > MAX_UPLOAD_BYTES:
                    continue
                handle = archive.extractfile(member)
                if handle is None:
                    continue
                raw = handle.read()
                decoded = _decode_repo_file(relative, raw)
                if decoded:
                    candidates.append(decoded)
    except tarfile.TarError as exc:
        raise HTTPException(502, f"Could not read the {provider} repository archive") from exc

    order = {path: index for index, path in enumerate(_sort_repo_paths([path for path, _ in candidates]))}
    candidates.sort(key=lambda item: order[item[0]])
    return candidates[:MAX_PROJECT_FILES]


async def _download_repo_archive(
    client: httpx.AsyncClient,
    url: str,
    *,
    provider: str,
    headers: dict,
    not_found: str,
    unauthorized: str,
) -> bytes:
    """Download a .tar.gz repository archive, keeping the auth header across redirects."""
    # SSRF guard: the archive host must be a GitHub/GitLab host (or api/codeload for
    # GitHub) over HTTPS, and any redirect hop is re-validated.
    try:
        validate_outbound_url(
            url,
            allowed_hosts=SUPPORTED_GIT_HOSTS | {"api.github.com", "codeload.github.com"},
        )
    except HTTPException:
        raise
    try:
        response = await client.get(url, headers=headers, follow_redirects=False)
        # GitHub redirects the API tarball URL to codeload.github.com; follow manually so the
        # Authorization header (required for private repositories) is preserved. When GitHub
        # embeds a signed token in the redirect URL, send the request without our auth header
        # to avoid codeload rejecting a replayed Authorization header.
        if response.is_redirect:
            location = response.headers.get("Location")
            if not location:
                raise HTTPException(502, f"Could not follow the {provider} redirect")
            redirect_headers = dict(headers)
            if "token=" in location:
                redirect_headers.pop("Authorization", None)
                redirect_headers.pop("PRIVATE-TOKEN", None)
            redirect_url = httpx.URL(location)
            if redirect_url.is_absolute_url:
                validate_outbound_url(
                    str(redirect_url),
                    allowed_hosts=SUPPORTED_GIT_HOSTS | {"api.github.com", "codeload.github.com"},
                )
            else:
                raise HTTPException(400, "Unsafe repository redirect")
            response = await client.get(location, headers=redirect_headers, follow_redirects=False)
        if response.status_code == 404:
            raise HTTPException(400, not_found)
        if response.status_code == 401:
            raise HTTPException(401, unauthorized)
        if response.status_code == 403:
            raise HTTPException(
                403,
                f"{provider} refused the request (HTTP 403). Check that your access token has "
                "read access to this repository, or try again later if a rate limit was hit.",
            )
        response.raise_for_status()
        return response.content
    except HTTPException:
        raise
    except httpx.HTTPStatusError as exc:
        raise HTTPException(400, f"{provider} API error: {exc.response.status_code}") from exc
    except httpx.RequestError as exc:
        raise _provider_error(provider) from exc


async def _github_codeload_archive(
    client: httpx.AsyncClient,
    owner: str,
    repo: str,
    branch: str | None,
) -> bytes | None:
    """Fetch a public GitHub archive directly from codeload (no API rate limit).

    Returns None when the branch cannot be resolved via the common default names.
    """
    refs = [branch] if branch else ["main", "master"]
    for ref in refs:
        quoted = urllib.parse.quote(ref, safe="")
        url = f"https://codeload.github.com/{owner}/{repo}/tar.gz/refs/heads/{quoted}"
        try:
            # SSRF guard: validate the target before following any redirect hop.
            validate_outbound_url(url, allowed_hosts={"codeload.github.com"})
            response = await client.get(url, follow_redirects=False)
            if response.is_redirect:
                location = response.headers.get("Location")
                if location:
                    validate_outbound_url(str(httpx.URL(location)), allowed_hosts={"codeload.github.com"})
                else:
                    raise HTTPException(502, "Could not follow GitHub archive redirect")
                response = await client.get(location, follow_redirects=False)
        except httpx.RequestError as exc:
            raise _provider_error("GitHub") from exc
        if response.status_code == 200:
            return response.content
        if response.status_code not in {404, 429}:
            break
    return None


def _clean_access_token(token: str | None) -> str | None:
    """Normalise a user-supplied token: trim it and drop a pasted 'Bearer '/'token ' prefix."""
    if not token:
        return None
    cleaned = token.strip()
    for prefix in ("bearer ", "token "):
        if cleaned.lower().startswith(prefix):
            cleaned = cleaned[len(prefix):].strip()
    return cleaned or None


async def _fetch_github_files(
    client: httpx.AsyncClient,
    owner: str,
    repo: str,
    branch: str | None,
    token: str | None,
) -> list[tuple[str, str]]:
    provider = "GitHub"
    token = _clean_access_token(token)
    headers = {"Accept": "application/vnd.github+json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    not_found = (
        "GitHub repository not found. If the repository is private, enter a personal access token "
        "with 'Contents: Read' access to it."
        if not token
        else "GitHub repository not found. Check that the repository URL is correct and that your "
        "personal access token has 'Contents: Read' access to this repository."
    )
    try:
        repo_resp = await _get_json(
            client,
            f"{GITHUB_API}/repos/{owner}/{repo}",
            provider=provider,
            headers=headers,
            not_found=not_found,
            unauthorized="GitHub authentication failed. Check that your personal access token is valid and not expired.",
            not_found_detail=_github_token_diagnostic if token else None,
        )
    except HTTPException as exc:
        if exc.status_code != 403 or token:
            raise
        # Unauthenticated GitHub API requests are limited to 60/hour; fall back to the public
        # codeload archive endpoint which is not rate limited.
        logger.info("GitHub API rate limited; using public codeload archive")
        archive = await _github_codeload_archive(client, owner, repo, branch)
        if archive is None:
            raise HTTPException(
                403,
                "GitHub rate limit reached for unauthenticated requests. Wait a while or enter a "
                "personal access token to analyse this repository.",
            ) from exc
        return _extract_repo_archive(archive, provider)

    default_branch = repo_resp.json().get("default_branch", branch)
    ref = branch or default_branch
    if not ref:
        raise HTTPException(400, "GitHub repository has no default branch; specify a branch")

    # Download from the modern codeload endpoint. The api.github.com "/tarball/"
    # URL redirects to the deprecated legacy.tar.gz stub, so prefer codeload directly.
    # codeload serves public archives unauthenticated and private ones with a token.
    codeload_url = (
        f"https://codeload.github.com/{owner}/{repo}/tar.gz/"
        f"{urllib.parse.quote(ref, safe='')}"
    )
    archive = await _download_repo_archive(
        client,
        codeload_url,
        provider=provider,
        headers={"Authorization": f"Bearer {token}"} if token else {},
        not_found=f"GitHub branch '{ref}' not found",
        unauthorized="GitHub authentication failed",
    )
    if not archive:
        # Fall back to the API tarball (handles private repos where codeload 404s).
        archive = await _download_repo_archive(
            client,
            f"{GITHUB_API}/repos/{owner}/{repo}/tarball/{urllib.parse.quote(ref, safe='')}",
            provider=provider,
            headers=headers,
            not_found=f"GitHub branch '{ref}' not found",
            unauthorized="GitHub authentication failed",
        )
    return _extract_repo_archive(archive, provider)


async def _fetch_gitlab_files(
    client: httpx.AsyncClient,
    project_path: str,
    branch: str | None,
    token: str | None,
    api_base: str = GITLAB_API,
) -> list[tuple[str, str]]:
    provider = "GitLab"
    token = _clean_access_token(token)
    headers = {"PRIVATE-TOKEN": token} if token else {}
    project_not_found = (
        "GitLab project not found"
        if token
        else "GitLab project not found. If the repository is private, enter a personal access token."
    )

    project_resp = await _get_json(
        client,
        f"{api_base}/projects/{project_path}",
        provider=provider,
        headers=headers,
        not_found=project_not_found,
        unauthorized="GitLab authentication failed",
    )
    default_branch = project_resp.json().get("default_branch", branch)
    ref = branch or default_branch
    archive_url = f"{api_base}/projects/{project_path}/repository/archive.tar.gz"
    if ref:
        archive_url += f"?sha={urllib.parse.quote(ref, safe='')}"

    archive = await _download_repo_archive(
        client,
        archive_url,
        provider=provider,
        headers=headers,
        not_found=f"GitLab branch '{ref}' not found",
        unauthorized="GitLab authentication failed",
    )
    return _extract_repo_archive(archive, provider)


def configure(repository: MongoRepository, chat) -> APIRouter:
    router = APIRouter(prefix="/api", tags=["project-analysis"])

    async def _run_analysis_stream(
        project_files: list[tuple[str, str]], filenames: list[str], limited: bool, owner_id: str
    ):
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
                conversation = repository.create_conversation("Project reflection", owner_id=owner_id)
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
                    owner_id=owner_id,
                )
                repository.update_reflection_state(
                    conversation["id"], result["reflection_state"], owner_id=owner_id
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
    async def analyse(
        http_request: Request,
        files: list[UploadFile] = File(...),
        principal: dict = Depends(require_scope()),
    ):
        if not files:
            raise HTTPException(400, "Select at least one document to analyse")
        owner_id = principal["scope"]
        correlation_id = bind_correlation_id(http_request)

        filenames = [uploaded_file.filename or "project-upload" for uploaded_file in files]
        collected: list[tuple[str, str]] = []
        limited = False
        total_bytes = 0
        collected_chars = 0
        try:
            for file_index, uploaded_file in enumerate(files, start=1):
                content = await uploaded_file.read(MAX_UPLOAD_BYTES + 1)
                total_bytes += len(content)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(413, "Combined uploads exceed the 30 MB limit")
                extracted, file_limited = extract_project(filenames[file_index - 1], content)
                collected.extend(extracted)
                collected_chars += sum(len(text) for _, text in extracted)
                limited |= file_limited
                if len(collected) >= MAX_PROJECT_FILES or collected_chars >= MAX_PROJECT_CHARS:
                    limited = True
                    break
            project_files, limited = _collect_uploaded_files(collected, limited)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        if not project_files:
            raise HTTPException(400, "No readable text was found in the uploads")

        return await _run_analysis_stream(project_files, filenames, limited, owner_id)

    @router.post("/projects/analyse-repo")
    async def analyse_repo(
        request: RepoAnalyseRequest,
        http_request: Request,
        principal: dict = Depends(require_scope()),
    ):
        owner_id = principal["scope"]
        correlation_id = bind_correlation_id(http_request)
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
        return await _run_analysis_stream(bounded, filenames, limited, owner_id)

    return router


def _event(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"