const uploadScreen = document.getElementById("upload-screen");
const chatScreen = document.getElementById("chat-screen");
const messagesEl = document.getElementById("messages");
const form = document.getElementById("chat-form");
const input = document.getElementById("message-input");
const projectFile = document.getElementById("project-file");
const dropZone = document.getElementById("drop-zone");
const repoSection = document.getElementById("repo-section");
const repoUrl = document.getElementById("repo-url");
const repoBranch = document.getElementById("repo-branch");
const repoToken = document.getElementById("repo-token");
const uploadStatus = document.getElementById("upload-status");
const analyseButton = document.getElementById("analyse-button");
const selectedFilesEl = document.getElementById("selected-files");
const agentProgressTemplate = document.getElementById("agent-progress-template");
let activeAgentProgress = null;
let activeUploadRequest = null;
let uploadStageTimer = null;
const chatLoaderTemplate = document.getElementById("chat-loader-template");
let conversationId = null;
let selectedFiles = [];
let analysisInProgress = false;
function repositoryUrlInfo(value) {
  const raw = value.trim();
  if (!raw) return null;
  try {
    const parsed = new URL(raw.includes("://") ? raw : `https://${raw}`);
    if (!["http:", "https:"].includes(parsed.protocol)) return null;
    const host = parsed.hostname.toLowerCase();
    const gitlabHosts = ["gitlab.com", "www.gitlab.com", "git.fhict.nl"];
    const provider = ["github.com", "www.github.com"].includes(host)
      ? "GitHub"
      : gitlabHosts.includes(host) ? "GitLab" : null;
    if (!provider) return null;
    let path = decodeURIComponent(parsed.pathname).replace(/^\/+|\/+$/g, "");
    if (path.endsWith(".git")) path = path.slice(0, -4);
    if (provider === "GitHub") path = path.split("/").slice(0, 2).join("/");
    if (provider === "GitLab" && path.includes("/-/")) path = path.split("/-/")[0];
    return path.split("/").filter(Boolean).length >= 2 ? {provider, url: parsed} : null;
  } catch {
    return null;
  }
}
let sourceMode = "upload";
let repoProvider = null;
let repoVisibility = "public";

const providerGitHub = document.getElementById("provider-github");
const providerGitLab = document.getElementById("provider-gitlab");
const repoProviderSelect = document.getElementById("repo-provider-select");
const repoPublicButton = document.getElementById("repo-public");
const repoPrivateButton = document.getElementById("repo-private");
const repoTokenField = document.getElementById("repo-token-field");
const repoPublicNote = document.getElementById("repo-public-note");
const repoPrivateHelp = document.getElementById("repo-private-help");

const TOKEN_KEY = "tict_auth_token";

function getToken() {
  return sessionStorage.getItem(TOKEN_KEY) || "";
}

function setToken(token) {
  if (token) sessionStorage.setItem(TOKEN_KEY, token);
  else sessionStorage.removeItem(TOKEN_KEY);
}

async function autoLogin() {
  // Background auto-auth for the single-user local UI: no user prompt.
  const response = await fetch("/api/auth/auto-login", {method: "POST"});
  if (!response.ok) throw new Error("Auto-login unavailable.");
  const data = await response.json();
  setToken(data.token);
  return data.token;
}

async function loginWithApiKey(apiKey) {
  const response = await fetch("/api/auth/login", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({api_key: apiKey}),
  });
  if (!response.ok) throw new Error("Login failed: invalid client credentials.");
  const data = await response.json();
  setToken(data.token);
  return data.token;
}

async function ensureSession() {
  if (getToken()) return getToken();
  // Preferred: background auto-login (no prompt). Fall back to the API key.
  try {
    return await autoLogin();
  } catch (_) {
    // Auto-login disabled/not configured: ask for the client key once.
    const entered = window.prompt("This application requires authentication.\nEnter your client API key to obtain a session token:");
    if (!entered) throw new Error("Authentication required.");
    sessionStorage.setItem("tict_browser_api_key", entered);
    return loginWithApiKey(entered);
  }
}

async function ensureSessionAndAttach(headers) {
  if (!getToken()) await ensureSession();
  if (getToken()) headers["Authorization"] = `Bearer ${getToken()}`;
  return headers;
}

async function api(path, options = {}) {
  const headers = {"Content-Type": "application/json", ...(options.headers || {})};
  if (getToken()) headers["Authorization"] = `Bearer ${getToken()}`;
  let response = await fetch(path, {...options, headers});
  if (response.status === 401) {
    try {
      await ensureSession();
      headers["Authorization"] = `Bearer ${getToken()}`;
      response = await fetch(path, {...options, headers});
    } catch (_) { /* fall through to error */ }
  }
  if (!response.ok) throw new Error((await response.json().catch(() => ({}))).detail || "Request failed");
  return response;
}

async function authFetch(url, options = {}) {
  const headers = {...(options.headers || {})};
  if (getToken()) headers["Authorization"] = `Bearer ${getToken()}`;
  let response = await fetch(url, {...options, headers});
  if (response.status === 401) {
    try {
      await ensureSession();
      headers["Authorization"] = `Bearer ${getToken()}`;
      response = await fetch(url, {...options, headers});
    } catch (_) { /* fall through */ }
  }
  return response;
}

function escapeHtml(value) {
  const element = document.createElement("div");
  element.textContent = value;
  return element.innerHTML;
}

function hideReferences(content) {
  return content
    .replace(/\[(?:REF-\d+|citation:[^\]]+|source reference omitted|citation omitted)\]/gi, "")
    .replace(/\[(?:REF-\d*|citation:[^\]]*)$/gi, "")
    .replace(/\s+([,.!?;:])/g, "$1");
}

// Render untrusted/model text by assigning it as textContent and only converting
// newlines into <br> elements ourselves; no HTML from model output is ever parsed.
function setSafeMessageText(element, text) {
  element.textContent = "";
  const lines = String(text ?? "").split("\n");
  lines.forEach((line, index) => {
    if (index > 0) element.appendChild(document.createElement("br"));
    element.appendChild(document.createTextNode(line));
  });
}

function addMessage(role, content) {
  const div = document.createElement("div");
  div.className = `message ${role}`;
  setSafeMessageText(div, hideReferences(String(content ?? "")));
  messagesEl.appendChild(div);
  messagesEl.scrollTop = messagesEl.scrollHeight;
  return div;
}

function resizeInput() {
  input.style.height = "auto";
  input.style.height = `${Math.min(input.scrollHeight, 140)}px`;
  input.style.overflowY = input.scrollHeight > 140 ? "auto" : "hidden";
}

function showChat() {
  uploadScreen.hidden = true;
  chatScreen.hidden = false;
  input.focus();
}

const projectReviewStages = [
  {id: "uploading", title: "Uploading project", detail: "Sending your project files securely"},
  {id: "reading", title: "Reading project files", detail: "Opening and extracting the project content"},
  {id: "checklist", title: "Mapping TICT questions", detail: "Finding checklist points that need evidence"},
  {id: "reasoning", title: "Connecting project details", detail: "Comparing project components with open impact questions"},
  {id: "question", title: "Preparing your first question", detail: "Choosing one focused prompt without giving away the answer"},
];

function addAgentProgress() {
  const card = agentProgressTemplate.content.firstElementChild.cloneNode(true);
  const list = card.querySelector(".agent-steps");
  projectReviewStages.forEach((stage, index) => {
    const item = document.createElement("li");
    item.className = index === 0 ? "active" : "pending";
    item.dataset.stage = stage.id;
    const iconSpan = document.createElement("span");
    iconSpan.className = "agent-step-icon";
    iconSpan.textContent = index === 0 ? "◌" : "·";
    const copySpan = document.createElement("span");
    copySpan.className = "agent-step-copy";
    const titleEl = document.createElement("strong");
    titleEl.textContent = stage.title;
    const detailEl = document.createElement("small");
    detailEl.textContent = stage.detail;
    copySpan.append(titleEl, detailEl);
    const stateSpan = document.createElement("span");
    stateSpan.className = "agent-step-state";
    stateSpan.textContent = index === 0 ? "Working" : "Queued";
    item.append(iconSpan, copySpan, stateSpan);
    list.appendChild(item);
  });
  messagesEl.appendChild(card);
  chatScreen.classList.add("project-review-active");
  messagesEl.scrollTop = messagesEl.scrollHeight;
  activeAgentProgress = card;
  return card;
}

function setAgentProgress(stage, message) {
  if (!activeAgentProgress) return;
  const stageMap = {uploading: 0, reading: 1, checklist: 2, reasoning: 3, question: 4, done: 5};
  if (stageMap[stage] !== undefined) activeAgentProgress.dataset.stageIndex = String(Math.max(Number(activeAgentProgress.dataset.stageIndex || 0), stageMap[stage]));
  const activeIndex = stageMap[stage] ?? 2;
  const effectiveIndex = stage === "done" ? 5 : activeIndex;
  const stateIndex = stageMap[stage] === undefined
    ? Number(activeAgentProgress.dataset.stageIndex || activeIndex)
    : effectiveIndex;
  const steps = [...activeAgentProgress.querySelectorAll(".agent-steps li")];
  steps.forEach((item, index) => {
    const state = index < stateIndex ? "complete" : index === stateIndex ? "active" : "pending";
    item.classList.remove("complete", "active", "pending");
    item.classList.add(state);
    item.querySelector(".agent-step-icon").textContent = state === "complete" ? "✓" : state === "active" ? "◌" : "·";
    item.querySelector(".agent-step-state").textContent = state === "complete" ? "Done" : state === "active" ? "Working" : "Queued";
  });
  const current = steps[Math.min(stateIndex, steps.length - 1)];
  activeAgentProgress.querySelector(".agent-current").textContent = message || current.querySelector("strong").textContent;
  if (stage === "done") {
    activeAgentProgress.classList.add("finished");
    activeAgentProgress.querySelector("strong").textContent = "Project review complete";
    steps.forEach((item) => {
      item.classList.remove("active", "pending");
      item.classList.add("complete");
      item.querySelector(".agent-step-icon").textContent = "✓";
      item.querySelector(".agent-step-state").textContent = "Done";
    });
    activeAgentProgress.querySelector(".agent-current").textContent = message || "Your reflection question is ready";
  }
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

function finishAgentProgress(message, isError = false) {
  if (!activeAgentProgress) return;
  const card = activeAgentProgress;
  card.classList.add(isError ? "failed" : "finished");
  if (!isError) {
    card.querySelector(".agent-current").textContent = message;
    return;
  }
  card.querySelector(".agent-summary strong").textContent = "Project review failed";
  card.querySelector(".agent-current").textContent = message;
  const steps = [...card.querySelectorAll(".agent-steps li")];
  // Freeze the step list: keep completed steps green, mark the step that was running as
  // failed (X) and show the remaining steps as skipped so it is obvious the run stopped.
  let failureMarked = false;
  steps.forEach((item) => {
    const previous = item.classList.contains("complete")
      ? "complete"
      : item.classList.contains("active")
        ? "active"
        : "pending";
    item.classList.remove("complete", "active", "pending", "failed", "skipped");
    const icon = item.querySelector(".agent-step-icon");
    const state = item.querySelector(".agent-step-state");
    if (previous === "complete" && !failureMarked) {
      item.classList.add("complete");
      icon.textContent = "✓";
      state.textContent = "Done";
    } else if (!failureMarked) {
      item.classList.add("failed");
      icon.textContent = "✕";
      state.textContent = "Failed";
      failureMarked = true;
    } else {
      item.classList.add("skipped");
      icon.textContent = "·";
      state.textContent = "Skipped";
    }
  });
}

function addInitialQuestion(content) {
  chatScreen.classList.remove("project-review-active");
  if (activeAgentProgress) {
    activeAgentProgress.classList.add("finished");
    activeAgentProgress.querySelector("strong").textContent = "Project review complete";
    activeAgentProgress.querySelector(".agent-current").textContent = "Ready for your reflection.";
    activeAgentProgress = null;
  }
  addMessage("assistant", content);
}

function showUpload() {
  conversationId = null;
  messagesEl.innerHTML = "";
  chatScreen.hidden = true;
  uploadScreen.hidden = false;
  input.value = "";
  resizeInput();
  projectFile.disabled = false;
  repoUrl.disabled = false;
  repoBranch.disabled = false;
  repoToken.disabled = false;
  analysisInProgress = false;
  if (activeUploadRequest) activeUploadRequest.abort();
  activeUploadRequest = null;
  activeAgentProgress = null;
  updateSelectedFiles([]);
  projectFile.value = "";
  repoUrl.value = "";
  repoBranch.value = "";
  repoToken.value = "";
  repoProvider = null;
  selectVisibility("public");
  providerGitHub.classList.remove("active");
  providerGitLab.classList.remove("active");
  providerGitHub.setAttribute("aria-checked", "false");
  providerGitLab.setAttribute("aria-checked", "false");
  repoProviderSelect.hidden = true;
  repoSection.hidden = true;
  analyseButton.disabled = true;
  uploadStatus.textContent = "Your files are processed securely for this analysis.";
  uploadScreen.scrollTop = 0;
}

function readableSize(bytes) {
  if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function updateSelectedFiles(files) {
  if (analysisInProgress) return;
  selectedFiles = Array.from(files || []);
  selectedFilesEl.innerHTML = "";
  if (!selectedFiles.length) {
    selectedFilesEl.hidden = true;
    analyseButton.disabled = true;
    return;
  }

  selectedFilesEl.hidden = false;
  selectedFiles.forEach((file) => {
    const row = document.createElement("div");
    row.className = "selected-file";
    const icon = document.createElement("span");
    icon.className = "file-icon";
    icon.setAttribute("aria-hidden", "true");
    icon.textContent = file.name.toLowerCase().endsWith(".zip") ? "ZIP" : "FILE";
    const meta = document.createElement("span");
    meta.className = "file-meta";
    const nameEl = document.createElement("strong");
    nameEl.textContent = file.name;
    const sizeEl = document.createElement("small");
    sizeEl.textContent = readableSize(file.size);
    meta.append(nameEl, sizeEl);
    row.append(icon, meta);
    selectedFilesEl.appendChild(row);
  });
  analyseButton.disabled = false;
  uploadStatus.textContent = `${selectedFiles.length} file${selectedFiles.length === 1 ? "" : "s"} ready for analysis.`;
}

form.onsubmit = async (event) => {
  event.preventDefault();
  const message = input.value.trim();
  if (!message) return;
  if (!conversationId) return;
  addMessage("user", message);
  input.value = "";
  resizeInput();
  const assistantDiv = document.createElement("div");
  assistantDiv.className = "message assistant thinking-message";
  const loader = chatLoaderTemplate.cloneNode(true);
  loader.removeAttribute("id");
  loader.hidden = false;
  assistantDiv.appendChild(loader);
  messagesEl.appendChild(assistantDiv);
  messagesEl.scrollTop = messagesEl.scrollHeight;
  const thinkingCopy = assistantDiv.querySelector(".loader-copy");
  const responseStages = [
    "Reading your answer…",
    "Comparing your reasoning with the open TICT questions…",
    "Considering what to ask next…",
  ];
  let responseStageIndex = 0;
  const responseProgressTimer = setInterval(() => {
    if (thinkingCopy && assistantDiv.classList.contains("thinking-message")) {
      thinkingCopy.querySelector("small").textContent = responseStages[responseStageIndex % responseStages.length];
      responseStageIndex += 1;
    }
  }, 3200);
  try {
    let response = await authFetch("/api/chat/stream", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({conversation_id: conversationId, message}),
    });
    if (response.status === 401) {
      await ensureSession();
      response = await authFetch("/api/chat/stream", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({conversation_id: conversationId, message}),
      });
    }
    if (!response.ok) throw new Error("The assistant request failed.");
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let text = "";
    while (true) {
      const {done, value} = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, {stream: true});
      const parts = buffer.split("\n\n");
      buffer = parts.pop();
      for (const part of parts) {
        if (!part.startsWith("data: ")) continue;
        const data = JSON.parse(part.slice(6));
        if (data.progress && thinkingCopy) {
          thinkingCopy.querySelector("small").textContent = data.progress.message || "Thinking it through…";
        }
        if (data.token) {
          text += data.token;
          assistantDiv.classList.remove("thinking-message");
          setSafeMessageText(assistantDiv, hideReferences(text));
          messagesEl.scrollTop = messagesEl.scrollHeight;
        }
        if (data.error) throw new Error(data.error);
      }
    }
    assistantDiv.classList.remove("thinking-message");
    setSafeMessageText(assistantDiv, hideReferences(text));
  } catch (error) {
    assistantDiv.classList.remove("thinking-message");
    assistantDiv.textContent = error.message;
  } finally {
    clearInterval(responseProgressTimer);
  }
};

projectFile.addEventListener("change", () => updateSelectedFiles(projectFile.files));
["dragenter", "dragover"].forEach((eventName) => {
  dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropZone.classList.add("drag-over");
  });
});
["dragleave", "dragend", "drop"].forEach((eventName) => {
  dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropZone.classList.remove("drag-over");
  });
});
dropZone.addEventListener("drop", (event) => updateSelectedFiles(event.dataTransfer.files));

const modeUpload = document.getElementById("mode-upload");
const modeRepo = document.getElementById("mode-repo");

function setSourceMode(mode) {
  sourceMode = mode;
  const isRepo = mode === "repo";
  modeUpload.classList.toggle("active", !isRepo);
  modeRepo.classList.toggle("active", isRepo);
  modeUpload.setAttribute("aria-checked", String(!isRepo));
  modeRepo.setAttribute("aria-checked", String(isRepo));
  dropZone.hidden = isRepo;
  if (!isRepo) {
    repoProvider = null;
    selectVisibility("public");
    providerGitHub.classList.remove("active");
    providerGitLab.classList.remove("active");
    providerGitHub.setAttribute("aria-checked", "false");
    providerGitLab.setAttribute("aria-checked", "false");
  }
  repoProviderSelect.hidden = !isRepo;
  repoSection.hidden = !isRepo || repoProvider === null;
  projectFile.disabled = isRepo;
  updateSelectedFiles([]);
  analyseButton.disabled = true;
  uploadStatus.textContent = isRepo && repoProvider
    ? `Enter a ${repoProvider} repository URL to analyse.`
    : isRepo
      ? "Select GitHub or GitLab to connect a repository."
      : "Your files are processed securely for this analysis.";
}

modeUpload.addEventListener("click", () => setSourceMode("upload"));
modeRepo.addEventListener("click", () => setSourceMode("repo"));

function selectProvider(provider) {
  repoProvider = provider;
  providerGitHub.classList.toggle("active", provider === "GitHub");
  providerGitLab.classList.toggle("active", provider === "GitLab");
  providerGitHub.setAttribute("aria-checked", String(provider === "GitHub"));
  providerGitLab.setAttribute("aria-checked", String(provider === "GitLab"));
  repoProviderSelect.hidden = false;
  repoSection.hidden = false;
  repoUrl.placeholder = provider === "GitHub"
    ? "https://github.com/owner/repo"
    : "https://gitlab.com/group/project or https://git.fhict.nl/group/project";
  const stepCreate = document.getElementById("token-step-create-text");
  const stepScope = document.getElementById("token-step-scope-text");
  if (stepCreate && stepScope) {
    if (provider === "GitLab") {
      stepCreate.innerHTML = "On GitLab: <em>Preferences → Access tokens</em> (or <em>User settings → Access tokens</em>). Add a token for this project.";
      stepScope.innerHTML = "<em>read_repository</em> is enough for private projects.";
    } else {
      stepCreate.innerHTML = "On GitHub: <em>Settings → Developer settings → Personal access tokens</em>. Choose a <em>fine-grained</em> token for this repository.";
      stepScope.innerHTML = "<em>Contents: Read-only</em> is enough (or the <em>repo</em> scope on a classic token).";
    }
  }
  uploadStatus.textContent = `Enter a ${provider} repository URL to analyse.`;
  validateRepoForm();
}

providerGitHub.addEventListener("click", () => selectProvider("GitHub"));
providerGitLab.addEventListener("click", () => selectProvider("GitLab"));

function selectVisibility(visibility) {
  repoVisibility = visibility === "private" ? "private" : "public";
  const isPrivate = repoVisibility === "private";
  repoPublicButton.classList.toggle("active", !isPrivate);
  repoPrivateButton.classList.toggle("active", isPrivate);
  repoPublicButton.setAttribute("aria-checked", String(!isPrivate));
  repoPrivateButton.setAttribute("aria-checked", String(isPrivate));
  repoTokenField.hidden = !isPrivate;
  repoPublicNote.hidden = isPrivate;
  repoPrivateHelp.hidden = !isPrivate;
  repoToken.required = isPrivate;
  if (!isPrivate) repoToken.value = "";
  validateRepoForm();
}

repoPublicButton.addEventListener("click", () => selectVisibility("public"));
repoPrivateButton.addEventListener("click", () => selectVisibility("private"));

function validateRepoForm() {
  const info = repositoryUrlInfo(repoUrl.value);
  const valid = Boolean(info && info.provider === repoProvider);
  const needsToken = repoVisibility === "private";
  const hasToken = Boolean(repoToken.value.trim());
  const wasDisabled = analyseButton.disabled;
  analyseButton.disabled = !valid || (needsToken && !hasToken) || analysisInProgress;
  if (info && repoProvider && info.provider !== repoProvider) {
    uploadStatus.textContent = `You selected ${repoProvider}; choose ${info.provider} to analyse this URL.`;
  } else if (valid && needsToken && !hasToken) {
    uploadStatus.textContent = `Private repository: add an access token or switch to Public repository.`;
  } else if (valid) {
    uploadStatus.textContent = `Ready to analyse this ${info.provider} repository.`;
  }
  if (valid && wasDisabled && !analysisInProgress) {
    // Make sure the enable action is actually visible on short screens.
    requestAnimationFrame(() => analyseButton.scrollIntoView({block: "nearest", behavior: "smooth"}));
  }
  return valid;
}

repoUrl.addEventListener("input", validateRepoForm);
repoBranch.addEventListener("input", validateRepoForm);
repoToken.addEventListener("input", validateRepoForm);

async function startRepoReview() {
  if (analysisInProgress) return;
  const url = repoUrl.value.trim();
  const urlInfo = repositoryUrlInfo(url);
  if (!urlInfo || urlInfo.provider !== repoProvider) return;
  analysisInProgress = true;
  analyseButton.disabled = true;
  repoUrl.disabled = true;
  repoBranch.disabled = true;
  repoToken.disabled = true;
  showChat();
  messagesEl.innerHTML = "";
  addAgentProgress();
  setAgentProgress("uploading", `Fetching ${repoProvider} repository…`);
  uploadStatus.textContent = `Your ${repoProvider} repository is being fetched and analysed…`;
  try {
    const result = await new Promise((resolve, reject) => {
      const controller = new AbortController();
      activeUploadRequest = { abort: () => controller.abort() };
      authFetch("/api/projects/analyse-repo", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({
          repo_url: url,
          branch: repoBranch.value.trim() || undefined,
          access_token: repoVisibility === "private" ? repoToken.value.trim() || undefined : undefined,
        }),
        signal: controller.signal,
      }).then(async (response) => {
        if (!response.ok) {
          const errData = await response.json().catch(() => ({}));
          throw new Error(errData.detail || `Repository analysis failed (${response.status})`);
        }
        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";
        let streamedResult = null;
        let streamedError = null;
        while (true) {
          const {done, value} = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, {stream: true});
          const parts = buffer.split("\n\n");
          buffer = parts.pop();
          for (const part of parts) {
            if (!part.startsWith("data: ")) continue;
            let payload;
            try {
              payload = JSON.parse(part.slice(6));
            } catch {
              continue;
            }
            if (payload.progress) {
              setAgentProgress(payload.progress.stage, payload.progress.message);
              const stageIndex = {reading: 1, checklist: 2, reasoning: 3, question: 4}[payload.progress.stage];
              const step = stageIndex === undefined ? null : activeAgentProgress?.querySelectorAll(".agent-steps li")[stageIndex];
              if (step && payload.progress.stage === "checklist") step.querySelector("small").textContent = "Comparing repository evidence with TICT questions";
              if (step && payload.progress.stage === "reasoning") step.querySelector("small").textContent = "Assessing checklist coverage and repository impacts";
              if (step && payload.progress.stage === "question") step.querySelector("small").textContent = "Shaping an open-ended question from repository code";
            }
            if (payload.error) streamedError = new Error(payload.error);
            if (payload.result) streamedResult = payload.result;
          }
        }
        if (streamedError) {
          reject(streamedError);
          return;
        }
        if (streamedResult) {
          resolve(streamedResult);
          return;
        }
        reject(new Error("The repository analysis stream ended before it returned a result"));
      }).catch((error) => {
        if (error.name === "AbortError") {
          reject(new Error("Repository analysis was interrupted"));
        } else {
          reject(error);
        }
      });
    });
    activeUploadRequest = null;
    analysisInProgress = false;
    conversationId = result.conversation.id;
    setAgentProgress("done", "Repository review complete");
    addInitialQuestion(result.message.content);
    input.focus();
  } catch (error) {
    activeUploadRequest = null;
    analysisInProgress = false;
    chatScreen.classList.remove("project-review-active");
    if (activeAgentProgress) finishAgentProgress(error.message, true);
    const errorMessage = addMessage("assistant", `I couldn't finish reviewing that repository: ${error.message}`);
    const retryButton = document.createElement("button");
    retryButton.type = "button";
    retryButton.className = "agent-retry-button";
    retryButton.textContent = "Try another repository";
    retryButton.onclick = () => { showUpload(); setSourceMode("repo"); };
    errorMessage.appendChild(retryButton);
    analyseButton.disabled = false;
    repoUrl.disabled = false;
    repoBranch.disabled = false;
    repoToken.disabled = false;
  }
}

async function startProjectReview() {
  if (analysisInProgress) return;
  if (sourceMode === "repo") {
    return startRepoReview();
  }
  if (selectedFiles.length === 0) return;
  analysisInProgress = true;
  analyseButton.disabled = true;
  projectFile.disabled = true;
  showChat();
  messagesEl.innerHTML = "";
  addAgentProgress();
  setAgentProgress("uploading", "Uploading your project files…");
  uploadStatus.textContent = "Your project is being securely uploaded and analysed…";
  const body = new FormData();
  selectedFiles.forEach((file) => body.append("files", file));
  try {
    await ensureSession();
    const result = await new Promise((resolve, reject) => {
      const request = new XMLHttpRequest();
      activeUploadRequest = request;

      request.open("POST", "/api/projects/analyse");
      request.setRequestHeader("Accept", "application/json");
      if (getToken()) request.setRequestHeader("Authorization", `Bearer ${getToken()}`);
      request.upload.onprogress = (event) => {
        if (!event.lengthComputable) return;
        const percent = Math.round((event.loaded / event.total) * 100);
        setAgentProgress("uploading", `Uploading your project files… ${percent}%`);
      };
      request.upload.onload = () => {
        setAgentProgress("reading", "Upload received; extracting project files…");
        const steps = activeAgentProgress?.querySelectorAll(".agent-steps li");
        if (steps?.[1]) steps[1].querySelector("small").textContent = "Inspecting archive structure and source code";
      };
      request.upload.onerror = () => reject(new Error("The file upload did not complete. Please retry the upload."));

      let streamedResult = null;
      let streamedError = null;
      let processedResponseLength = 0;
      let eventBuffer = "";
      const consumeProgressEvents = (chunk, flush = false) => {
        eventBuffer += chunk;
        const events = eventBuffer.split(/(?:\r\n|\n|\r){2}/);
        eventBuffer = flush ? "" : events.pop();
        if (flush && eventBuffer) events.push(eventBuffer);
        for (const event of events) {
          const dataLine = event.split(/\r?\n/).find((line) => line.startsWith("data:"));
          if (!dataLine) continue;
          let payload;
          try {
            payload = JSON.parse(dataLine.slice(5).trim());
          } catch {
            continue;
          }
          if (payload.progress) {
            setAgentProgress(payload.progress.stage, payload.progress.message);
            const stageIndex = {reading: 1, checklist: 2, reasoning: 3, question: 4}[payload.progress.stage];
            const step = stageIndex === undefined ? null : activeAgentProgress?.querySelectorAll(".agent-steps li")[stageIndex];
            if (step && payload.progress.stage === "checklist") step.querySelector("small").textContent = "Comparing evidence with canonical TICT questions";
            if (step && payload.progress.stage === "reasoning") step.querySelector("small").textContent = "Assessing checklist coverage and project impacts";
            if (step && payload.progress.stage === "question") step.querySelector("small").textContent = "Shaping an open-ended question from a project detail";
          }
          if (payload.error) streamedError = new Error(payload.error);
          if (payload.result) streamedResult = payload.result;
        }
      };
      request.onprogress = () => {
        const fresh = (request.responseText || "").slice(processedResponseLength);
        processedResponseLength = request.responseText.length;
        if (fresh) consumeProgressEvents(fresh);
      };
      request.onload = () => {
        if (request.status === 401) {
          // Token missing/expired: re-authenticate and retry the upload once.
          ensureSession().then(() => {
            analysisInProgress = false;
            analyseButton.disabled = false;
            projectFile.disabled = false;
            startProjectReview();
          }).catch(() => reject(new Error("Authentication required.")));
          return;
        }
        consumeProgressEvents((request.responseText || "").slice(processedResponseLength) + "\n\n", true);
        if (streamedError) {
          reject(streamedError);
          return;
        }
        if (streamedResult) {
          resolve(streamedResult);
          return;
        }
        const rawResponse = request.responseText || "";
        let data = null;
        const eventPayloads = [...rawResponse.matchAll(/^data:\s*(.+)$/gm)].map((match) => match[1].trim());
        if (/^\s*data:/.test(rawResponse)) {
          for (const payload of eventPayloads) {
            let eventData;
            try {
              eventData = JSON.parse(payload);
            } catch {
              continue;
            }
            if (eventData.progress) setAgentProgress(eventData.progress.stage, eventData.progress.message);
            if (eventData.error) {
              reject(new Error(eventData.error));
              return;
            }
            if (eventData.result) data = eventData.result;
          }
          if (!data) {
            reject(new Error("The analysis stream ended before it returned a project result"));
            return;
          }
        } else {
          try {
            data = rawResponse ? JSON.parse(rawResponse) : null;
          } catch {
            reject(new Error("The analysis service returned an unreadable response"));
            return;
          }
        }
        if (request.status < 200 || request.status >= 300) {
          reject(new Error(data?.detail || `Project analysis failed (${request.status})`));
        } else if (!data || !data.conversation || !data.message) {
          reject(new Error("The server returned an incomplete project analysis"));
        } else {
          resolve(data);
        }
      };
      request.onerror = () => reject(new Error("Could not connect to the project analysis service"));
      request.onabort = () => {
        if (analysisInProgress) reject(new Error("Project analysis was interrupted"));
      };
      request.ontimeout = () => reject(new Error("Project analysis took too long. Please try again."));
      request.timeout = 10 * 60 * 1000;
      request.send(body);
    });
    const data = result;
    activeUploadRequest = null;
    analysisInProgress = false;
    conversationId = data.conversation.id;
    setAgentProgress("done", "Project review complete");
    addInitialQuestion(data.message.content);
    input.focus();
  } catch (error) {
    activeUploadRequest = null;
    analysisInProgress = false;
    chatScreen.classList.remove("project-review-active");
    if (activeAgentProgress) finishAgentProgress(error.message, true);
    const errorMessage = addMessage("assistant", `I couldn't finish reviewing that project: ${error.message}`);
    const retryButton = document.createElement("button");
    retryButton.type = "button";
    retryButton.className = "agent-retry-button";
    retryButton.textContent = "Choose another file";
    retryButton.onclick = showUpload;
    errorMessage.appendChild(retryButton);
    analyseButton.disabled = false;
    projectFile.disabled = false;
  }
}

analyseButton.onclick = () => {
  if (sourceMode === "repo") {
    startRepoReview();
  } else {
    startProjectReview();
  }
};
document.getElementById("new-project").onclick = showUpload;
input.addEventListener("input", resizeInput);
input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    form.requestSubmit();
  }
});

const landingHealthButton = document.getElementById("landing-health-button");
const healthPanel = document.getElementById("health-panel");
async function checkHealth() {
  try {
    const response = await fetch("/api/health");
    const data = await response.json();
    const healthy = data.backend && data.ollama && data.embedding_model && data.chat_model && data.qdrant;
    document.getElementById("landing-health-dot").style.background = healthy ? "#36a269" : "#d6a23b";
    document.getElementById("landing-health-label").textContent = healthy ? "Systems ready" : "Needs attention";
    healthPanel.innerHTML = "";
    Object.entries(data).forEach(([key, value]) => {
      const row = document.createElement("div");
      row.className = "health-row";
      const keyEl = document.createElement("span");
      keyEl.textContent = key.replaceAll("_", " ");
      const valueEl = document.createElement("strong");
      valueEl.textContent = value === true ? "Ready" : value === false ? "Unavailable" : String(value);
      row.append(keyEl, valueEl);
      healthPanel.appendChild(row);
    });
  } catch {
    document.getElementById("landing-health-label").textContent = "Backend unavailable";
  }
}
landingHealthButton.onclick = () => { healthPanel.hidden = !healthPanel.hidden; };
checkHealth();
setInterval(checkHealth, 30000);
