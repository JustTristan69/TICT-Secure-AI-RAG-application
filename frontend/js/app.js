const uploadScreen = document.getElementById("upload-screen");
const chatScreen = document.getElementById("chat-screen");
const messagesEl = document.getElementById("messages");
const form = document.getElementById("chat-form");
const input = document.getElementById("message-input");
const projectFile = document.getElementById("project-file");
const dropZone = document.getElementById("drop-zone");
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

async function api(path, options = {}) {
  const response = await fetch(path, {
    ...options,
    headers: {"Content-Type": "application/json", ...(options.headers || {})},
  });
  if (!response.ok) throw new Error((await response.json()).detail || "Request failed");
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

function addMessage(role, content) {
  const div = document.createElement("div");
  div.className = `message ${role}`;
  div.innerHTML = escapeHtml(hideReferences(content)).replace(/\n/g, "<br>");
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
    item.innerHTML = `<span class="agent-step-icon">${index === 0 ? "◌" : "·"}</span><span class="agent-step-copy"><strong>${escapeHtml(stage.title)}</strong><small>${escapeHtml(stage.detail)}</small></span><span class="agent-step-state">${index === 0 ? "Working" : "Queued"}</span>`;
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
  activeAgentProgress.classList.add(isError ? "failed" : "finished");
  activeAgentProgress.querySelector(".agent-current").textContent = message;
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
  analysisInProgress = false;
  if (activeUploadRequest) activeUploadRequest.abort();
  activeUploadRequest = null;
  activeAgentProgress = null;
  updateSelectedFiles([]);
  projectFile.value = "";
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
    row.innerHTML = `<span class="file-icon" aria-hidden="true">${escapeHtml(file.name.toLowerCase().endsWith(".zip") ? "ZIP" : "FILE")}</span><span class="file-meta"><strong>${escapeHtml(file.name)}</strong><small>${readableSize(file.size)}</small></span>`;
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
    const response = await fetch("/api/chat/stream", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({conversation_id: conversationId, message}),
    });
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
          assistantDiv.innerHTML = escapeHtml(hideReferences(text)).replace(/\n/g, "<br>");
          messagesEl.scrollTop = messagesEl.scrollHeight;
        }
        if (data.error) throw new Error(data.error);
      }
    }
    assistantDiv.classList.remove("thinking-message");
    assistantDiv.innerHTML = escapeHtml(hideReferences(text)).replace(/\n/g, "<br>");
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

async function startProjectReview() {
  if (analysisInProgress || selectedFiles.length === 0) return;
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
    const result = await new Promise((resolve, reject) => {
      const request = new XMLHttpRequest();
      activeUploadRequest = request;

      request.open("POST", "/api/projects/analyse");
      request.setRequestHeader("Accept", "application/json");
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

analyseButton.onclick = startProjectReview;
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
    healthPanel.innerHTML = Object.entries(data).map(([key, value]) =>
      `<div class="health-row"><span>${escapeHtml(key.replaceAll("_", " "))}</span><strong>${value === true ? "Ready" : value === false ? "Unavailable" : escapeHtml(String(value))}</strong></div>`
    ).join("");
  } catch {
    document.getElementById("landing-health-label").textContent = "Backend unavailable";
  }
}
landingHealthButton.onclick = () => { healthPanel.hidden = !healthPanel.hidden; };
checkHealth();
setInterval(checkHealth, 30000);
