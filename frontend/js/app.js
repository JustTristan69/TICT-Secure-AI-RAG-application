const messagesEl = document.getElementById("messages");
const form = document.getElementById("chat-form");
const input = document.getElementById("message-input");
const conversationList = document.getElementById("conversation-list");
let conversationId = null;
let activeSources = [];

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

function normalizeCitations(content, sources) {
  const uniqueSources = [];
  const sourcesByIdentity = new Map();
  const referenceMap = new Map();
  for (const source of sources) {
    const identityValue = source.source_document_id
      || source.source_id
      || source.original_record_id
      || source.source_file
      || source.url
      || source.reference_id;
    const identity = `${source.source_collection || ""}:${identityValue}`;
    const existing = sourcesByIdentity.get(identity);
    if (existing) {
      referenceMap.set(source.reference_id, existing.reference_id);
    } else {
      sourcesByIdentity.set(identity, source);
      uniqueSources.push(source);
      referenceMap.set(source.reference_id, source.reference_id);
    }
  }

  const seenReferences = new Set();
  const normalizedContent = content.replace(/\[(REF-\d+)\]/g, (match, reference) => {
    const canonicalReference = referenceMap.get(reference) || reference;
    if (seenReferences.has(canonicalReference)) return "";
    seenReferences.add(canonicalReference);
    return `[${canonicalReference}]`;
  });
  return {content: normalizedContent, sources: uniqueSources};
}

function addSourceChips(message, sources) {
  if (!sources.length) return;
  const sourceRow = document.createElement("div");
  sourceRow.className = "sources";
  sources.forEach((source) => {
    const chip = source.url ? document.createElement("a") : document.createElement("span");
    if (source.url) chip.href = source.url;
    chip.className = "source-chip";
    chip.target = "_blank";
    chip.rel = "noopener";
    chip.textContent = `${source.reference_id}: ${source.title}`;
    sourceRow.appendChild(chip);
  });
  message.appendChild(sourceRow);
}

function addMessage(role, content, sources = []) {
  const normalized = normalizeCitations(content, sources);
  const div = document.createElement("div");
  div.className = `message ${role}`;
  div.innerHTML = escapeHtml(normalized.content).replace(/\n/g, "<br>");
  addSourceChips(div, normalized.sources);
  messagesEl.appendChild(div);
  messagesEl.scrollTop = messagesEl.scrollHeight;
  return div;
}

function resizeInput() {
  input.style.height = "auto";
  input.style.height = `${Math.min(input.scrollHeight, 140)}px`;
  input.style.overflowY = input.scrollHeight > 140 ? "auto" : "hidden";
}

async function createConversation() {
  const response = await api("/api/conversations", {
    method: "POST",
    body: JSON.stringify({title: "New conversation"}),
  });
  const conversation = await response.json();
  conversationId = conversation.id;
  messagesEl.innerHTML = "";
  addMessage("assistant", "What technology or TICT topic would you like to reflect on?");
  await loadConversations();
}

async function loadConversations() {
  const response = await api("/api/conversations");
  const data = await response.json();
  conversationList.innerHTML = "";
  data.conversations.forEach((conversation) => {
    const button = document.createElement("button");
    button.className = `conversation-item${conversation.id === conversationId ? " active" : ""}`;
    button.textContent = conversation.title;
    button.onclick = () => openConversation(conversation.id);
    conversationList.appendChild(button);
  });
}

async function openConversation(id) {
  conversationId = id;
  const response = await api(`/api/conversations/${id}`);
  const data = await response.json();
  messagesEl.innerHTML = "";
  data.messages.forEach((message) => addMessage(message.role, message.content, message.sources || []));
  await loadConversations();
}

form.onsubmit = async (event) => {
  event.preventDefault();
  const message = input.value.trim();
  if (!message) return;
  if (!conversationId) await createConversation();
  addMessage("user", message);
  input.value = "";
  resizeInput();
  activeSources = [];
  const assistantDiv = addMessage("assistant", "Thinking...");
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
    assistantDiv.textContent = "";
    while (true) {
      const {done, value} = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, {stream: true});
      const parts = buffer.split("\n\n");
      buffer = parts.pop();
      for (const part of parts) {
        if (!part.startsWith("data: ")) continue;
        const data = JSON.parse(part.slice(6));
        if (data.token) {
          text += data.token;
          assistantDiv.textContent = text;
          messagesEl.scrollTop = messagesEl.scrollHeight;
        }
        if (data.done) activeSources = data.sources || [];
        if (data.error) throw new Error(data.error);
      }
    }
    const normalized = normalizeCitations(text, activeSources);
    assistantDiv.innerHTML = escapeHtml(normalized.content).replace(/\n/g, "<br>");
    addSourceChips(assistantDiv, normalized.sources);
  } catch (error) {
    assistantDiv.textContent = error.message;
  }
  await loadConversations();
};

document.getElementById("new-conversation").onclick = createConversation;
document.getElementById("direct-button").onclick = () => {
  input.value = "Give me the direct answer. " + input.value;
  resizeInput();
  input.focus();
};
input.addEventListener("input", resizeInput);
input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    form.requestSubmit();
  }
});

const healthButton = document.getElementById("health-button");
const healthPanel = document.getElementById("health-panel");
async function checkHealth() {
  try {
    const response = await fetch("/api/health");
    const data = await response.json();
    const healthy = data.backend && data.ollama && data.embedding_model && data.chat_model && data.qdrant;
    document.getElementById("health-dot").style.background = healthy ? "#36a269" : "#d6a23b";
    document.getElementById("health-label").textContent = healthy ? "Systems ready" : "Needs attention";
    healthPanel.innerHTML = Object.entries(data).map(([key, value]) =>
      `<div class="health-row"><span>${escapeHtml(key.replaceAll("_", " "))}</span><strong>${value === true ? "Ready" : value === false ? "Unavailable" : escapeHtml(String(value))}</strong></div>`
    ).join("");
  } catch {
    document.getElementById("health-label").textContent = "Backend unavailable";
  }
}
healthButton.onclick = () => { healthPanel.hidden = !healthPanel.hidden; };
checkHealth();
setInterval(checkHealth, 30000);
createConversation();
