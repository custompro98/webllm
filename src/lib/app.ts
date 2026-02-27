import { ChatEngine, type ChatMessage, type InitProgress } from "./chat-engine";

// ---------------------------------------------------------------------------
// DOM references
// ---------------------------------------------------------------------------

const $ = <T extends HTMLElement>(sel: string) => document.querySelector<T>(sel)!;

const messagesEl = $<HTMLDivElement>("#messages");
const inputEl = $<HTMLTextAreaElement>("#chat-input");
const sendBtn = $<HTMLButtonElement>("#send-btn");
const progressBar = $<HTMLDivElement>("#progress-bar");
const progressText = $<HTMLDivElement>("#progress-text");
const progressContainer = $<HTMLDivElement>("#progress-container");
const mcpUrlInput = $<HTMLInputElement>("#mcp-url");
const mcpConnectBtn = $<HTMLButtonElement>("#mcp-connect-btn");
const mcpStatus = $<HTMLSpanElement>("#mcp-status");
const resetBtn = $<HTMLButtonElement>("#reset-btn");
const toastContainer = $<HTMLDivElement>("#toast-container");

// ---------------------------------------------------------------------------
// Toast notifications
// ---------------------------------------------------------------------------

function showToast(text: string, type: "info" | "success" | "error" = "info") {
  const toast = document.createElement("div");
  toast.className = `toast toast-${type}`;
  toast.textContent = text;
  toastContainer.appendChild(toast);

  // Trigger enter animation
  requestAnimationFrame(() => toast.classList.add("toast-visible"));

  // Auto-dismiss
  setTimeout(() => {
    toast.classList.remove("toast-visible");
    toast.addEventListener("transitionend", () => toast.remove());
  }, 4000);
}

// ---------------------------------------------------------------------------
// Chat Engine
// ---------------------------------------------------------------------------

const engine = new ChatEngine({
  onInitProgress(p: InitProgress) {
    progressContainer.style.display = "block";
    progressBar.style.width = `${Math.round(p.progress * 100)}%`;
    progressText.textContent = p.text;

    if (p.progress >= 1) {
      setTimeout(() => {
        progressContainer.style.display = "none";
        inputEl.disabled = false;
        sendBtn.disabled = false;
        inputEl.focus();
      }, 500);
    }
  },

  onMessageUpdate(messages: ChatMessage[]) {
    renderMessages(messages);
  },

  onGenerating(isGenerating: boolean) {
    inputEl.disabled = isGenerating;
    sendBtn.disabled = isGenerating;
    if (!isGenerating) inputEl.focus();
  },

  onError(error: string) {
    appendSystemMessage(`Error: ${error}`);
  },

  onMcpStatus(status: string) {
    mcpStatus.textContent = status;
  },

  onToolCall(name: string, _args: Record<string, unknown>) {
    showToast(`Calling tool: ${name}`, "info");
  },

  onToolResult(name: string, _result: string, isError: boolean) {
    if (isError) {
      showToast(`Tool failed: ${name}`, "error");
    } else {
      showToast(`Tool completed: ${name}`, "success");
    }
  },
});

// ---------------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------------

function renderMessages(messages: ChatMessage[]) {
  messagesEl.innerHTML = "";
  for (const msg of messages) {
    const el = document.createElement("div");
    el.className = `message message-${msg.role}`;

    if (msg.role === "user") {
      el.innerHTML = `<div class="message-label">You</div><div class="message-body">${escapeHtml(msg.content)}</div>`;
    } else if (msg.role === "assistant") {
      let body = escapeHtml(msg.content);
      if (msg.toolCalls && msg.toolCalls.length > 0) {
        body += `<div class="tool-calls">`;
        for (const tc of msg.toolCalls) {
          body += `<div class="tool-call"><span class="tool-call-name">${escapeHtml(tc.name)}</span><pre class="tool-call-args">${escapeHtml(formatJson(tc.arguments))}</pre></div>`;
        }
        body += `</div>`;
      }
      el.innerHTML = `<div class="message-label">Assistant</div><div class="message-body">${body || '<span class="typing">...</span>'}</div>`;
    } else if (msg.role === "tool") {
      const status = msg.isError ? "failed" : "succeeded";
      const statusClass = msg.isError ? "tool-status-error" : "tool-status-success";
      el.innerHTML = `<div class="message-label">Tool: ${escapeHtml(msg.name ?? "unknown")}</div><div class="message-body"><span class="${statusClass}">${status}</span></div>`;
    }

    messagesEl.appendChild(el);
  }

  messagesEl.scrollTop = messagesEl.scrollHeight;
}

function appendSystemMessage(text: string) {
  const el = document.createElement("div");
  el.className = "message message-system";
  el.innerHTML = `<div class="message-body">${escapeHtml(text)}</div>`;
  messagesEl.appendChild(el);
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

function escapeHtml(str: string): string {
  const d = document.createElement("div");
  d.textContent = str;
  return d.innerHTML;
}

function formatJson(str: string): string {
  try {
    return JSON.stringify(JSON.parse(str), null, 2);
  } catch {
    return str;
  }
}

// ---------------------------------------------------------------------------
// Event handlers
// ---------------------------------------------------------------------------

sendBtn.addEventListener("click", () => {
  const text = inputEl.value.trim();
  if (!text) return;
  inputEl.value = "";
  engine.send(text);
});

inputEl.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendBtn.click();
  }
});

mcpConnectBtn.addEventListener("click", async () => {
  const url = mcpUrlInput.value.trim();
  if (!url) return;

  if (mcpConnectBtn.textContent === "Disconnect") {
    await engine.disconnectMcp();
    mcpConnectBtn.textContent = "Connect";
    mcpUrlInput.disabled = false;
    return;
  }

  try {
    mcpConnectBtn.disabled = true;
    mcpUrlInput.disabled = true;
    await engine.connectMcp(url);
    mcpConnectBtn.textContent = "Disconnect";
    mcpConnectBtn.disabled = false;
  } catch {
    mcpUrlInput.disabled = false;
    mcpConnectBtn.disabled = false;
  }
});

resetBtn.addEventListener("click", () => {
  engine.reset();
});

// ---------------------------------------------------------------------------
// Init
// ---------------------------------------------------------------------------

inputEl.disabled = true;
sendBtn.disabled = true;
engine.init();
