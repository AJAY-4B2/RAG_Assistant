/* ===================================================
   RAG Assistant — Frontend Logic
   =================================================== */

// ── Session Management ─────────────────────────────

function getOrCreateSessionId() {
  let id = localStorage.getItem("rag_session_id");
  if (!id) {
    id = "sess_" + Math.random().toString(36).slice(2, 10) + Date.now().toString(36);
    localStorage.setItem("rag_session_id", id);
  }
  return id;
}

let sessionId = getOrCreateSessionId();

function updateSessionDisplay() {
  const el = document.getElementById("sessionDisplay");
  if (el) el.textContent = sessionId.slice(0, 16) + "…";
}

updateSessionDisplay();

// ── New Chat ───────────────────────────────────────

document.getElementById("newChatBtn").addEventListener("click", () => {
  sessionId = "sess_" + Math.random().toString(36).slice(2, 10) + Date.now().toString(36);
  localStorage.setItem("rag_session_id", sessionId);
  updateSessionDisplay();

  const area = document.getElementById("messagesArea");
  area.innerHTML = `
    <div class="welcome-card">
      <div class="welcome-icon">◈</div>
      <h2>How can I help you?</h2>
      <p>New session started. Ask anything about your account, billing, security, or team features.</p>
      <div class="example-queries">
        <button class="example-btn" onclick="fillExample(this)">How do I reset my password?</button>
        <button class="example-btn" onclick="fillExample(this)">What storage limits apply to my plan?</button>
        <button class="example-btn" onclick="fillExample(this)">How do I enable two-factor authentication?</button>
        <button class="example-btn" onclick="fillExample(this)">Can I export my data?</button>
      </div>
    </div>`;

  clearMeta();
});

// ── Example Queries ────────────────────────────────

function fillExample(btn) {
  const input = document.getElementById("messageInput");
  input.value = btn.textContent;
  autoResize(input);
  input.focus();
}

// ── Auto-resize textarea ───────────────────────────

const messageInput = document.getElementById("messageInput");

function autoResize(el) {
  el.style.height = "auto";
  el.style.height = Math.min(el.scrollHeight, 140) + "px";
}

messageInput.addEventListener("input", () => autoResize(messageInput));

messageInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendMessage();
  }
});

// ── Render message bubble ──────────────────────────

function renderMessage(role, text) {
  const area = document.getElementById("messagesArea");

  // Remove welcome card on first message
  const welcome = area.querySelector(".welcome-card");
  if (welcome) welcome.remove();

  const now = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });

  const div = document.createElement("div");
  div.className = `message ${role}`;
  div.innerHTML = `
    <div class="message-role">${role === "user" ? "You" : "Assistant"}</div>
    <div class="message-bubble">${escapeHtml(text)}</div>
    <div class="message-time">${now}</div>
  `;
  area.appendChild(div);
  area.scrollTop = area.scrollHeight;
}

function renderError(text) {
  const area = document.getElementById("messagesArea");
  const div = document.createElement("div");
  div.className = "message error";
  div.innerHTML = `
    <div class="message-role">Error</div>
    <div class="message-bubble">⚠️ ${escapeHtml(text)}</div>
  `;
  area.appendChild(div);
  area.scrollTop = area.scrollHeight;
}

function escapeHtml(str) {
  return str
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/\n/g, "<br>");
}

// ── Status helpers ─────────────────────────────────

function setLoading(isLoading) {
  const btn = document.getElementById("sendBtn");
  const dot = document.getElementById("statusDot");
  const statusText = document.getElementById("statusText");
  const indicator = document.getElementById("typingIndicator");

  btn.disabled = isLoading;
  messageInput.disabled = isLoading;

  if (isLoading) {
    dot.classList.add("loading");
    statusText.textContent = "Thinking…";
    indicator.classList.add("visible");
  } else {
    dot.classList.remove("loading");
    statusText.textContent = "Ready";
    indicator.classList.remove("visible");
  }
}

function updateMeta(tokensUsed, retrievedChunks) {
  document.getElementById("tokenInfo").textContent =
    tokensUsed > 0 ? `🔢 ${tokensUsed} tokens used` : "";
  document.getElementById("chunkInfo").textContent =
    retrievedChunks > 0 ? `📄 ${retrievedChunks} chunk(s) retrieved` : "";
}

function clearMeta() {
  document.getElementById("tokenInfo").textContent = "";
  document.getElementById("chunkInfo").textContent = "";
}

// ── Send Message ───────────────────────────────────

async function sendMessage() {
  const input = document.getElementById("messageInput");
  const message = input.value.trim();
  if (!message) return;

  // Render user bubble
  renderMessage("user", message);
  input.value = "";
  autoResize(input);
  clearMeta();
  setLoading(true);

  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ sessionId, message }),
    });

    const data = await response.json();

    if (!response.ok) {
      renderError(data.error || "Something went wrong. Please try again.");
    } else {
      renderMessage("assistant", data.reply);
      updateMeta(data.tokensUsed || 0, data.retrievedChunks || 0);
    }
  } catch (err) {
    renderError("Network error — make sure the backend server is running.");
    console.error(err);
  } finally {
    setLoading(false);
    input.focus();
  }
}
