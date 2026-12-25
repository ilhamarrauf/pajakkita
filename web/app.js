/* PajakKita — frontend logic */
(function () {
  "use strict";

  const els = {
    form: document.getElementById("chat-form"),
    input: document.getElementById("question-input"),
    send: document.getElementById("send-btn"),
    scroll: document.getElementById("chat-scroll"),
    messages: document.getElementById("messages"),
    empty: document.getElementById("empty-state"),
    newChat: document.getElementById("new-chat-btn"),
    status: document.getElementById("status"),
    statusText: document.getElementById("status-text"),
  };

  let busy = false;
  const state = { history: [] };

  // ---------- helpers ----------
  function escapeHtml(s) {
    return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }

  function renderMarkdown(text) {
    let html;
    if (window.marked && typeof window.marked.parse === "function") {
      window.marked.setOptions({ breaks: true, gfm: true });
      html = window.marked.parse(text);
    } else {
      html = escapeHtml(text).replace(/\n/g, "<br>");
    }
    // Highlight citations like [PP 20/2026 Pasal 57 ayat (2)] or [PMK 164/2023 Lampiran]
    html = html.replace(/\[((?:PP|PMK)\s*\d+\s*\/\s*\d+[^\]]{0,80})\]/g, '<span class="cite">$1</span>');
    return html;
  }

  function scrollToBottom() {
    els.scroll.scrollTop = els.scroll.scrollHeight;
  }

  function setStatus(text, kind) {
    els.statusText.textContent = text;
    els.status.classList.remove("ok", "err");
    if (kind) els.status.classList.add(kind);
  }

  function autoResize() {
    els.input.style.height = "auto";
    els.input.style.height = Math.min(els.input.scrollHeight, 160) + "px";
  }

  // ---------- render ----------
  function hideEmpty() {
    if (els.empty) els.empty.style.display = "none";
  }

  function addUserMessage(text) {
    hideEmpty();
    const el = document.createElement("div");
    el.className = "msg user";
    const bubble = document.createElement("div");
    bubble.className = "bubble";
    bubble.textContent = text;
    el.appendChild(bubble);
    els.messages.appendChild(el);
    scrollToBottom();
  }

  function addTyping() {
    const el = document.createElement("div");
    el.className = "msg assistant";
    el.id = "typing-msg";
    el.innerHTML =
      '<div class="card"><div class="who"><span class="avatar">P</span><span>PajakKita</span></div>' +
      '<div class="typing"><span></span><span></span><span></span></div></div>';
    els.messages.appendChild(el);
    scrollToBottom();
    return el;
  }

  function sourcesHtml(sources) {
    if (!sources || !sources.length) return "";
    const items = sources
      .map(
        (s) => `
      <div class="source-item">
        <div class="source-head">
          <span class="source-badge">${escapeHtml(s.doc_label)}</span>
          <span class="source-pasal">${escapeHtml(s.pasal_label)}</span>
          <span class="source-score">skor ${Number(s.score).toFixed(3)}</span>
        </div>
        <p class="source-snippet">${escapeHtml(s.snippet || "")}</p>
      </div>`
      )
      .join("");
    return `
      <details class="sources">
        <summary><span class="chev">▶</span> Sumber dokumen yang diambil <span class="source-count">${sources.length}</span></summary>
        <div class="source-list">${items}</div>
      </details>`;
  }

  function addAssistantMessage(payload) {
    const typing = document.getElementById("typing-msg");
    if (typing) typing.remove();

    const el = document.createElement("div");
    el.className = "msg assistant";
    const latency = payload.latency_ms ? `<span class="latency">${(payload.latency_ms / 1000).toFixed(1)} dtk</span>` : "";
    const tools = Array.isArray(payload.used_tools) && payload.used_tools.length
      ? `<span class="tool-chip">🧮 kalkulator PPh dipakai</span>`
      : "";
    el.innerHTML =
      `<div class="card">
        <div class="who"><span class="avatar">P</span><span>PajakKita</span>${tools}${latency}</div>
        <div class="answer">${renderMarkdown(payload.answer || "")}</div>
        ${sourcesHtml(payload.sources)}
      </div>`;
    els.messages.appendChild(el);
    scrollToBottom();
  }

  function addErrorMessage(message) {
    const typing = document.getElementById("typing-msg");
    if (typing) typing.remove();
    const el = document.createElement("div");
    el.className = "msg assistant";
    el.innerHTML =
      `<div class="card"><div class="who"><span class="avatar">!</span><span>PajakKita</span></div>
       <div class="answer"><p style="color:#f0b8bd">Maaf, terjadi kesalahan: ${escapeHtml(message)}</p>
       <p>Coba lagi sebentar ya. Kalau terus muncul, cek koneksi internet lalu muat ulang halaman.</p></div></div>`;
    els.messages.appendChild(el);
    scrollToBottom();
  }

  // ---------- ask ----------
  async function ask(question) {
    if (busy) return;
    const q = question.trim();
    if (!q) return;

    busy = true;
    els.send.disabled = true;
    els.input.value = "";
    autoResize();

    addUserMessage(q);
    addTyping();

    try {
      const res = await fetch("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: q, history: state.history.slice(-6) }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(data.detail || `HTTP ${res.status}`);
      }
      addAssistantMessage(data);
      state.history.push({ role: "user", content: q });
      state.history.push({ role: "assistant", content: String(data.answer || "") });
      if (state.history.length > 6) state.history = state.history.slice(-6);
    } catch (err) {
      addErrorMessage(err && err.message ? err.message : "tidak diketahui");
    } finally {
      busy = false;
      els.send.disabled = false;
      els.input.focus();
    }
  }

  // ---------- events ----------
  els.form.addEventListener("submit", (e) => {
    e.preventDefault();
    ask(els.input.value);
  });

  els.input.addEventListener("input", autoResize);
  els.input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      ask(els.input.value);
    }
  });

  els.newChat.addEventListener("click", () => {
    if (busy) return;
    els.messages.innerHTML = "";
    if (els.empty) els.empty.style.display = "";
    state.history = [];
    els.input.value = "";
    autoResize();
    els.input.focus();
  });

  document.querySelectorAll("[data-prompt]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const prompt = btn.getAttribute("data-prompt") || "";
      els.input.value = prompt;
      autoResize();
      ask(prompt);
    });
  });

  // ---------- init ----------
  async function checkHealth() {
    try {
      const res = await fetch("/api/health");
      const data = await res.json();
      if (data.status === "ok" && data.index_ready) {
        setStatus("Siap · dokumen resmi sudah terindeks", "ok");
      } else {
        setStatus("Mesin pencari belum siap", "err");
      }
    } catch (e) {
      setStatus("Backend tidak terjangkau", "err");
    }
  }

  autoResize();
  checkHealth();
  els.input.focus();
})();
