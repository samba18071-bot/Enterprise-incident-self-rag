const state = {
  threadId: null,
  messages: [],
  selectedMsgIdx: null,
  health: null,
};

const els = {
  pillLlm: document.getElementById("pill-llm"),
  pillKb: document.getElementById("pill-kb"),
  pillWeb: document.getElementById("pill-web"),
  threadList: document.getElementById("thread-list"),
  docsList: document.getElementById("docs-list"),
  chunkBadge: document.getElementById("chunk-badge"),
  dropzone: document.getElementById("dropzone"),
  fileInput: document.getElementById("file-input"),
  uploadStatus: document.getElementById("upload-status"),
  ingestSampleBtn: document.getElementById("ingest-sample-btn"),
  newThreadBtn: document.getElementById("new-thread-btn"),
  clearViewBtn: document.getElementById("clear-view-btn"),
  threadTitle: document.getElementById("thread-title"),
  threadMeta: document.getElementById("thread-meta"),
  messages: document.getElementById("messages"),
  welcomeState: document.getElementById("welcome-state"),
  chatForm: document.getElementById("chat-form"),
  queryInput: document.getElementById("query-input"),
  sendBtn: document.getElementById("send-btn"),
  checksSummary: document.getElementById("checks-summary"),
  evidenceHint: document.getElementById("evidence-hint"),
  evidenceList: document.getElementById("evidence-list"),
  auditList: document.getElementById("audit-list"),
  stackDetails: document.getElementById("stack-details"),
};

function makeEl(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function appendInlineFormatted(parent, line) {
  // Safely tokenize **bold**, *italic*, `code`, and <br> without ever calling innerHTML.
  const pattern = /(\*\*[^*]+\*\*|\*[^*\n]+\*|`[^`]+`|<br\s*\/?>)/gi;
  let last = 0;
  let match;
  while ((match = pattern.exec(line)) !== null) {
    if (match.index > last) {
      parent.appendChild(document.createTextNode(line.slice(last, match.index)));
    }
    const token = match[0];
    if (/^<br\s*\/?>$/i.test(token)) {
      parent.appendChild(document.createElement("br"));
    } else if (token.startsWith("**") && token.endsWith("**")) {
      parent.appendChild(makeEl("strong", "", token.slice(2, -2)));
    } else if (token.startsWith("*") && token.endsWith("*")) {
      parent.appendChild(makeEl("em", "", token.slice(1, -1)));
    } else if (token.startsWith("`") && token.endsWith("`")) {
      parent.appendChild(makeEl("code", "", token.slice(1, -1)));
    }
    last = pattern.lastIndex;
  }
  if (last < line.length) {
    parent.appendChild(document.createTextNode(line.slice(last)));
  }
}

function renderSafeMarkdown(container, text) {
  const lines = String(text || "").split("\n");
  let listEl = null;
  let listTag = null;
  let tableRows = [];
  let inCode = false;
  let codeLines = [];

  const flushList = () => {
    if (listEl) {
      container.appendChild(listEl);
      listEl = null;
      listTag = null;
    }
  };

  const flushTable = () => {
    if (!tableRows.length) return;
    const wrap = makeEl("div", "table-wrap");
    const table = makeEl("table", "md-table");
    const cleaned = tableRows.filter(
      (cells) => !cells.every((c) => /^:?-{2,}:?$/.test(c))
    );
    cleaned.forEach((cells, rIdx) => {
      const tr = document.createElement("tr");
      const tag = rIdx === 0 ? "th" : "td";
      cells.forEach((cell) => {
        const el = document.createElement(tag);
        appendInlineFormatted(el, cell);
        tr.appendChild(el);
      });
      table.appendChild(tr);
    });
    wrap.appendChild(table);
    container.appendChild(wrap);
    tableRows = [];
  };

  for (const rawLine of lines) {
    const line = rawLine.trimEnd();
    if (line.trim().startsWith("```")) {
      flushList();
      flushTable();
      if (!inCode) {
        inCode = true;
        codeLines = [];
      } else {
        const pre = makeEl("pre");
        pre.appendChild(makeEl("code", "", codeLines.join("\n")));
        container.appendChild(pre);
        inCode = false;
        codeLines = [];
      }
      continue;
    }

    if (inCode) {
      codeLines.push(rawLine);
      continue;
    }

    const trimmed = line.trim();
    if (!trimmed) {
      flushList();
      flushTable();
      continue;
    }

    if (trimmed.startsWith("|") && trimmed.endsWith("|")) {
      flushList();
      const cells = trimmed
        .slice(1, -1)
        .split("|")
        .map((c) => c.trim());
      tableRows.push(cells);
      continue;
    }
    flushTable();

    if (/^#{1,4}\s+/.test(trimmed)) {
      flushList();
      const h = makeEl("h4");
      appendInlineFormatted(h, trimmed.replace(/^#{1,4}\s+/, ""));
      container.appendChild(h);
      continue;
    }

    if (trimmed.startsWith("> ")) {
      flushList();
      const q = makeEl("div", "msg-quote");
      appendInlineFormatted(q, trimmed.slice(2));
      container.appendChild(q);
      continue;
    }

    if (/^[-*]\s+/.test(trimmed)) {
      if (listTag !== "ul") {
        flushList();
        listTag = "ul";
        listEl = makeEl("ul");
      }
      const li = makeEl("li");
      appendInlineFormatted(li, trimmed.replace(/^[-*]\s+/, ""));
      listEl.appendChild(li);
      continue;
    }

    if (/^\d+\.\s+/.test(trimmed)) {
      if (listTag !== "ol") {
        flushList();
        listTag = "ol";
        listEl = makeEl("ol");
      }
      const li = makeEl("li");
      appendInlineFormatted(li, trimmed.replace(/^\d+\.\s+/, ""));
      listEl.appendChild(li);
      continue;
    }

    flushList();
    const p = makeEl("p");
    appendInlineFormatted(p, trimmed);
    container.appendChild(p);
  }

  flushList();
  flushTable();
  if (inCode && codeLines.length) {
    const pre = makeEl("pre");
    pre.appendChild(makeEl("code", "", codeLines.join("\n")));
    container.appendChild(pre);
  }
}

function setStatusNote(message, kind = "") {
  els.uploadStatus.textContent = message;
  els.uploadStatus.className = kind ? `status-note ${kind}` : "status-note";
}

function switchTab(name) {
  document.querySelectorAll(".tab").forEach((btn) => {
    const active = btn.dataset.tab === name;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", String(active));
  });
  document.querySelectorAll(".tab-panel").forEach((panel) => {
    panel.classList.toggle("active", panel.id === `tab-${name}`);
  });
}

function apiHeaders(extra = {}) {
  const key = sessionStorage.getItem("copilot_api_key") || "";
  return key ? { "X-API-Key": key, ...extra } : { ...extra };
}

async function apiFetch(url, options = {}) {
  const headers = apiHeaders(options.headers || {});
  const res = await fetch(url, { ...options, headers });
  if (res.status === 401) {
    const entered = window.prompt("This deployment requires an API key (APP_API_KEY):");
    if (entered && entered.trim()) {
      sessionStorage.setItem("copilot_api_key", entered.trim());
      return fetch(url, { ...options, headers: apiHeaders(options.headers || {}) });
    }
  }
  return res;
}

function formatBackendName(name) {
  if (name === "pinecone") return "Pinecone (3072d)";
  if (name === "local_hybrid_rrf") return "Hybrid RRF (Dense + BM25)";
  if (name === "local_sqlite_hybrid") return "Local Hybrid KB";
  return name;
}

function renderTopPills(health) {
  const llmText =
    health.active_llm_provider === "none"
      ? "LLM: unconfigured"
      : `LLM: ${health.active_llm_provider.toUpperCase()} (${health.active_llm_model})`;
  els.pillLlm.textContent = llmText;
  els.pillLlm.className = `pill ${health.active_llm_provider === "none" ? "pill-warn" : "pill-ok"}`;

  els.pillKb.textContent = `KB: ${formatBackendName(health.active_vector_store)}`;
  els.pillKb.className = "pill pill-ok";

  const webActive = health.active_web_search === "tavily";
  els.pillWeb.textContent = webActive ? "Web: Tavily" : "Mode: Groq-only";
  els.pillWeb.className = `pill ${webActive ? "pill-ok" : "pill-neutral"}`;

  els.chunkBadge.textContent = `${health.indexed_chunks} chunk${health.indexed_chunks === 1 ? "" : "s"}`;
}

async function renderStackTab(health) {
  els.stackDetails.textContent = "";
  const cards = [
    {
      title: "Active AI Engine",
      rows: [
        ["LLM provider", health.active_llm_provider.toUpperCase()],
        ["Model", health.active_llm_model || "none"],
        ["Groq API key", health.services_configured.groq ? "Configured" : "Not set"],
      ],
    },
    {
      title: "Knowledge Base & Memory",
      rows: [
        ["Vector store", formatBackendName(health.active_vector_store)],
        ["Indexed chunks", String(health.indexed_chunks)],
        ["Persistence", `Checkpoints: ${health.active_checkpointer || "sqlite"}`],
        ["Web search", health.active_web_search === "tavily" ? "Tavily Live" : "Off (Groq-only mode)"],
      ],
    },
    {
      title: "Security & Streaming",
      rows: [
        ["Live trace", "SSE (/api/chat/stream)"],
        ["API key auth", health.services_configured.api_auth ? "Enabled" : "Local dev (open)"],
        ["Rate limiter", `${health.active_rate_limiter || "memory"} sliding window`],
      ],
    },
    {
      title: "Compiled LangGraph Nodes",
      rows: [["Total nodes", String(health.graph_nodes.length)]],
    },
  ];

  for (const cfg of cards) {
    const card = makeEl("div", "stack-card");
    card.appendChild(makeEl("div", "card-title", cfg.title));
    for (const [label, value] of cfg.rows) {
      const row = makeEl("div", "stack-row");
      row.appendChild(makeEl("span", "muted-xs", label));
      row.appendChild(makeEl("strong", "", value));
      card.appendChild(row);
    }
    els.stackDetails.appendChild(card);
  }

  try {
    const graphRes = await apiFetch("/api/graph");
    if (graphRes.ok) {
      const graphData = await graphRes.json();
      const details = makeEl("details", "trace-details");
      details.appendChild(makeEl("summary", "", "LangGraph Mermaid definition"));
      const pre = makeEl("pre", "excerpt", graphData.mermaid || "");
      pre.style.overflowX = "auto";
      pre.style.margin = "8px 0 0";
      details.appendChild(pre);
      els.stackDetails.appendChild(details);
    }
  } catch {
    // Non-critical diagnostic view
  }
}

function renderEvidencePanel(msg) {
  els.evidenceList.textContent = "";
  els.checksSummary.textContent = "";

  if (!msg || msg.role !== "assistant") {
    els.evidenceHint.classList.remove("hidden");
    els.checksSummary.classList.add("hidden");
    return;
  }

  els.evidenceHint.classList.add("hidden");
  const meta = msg.meta || {};
  els.checksSummary.classList.remove("hidden");

  const supStatus =
    meta.is_supported === true ? "Pass" : meta.is_supported === false ? "Fail" : "Pending";
  const useStatus =
    meta.is_useful === true ? "Pass" : meta.is_useful === false ? "Fail" : "Pending";

  const supLine = makeEl("div");
  supLine.appendChild(makeEl("strong", "", `IsSUP (Grounding): ${supStatus}`));
  if (meta.support_feedback) {
    supLine.appendChild(makeEl("div", "muted-xs", meta.support_feedback));
  }
  const useLine = makeEl("div");
  useLine.appendChild(makeEl("strong", "", `IsUSE (Usefulness): ${useStatus}`));
  if (meta.usefulness_feedback) {
    useLine.appendChild(makeEl("div", "muted-xs", meta.usefulness_feedback));
  }
  els.checksSummary.appendChild(supLine);
  els.checksSummary.appendChild(useLine);

  const sources = msg.sources || [];
  if (!sources.length) {
    els.evidenceList.appendChild(
      makeEl("p", "empty-row", "No source excerpts attached to this response.")
    );
    return;
  }

  for (const src of sources) {
    const card = makeEl("div", "evidence-card");
    const head = makeEl("div", "card-head");
    const originLabel =
      src.origin === "tavily" ? "WEB" : src.origin === "pinecone" ? "PINECONE" : "LOCAL KB";
    head.appendChild(makeEl("span", "card-title", `${originLabel} · ${src.source}`));
    if (src.score !== null && src.score !== undefined) {
      head.appendChild(makeEl("span", "score-tag", `score ${Number(src.score).toFixed(2)}`));
    }
    card.appendChild(head);
    if (src.excerpt) {
      card.appendChild(makeEl("p", "excerpt", src.excerpt));
    }
    els.evidenceList.appendChild(card);
  }
}

function renderMessages() {
  els.messages.textContent = "";
  if (!state.messages.length) {
    els.messages.appendChild(els.welcomeState);
    els.welcomeState.classList.remove("hidden");
    renderEvidencePanel(null);
    return;
  }

  state.messages.forEach((msg, idx) => {
    const card = makeEl("article", `msg msg-${msg.role}`);
    if (msg.role === "assistant" && idx === state.selectedMsgIdx) {
      card.classList.add("selected");
    }

    card.appendChild(
      makeEl("div", "msg-role", msg.role === "user" ? "Incident Query" : "Incident Copilot")
    );

    const body = makeEl("div", "msg-body");
    if (msg.role === "assistant") {
      renderSafeMarkdown(body, msg.content);
    } else {
      body.appendChild(makeEl("p", "", msg.content));
    }
    card.appendChild(body);

    if (msg.role === "assistant") {
      const meta = msg.meta || {};
      const badges = makeEl("div", "msg-badges");
      if (meta.is_supported === true) badges.appendChild(makeEl("span", "badge badge-ok", "IsSUP ✓"));
      if (meta.is_supported === false) badges.appendChild(makeEl("span", "badge badge-err", "IsSUP ✕"));
      if (meta.is_useful === true) badges.appendChild(makeEl("span", "badge badge-ok", "IsUSE ✓"));
      if (meta.is_useful === false) badges.appendChild(makeEl("span", "badge badge-warn", "IsUSE !"));

      const sourceCount = (msg.sources || []).length;
      badges.appendChild(
        makeEl("span", "badge", `${sourceCount} source${sourceCount === 1 ? "" : "s"}`)
      );
      card.appendChild(badges);

      const trace = meta.trace || [];
      if (trace.length) {
        const details = makeEl("details", "trace-details");
        details.appendChild(
          makeEl("summary", "", `Self-RAG trace (${trace.length} steps)`)
        );
        const ol = makeEl("ol", "trace-steps");
        trace.forEach((step) => ol.appendChild(makeEl("li", "", step)));
        details.appendChild(ol);
        details.addEventListener("click", (e) => e.stopPropagation());
        card.appendChild(details);
      }

      card.addEventListener("click", () => {
        state.selectedMsgIdx = idx;
        renderMessages();
        renderEvidencePanel(msg);
        switchTab("evidence");
      });
    }

    els.messages.appendChild(card);
  });

  els.messages.scrollTop = els.messages.scrollHeight;
  const selected = state.selectedMsgIdx !== null ? state.messages[state.selectedMsgIdx] : null;
  renderEvidencePanel(selected);
}

function renderThreads(threads) {
  els.threadList.textContent = "";
  if (!threads.length) {
    els.threadList.appendChild(makeEl("li", "empty-row", "No saved threads yet."));
    return;
  }
  for (const t of threads) {
    const li = makeEl(
      "li",
      `item-row clickable${t.thread_id === state.threadId ? " active" : ""}`
    );
    const main = makeEl("div", "item-main");
    main.appendChild(makeEl("div", "item-title", t.title));
    main.appendChild(makeEl("div", "item-meta", `${t.message_count} msgs`));
    main.addEventListener("click", () => loadThread(t.thread_id, t.title));

    const del = makeEl("button", "icon-btn", "✕");
    del.type = "button";
    del.title = "Delete thread";
    del.addEventListener("click", async (e) => {
      e.stopPropagation();
      await apiFetch(`/api/threads/${encodeURIComponent(t.thread_id)}`, { method: "DELETE" });
      if (state.threadId === t.thread_id) startNewThread();
      await refreshAll();
    });

    li.appendChild(main);
    li.appendChild(del);
    els.threadList.appendChild(li);
  }
}

function renderDocs(docs) {
  els.docsList.textContent = "";
  if (!docs.length) {
    els.docsList.appendChild(makeEl("li", "empty-row", "No runbooks uploaded yet."));
    return;
  }
  for (const d of docs) {
    const li = makeEl("li", "item-row");
    const main = makeEl("div", "item-main");
    main.appendChild(makeEl("div", "item-title", d.filename));
    const backend = d.indexed_in_pinecone ? "Pinecone" : "Local KB";
    main.appendChild(makeEl("div", "item-meta", `${d.chunk_count} chunks · ${backend}`));

    const del = makeEl("button", "icon-btn", "✕");
    del.type = "button";
    del.title = "Delete runbook";
    del.addEventListener("click", async () => {
      await apiFetch(`/api/documents/${encodeURIComponent(d.id)}`, { method: "DELETE" });
      setStatusNote(`Removed ${d.filename}.`);
      await refreshAll();
    });

    li.appendChild(main);
    li.appendChild(del);
    els.docsList.appendChild(li);
  }
}

function renderAudit(logs) {
  els.auditList.textContent = "";
  if (!logs.length) {
    els.auditList.appendChild(makeEl("p", "empty-row", "No investigations logged yet."));
    return;
  }
  for (const entry of logs) {
    const card = makeEl("div", "audit-card");
    const head = makeEl("div", "card-head");
    head.appendChild(makeEl("span", "card-title", entry.query));
    card.appendChild(head);

    const badges = makeEl("div", "msg-badges");
    badges.appendChild(makeEl("span", "badge", `${entry.trace.length} steps`));
    if (entry.is_supported === true) badges.appendChild(makeEl("span", "badge badge-ok", "IsSUP ✓"));
    if (entry.is_supported === false) badges.appendChild(makeEl("span", "badge badge-err", "IsSUP ✕"));
    if (entry.is_useful === true) badges.appendChild(makeEl("span", "badge badge-ok", "IsUSE ✓"));
    card.appendChild(badges);
    card.appendChild(makeEl("div", "item-meta", `${entry.action} · ${entry.created_at}`));
    els.auditList.appendChild(card);
  }
}

async function refreshAll() {
  const [healthRes, docsRes, threadsRes, auditRes] = await Promise.all([
    fetch("/api/health"),
    apiFetch("/api/documents"),
    apiFetch("/api/threads"),
    apiFetch("/api/audit?limit=30"),
  ]);
  const [health, docs, threads, audit] = await Promise.all([
    healthRes.json(),
    docsRes.json(),
    threadsRes.json(),
    auditRes.json(),
  ]);

  state.health = health;
  renderTopPills(health);
  renderStackTab(health);
  renderDocs(docs.documents || []);
  renderThreads(threads.threads || []);
  renderAudit(audit.audit_logs || []);
}

async function loadThread(threadId, title) {
  const res = await apiFetch(`/api/history?thread_id=${encodeURIComponent(threadId)}`);
  const data = await res.json();
  state.threadId = threadId;
  state.messages = data.messages || [];
  state.selectedMsgIdx = null;
  for (let i = state.messages.length - 1; i >= 0; i--) {
    if (state.messages[i].role === "assistant") {
      state.selectedMsgIdx = i;
      break;
    }
  }
  els.threadTitle.textContent = title || "Incident Investigation";
  els.threadMeta.textContent = `Thread ${threadId.slice(0, 8)} · Loaded from SQLite`;
  renderMessages();
  await refreshAll();
}

function startNewThread() {
  state.threadId = null;
  state.messages = [];
  state.selectedMsgIdx = null;
  els.threadTitle.textContent = "New Incident Investigation";
  els.threadMeta.textContent = "Grounded responses with IsSUP & IsUSE self-verification";
  renderMessages();
  refreshAll();
}

async function uploadFile(file) {
  if (!file) return;
  const formData = new FormData();
  formData.append("file", file);
  setStatusNote(`Indexing ${file.name}…`);
  const res = await apiFetch("/api/upload", { method: "POST", body: formData });
  const data = await res.json();
  if (!res.ok) {
    setStatusNote(data.detail || "Upload failed.", "error");
    return;
  }
  setStatusNote(data.message, "ok");
  await refreshAll();
}

async function sendQuery(queryText) {
  const query = queryText.trim();
  if (!query) return;

  els.sendBtn.disabled = true;
  els.queryInput.value = "";
  state.messages.push({ role: "user", content: query });
  renderMessages();

  const thinkingCard = makeEl("div", "msg msg-assistant thinking-card");
  const head = makeEl("div", "thinking");
  head.appendChild(makeEl("span", "dot-pulse"));
  const statusLabel = makeEl("span", "", "Starting Self-RAG workflow…");
  head.appendChild(statusLabel);
  thinkingCard.appendChild(head);
  const liveSteps = makeEl("ol", "trace-steps live-trace-steps");
  thinkingCard.appendChild(liveSteps);
  els.messages.appendChild(thinkingCard);
  els.messages.scrollTop = els.messages.scrollHeight;

  let finalData = null;
  let streamError = null;

  try {
    const res = await apiFetch("/api/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, thread_id: state.threadId }),
    });

    if (!res.ok || !res.body) {
      const errJson = await res.json().catch(() => ({}));
      throw new Error(errJson.detail || `Request failed (${res.status}).`);
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    const handleBlock = (block) => {
      let eventType = "message";
      const dataLines = [];
      for (const line of block.split("\n")) {
        if (line.startsWith("event:")) eventType = line.slice(6).trim();
        else if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
      }
      if (!dataLines.length) return;
      const payload = JSON.parse(dataLines.join("\n"));

      if (eventType === "step") {
        const secs = (payload.elapsed_ms / 1000).toFixed(1);
        const label = payload.node === "retrieve_pinecone" ? "retrieve_kb" : payload.node;
        statusLabel.textContent = `Running: ${label} (${secs}s)`;
        liveSteps.appendChild(makeEl("li", "", `${payload.trace_entry} (${secs}s)`));
        els.messages.scrollTop = els.messages.scrollHeight;
      } else if (eventType === "final") {
        finalData = payload;
      } else if (eventType === "error") {
        streamError = payload.detail || "Workflow error.";
      }
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split("\n\n");
      buffer = parts.pop() || "";
      parts.forEach(handleBlock);
    }
    if (buffer.trim()) handleBlock(buffer);

    thinkingCard.remove();

    if (streamError) {
      state.messages.push({
        role: "assistant",
        content: `Error: ${streamError}`,
        sources: [],
        meta: {},
      });
    } else if (finalData) {
      state.threadId = finalData.thread_id;
      if (state.messages.length <= 2) {
        els.threadTitle.textContent = query.slice(0, 64);
      }
      els.threadMeta.textContent = `Thread ${finalData.thread_id.slice(0, 8)} · ${finalData.llm_provider} (${formatBackendName(finalData.vector_store)})`;
      state.messages.push({
        role: "assistant",
        content: finalData.answer,
        sources: finalData.sources || [],
        meta: {
          trace: finalData.trace || [],
          is_supported: finalData.is_supported,
          is_useful: finalData.is_useful,
          support_feedback: finalData.support_feedback || "",
          usefulness_feedback: finalData.usefulness_feedback || "",
          insufficient_evidence: finalData.insufficient_evidence || false,
        },
      });
      state.selectedMsgIdx = state.messages.length - 1;
    }
  } catch (err) {
    thinkingCard.remove();
    state.messages.push({
      role: "assistant",
      content: `Error: ${err.message}`,
      sources: [],
      meta: {},
    });
  } finally {
    els.sendBtn.disabled = false;
    renderMessages();
    await refreshAll();
  }
}

// Event bindings
document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => switchTab(btn.dataset.tab));
});

document.querySelectorAll(".starter-chip").forEach((chip) => {
  chip.addEventListener("click", () => sendQuery(chip.dataset.prompt));
});

els.newThreadBtn.addEventListener("click", startNewThread);
els.clearViewBtn.addEventListener("click", startNewThread);

els.dropzone.addEventListener("click", () => els.fileInput.click());
els.dropzone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") els.fileInput.click();
});
els.fileInput.addEventListener("change", () => {
  if (els.fileInput.files.length) uploadFile(els.fileInput.files[0]);
  els.fileInput.value = "";
});

["dragenter", "dragover"].forEach((evt) => {
  els.dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    els.dropzone.classList.add("dragover");
  });
});
["dragleave", "drop"].forEach((evt) => {
  els.dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    els.dropzone.classList.remove("dragover");
  });
});
els.dropzone.addEventListener("drop", (e) => {
  const file = e.dataTransfer?.files?.[0];
  if (file) uploadFile(file);
});

els.ingestSampleBtn.addEventListener("click", async () => {
  els.ingestSampleBtn.disabled = true;
  setStatusNote("Loading sample runbooks…");
  const res = await apiFetch("/api/documents/ingest-sample", { method: "POST" });
  const data = await res.json();
  els.ingestSampleBtn.disabled = false;
  if (!res.ok) {
    setStatusNote(data.detail || "Failed to load sample runbook.", "error");
    return;
  }
  setStatusNote(data.message, "ok");
  await refreshAll();
});

els.chatForm.addEventListener("submit", (e) => {
  e.preventDefault();
  sendQuery(els.queryInput.value);
});

els.queryInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendQuery(els.queryInput.value);
  }
});

refreshAll();
