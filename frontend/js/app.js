let allDocs = [];
let vizData = null;

function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

function parsePipeRow(line) {
  let trimmed = line.trim();
  if (trimmed.startsWith("|")) trimmed = trimmed.slice(1);
  if (trimmed.endsWith("|")) trimmed = trimmed.slice(0, -1);
  return trimmed.split("|").map((cell) => cell.trim());
}

function renderMarkdownTable(tableLines) {
  if (!tableLines.length) return "";
  const isSep = (line) => /^[\s|:-]+$/.test(line) && line.includes("-");
  const headers = parsePipeRow(tableLines[0]);
  const bodyLines = tableLines.slice(1).filter((line) => !isSep(line));

  const thHtml = headers.map((h) => `<th>${esc(h)}</th>`).join("");
  const rowsHtml = bodyLines.length
    ? bodyLines
        .map((line) => {
          const cells = parsePipeRow(line);
          const padded = headers.map((_, i) => cells[i] ?? "");
          return `<tr>${padded.map((v) => `<td>${esc(v)}</td>`).join("")}</tr>`;
        })
        .join("")
    : `<tr><td colspan="${headers.length}" class="muted">Template headers only</td></tr>`;

  return `<div class="chunk-table-wrap"><table class="chunk-table"><thead><tr>${thHtml}</tr></thead><tbody>${rowsHtml}</tbody></table></div>`;
}

function formatChunkBodyHtml(chunk) {
  const raw = String(chunk.text || "");
  if (chunk.content_type !== "table" || !raw.includes("|")) {
    return `<div class="chunk-body">${esc(raw)}</div>`;
  }

  const lines = raw.split(/\r?\n/);
  const parts = [];
  let textBuf = [];
  let tableBuf = [];

  const flushText = () => {
    const clean = textBuf.map((l) => l.trim()).filter(Boolean);
    if (clean.length) {
      parts.push(`<div class="chunk-note">${clean.map(esc).join("<br>")}</div>`);
    }
    textBuf = [];
  };

  const flushTable = () => {
    if (tableBuf.length >= 2) {
      parts.push(renderMarkdownTable(tableBuf));
    } else if (tableBuf.length) {
      textBuf.push(...tableBuf);
      flushText();
    }
    tableBuf = [];
  };

  for (const line of lines) {
    const t = line.trim();
    if (t.startsWith("|") && t.includes("|")) {
      flushText();
      tableBuf.push(t);
    } else {
      flushTable();
      textBuf.push(line);
    }
  }
  flushTable();
  flushText();

  if (!parts.some((p) => p.includes("chunk-table-wrap"))) {
    return `<div class="chunk-body">${esc(raw)}</div>`;
  }
  return `<div class="chunk-body chunk-table-mode">${parts.join("")}</div>`;
}

function formatAnswerHtml(rawText) {
  const lines = String(rawText || "").split(/\r?\n/);
  let html = "";
  let inList = false;

  const fmtInline = (s) => {
    let out = esc(s);
    // Highlight **key values/terms** in soft teal box
    out = out.replace(/\*\*(.+?)\*\*/g, '<span class="ans-highlight">$1</span>');
    // Highlight [Filename, p. X] citations in distinct amber pill
    out = out.replace(/\[([^\]]+\.(?:pdf|PDF)[^\]]*)\]/g, '<span class="cite-pill">[$1]</span>');
    return out;
  };

  for (const line of lines) {
    const trimmed = line.trim();
    if (!trimmed) {
      if (inList) {
        html += "</ul>";
        inList = false;
      }
      continue;
    }
    if (/^[-*•]\s+/.test(trimmed)) {
      if (!inList) {
        html += "<ul>";
        inList = true;
      }
      html += `<li>${fmtInline(trimmed.replace(/^[-*•]\s+/, ""))}</li>`;
    } else {
      if (inList) {
        html += "</ul>";
        inList = false;
      }
      html += `<p>${fmtInline(trimmed)}</p>`;
    }
  }
  if (inList) html += "</ul>";
  return html;
}

function renderStatusBadge(rawStatus) {
  const st = String(rawStatus || "").toLowerCase();
  if (st === "indexed" || st === "processed") {
    return `<span class="badge status-processed">Processed</span>`;
  }
  if (st === "failed" || st === "error") {
    return `<span class="badge status-failed">Failed</span>`;
  }
  return `<span class="badge status-processing">Processing</span>`;
}

// Slide-out sidebar drawer controls
const drawer = document.getElementById("sidebar-drawer");
const backdrop = document.getElementById("sidebar-backdrop");

function openDrawer() {
  drawer.classList.add("open");
  drawer.setAttribute("aria-hidden", "false");
  backdrop.classList.remove("hidden");
}

function closeDrawer() {
  drawer.classList.remove("open");
  drawer.setAttribute("aria-hidden", "true");
  backdrop.classList.add("hidden");
}

document.getElementById("menu-toggle-btn").addEventListener("click", openDrawer);
document.getElementById("menu-close-btn").addEventListener("click", closeDrawer);
backdrop.addEventListener("click", closeDrawer);

// Tab switching
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(btn.dataset.tab).classList.add("active");
    document.getElementById("active-tab-pill").textContent = btn.textContent.trim();
    closeDrawer();
    if (btn.dataset.tab === "viz-tab") {
      loadAnalytics();
      loadChunks();
    }
  });
});

document.querySelectorAll(".sub-btn[data-sub]").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".sub-btn[data-sub]").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".sub-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(btn.dataset.sub).classList.add("active");
  });
});

async function loadHealth() {
  const res = await fetch("/api/health");
  const h = await res.json();
  document.getElementById("health-status").textContent =
    `CCAC Oil & Gas Methane Partnership (OGMP) Technical Guidance Corpus · ${h.documents_count} Documents Indexed`;
}

async function loadDocuments() {
  const res = await fetch("/api/documents");
  allDocs = await res.json();

  const totalPages = allDocs.reduce((a, d) => a + d.page_count, 0);
  const totalTables = allDocs.reduce((a, d) => a + d.tables_count, 0);
  const totalFigs = allDocs.reduce((a, d) => a + d.figures_count, 0);

  document.getElementById("corpus-kpis").innerHTML = `
    <div class="kpi-card"><div class="kpi-val">${allDocs.length}</div><div class="kpi-lbl">Documents Indexed</div></div>
    <div class="kpi-card"><div class="kpi-val">${totalPages}</div><div class="kpi-lbl">Total PDF Pages</div></div>
    <div class="kpi-card"><div class="kpi-val">${totalTables}</div><div class="kpi-lbl">Normalized Tables</div></div>
    <div class="kpi-card"><div class="kpi-val">${totalFigs}</div><div class="kpi-lbl">Composite Figures</div></div>
  `;

  document.getElementById("docs-tbody").innerHTML = allDocs
    .map(
      (d) => `<tr>
        <td><code>${esc(d.doc_id)}</code></td>
        <td><strong>${esc(d.filename)}</strong></td>
        <td>${d.page_count}</td>
        <td>${d.total_chars.toLocaleString()}</td>
        <td>${d.text_blocks}</td>
        <td>${d.tables_count}</td>
        <td>${d.figures_count}</td>
        <td>${renderStatusBadge(d.status)}</td>
      </tr>`
    )
    .join("");

  const opts = allDocs
    .map((d) => `<option value="${esc(d.doc_id)}">${esc(d.filename)}</option>`)
    .join("");
  document.getElementById("inspect-doc-select").innerHTML = opts;
  document.getElementById("chunk-doc-select").innerHTML =
    `<option value="">All Documents</option>` + opts;

  if (allDocs.length > 0) {
    loadDocumentContent(allDocs[0].doc_id);
  }
}

document.getElementById("upload-btn").addEventListener("click", async () => {
  const input = document.getElementById("pdf-upload-input");
  const statusEl = document.getElementById("upload-status");
  if (!input.files.length) return alert("Please select a PDF file first.");

  const file = input.files[0];
  const btn = document.getElementById("upload-btn");
  btn.disabled = true;
  statusEl.classList.remove("hidden");
  statusEl.textContent = `Processing ${file.name}...`;

  const tbody = document.getElementById("docs-tbody");
  const tempRow = document.createElement("tr");
  tempRow.innerHTML = `
    <td><code>PENDING</code></td>
    <td><strong>${esc(file.name)}</strong></td>
    <td>-</td><td>-</td><td>-</td><td>-</td><td>-</td>
    <td>${renderStatusBadge("processing")}</td>
  `;
  tbody.prepend(tempRow);

  const form = new FormData();
  form.append("file", file);

  try {
    const res = await fetch("/api/documents/upload", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Upload failed");
    statusEl.textContent = `${data.filename} processed (${data.action}).`;
    await loadHealth();
    await loadDocuments();
  } catch (err) {
    tempRow.lastElementChild.innerHTML = renderStatusBadge("failed");
    statusEl.textContent = `Failed: ${err.message}`;
  } finally {
    btn.disabled = false;
  }
});

document.getElementById("inspect-doc-select").addEventListener("change", (e) => {
  loadDocumentContent(e.target.value);
});

async function loadDocumentContent(docId) {
  const res = await fetch(`/api/documents/${docId}/content`);
  const data = await res.json();

  document.getElementById("inspect-text").innerHTML = data.text_blocks.length
    ? data.text_blocks
        .map(
          (b) => `<div class="inspect-card">
            <div class="chunk-meta">
              <span class="badge text">Page ${b.page_start}</span>
              <span class="badge">${esc(b.section)}</span>
            </div>
            <div style="font-size:0.9rem;color:#334155;">${esc(b.text)}</div>
          </div>`
        )
        .join("")
    : `<p class="muted">No text blocks extracted for this document.</p>`;

  document.getElementById("inspect-tables").innerHTML = data.tables.length
    ? data.tables
        .map((t) => {
          const cols = t.records.length ? Object.keys(t.records[0]) : t.headers;
          const headerHtml = cols.map((c) => `<th>${esc(c)}</th>`).join("");
          const bodyHtml = t.records.length
            ? t.records
                .map(
                  (r) =>
                    `<tr>${cols.map((c) => `<td>${esc(r[c])}</td>`).join("")}</tr>`
                )
                .join("")
            : `<tr><td colspan="${cols.length}" class="muted">Blank template table (headers preserved)</td></tr>`;
          const flags = (t.qa_flags || [])
            .map((f) => `<span class="badge flag">${esc(f)}</span>`)
            .join("");
          const fns = (t.footnotes || []).length
            ? `<p class="muted" style="margin-top:8px;"><strong>Footnotes:</strong> ${esc(t.footnotes.join(" | "))}</p>`
            : "";
          return `<div class="inspect-card">
            <div class="chunk-meta">
              <span class="badge table">${esc(t.table_id)}</span>
              <span class="badge">Pages: ${t.pages.join(", ")}</span>
              ${flags}
            </div>
            <h3 style="margin-bottom:8px;font-size:0.95rem;">${esc(t.caption || "Untitled Table")}</h3>
            <div class="table-wrap"><table class="data-table"><thead><tr>${headerHtml}</tr></thead><tbody>${bodyHtml}</tbody></table></div>
            ${fns}
          </div>`;
        })
        .join("")
    : `<p class="muted">No tables detected in this document.</p>`;

  document.getElementById("inspect-figures").innerHTML = data.figures.length
    ? data.figures
        .map(
          (f) => `<div class="fig-card">
            <img src="${esc(f.image_url)}" alt="${esc(f.image_id)}" loading="lazy" />
            <div class="chunk-meta">
              <span class="badge image">${esc(f.image_id)}</span>
              <span class="badge">Page ${f.page}</span>
              <span class="badge">${f.width_px}x${f.height_px}px</span>
            </div>
            <p style="font-size:0.86rem;font-weight:600;margin-bottom:4px;">${esc(f.caption || "Unlabeled Figure")}</p>
            ${f.description ? `<p class="muted">${esc(f.description)}</p>` : ""}
          </div>`
        )
        .join("")
    : `<p class="muted">No figures detected in this document.</p>`;
}

async function loadAnalytics() {
  if (!vizData) {
    const res = await fetch("/api/viz/analytics");
    vizData = await res.json();
  }
  const s = vizData.corpus_summary;
  const strategies = ["fixed", "recursive", "semantic", "table", "image"];
  const labels = ["Fixed", "Recursive", "Semantic", "Table", "Image"];
  const plotCfg = {
    responsive: true,
    displaylogo: false,
    modeBarButtonsToRemove: ["select2d", "lasso2d"],
  };

  Plotly.newPlot(
    "chart-strategy-bar",
    [
      {
        x: labels,
        y: strategies.map((k) => s[k].count),
        name: "Chunk Count",
        type: "bar",
        marker: { color: "#0f766e" },
      },
      {
        x: labels,
        y: strategies.map((k) => s[k].avg_tokens),
        name: "Avg Tokens",
        type: "bar",
        marker: { color: "#3b82f6" },
      },
    ],
    { barmode: "group", margin: { t: 20, l: 45, r: 20, b: 40 } },
    plotCfg
  );

  Plotly.newPlot(
    "chart-size-hist",
    [
      { x: s.fixed.token_lengths, name: "Fixed", type: "histogram", opacity: 0.6 },
      { x: s.recursive.token_lengths, name: "Recursive", type: "histogram", opacity: 0.6 },
      { x: s.semantic.token_lengths, name: "Semantic", type: "histogram", opacity: 0.6 },
    ],
    {
      barmode: "overlay",
      xaxis: { title: "Tokens per Chunk" },
      yaxis: { title: "Count" },
      margin: { t: 20, l: 45, r: 20, b: 45 },
    },
    plotCfg
  );

  const docs = vizData.per_document;
  const shortNames = docs.map((d) =>
    d.filename.replace("2017_OGMP-", "").replace("_CCAC.pdf", "").slice(0, 18)
  );
  Plotly.newPlot(
    "chart-modality-doc",
    [
      { x: shortNames, y: docs.map((d) => d.recursive.count), name: "Text (Recursive)", type: "bar", marker: { color: "#2563eb" } },
      { x: shortNames, y: docs.map((d) => d.table.count), name: "Tables", type: "bar", marker: { color: "#0f766e" } },
      { x: shortNames, y: docs.map((d) => d.image.count), name: "Figures", type: "bar", marker: { color: "#d97706" } },
    ],
    { barmode: "stack", margin: { t: 20, l: 45, r: 20, b: 85 } },
    plotCfg
  );

  Plotly.newPlot(
    "chart-runtime",
    [
      {
        x: labels,
        y: strategies.map((k) => s[k].runtime_ms),
        type: "bar",
        marker: { color: ["#64748b", "#0f766e", "#b45309", "#2563eb", "#7c3aed"] },
      },
    ],
    { yaxis: { title: "Time (ms)" }, margin: { t: 20, l: 55, r: 20, b: 40 } },
    plotCfg
  );
}

async function loadChunks() {
  const strat = document.getElementById("chunk-strategy-select").value;
  const docId = document.getElementById("chunk-doc-select").value;
  const mod = document.getElementById("chunk-modality-select").value;

  const params = new URLSearchParams({ strategy: strat, limit: "150" });
  if (docId) params.set("doc_id", docId);
  if (mod) params.set("content_type", mod);

  const res = await fetch(`/api/chunks?${params.toString()}`);
  const data = await res.json();

  document.getElementById("chunk-count-label").textContent =
    `Showing ${data.count} chunks (strategy: ${data.strategy}${mod ? ", modality: " + mod : ""})`;

  document.getElementById("chunk-list").innerHTML = data.chunks
    .map(
      (c) => `<div class="chunk-card">
        <div class="chunk-meta">
          <span class="badge ${esc(c.content_type)}">${esc(c.content_type.toUpperCase())}</span>
          <span class="badge">${esc(c.chunk_id)}</span>
          <span class="badge">p.${c.page_start}${c.page_end !== c.page_start ? "-" + c.page_end : ""}</span>
          <span class="badge">${c.token_count} tok</span>
          ${c.overlap_tokens ? `<span class="badge">ovl: ${c.overlap_tokens}</span>` : ""}
        </div>
        <div style="font-size:0.8rem;color:#475569;margin-bottom:6px;"><strong>${esc(c.filename)}</strong> · ${esc(c.section)}</div>
        ${formatChunkBodyHtml(c)}
        ${c.image_url ? `<img src="${esc(c.image_url)}" class="thumb-sm" loading="lazy" />` : ""}
      </div>`
    )
    .join("");
}

document.getElementById("load-chunks-btn").addEventListener("click", loadChunks);

// RAG Chat (uses winning strategy: recursive; inline citations only, no raw source dump)
document.querySelectorAll(".pill").forEach((pill) => {
  pill.addEventListener("click", () => {
    document.getElementById("chat-input").value = pill.dataset.q;
    sendChat();
  });
});

document.getElementById("chat-send-btn").addEventListener("click", sendChat);
document.getElementById("chat-input").addEventListener("keydown", (e) => {
  if (e.key === "Enter") sendChat();
});

async function sendChat() {
  const q = document.getElementById("chat-input").value.trim();
  if (!q) return;

  const btn = document.getElementById("chat-send-btn");
  const out = document.getElementById("chat-output");
  btn.disabled = true;
  btn.textContent = "Answering...";

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: q, strategy: "recursive", top_k: 6 }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Chat request failed");

    out.innerHTML = `
      <div class="answer-box">
        <div class="answer-text">${formatAnswerHtml(data.answer)}</div>
      </div>
    `;
  } catch (err) {
    out.innerHTML = `<div class="status-banner" style="background:#fef2f2;border-color:#dc2626;color:#991b1b;">Error: ${esc(err.message)}</div>`;
  } finally {
    btn.disabled = false;
    btn.textContent = "Ask Chatbot";
  }
}

// Initialize
loadHealth();
loadDocuments();