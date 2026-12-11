const state = {
  sessionId: null,
  busy: false,
  devMode: false,
  model: null,
};

const welcome = `Benvenuto. Sono l'assistente del Museo Egizio di Torino (POC di ricerca).

Posso consultare **tre fonti open access**:
- il catalogo **papiri**
- la **collezione reperti**
- il **sito istituzionale** (storia, ricerca, notizie)

Durante la risposta vedrai quali fonti sto consultando.

Esempio: «Qual è la storia del museo?» oppure «Mostrami il sarcofago di Kha».`;

const messagesEl = document.getElementById("messages");
const form = document.getElementById("chat-form");
const input = document.getElementById("message-input");
const sendBtn = document.getElementById("send-btn");

function escapeHtml(text) {
  return text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function isImageUrl(url) {
  return (
    /\.(jpe?g|png|gif|webp|tif{1,2})(?:\?|$)/i.test(url) ||
    /\/media\//i.test(url) ||
    /\/public\/objects\/images\//i.test(url) ||
    /wp-content\/uploads\//i.test(url) ||
    /api\.museoegizio\.it\/.*\.(jpe?g|png|webp)/i.test(url)
  );
}

function imageFigure(url, alt = "Immagine") {
  const safeUrl = escapeHtml(url);
  const safeAlt = escapeHtml(alt);
  return (
    `<figure class="msg-figure">` +
    `<a href="${safeUrl}" target="_blank" rel="noopener noreferrer">` +
    `<img src="${safeUrl}" alt="${safeAlt}" loading="lazy" decoding="async">` +
    `</a>` +
    (alt ? `<figcaption>${safeAlt}</figcaption>` : "") +
    `</figure>`
  );
}

function linkHtml(url, label) {
  const safeUrl = escapeHtml(url);
  const safeLabel = escapeHtml(label);
  return `<a href="${safeUrl}" target="_blank" rel="noopener noreferrer">${safeLabel}</a>`;
}

function renderMessageContent(text) {
  const placeholders = [];
  let slot = 0;
  const stash = (html) => {
    const key = `@@PH${slot++}@@`;
    placeholders.push({ key, html });
    return key;
  };

  let s = escapeHtml(text);

  s = s.replace(/!\[([^\]]*)\]\((https?:\/\/[^)\s]+)\)/g, (_, alt, url) =>
    stash(imageFigure(url, alt || "Immagine"))
  );

  s = s.replace(/\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)/g, (_, label, url) => {
    if (isImageUrl(url)) return stash(imageFigure(url, label));
    return stash(linkHtml(url, label));
  });

  s = s.replace(/https?:\/\/[^\s<>"')\]]+/g, (url) => {
    const trimmed = url.replace(/[.,;:!?)]+$/, "");
    const suffix = url.slice(trimmed.length);
    if (isImageUrl(trimmed)) return stash(imageFigure(trimmed)) + suffix;
    return stash(linkHtml(trimmed, trimmed)) + suffix;
  });

  s = s.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
  s = s.replace(/\n/g, "<br>");

  for (const { key, html } of placeholders) {
    s = s.split(key).join(html);
  }
  return s;
}

function appendMessage(role, text, meta = "") {
  const wrap = document.createElement("div");
  wrap.className = `msg ${role}`;
  if (meta) {
    const m = document.createElement("div");
    m.className = "msg meta";
    m.textContent = meta;
    wrap.appendChild(m);
  }
  const body = document.createElement("div");
  body.className = "msg-body";
  body.innerHTML = renderMessageContent(text);
  wrap.appendChild(body);
  messagesEl.appendChild(wrap);
  messagesEl.scrollTop = messagesEl.scrollHeight;
  return wrap;
}

function appendAssistantShell() {
  const wrap = document.createElement("div");
  wrap.className = "msg assistant";
  const meta = document.createElement("div");
  meta.className = "msg meta";
  meta.textContent = "Assistente";
  wrap.appendChild(meta);

  const workStatus = document.createElement("div");
  workStatus.className = "work-status";
  workStatus.innerHTML =
    '<span class="status-pulse" aria-hidden="true"></span>' +
    '<span class="work-status-label">Sto elaborando la risposta…</span>';
  wrap.appendChild(workStatus);

  const activity = document.createElement("div");
  activity.className = "source-activity";
  activity.hidden = true;
  wrap.appendChild(activity);

  const body = document.createElement("div");
  body.className = "msg-body";
  body.hidden = true;
  wrap.appendChild(body);

  const usage = document.createElement("div");
  usage.className = "usage-stats";
  usage.hidden = true;
  wrap.appendChild(usage);

  messagesEl.appendChild(wrap);
  messagesEl.scrollTop = messagesEl.scrollHeight;
  return { wrap, workStatus, activity, body, usage };
}

const WORK_STATUS_LABELS = {
  processing: "Sto elaborando la risposta…",
  reasoning: "Sto ragionando…",
};

const ACTIVE_PHASES = new Set(["processing", "reasoning", "tools", "responding"]);

function setWorkStatus(workStatusEl, phase) {
  const label = workStatusEl.querySelector(".work-status-label");
  if (phase === "done") {
    workStatusEl.hidden = true;
    return;
  }
  if (!ACTIVE_PHASES.has(phase)) return;
  workStatusEl.hidden = false;
  if (label) {
    label.textContent =
      phase === "processing"
        ? WORK_STATUS_LABELS.processing
        : WORK_STATUS_LABELS.reasoning;
  }
}

function formatUsd(value) {
  if (value < 0.01) return `$${value.toFixed(4)}`;
  return `$${value.toFixed(3)}`;
}

function renderUsageStats(usageEl, usage, model) {
  if (!usage || !state.devMode) return;

  const tokens = usage.tokens || {};
  const cost = usage.cost || {};
  const lines = [
    `Token — input: ${tokens.input_tokens ?? 0}, output: ${tokens.output_tokens ?? 0}, totale: ${tokens.total_tokens ?? 0}`,
  ];
  if (tokens.cache_read_input_tokens) {
    lines.push(`Cache read: ${tokens.cache_read_input_tokens}`);
  }
  if (cost.total_usd != null) {
    lines.push(
      `Costo stimato (${cost.pricing_key || model || "modello"}): ${formatUsd(cost.total_usd)} ` +
        `(in ${formatUsd(cost.input_usd || 0)}, out ${formatUsd(cost.output_usd || 0)})`
    );
  }

  usageEl.textContent = lines.join(" · ");
  usageEl.hidden = false;
}

function addSourceStep(activityEl, source, action) {
  activityEl.hidden = false;
  const item = document.createElement("div");
  item.className = "source-step";
  item.innerHTML =
    `<span class="source-name">${escapeHtml(source)}</span>` +
    `<span class="source-action">${escapeHtml(action)}</span>`;
  activityEl.appendChild(item);
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

document.querySelectorAll(".example-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    input.value = btn.textContent;
    input.focus();
  });
});

async function sendMessage(text) {
  if (state.busy) return;
  state.busy = true;
  sendBtn.disabled = true;
  appendMessage("user", text);
  input.value = "";

  const { wrap, workStatus, activity, body, usage } = appendAssistantShell();

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message: text,
        session_id: state.sessionId,
        stream: true,
      }),
    });

    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `Errore ${res.status}`);
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let preview = "";

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() || "";

      for (const line of lines) {
        if (!line.startsWith("data: ")) continue;
        const payload = JSON.parse(line.slice(6));

        if (payload.type === "status") {
          setWorkStatus(workStatus, payload.phase);
        } else if (payload.type === "source") {
          setWorkStatus(workStatus, "tools");
          addSourceStep(activity, payload.source, payload.action);
        } else if (payload.type === "token") {
          setWorkStatus(workStatus, "responding");
          body.hidden = false;
          preview += payload.content || "";
          // Anteprima grezza durante lo stream; il markdown finale arriva con "done".
          body.textContent = preview;
          messagesEl.scrollTop = messagesEl.scrollHeight;
        } else if (payload.type === "done") {
          state.sessionId = payload.session_id;
          const reply = payload.reply || preview;
          setWorkStatus(workStatus, "done");
          if (reply) {
            body.hidden = false;
            body.innerHTML = renderMessageContent(reply);
          } else if (!activity.children.length) {
            body.hidden = false;
            body.textContent = "(nessuna risposta)";
          }
          renderUsageStats(usage, payload.usage, state.model);
        } else if (payload.type === "error") {
          throw new Error(payload.message);
        }
      }
    }
  } catch (err) {
    wrap.remove();
    appendMessage("assistant", `Errore: ${err.message}`, "Sistema");
  } finally {
    state.busy = false;
    sendBtn.disabled = false;
    input.focus();
  }
}

form.addEventListener("submit", (e) => {
  e.preventDefault();
  const text = input.value.trim();
  if (text) sendMessage(text);
});

async function loadHealth() {
  try {
    const res = await fetch("/api/health");
    if (!res.ok) return;
    const data = await res.json();
    state.devMode = Boolean(data.dev_mode);
    state.model = data.model || null;
  } catch {
    // health opzionale in dev
  }
}

loadHealth();
appendMessage("assistant", welcome, "Assistente");
