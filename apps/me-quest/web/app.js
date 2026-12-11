const STORAGE_KEY = "me-quest";

let index = null;
let currentPath = null;
let currentStep = 0;

function normalize(text) {
  return (text || "")
    .trim()
    .toLowerCase()
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "");
}

function answersForClue(clue) {
  const raw = [clue.password, ...(clue.accept || [])];
  return raw.map(normalize).filter(Boolean);
}

function loadProgress(pathId) {
  try {
    const all = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{}");
    return all[pathId] || { step: 0 };
  } catch {
    return { step: 0 };
  }
}

function saveProgress(pathId, step) {
  try {
    const all = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{}");
    all[pathId] = { step, updated: Date.now() };
    localStorage.setItem(STORAGE_KEY, JSON.stringify(all));
  } catch {
    /* ignore */
  }
}

function clearProgress(pathId) {
  try {
    const all = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{}");
    delete all[pathId];
    localStorage.setItem(STORAGE_KEY, JSON.stringify(all));
  } catch {
    /* ignore */
  }
}

async function loadJson(path) {
  const res = await fetch(path);
  if (!res.ok) throw new Error(`Cannot load ${path}`);
  return res.json();
}

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text || "";
  return div.innerHTML;
}

function riddleHtml(text) {
  const parts = (text || "").split(/\n\n+/);
  if (parts.length < 2) {
    return `<p class="riddle">${escapeHtml(text)}</p>`;
  }
  const quatrain = parts.slice(0, -1).join("\n\n");
  const question = parts[parts.length - 1];
  return `
    <blockquote class="riddle-quatrain">${escapeHtml(quatrain)}</blockquote>
    <p class="riddle-question">${escapeHtml(question)}</p>
  `;
}

function setTitle(text) {
  document.getElementById("screen-title").textContent = text;
}

function renderHome() {
  setTitle("Caccia al tesoro");
  const main = document.getElementById("main");
  main.innerHTML = `
    <div class="screen-intro">
      <p>Scegli un percorso e risolvi gli indizi in rima seguendo l'ordine di visita del museo. Ogni password si trova osservando i reperti in sala.</p>
    </div>
    <ul class="path-list" id="path-list"></ul>
  `;
  const list = document.getElementById("path-list");
  for (const entry of index.paths_index) {
    const li = document.createElement("li");
    const lang = entry.locale === "it" ? "Italiano" : "English";
    li.innerHTML = `
      <button type="button" class="path-card" data-file="${escapeHtml(entry.file)}">
        <h2>${escapeHtml(entry.title)}</h2>
        <p>${escapeHtml(entry.subtitle)}</p>
        <span class="badge">${lang} · ${entry.clues_count} indizi · ${escapeHtml(entry.visit_order || "")}</span>
      </button>
    `;
    list.appendChild(li);
  }
  list.addEventListener("click", async (e) => {
    const btn = e.target.closest("[data-file]");
    if (!btn) return;
    await startPath(btn.dataset.file);
  });
}

async function startPath(file) {
  currentPath = await loadJson(`data/${file}`);
  const saved = loadProgress(currentPath.id);
  currentStep = Math.min(saved.step, currentPath.clues.length);
  if (currentStep >= currentPath.clues.length) {
    renderComplete();
  } else if (currentStep === 0) {
    renderPathIntro();
  } else {
    renderClue();
  }
}

function renderPathIntro() {
  setTitle(currentPath.title);
  const main = document.getElementById("main");
  main.innerHTML = `
    <div class="screen-intro">
      <p>${escapeHtml(currentPath.intro)}</p>
      <p><strong>Percorso:</strong> ${escapeHtml(currentPath.visit_order || "")}</p>
    </div>
    <button type="button" class="btn btn-primary btn-block" id="btn-start">Inizia</button>
    <button type="button" class="btn btn-ghost btn-block" id="btn-back" style="margin-top:0.5rem">← Percorsi</button>
  `;
  document.getElementById("btn-start").addEventListener("click", () => {
    currentStep = 0;
    renderClue();
  });
  document.getElementById("btn-back").addEventListener("click", () => {
    currentPath = null;
    renderHome();
  });
}

function renderClue() {
  const clue = currentPath.clues[currentStep];
  const total = currentPath.clues.length;
  const pct = Math.round((currentStep / total) * 100);

  setTitle(`${currentPath.title}`);
  const main = document.getElementById("main");
  main.innerHTML = `
    <div class="progress">
      <div class="progress-bar" role="progressbar" aria-valuenow="${currentStep}" aria-valuemin="0" aria-valuemax="${total}">
        <div class="progress-fill" style="width:${pct}%"></div>
      </div>
      <span class="progress-label">${currentStep + 1}/${total}</span>
    </div>
    <span class="room-tag">${escapeHtml(clue.room)}</span>
    ${riddleHtml(clue.riddle)}
    <form id="clue-form" class="form-row" autocomplete="off">
      <input type="text" id="password-input" placeholder="Password" inputmode="text" autocapitalize="off" autocorrect="off" spellcheck="false" aria-label="Password" />
      <button type="submit" class="btn btn-primary">OK</button>
    </form>
    <p class="feedback" id="feedback" aria-live="polite"></p>
    <button type="button" class="btn btn-ghost btn-block" id="btn-hint">Mostra suggerimento</button>
    <div class="hint-box" id="hint-box" hidden>${escapeHtml(clue.hint || "")}</div>
    <div class="toolbar">
      <button type="button" class="btn btn-ghost" id="btn-quit">Esci</button>
      <button type="button" class="btn btn-ghost" id="btn-reset">Ricomincia</button>
    </div>
  `;

  const form = document.getElementById("clue-form");
  const input = document.getElementById("password-input");
  const feedback = document.getElementById("feedback");

  document.getElementById("btn-hint").addEventListener("click", () => {
    document.getElementById("hint-box").hidden = false;
  });

  document.getElementById("btn-quit").addEventListener("click", () => {
    saveProgress(currentPath.id, currentStep);
    currentPath = null;
    renderHome();
  });

  document.getElementById("btn-reset").addEventListener("click", () => {
    if (confirm("Ricominciare il percorso dall'inizio?")) {
      clearProgress(currentPath.id);
      currentStep = 0;
      renderPathIntro();
    }
  });

  form.addEventListener("submit", (e) => {
    e.preventDefault();
    const guess = normalize(input.value);
    const valid = answersForClue(clue);
    if (!guess) {
      feedback.textContent = "Inserisci una risposta.";
      feedback.className = "feedback error";
      return;
    }
    if (valid.includes(guess)) {
      feedback.textContent = clue.success || "Corretto!";
      feedback.className = "feedback success";
      input.disabled = true;
      form.querySelector("button").disabled = true;
      currentStep += 1;
      saveProgress(currentPath.id, currentStep);
      setTimeout(() => {
        if (currentStep >= currentPath.clues.length) {
          renderComplete();
        } else {
          renderClue();
        }
      }, 1400);
    } else {
      feedback.textContent = "Non è la password giusta. Osserva il reperto e riprova.";
      feedback.className = "feedback error";
      input.select();
    }
  });

  input.focus();
}

function renderComplete() {
  setTitle("Completato!");
  const last = currentPath.clues[currentPath.clues.length - 1];
  const main = document.getElementById("main");
  main.innerHTML = `
    <div class="complete-screen">
      <div class="icon" aria-hidden="true">𓂀</div>
      <h2>Percorso completato</h2>
      <p>${escapeHtml(last.success || "Hai risolto tutti gli indizi!")}</p>
      <button type="button" class="btn btn-primary btn-block" id="btn-home">Altri percorsi</button>
      <button type="button" class="btn btn-ghost btn-block" id="btn-replay" style="margin-top:0.5rem">Rigioca</button>
    </div>
  `;
  document.getElementById("btn-home").addEventListener("click", () => {
    currentPath = null;
    renderHome();
  });
  document.getElementById("btn-replay").addEventListener("click", () => {
    clearProgress(currentPath.id);
    currentStep = 0;
    renderPathIntro();
  });
}

async function init() {
  try {
    index = await loadJson("data/index.json");
    renderHome();
  } catch (err) {
    document.getElementById("main").innerHTML = `<p class="feedback error">Errore di caricamento: ${escapeHtml(err.message)}</p>`;
  }
}

init();
