const codeSelect = document.getElementById("code-select");
const signSelect = document.getElementById("sign-select");
const qualitySelect = document.getElementById("quality-select");
const runBtn = document.getElementById("run-btn");
const sampleBtn = document.getElementById("sample-btn");
const statusEl = document.getElementById("status");
const queryCard = document.getElementById("query-card");
const neighborsGrid = document.getElementById("neighbors-grid");
const metricsEl = document.getElementById("metrics");

let meta = null;
let lastResult = null;
let codes = [];

function mediaUrl(index) {
  return `/media/${encodeURIComponent(index)}.png`;
}

function setStatus(text) {
  statusEl.textContent = text;
}

function renderTile(index, signCode, score, isGroundTruth, rank) {
  const div = document.createElement("div");
  div.className = `tile${isGroundTruth ? " gt" : ""}`;
  const scoreText = typeof score === "number" ? score.toFixed(3) : "—";
  const rankText = typeof rank === "number" ? `#${rank}` : "";
  div.innerHTML = `
    <img src="${mediaUrl(index)}" alt="Segno ${signCode}" loading="lazy" />
    <div class="tile-meta">
      <strong>${signCode}</strong>${rankText ? ` · ${rankText}` : ""} · score ${scoreText}
      ${isGroundTruth ? " · classe corretta" : ""}
    </div>
  `;
  return div;
}

function clearResults() {
  lastResult = null;
  queryCard.className = "card empty";
  queryCard.innerHTML = "<p>Scegli un codice Gardiner e un’istanza.</p>";
  neighborsGrid.innerHTML = '<p class="placeholder">I suggerimenti compariranno qui.</p>';
  metricsEl.textContent = meta
    ? `${meta.dataset_size} segni · ${meta.n_codes} codici Gardiner`
    : "";
}

function renderResult(result) {
  lastResult = result;
  queryCard.className = "card";
  queryCard.innerHTML = "";

  const tile = renderTile(result.query_index, result.query_sign_code, null, false, null);
  queryCard.appendChild(tile);

  const pred = document.createElement("div");
  pred.className = "prediction";
  const ok = result.correct_prediction;
  pred.innerHTML = `
    Predizione: <strong class="${ok ? "ok" : "bad"}">${result.predicted_sign_code}</strong>
    ${ok ? " · corretta" : ` · GT ${result.query_sign_code}`}
    · ${result.mode} · ${result.elapsed_s}s
  `;
  queryCard.appendChild(pred);

  neighborsGrid.innerHTML = "";
  if (!result.candidates.length) {
    neighborsGrid.innerHTML = '<p class="placeholder">Nessun candidato.</p>';
    return;
  }

  for (const item of result.candidates) {
    neighborsGrid.appendChild(
      renderTile(
        item.index,
        item.sign_code,
        item.score,
        item.is_correct_class,
        item.rank
      )
    );
  }

  const hit = result.retrieval_hit_at_10 ? "hit@10 sì" : "hit@10 no";
  metricsEl.textContent = `${meta.dataset_size} segni · pred ${ok ? "ok" : "err"} · ${hit} · ${result.elapsed_s}s · ${result.quality}`;
}

async function loadCodes() {
  const [metaRes, codesRes] = await Promise.all([
    fetch("/api/meta"),
    fetch("/api/codes"),
  ]);
  meta = await metaRes.json();
  codes = await codesRes.json();

  codeSelect.innerHTML = "";
  if (!codes.length) {
    codeSelect.innerHTML = '<option value="">Nessun codice</option>';
    setStatus("Esegui prima: me-papyrus-plus fetch-data");
    return;
  }

  for (const row of codes) {
    const option = document.createElement("option");
    option.value = row.sign_code;
    option.textContent = `${row.sign_code} (${row.count})`;
    codeSelect.appendChild(option);
  }

  metricsEl.textContent = `${meta.dataset_size} segni · ${meta.n_codes} codici Gardiner`;
  setStatus("Seleziona un codice, un’istanza e premi Identifica.");
  await loadSignsForCode(codeSelect.value);
}

async function loadSignsForCode(code) {
  signSelect.disabled = true;
  signSelect.innerHTML = '<option value="">Caricamento…</option>';
  runBtn.disabled = true;
  clearResults();

  if (!code) {
    signSelect.innerHTML = '<option value="">Seleziona un codice</option>';
    return;
  }

  const response = await fetch(`/api/signs?code=${encodeURIComponent(code)}`);
  const signs = await response.json();
  signSelect.innerHTML = "";

  if (!signs.length) {
    signSelect.innerHTML = '<option value="">Nessuna istanza</option>';
    return;
  }

  for (const sign of signs) {
    const option = document.createElement("option");
    option.value = String(sign.index);
    option.textContent = sign.label;
    signSelect.appendChild(option);
  }

  signSelect.disabled = false;
  runBtn.disabled = false;

  queryCard.className = "card";
  queryCard.innerHTML = "";
  queryCard.appendChild(
    renderTile(Number(signSelect.value), code, null, false, null)
  );
}

async function runMatch() {
  const queryIndex = Number(signSelect.value);
  if (Number.isNaN(queryIndex)) {
    return;
  }

  runBtn.disabled = true;
  sampleBtn.disabled = true;
  setStatus("Identificazione in corso con PaPYrus+…");

  try {
    const response = await fetch("/api/match", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query_index: queryIndex,
        quality: qualitySelect.value,
        top_k: 10,
      }),
    });
    if (!response.ok) {
      const err = await response.json();
      throw new Error(err.error || response.statusText);
    }
    const result = await response.json();
    renderResult(result);
    const predLabel = result.correct_prediction ? "predizione corretta" : "predizione errata";
    const hitLabel = result.retrieval_hit_at_10
      ? "classe vera in top-10"
      : "classe vera assente in top-10";
    setStatus(
      `Completato in ${result.elapsed_s}s · ${predLabel} · ${hitLabel} (${result.mode}).`
    );
  } catch (error) {
    setStatus(`Errore: ${error.message}`);
    clearResults();
  } finally {
    runBtn.disabled = false;
    sampleBtn.disabled = false;
  }
}

async function pickRandomSample() {
  sampleBtn.disabled = true;
  try {
    const response = await fetch("/api/sample?limit=80");
    const pool = await response.json();
    if (!pool.length) {
      setStatus("Campione vuoto.");
      return;
    }
    const chosen = pool[Math.floor(Math.random() * pool.length)];

    codeSelect.value = chosen.sign_code;
    await loadSignsForCode(chosen.sign_code);
    signSelect.value = String(chosen.index);
    queryCard.className = "card";
    queryCard.innerHTML = "";
    queryCard.appendChild(
      renderTile(chosen.index, chosen.sign_code, null, false, null)
    );
    setStatus(`Campione: ${chosen.sign_code} · #${chosen.index}. Premi Identifica.`);
  } catch (error) {
    setStatus(`Errore campione: ${error.message}`);
  } finally {
    sampleBtn.disabled = false;
  }
}

codeSelect.addEventListener("change", () => {
  loadSignsForCode(codeSelect.value).catch((error) =>
    setStatus(`Errore: ${error.message}`)
  );
});

signSelect.addEventListener("change", () => {
  const idx = Number(signSelect.value);
  const code = codeSelect.value;
  if (Number.isNaN(idx) || !code) {
    return;
  }
  lastResult = null;
  neighborsGrid.innerHTML = '<p class="placeholder">I suggerimenti compariranno qui.</p>';
  queryCard.className = "card";
  queryCard.innerHTML = "";
  queryCard.appendChild(renderTile(idx, code, null, false, null));
});

runBtn.addEventListener("click", () => runMatch());
sampleBtn.addEventListener("click", () => pickRandomSample());

loadCodes().catch((error) => setStatus(`Errore caricamento: ${error.message}`));
