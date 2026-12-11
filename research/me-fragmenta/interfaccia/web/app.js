const sampleSelect = document.getElementById("sample-select");
const fragmentSelect = document.getElementById("fragment-select");
const runBtn = document.getElementById("run-btn");
const statusEl = document.getElementById("status");
const queryCard = document.getElementById("query-card");
const neighborsGrid = document.getElementById("neighbors-grid");
const metricsEl = document.getElementById("metrics");

let currentMatch = null;

function mediaUrl(sampleId, file) {
  return `/media/${encodeURIComponent(sampleId)}/${encodeURIComponent(file)}`;
}

function setStatus(text) {
  statusEl.textContent = text;
}

function renderTile(sampleId, fragId, file, score, isGroundTruth) {
  const div = document.createElement("div");
  div.className = `tile${isGroundTruth ? " gt" : ""}`;
  const scoreText = typeof score === "number" ? score.toFixed(3) : "—";
  div.innerHTML = `
    <img src="${mediaUrl(sampleId, file)}" alt="Frammento ${fragId}" loading="lazy" />
    <div class="tile-meta">
      <strong>#${fragId}</strong> · score ${scoreText}
      ${isGroundTruth ? " · vicino vero" : ""}
    </div>
  `;
  return div;
}

function renderQuery() {
  if (!currentMatch) {
    queryCard.className = "card empty";
    queryCard.innerHTML = "<p>Scegli un documento e un frammento.</p>";
    neighborsGrid.innerHTML = '<p class="placeholder">I suggerimenti compariranno qui.</p>';
    metricsEl.textContent = "";
    return;
  }

  const queryId = Number(fragmentSelect.value);
  if (Number.isNaN(queryId)) {
    return;
  }

  const frag = currentMatch.fragments.find((f) => f.id === queryId);
  if (!frag) {
    return;
  }

  queryCard.className = "card";
  queryCard.innerHTML = "";
  queryCard.appendChild(
    renderTile(currentMatch.sample_id, frag.id, frag.file, null, false)
  );

  const ranked = currentMatch.rankings[String(queryId)] || [];
  neighborsGrid.innerHTML = "";
  if (!ranked.length) {
    neighborsGrid.innerHTML = '<p class="placeholder">Nessun candidato per questo frammento.</p>';
    return;
  }

  for (const item of ranked) {
    neighborsGrid.appendChild(
      renderTile(
        currentMatch.sample_id,
        item.candidate,
        item.file,
        item.score,
        item.is_ground_truth
      )
    );
  }

  metricsEl.textContent = `${currentMatch.n_fragments} frammenti · ${currentMatch.n_joins} join noti · analisi ${currentMatch.elapsed_s}s · query hit@5 ${(currentMatch.query_hit_at_5 * 100).toFixed(0)}%`;
}

async function loadSamples() {
  const response = await fetch("/api/samples");
  const samples = await response.json();
  sampleSelect.innerHTML = "";
  if (!samples.length) {
    sampleSelect.innerHTML = '<option value="">Nessun campione</option>';
    setStatus("Genera prima un dataset sintetico (me-thothlib generate).");
    return;
  }

  for (const sample of samples) {
    const option = document.createElement("option");
    option.value = sample.sample_id;
    option.textContent = `${sample.sample_id} (${sample.fragments} fr.)`;
    sampleSelect.appendChild(option);
  }

  runBtn.disabled = false;
  setStatus("Seleziona un documento e premi Analizza.");
}

async function runMatch(force = false) {
  const sampleId = sampleSelect.value;
  if (!sampleId) {
    return;
  }

  runBtn.disabled = true;
  fragmentSelect.disabled = true;
  setStatus("Analisi in corso con ThothLib…");

  try {
    const response = await fetch("/api/match", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ sample_id: sampleId, force }),
    });
    if (!response.ok) {
      const err = await response.json();
      throw new Error(err.error || response.statusText);
    }
    currentMatch = await response.json();

    fragmentSelect.innerHTML = "";
    for (const frag of currentMatch.fragments) {
      const option = document.createElement("option");
      option.value = String(frag.id);
      option.textContent = frag.label;
      fragmentSelect.appendChild(option);
    }
    fragmentSelect.disabled = false;

    setStatus(
      `Analisi completata in ${currentMatch.elapsed_s}s · query hit@5 ${(currentMatch.query_hit_at_5 * 100).toFixed(0)}% su questo documento.`
    );
    renderQuery();
  } catch (error) {
    setStatus(`Errore: ${error.message}`);
    currentMatch = null;
    renderQuery();
  } finally {
    runBtn.disabled = false;
  }
}

sampleSelect.addEventListener("change", () => {
  currentMatch = null;
  fragmentSelect.innerHTML = '<option value="">Esegui Analizza documento</option>';
  fragmentSelect.disabled = true;
  renderQuery();
});

fragmentSelect.addEventListener("change", renderQuery);
runBtn.addEventListener("click", () => runMatch(false));

loadSamples().catch((error) => setStatus(`Errore caricamento: ${error.message}`));
