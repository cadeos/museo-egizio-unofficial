const token = window.location.pathname.split("/").filter(Boolean).pop();

const loading = document.getElementById("share-loading");
const errorEl = document.getElementById("share-error");
const image = document.getElementById("share-image");
const hint = document.getElementById("share-hint");
const download = document.getElementById("share-download");

async function loadShare() {
  if (!token) {
    showError("Link non valido.");
    return;
  }

  try {
    const metaRes = await fetch(`/api/share/${token}/meta`);
    if (!metaRes.ok) {
      throw new Error("Link scaduto o non valido.");
    }
    const meta = await metaRes.json();
    image.src = meta.image_url;
    download.href = meta.image_url;
    image.classList.remove("hidden");
    hint.classList.remove("hidden");
    download.classList.remove("hidden");
    loading.classList.add("hidden");
  } catch (err) {
    showError(err.message || "Impossibile caricare il ritratto.");
  }
}

function showError(message) {
  loading.classList.add("hidden");
  errorEl.textContent = message;
  errorEl.classList.remove("hidden");
}

loadShare();
