/* ME Portrait — consent-gated webcam flow */

const CONSENT_VERSION = "1";

let consentGiven = false;
let cameraStream = null;
let capturedBlob = null;
let sessionQrLoaded = false;

const $ = (id) => document.getElementById(id);

const consentOverlay = $("consent-overlay");
const consentCheckbox = $("consent-checkbox");
const consentAccept = $("consent-accept");
const consentDecline = $("consent-decline");
const declineScreen = $("decline-screen");
const app = $("app");
const workspace = $("workspace");

const cameraVideo = $("camera-video");
const captureCanvas = $("capture-canvas");
const capturePreview = $("capture-preview");
const cameraActions = $("camera-actions");
const generateActions = $("generate-actions");
const resultSection = $("result-section");
const resultImage = $("result-image");
const sessionQr = $("session-qr");
const shareQr = $("share-qr");
const statusEl = $("status");

const btnPhoneQr = $("btn-phone-qr");
const phoneQrPopover = $("phone-qr-popover");

function showStatus(message, isError = false) {
  statusEl.textContent = message;
  statusEl.classList.toggle("error", isError);
  statusEl.classList.remove("hidden");
}

function hideStatus() {
  statusEl.classList.add("hidden");
}

function setQrImage(imgEl, targetUrl) {
  imgEl.src = `/api/qr?data=${encodeURIComponent(targetUrl)}`;
}

async function ensureSessionQr() {
  if (sessionQrLoaded) return;
  try {
    const res = await fetch("/api/session-url");
    const data = await res.json();
    setQrImage(sessionQr, data.url);
  } catch {
    setQrImage(sessionQr, window.location.origin + "/");
  }
  sessionQrLoaded = true;
}

function closePopovers() {
  phoneQrPopover.classList.add("hidden");
  btnPhoneQr.setAttribute("aria-expanded", "false");
}

function togglePopover(btn, panel, beforeOpen) {
  const isOpen = !panel.classList.contains("hidden");
  if (isOpen) {
    closePopovers();
    return;
  }
  closePopovers();
  if (beforeOpen) beforeOpen();
  panel.classList.remove("hidden");
  btn.setAttribute("aria-expanded", "true");
}

btnPhoneQr.addEventListener("click", async (e) => {
  e.stopPropagation();
  togglePopover(btnPhoneQr, phoneQrPopover, ensureSessionQr);
});

document.addEventListener("click", (e) => {
  if (phoneQrPopover.contains(e.target) || btnPhoneQr.contains(e.target)) {
    return;
  }
  closePopovers();
});

function setWorkspaceMode(mode) {
  workspace.classList.remove("workspace--capture", "workspace--result");
  if (mode) workspace.classList.add(mode);
}

consentCheckbox.addEventListener("change", () => {
  consentAccept.disabled = !consentCheckbox.checked;
});

consentDecline.addEventListener("click", () => {
  consentGiven = false;
  consentOverlay.classList.add("hidden");
  declineScreen.classList.remove("hidden");
});

consentAccept.addEventListener("click", async () => {
  if (!consentCheckbox.checked) return;
  consentGiven = true;
  consentOverlay.classList.add("hidden");
  app.classList.remove("hidden");
  setWorkspaceMode("workspace--capture");
  await startCamera();
});

async function startCamera() {
  if (!consentGiven) {
    return;
  }
  try {
    cameraStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 960 } },
      audio: false,
    });
    cameraVideo.srcObject = cameraStream;
    cameraVideo.classList.remove("hidden");
    capturePreview.classList.add("hidden");
  } catch (err) {
    showStatus(
      "Impossibile accedere alla fotocamera. Verifica i permessi del browser.",
      true,
    );
    console.error(err);
  }
}

function stopCamera() {
  if (cameraStream) {
    cameraStream.getTracks().forEach((t) => t.stop());
    cameraStream = null;
  }
}

$("btn-capture").addEventListener("click", () => {
  if (!consentGiven || !cameraStream) return;

  const video = cameraVideo;
  const canvas = captureCanvas;
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(video, 0, 0);

  canvas.toBlob(
    (blob) => {
      if (!blob) return;
      capturedBlob = blob;
      capturePreview.src = URL.createObjectURL(blob);
      cameraVideo.classList.add("hidden");
      capturePreview.classList.remove("hidden");
      cameraActions.classList.add("hidden");
      generateActions.classList.remove("hidden");
      stopCamera();
    },
    "image/jpeg",
    0.92,
  );
});

$("btn-retake").addEventListener("click", async () => {
  capturedBlob = null;
  capturePreview.classList.add("hidden");
  generateActions.classList.add("hidden");
  cameraActions.classList.remove("hidden");
  resultSection.classList.add("hidden");
  $("camera-section").classList.remove("hidden");
  setWorkspaceMode("workspace--capture");
  closePopovers();
  hideStatus();
  await startCamera();
});

$("btn-generate").addEventListener("click", async () => {
  if (!consentGiven || !capturedBlob) return;

  const btn = $("btn-generate");
  btn.disabled = true;
  showStatus("Generazione in corso… può richiedere un minuto.");

  const form = new FormData();
  form.append("photo", capturedBlob, "capture.jpg");
  form.append("consent_accepted", "true");
  form.append("consent_version", CONSENT_VERSION);

  try {
    const res = await fetch("/api/generate", { method: "POST", body: form });
    const payload = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(payload.detail || `Errore ${res.status}`);
    }

    const dataUrl = `data:image/png;base64,${payload.image_base64}`;
    resultImage.src = dataUrl;
    $("btn-download").href = dataUrl;
    setQrImage(shareQr, payload.share_url);

    $("camera-section").classList.add("hidden");
    resultSection.classList.remove("hidden");
    setWorkspaceMode("workspace--result");
    hideStatus();
  } catch (err) {
    showStatus(err.message || "Generazione non riuscita.", true);
  } finally {
    btn.disabled = false;
  }
});

$("btn-restart").addEventListener("click", async () => {
  capturedBlob = null;
  resultSection.classList.add("hidden");
  $("camera-section").classList.remove("hidden");
  capturePreview.classList.add("hidden");
  generateActions.classList.add("hidden");
  cameraActions.classList.remove("hidden");
  setWorkspaceMode("workspace--capture");
  closePopovers();
  hideStatus();
  await startCamera();
});

// Guard: never call getUserMedia without consent
const originalGetUserMedia = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
navigator.mediaDevices.getUserMedia = function guardedGetUserMedia(constraints) {
  if (!consentGiven) {
    return Promise.reject(new DOMException("Consent required", "NotAllowedError"));
  }
  return originalGetUserMedia(constraints);
};
