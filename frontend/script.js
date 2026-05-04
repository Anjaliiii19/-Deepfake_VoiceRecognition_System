/* ────────────────────────────────────────────────────────────
   Deepfake Voice Detection — Frontend Logic
──────────────────────────────────────────────────────────── */

const API_ENDPOINT = "http://localhost:5000/predict";

// ── DOM refs ──────────────────────────────────────────────
const dropZone      = document.getElementById("dropZone");
const fileInput     = document.getElementById("fileInput");
const fileInfo      = document.getElementById("fileInfo");
const fileName      = document.getElementById("fileName");
const fileSize      = document.getElementById("fileSize");
const fileRemove    = document.getElementById("fileRemove");
const waveformWrap  = document.getElementById("waveformWrap");
const waveCanvas    = document.getElementById("waveformCanvas");
const btnCheck      = document.getElementById("btnCheck");
const uploadSection = document.getElementById("uploadSection");
const loadingCard   = document.getElementById("loadingCard");
const loadingMsg    = document.getElementById("loadingMsg");
const progressFill  = document.getElementById("progressFill");
const resultCard    = document.getElementById("resultCard");
const resultVerdict = document.getElementById("resultVerdict");
const verdictIcon   = document.getElementById("verdictIcon");
const verdictLabel  = document.getElementById("verdictLabel");
const verdictSub    = document.getElementById("verdictSub");
const humanBar      = document.getElementById("humanBar");
const aiBar         = document.getElementById("aiBar");
const humanPct      = document.getElementById("humanPct");
const aiPct         = document.getElementById("aiPct");
const resultMeta    = document.getElementById("resultMeta");
const btnReset      = document.getElementById("btnReset");
const errorCard     = document.getElementById("errorCard");
const errorMsg      = document.getElementById("errorMsg");
const btnResetErr   = document.getElementById("btnResetErr");

let selectedFile = null;

// ── File selection ────────────────────────────────────────
dropZone.addEventListener("click", () => fileInput.click());

fileInput.addEventListener("change", (e) => {
  if (e.target.files.length) handleFile(e.target.files[0]);
});

dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropZone.classList.add("drag-over");
});
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag-over"));
dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropZone.classList.remove("drag-over");
  if (e.dataTransfer.files.length) handleFile(e.dataTransfer.files[0]);
});

fileRemove.addEventListener("click", resetFileSelection);

function handleFile(file) {
  const allowed = ["audio/wav", "audio/mpeg", "audio/mp3", "audio/flac",
                   "audio/ogg", "audio/x-wav", "audio/wave", "audio/m4a",
                   "audio/mp4", "audio/x-m4a"];
  const extAllowed = /\.(wav|mp3|flac|ogg|m4a)$/i.test(file.name);

  if (!extAllowed && !allowed.includes(file.type)) {
    showError("Unsupported file type. Please upload WAV, MP3, FLAC, or OGG.");
    return;
  }
  if (file.size > 20 * 1024 * 1024) {
    showError("File is too large. Maximum size is 20 MB.");
    return;
  }

  selectedFile = file;
  fileName.textContent = file.name;
  fileSize.textContent = formatBytes(file.size);
  fileInfo.hidden = false;
  btnCheck.disabled = false;

  // Draw waveform preview
  drawWaveform(file);
}

function resetFileSelection() {
  selectedFile = null;
  fileInput.value = "";
  fileInfo.hidden = true;
  waveformWrap.hidden = true;
  btnCheck.disabled = true;
}

// ── Waveform drawing ──────────────────────────────────────
function drawWaveform(file) {
  const reader = new FileReader();
  reader.onload = async (e) => {
    try {
      const ctx = new (window.AudioContext || window.webkitAudioContext)();
      const buffer = await ctx.decodeAudioData(e.target.result.slice(0));
      const data   = buffer.getChannelData(0);
      renderWave(data);
      waveformWrap.hidden = false;
    } catch {
      // Browser couldn't decode (e.g. mp3 codec missing) — just hide waveform
      waveformWrap.hidden = true;
    }
  };
  reader.readAsArrayBuffer(file);
}

function renderWave(data) {
  const canvas = waveCanvas;
  const dpr    = window.devicePixelRatio || 1;
  canvas.width = canvas.offsetWidth * dpr || 600 * dpr;
  canvas.height = 56 * dpr;
  const ctx    = canvas.getContext("2d");
  ctx.scale(dpr, dpr);

  const W = canvas.width / dpr;
  const H = canvas.height / dpr;
  const step    = Math.ceil(data.length / W);
  const midY    = H / 2;

  ctx.clearRect(0, 0, W, H);

  // Gradient stroke
  const grad = ctx.createLinearGradient(0, 0, W, 0);
  grad.addColorStop(0,   "#00e5ff");
  grad.addColorStop(.5,  "#00ff9d");
  grad.addColorStop(1,   "#00e5ff");
  ctx.strokeStyle = grad;
  ctx.lineWidth   = 1;
  ctx.globalAlpha = .85;

  ctx.beginPath();
  for (let x = 0; x < W; x++) {
    let min = 1, max = -1;
    for (let s = 0; s < step; s++) {
      const v = data[x * step + s] || 0;
      if (v < min) min = v;
      if (v > max) max = v;
    }
    ctx.moveTo(x, midY + min * midY * .9);
    ctx.lineTo(x, midY + max * midY * .9);
  }
  ctx.stroke();
}

// ── Loading sequence ──────────────────────────────────────
const LOADING_STEPS = [
  "Reading audio stream…",
  "Resampling to 16kHz mono…",
  "Extracting MFCC features…",
  "Computing spectral deltas…",
  "Running classifier…",
  "Finalising prediction…",
];

let loadingTimer = null;

function startLoading() {
  uploadSection.hidden = true;
  loadingCard.hidden   = false;
  resultCard.hidden    = true;
  errorCard.hidden     = true;

  let step = 0;
  progressFill.style.width = "0%";
  loadingMsg.textContent   = LOADING_STEPS[0];

  loadingTimer = setInterval(() => {
    step++;
    if (step < LOADING_STEPS.length) {
      loadingMsg.textContent = LOADING_STEPS[step];
      progressFill.style.width = `${Math.round((step / LOADING_STEPS.length) * 85)}%`;
    }
  }, 600);
}

function stopLoading() {
  clearInterval(loadingTimer);
  progressFill.style.width = "100%";
}

// ── Prediction ────────────────────────────────────────────
btnCheck.addEventListener("click", () => {
  if (!selectedFile) return;
  runPrediction(selectedFile);
});

async function runPrediction(file) {
  startLoading();

  const formData = new FormData();
  formData.append("file", file);

  try {
    const res = await fetch(API_ENDPOINT, {
      method: "POST",
      body:   formData,
    });

    const json = await res.json();
    stopLoading();

    if (!res.ok) {
      showError(json.error || `Server error (${res.status})`);
      return;
    }

    showResult(json);
  } catch (err) {
    stopLoading();
    if (err.name === "TypeError") {
      showError(
        "Cannot connect to the backend server.\n\n" +
        "Make sure you have run:\n  cd backend && python app.py"
      );
    } else {
      showError(err.message || "Unexpected error.");
    }
  }
}

// ── Show result ───────────────────────────────────────────
function showResult(data) {
  loadingCard.hidden = true;
  resultCard.hidden  = false;

  const isHuman = data.prediction === "Human";
  const probs   = data.probabilities || {};
  const hPct    = Math.round((probs.Human ?? (isHuman ? data.confidence : 1 - data.confidence)) * 100);
  const aPct    = Math.round((probs.AI    ?? (isHuman ? 1 - data.confidence : data.confidence)) * 100);
  const confPct = Math.round(data.confidence * 100);

  // Verdict panel
  resultVerdict.className = "result-verdict " + (isHuman ? "human" : "ai");
  verdictIcon.textContent  = isHuman ? "👤" : "🤖";
  verdictLabel.textContent = isHuman ? "Human Voice" : "AI Generated Voice";
  verdictLabel.style.color = isHuman ? "var(--human)" : "var(--ai)";
  verdictSub.textContent   = `${confPct}% confidence`;

  // Animate bars
  setTimeout(() => {
    humanBar.style.width = hPct + "%";
    aiBar.style.width    = aPct + "%";
    humanPct.textContent = hPct + "%";
    aiPct.textContent    = aPct + "%";
  }, 100);

  humanPct.style.color = "var(--human)";
  aiPct.style.color    = "var(--ai)";

  // Meta info
  resultMeta.innerHTML =
    `FILE: ${escHtml(selectedFile?.name || "–")}<br>` +
    `SIZE: ${formatBytes(selectedFile?.size || 0)}<br>` +
    `MODEL: Random Forest + MFCC (40 coefficients + Δ + Δ²)`;
}

// ── Error display ─────────────────────────────────────────
function showError(msg) {
  clearInterval(loadingTimer);
  uploadSection.hidden = true;
  loadingCard.hidden   = true;
  resultCard.hidden    = true;
  errorCard.hidden     = false;
  errorMsg.textContent = msg;
}

// ── Reset ─────────────────────────────────────────────────
[btnReset, btnResetErr].forEach((btn) =>
  btn.addEventListener("click", resetAll)
);

function resetAll() {
  resetFileSelection();
  uploadSection.hidden = false;
  loadingCard.hidden   = true;
  resultCard.hidden    = true;
  errorCard.hidden     = true;
  progressFill.style.width = "0%";
  humanBar.style.width = "0%";
  aiBar.style.width    = "0%";
}

// ── Helpers ───────────────────────────────────────────────
function formatBytes(bytes) {
  if (bytes < 1024)        return bytes + " B";
  if (bytes < 1024 ** 2)   return (bytes / 1024).toFixed(1) + " KB";
  return (bytes / 1024 ** 2).toFixed(2) + " MB";
}

function escHtml(str) {
  return str.replace(/[&<>"']/g, (c) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])
  );
}
