const form = document.querySelector("#telemetry-form");
const button = document.querySelector("#predict-button");
const resultPanel = document.querySelector("#prediction-result");
const errorPanel = document.querySelector("#form-error");
const historyBody = document.querySelector("#history-body");
let predictionHistory = [];

const fields = ["temperature_c", "vibration_mm_s", "operating_hours", "load_percentage", "error_count_30d"];

function collectTelemetry() {
  return Object.fromEntries(fields.map((field) => [field, Number(document.querySelector(`#${field}`).value)]));
}

function renderResult(data) {
  const maintenance = data.prediction === "maintenance_required";
  resultPanel.className = `result-state ${maintenance ? "maintenance" : "normal"}`;
  resultPanel.innerHTML = `<div class="result-icon">${maintenance ? "⚠" : "✓"}</div><p class="result-kicker">PREDICTION COMPLETE</p><h3>${maintenance ? "MAINTENANCE RECOMMENDED" : "NORMAL OPERATION"}</h3><div class="confidence">${(data.confidence * 100).toFixed(2)}%</div><p>${maintenance ? "Current telemetry suggests an increased maintenance requirement." : "Current telemetry is consistent with normal machine operation."}</p>`;
}

function renderHistory() {
  if (!predictionHistory.length) return;
  historyBody.innerHTML = predictionHistory.map((item) => `<tr><td>${item.time}</td><td>${item.telemetry.temperature_c} °C</td><td>${item.telemetry.vibration_mm_s} mm/s</td><td>${item.telemetry.load_percentage}%</td><td><span class="tag ${item.data.prediction === "maintenance_required" ? "maintenance" : ""}">${item.data.label}</span></td><td>${(item.data.confidence * 100).toFixed(2)}%</td></tr>`).join("");
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (button.disabled) return;
  errorPanel.textContent = "";
  button.disabled = true;
  button.firstChild.textContent = "ANALYZING... ";
  const telemetry = collectTelemetry();
  try {
    const response = await fetch("/predict", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(telemetry)});
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Prediction request failed.");
    renderResult(data);
    predictionHistory.unshift({time: new Date().toLocaleTimeString([], {hour12: false}), telemetry, data});
    predictionHistory = predictionHistory.slice(0, 5);
    renderHistory();
  } catch (error) {
    errorPanel.textContent = error.message;
  } finally {
    button.disabled = false;
    button.firstChild.textContent = "RUN PREDICTION ";
  }
});

async function loadModelInfo() {
  const container = document.querySelector("#model-info");
  try {
    const response = await fetch("/api/model-info");
    const info = await response.json();
    if (!response.ok) throw new Error("Model information unavailable.");
    container.innerHTML = `<div><span>MODEL</span><strong>${info.model}</strong></div><div><span>DATASET</span><strong>${info.dataset}</strong></div><div><span>SAMPLES</span><strong>${info.dataset_rows}</strong></div><div><span>FEATURES</span><strong>${info.features.length}</strong></div><div><span>ACCURACY</span><strong>${(info.metrics.accuracy * 100).toFixed(2)}%</strong></div><div><span>F1 SCORE</span><strong>${(info.metrics.f1_score * 100).toFixed(2)}%</strong></div>`;
  } catch (error) {
    container.innerHTML = `<div><span>STATUS</span><strong>${error.message}</strong></div>`;
  }
}

loadModelInfo();
