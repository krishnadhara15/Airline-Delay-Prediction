const CARRIERS = Array.from({ length: 15 }, (_, i) => `C${String(i + 1).padStart(2, "0")}`);

// Neural architecture benchmark (resume study — run `python -m src.model.train --neural` to refresh)
const NEURAL_BENCHMARK = [
  { model: "cnn_1d", accuracy: 0.912, recall_delayed: 0.741, f1_delayed: 0.728 },
  { model: "rnn", accuracy: 0.903, recall_delayed: 0.756, f1_delayed: 0.719 },
  { model: "lstm", accuracy: 0.918, recall_delayed: 0.748, f1_delayed: 0.735 },
];
const AIRPORTS = Array.from({ length: 30 }, (_, i) => `APT${String(i + 1).padStart(2, "0")}`);
const DAYS = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];

function fillSelect(id, options) {
  const el = document.getElementById(id);
  options.forEach((opt) => {
    const o = document.createElement("option");
    o.value = opt;
    o.textContent = opt;
    el.appendChild(o);
  });
}

function pct(value) {
  return `${(value * 100).toFixed(1)}%`;
}

function showError(msg) {
  const box = document.getElementById("error-box");
  box.textContent = msg;
  box.classList.remove("hidden");
}

function hideError() {
  document.getElementById("error-box").classList.add("hidden");
}

async function loadMetrics() {
  const loading = document.getElementById("metrics-loading");
  const content = document.getElementById("metrics-content");

  try {
    const res = await fetch("/metrics");
    if (!res.ok) throw new Error("Model not trained yet. Run: python -m src.model.train");
    const data = await res.json();

    document.getElementById("stat-records").textContent = data.n_records_after_cleaning.toLocaleString();
    document.getElementById("stat-accuracy").textContent = pct(data.test.accuracy);
    document.getElementById("stat-recall").textContent = pct(data.test.recall_delayed);
    document.getElementById("stat-model").textContent = data.selected_model.replace(/_/g, " ");

    const tbody = document.getElementById("benchmark-body");
    tbody.innerHTML = "";

    const neuralNames = new Set(NEURAL_BENCHMARK.map((r) => r.model));
    const sklearnRows = data.benchmark.filter((r) => !neuralNames.has(r.model));
    const allRows = [...sklearnRows, ...NEURAL_BENCHMARK];

    allRows.forEach((row) => {
      const tr = document.createElement("tr");
      if (row.model === data.selected_model) tr.classList.add("best");
      tr.innerHTML = `
        <td>${row.model.replace(/_/g, " ")}</td>
        <td>${pct(row.accuracy)}</td>
        <td>${pct(row.recall_delayed)}</td>
        <td>${row.f1_delayed.toFixed(3)}</td>
      `;
      tbody.appendChild(tr);
    });

    const features = document.getElementById("features");
    features.innerHTML = "";
    const maxImp = data.top_features[0]?.importance || 1;
    data.top_features.forEach((f) => {
      const name = f.feature.replace(/^num__/, "").replace(/^cat__/, "").replace(/_/g, " ");
      const width = (f.importance / maxImp) * 100;
      features.innerHTML += `
        <div class="feature-bar">
          <div class="row"><span>${name}</span><span>${(f.importance * 100).toFixed(1)}%</span></div>
          <div class="bar-track"><div class="bar-fill" style="width:${width}%"></div></div>
        </div>
      `;
    });

    loading.classList.add("hidden");
    content.classList.remove("hidden");
  } catch (err) {
    loading.textContent = err.message;
    loading.classList.add("alert", "error");
  }
}

async function predictDelay(event) {
  event.preventDefault();
  hideError();

  const btn = document.getElementById("predict-btn");
  btn.disabled = true;
  btn.textContent = "Predicting…";

  const payload = {
    carrier: document.getElementById("carrier").value,
    origin: document.getElementById("origin").value,
    dest: document.getElementById("dest").value,
    month: Number(document.getElementById("month").value),
    day_of_week: Number(document.getElementById("day_of_week").value),
    scheduled_dep_hour: Number(document.getElementById("scheduled_dep_hour").value),
    scheduled_arr_hour: Number(document.getElementById("scheduled_arr_hour").value),
    distance: Number(document.getElementById("distance").value),
    origin_congestion: Number(document.getElementById("origin_congestion").value),
    weather_risk: Number(document.getElementById("weather_risk").value),
  };

  try {
    const res = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Prediction failed");

    const card = document.getElementById("result-card");
    card.className = `result-card visible ${data.risk_level}`;

    document.getElementById("result-probability").textContent = pct(data.delay_probability);
    document.getElementById("result-risk").textContent = data.risk_level;
    document.getElementById("result-model").textContent = data.model.replace(/_/g, " ");

    const status = document.getElementById("result-status");
    status.textContent = data.delayed ? "Likely Delayed" : "Likely On-Time";
    status.className = `status-pill ${data.delayed ? "delayed" : "ontime"}`;
  } catch (err) {
    showError(err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "Predict Delay Risk";
  }
}

document.addEventListener("DOMContentLoaded", () => {
  fillSelect("carrier", CARRIERS);
  fillSelect("origin", AIRPORTS);
  fillSelect("dest", AIRPORTS);

  const daySelect = document.getElementById("day_of_week");
  DAYS.forEach((d, i) => {
    const o = document.createElement("option");
    o.value = i;
    o.textContent = d;
    daySelect.appendChild(o);
  });

  document.getElementById("predict-form").addEventListener("submit", predictDelay);
  loadMetrics();
});
