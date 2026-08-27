const state = {
  stats: null,
  chart: null,
  busy: false,
};

const colors = {
  green: "#32d583",
  yellow: "#f7c948",
  red: "#ff5b5f",
  cyan: "#56c7ff",
  violet: "#b38cff",
  text: "#f3f6f7",
  muted: "#9da9b1",
  grid: "#30363b",
};

const el = (id) => document.getElementById(id);

function formatDuration(seconds) {
  const s = Math.max(0, Number(seconds) || 0);
  const mins = Math.floor(s / 60);
  const rem = s % 60;
  return mins > 0 ? `${mins}m ${rem}s` : `${rem}s`;
}

function signalClass(signal) {
  return String(signal || "RED").toLowerCase();
}

function updateClock() {
  el("clock").textContent = new Date().toLocaleTimeString([], {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

function updateOverview(stats) {
  const controller = stats.controller || {};
  const totals = stats.totals || {};
  const detector = stats.detector || {};
  const active = Number(controller.active || 0) + 1;

  el("totalVehicles").textContent = totals.raw_count ?? 0;
  el("totalDensity").textContent = Number(totals.density || 0).toFixed(1);
  el("activeRoad").textContent = `R${active}`;
  el("remainingTime").textContent = `${controller.remaining ?? 0}s`;
  el("runtime").textContent = formatDuration(stats.uptime_seconds || 0);
  el("streamFps").textContent = `${Number(totals.fps || 0).toFixed(1)} fps`;
  el("phaseMode").textContent = controller.mode || "GREEN";
  el("modelName").textContent = detector.model || "Model";

  const status = el("detectorStatus");
  status.className = "system-pill";
  if (!stats.running) {
    status.textContent = "Idle";
    status.classList.add("warn");
  } else if (detector.ok) {
    status.textContent = stats.paused ? "Paused" : "Live";
    status.classList.add("live");
  } else {
    status.textContent = "Model offline";
    status.classList.add("warn");
  }

  el("pauseBtn").textContent = stats.paused ? "Resume" : "Pause";
  el("pauseBtn").disabled = !stats.running || state.busy;
  el("stopBtn").disabled = !stats.running || state.busy;
}

function updateFeeds(stats) {
  (stats.lanes || []).forEach((lane) => {
    const title = el(`laneTitle${lane.id}`);
    const sub = el(`laneSub${lane.id}`);
    const signal = el(`laneSignal${lane.id}`);
    title.textContent = lane.name;
    if (stats.running) {
      sub.textContent = `${lane.video} | ${lane.raw_count} vehicles | density ${Number(lane.density || 0).toFixed(1)}`;
    } else {
      sub.textContent = lane.video;
    }
    signal.textContent = lane.signal;
    signal.className = `signal-dot ${signalClass(lane.signal)}`;
  });
}

function updatePhaseList(stats) {
  const list = el("phaseList");
  const lanes = stats.lanes || [];
  const controller = stats.controller || {};
  const greens = controller.greens || [];
  const maxGreen = Math.max(1, ...greens);

  list.innerHTML = lanes.map((lane) => {
    const active = lane.id === controller.active;
    const mode = active ? signalClass(controller.mode) : "red";
    const fill = Math.max(8, Math.round((Number(lane.green_seconds || 0) / maxGreen) * 100));
    const classes = ["phase-row"];
    if (active) classes.push("active");
    if (active && controller.mode === "YELLOW") classes.push("yellow");
    return `
      <div class="${classes.join(" ")}">
        <div class="phase-name">R${lane.id + 1}</div>
        <div class="bar-track"><span class="bar-fill" style="width:${fill}%"></span></div>
        <div class="phase-time">${active ? controller.remaining : lane.green_seconds}s</div>
      </div>
    `;
  }).join("");
}

function updateLaneList(stats) {
  const list = el("laneList");
  const lanes = stats.lanes || [];

  list.innerHTML = lanes.map((lane) => `
    <div class="lane-row">
      <div>
        <div class="lane-name">${lane.name}</div>
        <div class="lane-video">${lane.source_error ? "Source unavailable" : lane.video}</div>
      </div>
      <div class="lane-count">${lane.raw_count} obj</div>
      <div class="lane-density">${Number(lane.density || 0).toFixed(1)} load</div>
    </div>
  `).join("");
}

function updateSetupState(stats) {
  const hasAllFiles = Array.from({ length: 4 }, (_, lane) => el(`laneInput${lane}`).files.length > 0).every(Boolean);
  const setupHint = el("setupHint");
  const startBtn = el("startBtn");

  if (state.busy) {
    setupHint.textContent = "Preparing uploaded videos...";
  } else if (stats?.running) {
    setupHint.textContent = "Detection is running";
  } else if (hasAllFiles) {
    setupHint.textContent = "Ready to start detection";
  } else {
    setupHint.textContent = "Upload 4 road videos before starting";
  }

  startBtn.disabled = state.busy || stats?.running || !hasAllFiles;
}

function setupChart() {
  const canvas = el("densityChart");
  const ctx = canvas.getContext("2d");
  state.chart = { canvas, ctx };
}

function drawChart(stats) {
  if (!state.chart) setupChart();
  const { canvas, ctx } = state.chart;
  const lanes = stats.lanes || [];
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const width = Math.max(320, Math.round(rect.width));
  const height = Math.max(180, Math.round(rect.height));

  if (canvas.width !== width * dpr || canvas.height !== height * dpr) {
    canvas.width = width * dpr;
    canvas.height = height * dpr;
  }

  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = "#14171a";
  ctx.fillRect(0, 0, width, height);

  const pad = { left: 38, right: 16, top: 18, bottom: 34 };
  const chartW = width - pad.left - pad.right;
  const chartH = height - pad.top - pad.bottom;
  const maxValue = Math.max(5, ...lanes.map((lane) => Number(lane.density || 0) + 1));

  ctx.strokeStyle = colors.grid;
  ctx.lineWidth = 1;
  ctx.fillStyle = colors.muted;
  ctx.font = "12px system-ui, sans-serif";
  for (let i = 0; i <= 4; i += 1) {
    const y = pad.top + (chartH / 4) * i;
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(width - pad.right, y);
    ctx.stroke();
    const value = Math.round(maxValue - (maxValue / 4) * i);
    ctx.fillText(String(value), 8, y + 4);
  }

  const slot = chartW / Math.max(1, lanes.length);
  lanes.forEach((lane, index) => {
    const density = Number(lane.density || 0);
    const raw = Number(lane.raw_count || 0);
    const barW = Math.min(62, slot * 0.42);
    const x = pad.left + slot * index + slot / 2 - barW / 2;
    const barH = Math.max(2, (density / maxValue) * chartH);
    const y = pad.top + chartH - barH;
    const color = lane.signal === "GREEN" ? colors.green : lane.signal === "YELLOW" ? colors.yellow : colors.red;

    ctx.fillStyle = color;
    ctx.fillRect(x, y, barW, barH);
    ctx.fillStyle = colors.cyan;
    ctx.fillRect(x + barW + 5, pad.top + chartH - Math.max(2, (raw / maxValue) * chartH), 8, Math.max(2, (raw / maxValue) * chartH));

    ctx.fillStyle = colors.text;
    ctx.font = "700 12px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(`R${lane.id + 1}`, x + barW / 2, height - 12);
  });

  ctx.textAlign = "left";
}

async function fetchStats() {
  try {
    const response = await fetch("/api/stats", { cache: "no-store" });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const stats = await response.json();
    state.stats = stats;
    updateOverview(stats);
    updateFeeds(stats);
    updatePhaseList(stats);
    updateLaneList(stats);
    drawChart(stats);
    updateSetupState(stats);
  } catch (error) {
    const status = el("detectorStatus");
    status.textContent = "Disconnected";
    status.className = "system-pill warn";
  }
}

async function togglePause() {
  await fetch("/api/control", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ action: "toggle" }),
  });
  await fetchStats();
}

async function startDetection(event) {
  event.preventDefault();
  if (state.busy) return;

  const formData = new FormData();
  for (let lane = 0; lane < 4; lane += 1) {
    const input = el(`laneInput${lane}`);
    if (!input.files.length) return;
    formData.append(`lane_${lane}`, input.files[0]);
  }

  state.busy = true;
  updateSetupState(state.stats);

  try {
    const response = await fetch("/api/start", {
      method: "POST",
      body: formData,
    });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const stats = await response.json();
    state.stats = stats;
    updateOverview(stats);
    updateFeeds(stats);
    updatePhaseList(stats);
    updateLaneList(stats);
    drawChart(stats);
  } finally {
    state.busy = false;
    updateSetupState(state.stats);
  }
}

async function stopDetection() {
  if (state.busy) return;
  state.busy = true;
  updateSetupState(state.stats);

  try {
    const response = await fetch("/api/stop", { method: "POST" });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const stats = await response.json();
    state.stats = stats;
    updateOverview(stats);
    updateFeeds(stats);
    updatePhaseList(stats);
    updateLaneList(stats);
    drawChart(stats);
  } finally {
    state.busy = false;
    updateSetupState(state.stats);
  }
}

window.addEventListener("resize", () => {
  if (state.stats) drawChart(state.stats);
});

for (let lane = 0; lane < 4; lane += 1) {
  el(`laneInput${lane}`).addEventListener("change", () => updateSetupState(state.stats));
}

el("uploadForm").addEventListener("submit", startDetection);
el("stopBtn").addEventListener("click", stopDetection);
el("pauseBtn").addEventListener("click", togglePause);
setupChart();
updateClock();
fetchStats();
updateSetupState(null);
setInterval(updateClock, 1000);
setInterval(fetchStats, 1000);
