let currentGridN = 2;
let cameras = [];
let pollInterval = null;
let globalFallGuard = false;
let audioAlertsEnabled = true;
let alertHistory = [];
const activeSockets = new Map(); // camId -> WebSocket
let alertsSocket = null;
const cubeCalibrations = new Map(); // camId -> working calibration state
const activeCalEditors = new Set(); // camIds currently showing interactive 3D editor

const DEFAULT_CUBE_CORNERS = [
  [0.3582, 0.7327],
  [0.6418, 0.7327],
  [0.6023, 0.4912],
  [0.3977, 0.4912],
  [0.3193, 0.2348],
  [0.6807, 0.2348],
  [0.6210, 0.1134],
  [0.3790, 0.1134],
];

// DOM Elements
const gridContainer = document.getElementById("gridContainer");
const activeCamCountEl = document.getElementById("activeCamCount");
const gridLabelEl = document.getElementById("gridLabel");
const resolutionSelect = document.getElementById("resolutionSelect");
const gridButtons = document.getElementById("gridButtons");
const toggleGlobalAiBtn = document.getElementById("toggleGlobalAiBtn");
const globalAiLabel = document.getElementById("globalAiLabel");
const toastContainer = document.getElementById("toastContainer");
const alertsDrawer = document.getElementById("alertsDrawer");
const alertsDrawerBtn = document.getElementById("alertsDrawerBtn");
const alertsBadge = document.getElementById("alertsBadge");
const alertsList = document.getElementById("alertsList");
const closeDrawerBtn = document.getElementById("closeDrawerBtn");
const clearAlertsBtn = document.getElementById("clearAlertsBtn");
const toggleAudioBtn = document.getElementById("toggleAudioBtn");
const audioIcon = document.getElementById("audioIcon");
const testAlertBtn = document.getElementById("testAlertBtn");

// Modal Elements
const cameraModal = document.getElementById("cameraModal");
const modalTitle = document.getElementById("modalTitle");
const cameraIdInput = document.getElementById("cameraIdInput");
const cameraNameInput = document.getElementById("cameraNameInput");
const cameraUrlInput = document.getElementById("cameraUrlInput");
const cameraFallGuardInput = document.getElementById("cameraFallGuardInput");
const cameraVandalismInput = document.getElementById("cameraVandalismInput");
const cameraSmokingInput = document.getElementById("cameraSmokingInput");
const cameraVideoFileInput = document.getElementById("cameraVideoFileInput");
const uploadVideoStatus = document.getElementById("uploadVideoStatus");
const modalCloseBtn = document.getElementById("modalCloseBtn");
const modalCancelBtn = document.getElementById("modalCancelBtn");
const addCameraBtn = document.getElementById("addCameraBtn");
const useTestFeedBtn = document.getElementById("useTestFeedBtn");
const cameraForm = document.getElementById("cameraForm");
const fullscreenAllBtn = document.getElementById("fullscreenAllBtn");

async function init() {
  await fetchCamerasAndSettings();
  setupEventListeners();
  startStatusPolling();
  connectAlertsWebSocket();
}

async function fetchCamerasAndSettings() {
  try {
    const res = await fetch("/api/cameras");
    const data = await res.json();
    cameras = data.cameras || [];
    cameras.forEach((c) => {
      if (c.calibration && !activeCalEditors.has(c.id)) {
        cubeCalibrations.set(c.id, cloneCalibration(c.calibration, true));
      }
    });
    if (data.recent_alerts && data.recent_alerts.length > 0) {
      alertHistory = data.recent_alerts;
      updateAlertsUI();
    }
    if (data.settings) {
      currentGridN = data.settings.grid_n || 2;
      if (data.settings.target_width && resolutionSelect) {
        resolutionSelect.value = String(data.settings.target_width);
      }
      globalFallGuard = !!data.settings.fall_guard_global;
      updateGlobalAiButtonUI();
    }
    updateGridDimensionUI();
    renderGrid();
  } catch (err) {
    console.error("Failed to load camera data:", err);
  }
}

function updateGlobalAiButtonUI() {
  if (globalFallGuard) {
    toggleGlobalAiBtn.classList.add("active");
    globalAiLabel.textContent = "Fall Guard: ON";
  } else {
    toggleGlobalAiBtn.classList.remove("active");
    globalAiLabel.textContent = "Fall Guard: OFF";
  }
}

function updateGridDimensionUI() {
  gridContainer.setAttribute("data-grid", currentGridN);
  gridLabelEl.textContent = `${currentGridN}×${currentGridN} (${currentGridN * currentGridN} Slots)`;

  gridButtons.querySelectorAll(".btn").forEach((btn) => {
    const n = parseInt(btn.getAttribute("data-n"), 10);
    btn.classList.toggle("active", n === currentGridN);
  });
}

function renderGrid() {
  const totalSlots = currentGridN * currentGridN;
  const existingCards = new Map();

  document.querySelectorAll(".camera-card").forEach((el) => {
    const id = el.id.replace("card-", "");
    existingCards.set(id, el);
  });

  gridContainer.innerHTML = "";
  const currentSlotCamIds = new Set();
  let activeCount = 0;

  for (let i = 0; i < totalSlots; i++) {
    const cam = cameras[i];
    if (cam) {
      activeCount++;
      currentSlotCamIds.add(cam.id);

      if (existingCards.has(cam.id)) {
        const card = existingCards.get(cam.id);
        gridContainer.appendChild(card);
        updateCardAiBadge(cam.id, cam.fall_guard_enabled);
      } else {
        const card = createCameraCard(cam, i + 1);
        gridContainer.appendChild(card);
        attachStreamPipeline(cam.id);
      }
    } else {
      const emptySlot = createEmptySlot(i + 1);
      gridContainer.appendChild(emptySlot);
    }
  }

  for (const [camId, ws] of activeSockets.entries()) {
    if (!currentSlotCamIds.has(camId)) {
      ws.close();
      activeSockets.delete(camId);
    }
  }

  activeCamCountEl.textContent = `${activeCount} Camera${activeCount === 1 ? "" : "s"} Active`;
}

function createCameraCard(cam, slotNumber) {
  const card = document.createElement("div");
  card.className = "camera-card";
  card.id = `card-${cam.id}`;

  const statusClass = cam.is_connected ? "online" : "connecting";
  const origRes = cam.original_resolution !== "N/A" ? cam.original_resolution : "2688x1520";
  const scaledRes = cam.scaled_resolution !== "N/A" ? cam.scaled_resolution : `${cam.target_width}p`;
  const aiActiveClass = cam.fall_guard_enabled ? "active" : "";
  const vandalActiveClass = cam.vandalism_enabled ? "active" : "";
  const smokeActiveClass = cam.smoking_enabled ? "active" : "";
  const isCalibrated = !!(cam.calibration && cam.calibration.enabled);
  const cubeBtnClass = (isCalibrated ? "calibrated " : "") + (activeCalEditors.has(cam.id) ? "active" : "");

  card.innerHTML = `
    <!-- Top Overlay -->
    <div class="card-overlay-top">
      <div class="card-title-group">
        <span class="status-dot ${statusClass}" id="dot-${cam.id}"></span>
        <span class="card-title">${escapeHtml(cam.name)}</span>
      </div>
      <div class="card-actions">
        ${cam.is_video_file ? `
        <button class="btn-card-action" id="btn-pause-${cam.id}" title="Pause / Resume Video (great for calibrating)" onclick="playbackControl('${cam.id}', 'toggle_pause')">
          ${cam.paused ? "▶" : "⏸"}
        </button>
        <button class="btn-card-action" title="Restart Video from Beginning" onclick="playbackControl('${cam.id}', 'restart')">
          ⏮
        </button>
        ` : ""}
        <button class="btn-card-action btn-cube-card ${cubeBtnClass}" id="btn-cube-${cam.id}" title="3D X×X×X Cube Calibration" onclick="toggleCubeCalibrator('${cam.id}')">
          🧊
        </button>
        <button class="btn-card-action btn-ai-card ${aiActiveClass}" id="btn-ai-${cam.id}" title="Toggle Fall Guard AI for this camera" onclick="toggleCameraAi('${cam.id}')">
          🧠
        </button>
        <button class="btn-card-action btn-ai-card ${vandalActiveClass}" id="btn-vandal-${cam.id}" title="Toggle Vandalism AI for this camera" onclick="toggleCameraVandalism('${cam.id}')">
          🛡️
        </button>
        <button class="btn-card-action btn-ai-card ${smokeActiveClass}" id="btn-smoke-${cam.id}" title="Toggle Smoking AI for this camera" onclick="toggleCameraSmoking('${cam.id}')">
          🚬
        </button>
        <button class="btn-card-action" title="Edit Camera" onclick="openEditModal('${cam.id}')">
          <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <path d="M12 20h9"/>
            <path d="M16.5 3.5a2.121 2.121 0 0 1 3 3L7 19l-4 1 1-4L16.5 3.5z"/>
          </svg>
        </button>
        <button class="btn-card-action" title="Delete Camera" onclick="deleteCamera('${cam.id}')">
          <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <polyline points="3 6 5 6 21 6"/>
            <path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/>
          </svg>
        </button>
        <button class="btn-card-action" title="Maximize" onclick="toggleMaximize('${cam.id}')">
          <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <polyline points="15 3 21 3 21 9"/>
            <polyline points="9 21 3 21 3 15"/>
            <line x1="21" y1="3" x2="14" y2="10"/>
            <line x1="3" y1="21" x2="10" y2="14"/>
          </svg>
        </button>
      </div>
    </div>

    <!-- On-screen Live Fall Notification Tag for this specific tile -->
    <div class="tile-fall-banner" id="banner-${cam.id}">
      <span>🚨</span>
      <span class="banner-text">POSSIBLE FALL DETECTED</span>
    </div>

    <!-- Canvas Stream with Image Fallback -->
    <canvas class="camera-stream-canvas" id="canvas-${cam.id}"></canvas>
    <img class="camera-stream-img" id="img-${cam.id}" style="display:none;" alt="${escapeHtml(cam.name)}">

    <!-- Interactive 3D Cube Calibration Overlay -->
    <div class="cube-toolbar" id="cube-toolbar-${cam.id}" style="display:none;"></div>
    <div class="cube-cal-layer" id="cube-layer-${cam.id}" style="display:none;"></div>

    <!-- Bottom Overlay -->
    <div class="card-overlay-bottom">
      <span class="stats-badge" id="fps-${cam.id}">${cam.fps} FPS</span>
      <span class="res-badge" id="res-${cam.id}">${origRes} → ${scaledRes}</span>
    </div>
  `;

  return card;
}

function updateCardAiBadge(camId, enabled) {
  const btn = document.getElementById(`btn-ai-${camId}`);
  if (btn) {
    btn.classList.toggle("active", !!enabled);
  }
}

function createEmptySlot(slotNumber) {
  const slot = document.createElement("div");
  slot.className = "empty-slot";
  slot.onclick = () => openAddModal(slotNumber);
  slot.innerHTML = `
    <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8">
      <circle cx="12" cy="12" r="10" />
      <line x1="12" y1="8" x2="12" y2="16" />
      <line x1="8" y1="12" x2="16" y2="12" />
    </svg>
    <span>Slot ${slotNumber} (Click to Add)</span>
  `;
  return slot;
}

function attachStreamPipeline(camId) {
  const canvas = document.getElementById(`canvas-${camId}`);
  const fallbackImg = document.getElementById(`img-${camId}`);
  if (!canvas) return;

  const ctx = canvas.getContext("2d", { alpha: false });
  const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  const wsUrl = `${protocol}//${window.location.host}/ws/stream/${camId}`;

  try {
    const ws = new WebSocket(wsUrl);
    ws.binaryType = "blob";
    activeSockets.set(camId, ws);

    ws.onmessage = async (event) => {
      try {
        const imageBitmap = await createImageBitmap(event.data);
        if (canvas.width !== imageBitmap.width || canvas.height !== imageBitmap.height) {
          canvas.width = imageBitmap.width;
          canvas.height = imageBitmap.height;
          if (activeCalEditors.has(camId)) {
            syncCubeLayerRect(camId);
          }
        }
        ctx.drawImage(imageBitmap, 0, 0);
        imageBitmap.close();
      } catch (e) {}
    };

    ws.onerror = () => {
      useFallbackMJPEG(camId, canvas, fallbackImg);
    };

    ws.onclose = () => {
      activeSockets.delete(camId);
      setTimeout(() => {
        if (document.getElementById(`canvas-${camId}`)) {
          attachStreamPipeline(camId);
        }
      }, 3000);
    };
  } catch (e) {
    useFallbackMJPEG(camId, canvas, fallbackImg);
  }
}

function useFallbackMJPEG(camId, canvas, fallbackImg) {
  if (canvas) canvas.style.display = "none";
  if (fallbackImg) {
    fallbackImg.style.display = "block";
    fallbackImg.src = `/api/stream/${camId}?t=${Date.now()}`;
  }
}

/* =========================================================
   ON-SCREEN ALERT NOTIFICATION SYSTEM
   ========================================================= */

function connectAlertsWebSocket() {
  const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  const wsUrl = `${protocol}//${window.location.host}/ws/alerts`;

  try {
    alertsSocket = new WebSocket(wsUrl);
    alertsSocket.onmessage = (event) => {
      try {
        const alert = JSON.parse(event.data);
        if (alert && alert.kind) {
          handleIncomingFallAlert(alert);
        }
      } catch (e) {}
    };

    alertsSocket.onclose = () => {
      setTimeout(connectAlertsWebSocket, 4000);
    };
  } catch (e) {
    setTimeout(connectAlertsWebSocket, 4000);
  }
}

function handleIncomingFallAlert(alert) {
  // 1. Add to history
  alertHistory.unshift(alert);
  if (alertHistory.length > 50) alertHistory.pop();
  updateAlertsUI();

  // 2. Highlight camera tile
  const card = document.getElementById(`card-${alert.camera_id}`);
  const banner = document.getElementById(`banner-${alert.camera_id}`);

  const isWarning = alert.severity === "warning" || alert.kind === "possible_fall";
  const alertClass = isWarning ? "alert-possible" : "alert-fall";
  const labelText = alert.kind === "vandalism"
    ? `🚨 VANDALISM SUSPECTED (p=${((alert.details || {}).smoothed_p ?? 0).toFixed(2)})`
    : alert.kind === "smoking"
    ? `🚬 SMOKING DETECTED (score ${((alert.details || {}).combo ?? 0).toFixed(2)})`
    : isWarning ? `⚠️ POSSIBLE FALL (Track #${alert.track_id})` : `🚨 CONFIRMED FALL (Track #${alert.track_id})`;

  if (card) {
    card.classList.remove("alert-fall", "alert-possible");
    card.classList.add(alertClass);
    setTimeout(() => {
      card.classList.remove("alert-fall", "alert-possible");
    }, 15000);
  }

  if (banner) {
    banner.className = `tile-fall-banner active ${isWarning ? "warning" : ""}`;
    const textSpan = banner.querySelector(".banner-text");
    if (textSpan) textSpan.textContent = labelText;
    setTimeout(() => {
      banner.classList.remove("active");
    }, 12000);
  }

  // 3. Show floating toast on screen
  createAlertToast(alert);

  // 4. Play audio chime
  if (audioAlertsEnabled) {
    playAlertChime(alert.severity);
  }
}

function createAlertToast(alert) {
  const toast = document.createElement("div");
  const isWarning = alert.severity === "warning" || alert.kind === "possible_fall";
  const sevClass = isWarning ? "warning" : "alert";
  toast.className = `alert-toast ${sevClass}`;

  const timeStr = alert.time_str || new Date().toLocaleTimeString();
  const d = alert.details || {};
  const angleStr = d.torso_angle ? `${Math.round(d.torso_angle)}°` : "-";
  const dropStr = d.onset_drop ? `${Math.round(d.onset_drop * 100)}%` : "-";
  const stayDown = d.stay_down_s ? `${d.stay_down_s}s` : "0s";

  const isSmoke = alert.kind === "smoking";
  const isVandal = alert.kind === "vandalism" || isSmoke;
  const kindLabel = isSmoke ? "SMOKING" : isVandal ? "VANDALISM" :
                    alert.kind === "possible_fall" ? "POSSIBLE FALL" :
                    alert.kind === "fall_confirmed" ? "CONFIRMED FALL" :
                    alert.kind.replace("_", " ").toUpperCase();

  toast.innerHTML = `
    <div class="toast-header">
      <span class="toast-tag ${sevClass}">${kindLabel}</span>
      <span class="toast-time">${timeStr}</span>
    </div>
    <div class="toast-title">
      🚨 ${escapeHtml(alert.camera_name || alert.camera_id)}${isVandal ? "" : ` (Track #${alert.track_id})`}
    </div>
    <div class="toast-meta">
      ${isSmoke ? `
      <span>Combined: <b>${(d.combo ?? 0).toFixed(2)}</b></span>
      <span>Zero-shot: <b>${(d.zero_shot ?? 0).toFixed(2)}</b></span>
      <span>Threshold: <b>${d.threshold ?? "-"}</b></span>
      ` : isVandal ? `
      <span>P(vandalism): <b>${(d.smoothed_p ?? 0).toFixed(2)}</b></span>
      <span>Threshold: <b>${d.threshold ?? "-"}</b></span>
      ` : `
      <span>Angle: <b>${angleStr}</b></span>
      <span>Drop: <b>${dropStr}</b></span>
      <span>Down: <b>${stayDown}</b></span>
      `}
      <span>Status: <b>${alert.severity.toUpperCase()}</b></span>
    </div>
    <div class="toast-actions">
      <button class="toast-btn" onclick="focusCamera('${alert.camera_id}')">View Stream</button>
      <button class="toast-btn" onclick="this.closest('.alert-toast').remove()">Dismiss</button>
    </div>
  `;

  toastContainer.appendChild(toast);

  // Auto remove toast after 10 seconds
  setTimeout(() => {
    if (toast.parentNode) {
      toast.style.opacity = "0";
      toast.style.transform = "translateX(100%)";
      setTimeout(() => toast.remove(), 300);
    }
  }, 10000);
}

function updateAlertsUI() {
  const count = alertHistory.length;
  alertsBadge.textContent = count;
  if (count > 0) {
    alertsBadge.classList.add("has-alerts");
  } else {
    alertsBadge.classList.remove("has-alerts");
  }

  if (count === 0) {
    alertsList.innerHTML = '<div class="empty-alerts">No fall, vandalism or smoking events detected yet.</div>';
    return;
  }

  alertsList.innerHTML = "";
  alertHistory.forEach((a) => {
    const item = document.createElement("div");
    const isWarn = a.severity === "warning" || a.kind === "possible_fall";
    item.className = `drawer-item ${isWarn ? "warning" : "critical"}`;

    const d = a.details || {};
    const angleStr = d.torso_angle ? `${Math.round(d.torso_angle)}°` : "-";
    const dropStr = d.onset_drop ? `${Math.round(d.onset_drop * 100)}%` : "-";

    item.innerHTML = `
      <div class="drawer-item-header">
        <span class="toast-tag ${isWarn ? "warning" : "alert"}">${a.kind.replace("_", " ").toUpperCase()}</span>
        <span class="toast-time">${a.time_str || ""}</span>
      </div>
      <div class="drawer-item-title">
        ${escapeHtml(a.camera_name || a.camera_id)}${a.kind === "vandalism" || a.kind === "smoking" ? "" : ` — Track #${a.track_id}`}
      </div>
      <div class="drawer-item-details">
        ${a.kind === "smoking"
          ? `Combined: ${(d.combo ?? 0).toFixed(2)} | Zero-shot: ${(d.zero_shot ?? 0).toFixed(2)} | Threshold: ${d.threshold ?? "-"}`
          : a.kind === "vandalism"
          ? `P(vandalism): ${(d.smoothed_p ?? 0).toFixed(2)} | Threshold: ${d.threshold ?? "-"} | Severity: ${a.severity}`
          : `Angle: ${angleStr} | Drop: ${dropStr} | Severity: ${a.severity}`}
      </div>
    `;
    item.onclick = () => focusCamera(a.camera_id);
    alertsList.appendChild(item);
  });
}

function playAlertChime(severity) {
  try {
    const audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    const osc = audioCtx.createOscillator();
    const gain = audioCtx.createGain();

    const isWarn = severity === "warning";
    const baseFreq = isWarn ? 660 : 880;

    osc.type = isWarn ? "sine" : "sawtooth";
    osc.frequency.setValueAtTime(baseFreq, audioCtx.currentTime);
    osc.frequency.exponentialRampToValueAtTime(baseFreq / 2, audioCtx.currentTime + 0.35);

    gain.gain.setValueAtTime(0.25, audioCtx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.01, audioCtx.currentTime + 0.35);

    osc.connect(gain);
    gain.connect(audioCtx.destination);
    osc.start();
    osc.stop(audioCtx.currentTime + 0.35);
  } catch (e) {}
}

window.focusCamera = function (camId) {
  const card = document.getElementById(`card-${camId}`);
  if (card) {
    card.scrollIntoView({ behavior: "smooth", block: "center" });
    card.classList.add("alert-fall");
    setTimeout(() => card.classList.remove("alert-fall"), 4000);
  }
};

window.toggleCameraAi = async function (camId) {
  const cam = cameras.find((c) => c.id === camId);
  if (!cam) return;
  const newState = !cam.fall_guard_enabled;
  try {
    await fetch(`/api/cameras/${camId}/fall_guard`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ enabled: newState }),
    });
    cam.fall_guard_enabled = newState;
    updateCardAiBadge(camId, newState);
  } catch (err) {
    alert("Failed to toggle Fall Guard for camera.");
  }
};

window.toggleCameraVandalism = async function (camId) {
  const cam = cameras.find((c) => c.id === camId);
  if (!cam) return;
  const newState = !cam.vandalism_enabled;
  try {
    const res = await fetch(`/api/cameras/${camId}/vandalism`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ enabled: newState }),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    cam.vandalism_enabled = newState;
    const btn = document.getElementById(`btn-vandal-${camId}`);
    if (btn) btn.classList.toggle("active", newState);
  } catch (err) {
    alert("Failed to toggle Vandalism AI for camera.");
  }
};

window.toggleCameraSmoking = async function (camId) {
  const cam = cameras.find((c) => c.id === camId);
  if (!cam) return;
  const newState = !cam.smoking_enabled;
  try {
    const res = await fetch(`/api/cameras/${camId}/smoking`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ enabled: newState }),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    cam.smoking_enabled = newState;
    const btn = document.getElementById(`btn-smoke-${camId}`);
    if (btn) btn.classList.toggle("active", newState);
  } catch (err) {
    alert("Failed to toggle Smoking AI for camera.");
  }
};

function startStatusPolling() {
  if (pollInterval) clearInterval(pollInterval);
  pollInterval = setInterval(async () => {
    try {
      const res = await fetch("/api/cameras");
      const data = await res.json();
      const updated = data.cameras || [];

      updated.forEach((c) => {
        const dot = document.getElementById(`dot-${c.id}`);
        const fpsEl = document.getElementById(`fps-${c.id}`);
        const resEl = document.getElementById(`res-${c.id}`);

        if (dot) {
          dot.className = `status-dot ${c.is_connected ? "online" : "error"}`;
        }
        if (fpsEl) {
          fpsEl.textContent = `${c.fps} FPS`;
        }
        if (resEl) {
          const orig = c.original_resolution !== "N/A" ? c.original_resolution : "2688x1520";
          const sc = c.scaled_resolution !== "N/A" ? c.scaled_resolution : `${c.target_width}p`;
          resEl.textContent = `${orig} → ${sc}`;
        }
        updateCardAiBadge(c.id, c.fall_guard_enabled);
        const pauseBtn = document.getElementById(`btn-pause-${c.id}`);
        if (pauseBtn) {
          pauseBtn.textContent = c.paused ? "▶" : "⏸";
        }
      });
    } catch (e) {}
  }, 2000);
}

window.toggleMaximize = function (camId) {
  const card = document.getElementById(`card-${camId}`);
  if (card) {
    card.classList.toggle("fullscreen-tile");
    requestAnimationFrame(() => syncAllCubeLayers());
  }
};

window.playbackControl = async function (camId, action) {
  try {
    const res = await fetch(`/api/cameras/${camId}/playback`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action }),
    });
    const data = await res.json();
    if (res.ok) {
      const pauseBtn = document.getElementById(`btn-pause-${camId}`);
      if (pauseBtn) pauseBtn.textContent = data.paused ? "▶" : "⏸";
    }
  } catch (err) {
    console.error("Playback control error:", err);
  }
};

function openAddModal(suggestedSlot) {
  modalTitle.textContent = "Add RTSP / Video Stream";
  cameraIdInput.value = "";
  cameraNameInput.value = `Camera ${suggestedSlot || cameras.length + 1}`;
  cameraUrlInput.value = "";
  cameraFallGuardInput.checked = globalFallGuard;
  cameraVandalismInput.checked = false;
  cameraSmokingInput.checked = false;
  if (cameraVideoFileInput) cameraVideoFileInput.value = "";
  if (uploadVideoStatus) uploadVideoStatus.textContent = "";
  cameraModal.classList.add("active");
  cameraUrlInput.focus();
}

window.openEditModal = function (camId) {
  const cam = cameras.find((c) => c.id === camId);
  if (!cam) return;
  modalTitle.textContent = "Edit RTSP / Video Stream";
  cameraIdInput.value = cam.id;
  cameraNameInput.value = cam.name;
  cameraUrlInput.value = cam.raw_url || cam.url;
  cameraFallGuardInput.checked = !!cam.fall_guard_enabled;
  cameraVandalismInput.checked = !!cam.vandalism_enabled;
  cameraSmokingInput.checked = !!cam.smoking_enabled;
  if (cameraVideoFileInput) cameraVideoFileInput.value = "";
  if (uploadVideoStatus) uploadVideoStatus.textContent = "";
  cameraModal.classList.add("active");
};

function closeModal() {
  cameraModal.classList.remove("active");
}

window.deleteCamera = async function (camId) {
  if (!confirm("Are you sure you want to remove this camera stream?")) return;
  try {
    await fetch(`/api/cameras/${camId}`, { method: "DELETE" });
    const ws = activeSockets.get(camId);
    if (ws) {
      ws.close();
      activeSockets.delete(camId);
    }
    await fetchCamerasAndSettings();
  } catch (err) {
    alert("Failed to delete camera.");
  }
};

function setupEventListeners() {
  // Global AI toggle
  toggleGlobalAiBtn.addEventListener("click", async () => {
    globalFallGuard = !globalFallGuard;
    updateGlobalAiButtonUI();
    try {
      await fetch("/api/settings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ fall_guard_global: globalFallGuard }),
      });
      await fetchCamerasAndSettings();
    } catch (err) {
      alert("Failed to toggle global Fall Guard.");
    }
  });

  // Drawer open/close
  alertsDrawerBtn.addEventListener("click", () => {
    alertsDrawer.classList.toggle("open");
  });
  closeDrawerBtn.addEventListener("click", () => {
    alertsDrawer.classList.remove("open");
  });
  clearAlertsBtn.addEventListener("click", () => {
    alertHistory = [];
    updateAlertsUI();
  });

  // Audio toggle
  toggleAudioBtn.addEventListener("click", () => {
    audioAlertsEnabled = !audioAlertsEnabled;
    audioIcon.textContent = audioAlertsEnabled ? "🔊" : "🔇";
    toggleAudioBtn.classList.toggle("btn-secondary", !audioAlertsEnabled);
  });

  // Test Alert Trigger Button
  testAlertBtn.addEventListener("click", async () => {
    try {
      const res = await fetch("/api/test_alert", { method: "POST" });
      const data = await res.json();
      if (data && data.alert) {
        handleIncomingFallAlert(data.alert);
      }
    } catch (e) {
      console.error("Test alert error:", e);
    }
  });

  // Grid dimension
  gridButtons.querySelectorAll(".btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const n = parseInt(btn.getAttribute("data-n"), 10);
      currentGridN = n;
      updateGridDimensionUI();
      renderGrid();
      await fetch("/api/settings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ grid_n: n }),
      });
    });
  });

  // Resolution selector
  resolutionSelect.addEventListener("change", async (e) => {
    const targetWidth = parseInt(e.target.value, 10);

    document.querySelectorAll(".res-badge").forEach((el) => {
      const parts = el.textContent.split("→");
      const orig = parts[0] ? parts[0].trim() : "2688x1520";
      const newH = Math.round(targetWidth * (1520 / 2688));
      el.textContent = `${orig} → ${targetWidth}x${newH}`;
    });

    await fetch("/api/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ target_width: targetWidth }),
    });

    await fetchCamerasAndSettings();
  });

  // Modal actions
  addCameraBtn.addEventListener("click", () => openAddModal());
  modalCloseBtn.addEventListener("click", closeModal);
  modalCancelBtn.addEventListener("click", closeModal);

  useTestFeedBtn.addEventListener("click", () => {
    const nextIdx = cameras.length + 1;
    cameraUrlInput.value = `test:${nextIdx}`;
  });

  if (cameraVideoFileInput) {
    cameraVideoFileInput.addEventListener("change", async (e) => {
      const file = e.target.files && e.target.files[0];
      if (!file) return;
      if (uploadVideoStatus) uploadVideoStatus.textContent = `Uploading ${file.name}...`;
      try {
        const res = await fetch(`/api/upload_video?filename=${encodeURIComponent(file.name)}`, {
          method: "POST",
          headers: { "Content-Type": "application/octet-stream" },
          body: file,
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
        cameraUrlInput.value = data.url;
        if (!cameraNameInput.value || cameraNameInput.value.startsWith("Camera ")) {
          cameraNameInput.value = file.name.replace(/\.[^.]+$/, "");
        }
        if (uploadVideoStatus) {
          uploadVideoStatus.textContent = `Ready: ${data.filename} (${(data.bytes / (1024 * 1024)).toFixed(1)} MB)`;
        }
      } catch (err) {
        if (uploadVideoStatus) uploadVideoStatus.textContent = `Upload failed: ${err.message}`;
      }
    });
  }

  cameraForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    let url = cameraUrlInput.value.trim();

    if (url.startsWith("rtsp://") && url.includes(":7001")) {
      url = "rtsps://" + url.slice(7);
    }

    const payload = {
      id: cameraIdInput.value || undefined,
      name: cameraNameInput.value.trim(),
      url: url,
      target_width: parseInt(resolutionSelect.value, 10),
      fall_guard_enabled: cameraFallGuardInput.checked,
      vandalism_enabled: cameraVandalismInput.checked,
      smoking_enabled: cameraSmokingInput.checked,
    };

    try {
      const res = await fetch("/api/cameras", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `HTTP ${res.status}`);
      }

      closeModal();

      if (payload.id && activeSockets.has(payload.id)) {
        activeSockets.get(payload.id).close();
        activeSockets.delete(payload.id);
      }

      await fetchCamerasAndSettings();
    } catch (err) {
      alert(`Failed to save camera: ${err.message || err}`);
    }
  });

  fullscreenAllBtn.addEventListener("click", () => {
    if (!document.fullscreenElement) {
      document.documentElement.requestFullscreen().catch(() => {});
    } else {
      document.exitFullscreen().catch(() => {});
    }
  });

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      document.querySelectorAll(".fullscreen-tile").forEach((el) => {
        el.classList.remove("fullscreen-tile");
      });
      alertsDrawer.classList.remove("open");
      requestAnimationFrame(() => syncAllCubeLayers());
    }
  });

  window.addEventListener("resize", () => syncAllCubeLayers());
}

/* =========================================================
   INTERACTIVE 3D X×Y×Z CALIBRATION CUBE
   ========================================================= */

function defaultRigidState() {
  return {
    pitch: 42,
    roll: 0,
    fov: 80,
    anchorU: 0.50,
    anchorV: 0.65,
    yaw: 0,
    camDist: 7.0,
    aspect_lock: true,
  };
}

function cloneCalibration(cal, fromSaved = false) {
  const sx = Number(cal.size_x || 2.0);
  const sy = Number(cal.size_y || 2.0);
  const sz = Number(cal.size_z || 2.0);
  const baseRigid = defaultRigidState();
  const rigid = cal.rigid ? { ...baseRigid, ...cal.rigid } : baseRigid;
  return {
    enabled: cal.enabled !== false,
    corners_norm: (cal.corners_norm || DEFAULT_CUBE_CORNERS).map((p) => [p[0], p[1]]),
    size_x: sx,
    size_y: sy,
    size_z: sz,
    mode: cal.mode || "rigid",
    show_overlay: cal.show_overlay === true,
    rigid: rigid,
    f_scale: 0.65,
    locked_hidden: fromSaved && cal.show_overlay === false,
    status_text: fromSaved ? "Applied (3D Ref)" : "Draft",
  };
}

function getOrCreateCal(camId) {
  if (!cubeCalibrations.has(camId)) {
    const cam = cameras.find((c) => c.id === camId);
    if (cam && cam.calibration) {
      cubeCalibrations.set(camId, cloneCalibration(cam.calibration, true));
    } else {
      const fresh = cloneCalibration({
        enabled: true,
        corners_norm: DEFAULT_CUBE_CORNERS,
        size_x: 2.0,
        size_y: 2.0,
        size_z: 2.0,
        mode: "rigid",
        show_overlay: false,
        rigid: defaultRigidState(),
      }, false);
      applyRigidProjection(fresh, getCameraAspect(camId));
      cubeCalibrations.set(camId, fresh);
    }
  }
  return cubeCalibrations.get(camId);
}

function getCameraAspect(camId) {
  const canvas = document.getElementById(`canvas-${camId}`);
  if (canvas && canvas.width > 0 && canvas.height > 0) {
    return canvas.width / canvas.height;
  }
  return 16 / 9;
}

function syncCubeLayerRect(camId) {
  const card = document.getElementById(`card-${camId}`);
  const canvas = document.getElementById(`canvas-${camId}`);
  const layer = document.getElementById(`cube-layer-${camId}`);
  if (!card || !canvas || !layer) return;

  const cardRect = card.getBoundingClientRect();
  const vw = canvas.width || 1280;
  const vh = canvas.height || 720;
  if (cardRect.width <= 0 || cardRect.height <= 0) return;

  const scale = Math.min(cardRect.width / vw, cardRect.height / vh);
  const drawW = vw * scale;
  const drawH = vh * scale;
  const left = (cardRect.width - drawW) * 0.5;
  const top = (cardRect.height - drawH) * 0.5;

  layer.style.left = `${left}px`;
  layer.style.top = `${top}px`;
  layer.style.width = `${drawW}px`;
  layer.style.height = `${drawH}px`;
}

function syncAllCubeLayers() {
  activeCalEditors.forEach((camId) => {
    syncCubeLayerRect(camId);
  });
}

window.toggleCubeCalibrator = function (camId) {
  const layer = document.getElementById(`cube-layer-${camId}`);
  const toolbar = document.getElementById(`cube-toolbar-${camId}`);
  const btn = document.getElementById(`btn-cube-${camId}`);
  if (!layer || !toolbar) return;

  if (activeCalEditors.has(camId)) {
    activeCalEditors.delete(camId);
    layer.style.display = "none";
    toolbar.style.display = "none";
    if (btn) btn.classList.remove("active");
  } else {
    activeCalEditors.add(camId);
    const cal = getOrCreateCal(camId);
    if (cal.mode === "rigid" && !cal.locked_hidden) {
      applyRigidProjection(cal, getCameraAspect(camId));
    }
    // Keep cube invisible if already saved until user clicks Reset
    layer.style.display = cal.locked_hidden ? "none" : "block";
    toolbar.style.display = "flex";
    if (btn) btn.classList.add("active");
    syncCubeLayerRect(camId);
    renderCubeToolbar(camId);
    if (!cal.locked_hidden) {
      renderCubeOverlay(camId);
    }
  }
};

// Rigid 3D Mirrored Cube Solver (always preserves exact X:Y:Z aspect ratio & parallel opposite faces)
function solveRigidCube(cal, ar) {
  const r = cal.rigid || defaultRigidState();
  const cx = ar * 0.5, cy = 0.5;
  const fovRad = Math.max(25, Math.min(135, r.fov)) * Math.PI / 180.0;
  const f = (0.5 * ar) / Math.tan(fovRad * 0.5);
  const roll = (r.roll || 0) * Math.PI / 180.0;
  const yaw = (r.yaw || 0) * Math.PI / 180.0;

  // Compute pitch relative to the cube's anchor ray so Pitch (5..76 deg) works cleanly
  // anywhere on screen without flipping upside-down past 90-deg nadir.
  const dxA = r.anchorU * ar - cx;
  const dyA = r.anchorV - cy;
  const cosR = Math.cos(roll), sinR = Math.sin(roll);
  const dyUnrolled = -sinR * dxA + cosR * dyA;
  const rayPitchOffset = Math.atan2(dyUnrolled, f);
  const targetCubePitch = Math.max(5, Math.min(76, r.pitch)) * Math.PI / 180.0;
  const camPitch = targetCubePitch - rayPitchOffset;

  const zc = [0, Math.cos(camPitch), -Math.sin(camPitch)];
  const xc0 = [1, 0, 0];
  const yc0 = [
    zc[1] * xc0[2] - zc[2] * xc0[1],
    zc[2] * xc0[0] - zc[0] * xc0[2],
    zc[0] * xc0[1] - zc[1] * xc0[0],
  ];
  const xc = [cosR * xc0[0] + sinR * yc0[0], cosR * xc0[1] + sinR * yc0[1], cosR * xc0[2] + sinR * yc0[2]];
  const yc = [-sinR * xc0[0] + cosR * yc0[0], -sinR * xc0[1] + cosR * yc0[1], -sinR * xc0[2] + cosR * yc0[2]];
  const R = [xc, yc, zc];

  const toWorld = (v) => [
    R[0][0] * v[0] + R[1][0] * v[1] + R[2][0] * v[2],
    R[0][1] * v[0] + R[1][1] * v[1] + R[2][1] * v[2],
    R[0][2] * v[0] + R[1][2] * v[1] + R[2][2] * v[2],
  ];

  const rayAnchorC = [dxA / f, dyA / f, 1.0];
  const rayAnchorW = toWorld(rayAnchorC);
  const rayAnchorLen = Math.hypot(rayAnchorC[0], rayAnchorC[1], rayAnchorC[2]);
  const Hcam = Math.max(0.25, -rayAnchorW[2] * (Math.max(0.5, r.camDist) / rayAnchorLen));

  // Intersect screen ray with floor plane Z = 0
  const rayToFloor = (uNorm, vNorm) => {
    const rayC = [(uNorm * ar - cx) / f, (vNorm - cy) / f, 1.0];
    const rayW = toWorld(rayC);
    if (rayW[2] >= -0.03) return null;
    const lam = -Hcam / rayW[2];
    return [rayW[0] * lam, rayW[1] * lam];
  };

  let fc = rayToFloor(r.anchorU, r.anchorV);
  if (!fc) {
    fc = [0, Hcam / Math.tan(targetCubePitch)];
  }

  const cosY = Math.cos(yaw), sinY = Math.sin(yaw);
  const sx = cal.size_x, sy = cal.size_y, sz = cal.size_z;
  const hx = sx * 0.5, hy = sy * 0.5;

  const projectLocal = (lx, ly, lz) => {
    const wx = fc[0] + lx * cosY - ly * sinY;
    const wy = fc[1] + lx * sinY + ly * cosY;
    const wz = lz - Hcam;
    const pc = [
      R[0][0] * wx + R[0][1] * wy + R[0][2] * wz,
      R[1][0] * wx + R[1][1] * wy + R[1][2] * wz,
      R[2][0] * wx + R[2][1] * wy + R[2][2] * wz,
    ];
    if (pc[2] <= 0.05) return null;
    return [(f * pc[0] / pc[2] + cx) / ar, (f * pc[1] / pc[2] + cy)];
  };

  const corners = [
    projectLocal(-hx, -hy, 0),
    projectLocal(hx, -hy, 0),
    projectLocal(hx, hy, 0),
    projectLocal(-hx, hy, 0),
    projectLocal(-hx, -hy, sz),
    projectLocal(hx, -hy, sz),
    projectLocal(hx, hy, sz),
    projectLocal(-hx, hy, sz),
  ];
  if (corners.some((c) => !c)) return null;

  const grid = [];
  for (let i = 1; i <= 3; i++) {
    const t = -0.5 + i / 4;
    const a1 = projectLocal(t * sx, -hy, 0), b1 = projectLocal(t * sx, hy, 0);
    const a2 = projectLocal(-hx, t * sy, 0), b2 = projectLocal(hx, t * sy, 0);
    if (a1 && b1) grid.push([a1, b1]);
    if (a2 && b2) grid.push([a2, b2]);
  }

  const axLen = Math.min(sx, sy, sz) * 0.55;
  const axes = {
    origin: projectLocal(-hx, -hy, 0),
    x: projectLocal(-hx + axLen, -hy, 0),
    y: projectLocal(-hx, -hy + axLen, 0),
    z: projectLocal(-hx, -hy, axLen),
  };

  const pBot = projectLocal(0, 0, 0);
  const pTop = projectLocal(0, 0, 1.70);

  return {
    corners,
    grid,
    axes,
    person: pBot && pTop ? [pBot, pTop] : null,
    fc,
    rayToFloor,
    projectLocal,
  };
}

function applyRigidProjection(cal, ar) {
  const sol = solveRigidCube(cal, ar);
  if (!sol) return null;
  cal.corners_norm = sol.corners;
  return sol;
}

function dragRigidCorner(cal, idx, targetU, targetV, ar, origRigid, origSizeZ) {
  const r = cal.rigid;
  // Restore baseline pose for consistent ray intersection
  r.yaw = origRigid.yaw;
  r.camDist = origRigid.camDist;
  cal.size_z = origSizeZ;

  const baseSol = solveRigidCube(cal, ar);
  if (!baseSol) return;

  if (idx < 4) {
    // Floor corner: back-project onto Z=0 plane -> updates yaw & camDist while mirroring all 4 sides
    const hit = baseSol.rayToFloor(targetU, targetV);
    if (!hit) return;
    const dx = hit[0] - baseSol.fc[0];
    const dy = hit[1] - baseSol.fc[1];
    const rCursor = Math.hypot(dx, dy);
    if (rCursor < 0.05) return;

    const hx = cal.size_x * 0.5, hy = cal.size_y * 0.5;
    const signs = [[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]];
    const baseAngle = Math.atan2(signs[idx][1], signs[idx][0]);
    const cursorAngle = Math.atan2(dy, dx);
    const newYaw = ((cursorAngle - baseAngle) * 180.0) / Math.PI;
    const rBase = Math.hypot(hx, hy);

    // First estimate of camDist so dragged corner lands cleanly under cursor
    let newDist = Math.max(1.2, Math.min(35.0, origRigid.camDist * (rBase / rCursor)));
    r.yaw = Number(newYaw.toFixed(1));
    r.camDist = Number(newDist.toFixed(3));

    // One-step perspective refinement so corner hits exact pixel (targetU, targetV)
    const refSol = solveRigidCube(cal, ar);
    if (refSol) {
      const pGot = refSol.corners[idx];
      const pCen = refSol.rayToFloor(r.anchorU, r.anchorV) ? [r.anchorU, r.anchorV] : [0.5, 0.65];
      const dGot = Math.hypot((pGot[0] - pCen[0]) * ar, pGot[1] - pCen[1]);
      const dWant = Math.hypot((targetU - pCen[0]) * ar, targetV - pCen[1]);
      if (dGot > 0.01 && dWant > 0.01) {
        r.camDist = Number(Math.max(1.2, Math.min(35.0, newDist * (dGot / dWant))).toFixed(3));
      }
    }
    applyRigidProjection(cal, ar);
  } else {
    // Top corner: either scale whole cube uniformly (Aspect Lock ON) or resize Z (Aspect Lock OFF)
    const floorIdx = idx - 4;
    const pBot = baseSol.corners[floorIdx];
    const pTop = baseSol.corners[idx];
    const vx = (pTop[0] - pBot[0]) * ar, vy = pTop[1] - pBot[1];
    const vLen = Math.hypot(vx, vy);
    if (vLen < 0.01) return;

    const tx = (targetU - pBot[0]) * ar, ty = targetV - pBot[1];
    const projFrac = Math.max(0.12, Math.min(4.0, (tx * vx + ty * vy) / (vLen * vLen)));

    if (r.aspect_lock) {
      // Uniform visual scale around anchor (maintains fixed X:Y:Z cube shape)
      r.camDist = Number(Math.max(1.2, Math.min(35.0, origRigid.camDist / projFrac)).toFixed(3));
    } else {
      cal.size_z = Number(Math.max(0.15, Math.min(12.0, origSizeZ * projFrac)).toFixed(2));
    }
    applyRigidProjection(cal, ar);
  }
}

function scaleCubeCorners(cal, factor, ar) {
  if (cal.mode === "rigid") {
    cal.rigid.camDist = Number(Math.max(1.2, Math.min(35.0, cal.rigid.camDist / factor)).toFixed(3));
    applyRigidProjection(cal, ar);
    return;
  }
  let cx = 0, cy = 0;
  for (let i = 0; i < 4; i++) {
    cx += cal.corners_norm[i][0];
    cy += cal.corners_norm[i][1];
  }
  cx *= 0.25;
  cy *= 0.25;
  for (let i = 0; i < 8; i++) {
    cal.corners_norm[i] = [
      Math.max(0.005, Math.min(0.995, cx + (cal.corners_norm[i][0] - cx) * factor)),
      Math.max(0.005, Math.min(0.995, cy + (cal.corners_norm[i][1] - cy) * factor)),
    ];
  }
}

function rotateCubeFloor3D(cal, deltaDeg, ar) {
  if (cal.mode === "rigid") {
    let y = ((cal.rigid.yaw + deltaDeg + 180) % 360 + 360) % 360 - 180;
    cal.rigid.yaw = Number(y.toFixed(1));
    applyRigidProjection(cal, ar);
  }
}

function renderCubeToolbar(camId) {
  const toolbar = document.getElementById(`cube-toolbar-${camId}`);
  if (!toolbar) return;
  const cal = getOrCreateCal(camId);
  const r = cal.rigid || defaultRigidState();

  if (cal.locked_hidden) {
    toolbar.innerHTML = `
      <span class="cube-status-pill">✅ 3D Reference Frame Active (X:${cal.size_x}m Y:${cal.size_y}m Z:${cal.size_z}m)</span>
      <button class="btn-xs primary" id="cal-reset-${camId}" title="Reset and re-open 3D cube">Reset</button>
      <button class="btn-xs danger" id="cal-clear-${camId}" title="Remove 3D calibration">Clear</button>
      <button class="btn-xs" id="cal-close-${camId}">Close</button>
    `;
    document.getElementById(`cal-reset-${camId}`).addEventListener("click", () => {
      const fresh = cloneCalibration({
        enabled: true,
        corners_norm: DEFAULT_CUBE_CORNERS,
        size_x: 2.0,
        size_y: 2.0,
        size_z: 2.0,
        mode: "rigid",
        show_overlay: false,
        rigid: defaultRigidState(),
      }, false);
      fresh.locked_hidden = false;
      applyRigidProjection(fresh, getCameraAspect(camId));
      cubeCalibrations.set(camId, fresh);
      const layer = document.getElementById(`cube-layer-${camId}`);
      if (layer) layer.style.display = "block";
      syncCubeLayerRect(camId);
      renderCubeToolbar(camId);
      renderCubeOverlay(camId);
    });
    document.getElementById(`cal-clear-${camId}`).addEventListener("click", async () => {
      await clearCameraCube(camId);
    });
    document.getElementById(`cal-close-${camId}`).addEventListener("click", () => {
      window.toggleCubeCalibrator(camId);
    });
    return;
  }

  toolbar.innerHTML = `
    <span style="display:inline-flex;align-items:center;gap:2px;" title="Shrink / Grow entire 3D cube">
      Size:
      <button class="btn-xs" id="cal-shrink-${camId}" title="Decrease cube size">−</button>
      <button class="btn-xs" id="cal-grow-${camId}" title="Increase cube size">+</button>
    </span>
    <label title="Cube Width X (meters)">X:<input type="number" step="0.1" min="0.2" max="15" value="${cal.size_x}" data-axis="x"></label>
    <label title="Cube Depth Y (meters)">Y:<input type="number" step="0.1" min="0.2" max="15" value="${cal.size_y}" data-axis="y"></label>
    <label title="Cube Height Z (meters)">Z:<input type="number" step="0.1" min="0.1" max="15" value="${cal.size_z}" data-axis="z"></label>
    <label title="Lock Fixed X:Y:Z Aspect Ratio & Mirror Cube Shape"><input type="checkbox" id="cal-aspect-${camId}" ${r.aspect_lock ? "checked" : ""}>Aspect</label>
    <label title="Ceiling Camera Tilt Pitch (°)">Pitch:<input type="range" id="cal-pitch-${camId}" min="5" max="76" step="1" value="${r.pitch}" style="width:54px;"><span id="cal-pitch-val-${camId}" style="min-width:24px;color:#fb923c;">${Math.round(r.pitch)}°</span></label>
    <label title="Horizon Roll Tilt (°)">Roll:<input type="range" id="cal-roll-${camId}" min="-45" max="45" step="1" value="${r.roll}" style="width:46px;"></label>
    <label title="Floor Yaw Rotation (°)">Yaw:<input type="range" id="cal-yaw-${camId}" min="-180" max="180" step="1" value="${r.yaw}" style="width:52px;"></label>
    <label title="Lens Field of View (°)">FOV:<input type="range" id="cal-fov-${camId}" min="45" max="120" step="1" value="${r.fov}" style="width:46px;"></label>
    <select id="cal-mode-${camId}" title="Cube Geometry Mode">
      <option value="rigid" ${cal.mode === "rigid" ? "selected" : ""}>Rigid Mirror Cube</option>
      <option value="free_8" ${cal.mode === "free_8" ? "selected" : ""}>Free 8-Pt</option>
    </select>
    <label title="Show 3D HUD on live video"><input type="checkbox" id="cal-hud-${camId}" ${cal.show_overlay ? "checked" : ""}>HUD</label>
    <button class="btn-xs" id="cal-reset-${camId}">Reset</button>
    <button class="btn-xs primary" id="cal-save-${camId}">Save</button>
    <button class="btn-xs danger" id="cal-clear-${camId}">Clear</button>
    <span class="cube-status-pill" id="cal-stat-${camId}">${escapeHtml(cal.status_text || "")}</span>
  `;

  document.getElementById(`cal-shrink-${camId}`).addEventListener("click", () => {
    scaleCubeCorners(cal, 0.85, getCameraAspect(camId));
    renderCubeOverlay(camId);
  });

  document.getElementById(`cal-grow-${camId}`).addEventListener("click", () => {
    scaleCubeCorners(cal, 1.18, getCameraAspect(camId));
    renderCubeOverlay(camId);
  });

  const bindSlider = (id, key, valId = null) => {
    const el = document.getElementById(id);
    if (!el) return;
    el.addEventListener("input", () => {
      cal.rigid[key] = parseFloat(el.value);
      if (valId) {
        const vEl = document.getElementById(valId);
        if (vEl) vEl.textContent = `${Math.round(cal.rigid[key])}°`;
      }
      if (cal.mode !== "rigid") {
        cal.mode = "rigid";
        const mSel = document.getElementById(`cal-mode-${camId}`);
        if (mSel) mSel.value = "rigid";
      }
      applyRigidProjection(cal, getCameraAspect(camId));
      renderCubeOverlay(camId);
    });
  };
  bindSlider(`cal-pitch-${camId}`, "pitch", `cal-pitch-val-${camId}`);
  bindSlider(`cal-roll-${camId}`, "roll");
  bindSlider(`cal-yaw-${camId}`, "yaw");
  bindSlider(`cal-fov-${camId}`, "fov");

  toolbar.querySelectorAll('input[type="number"]').forEach((inp) => {
    const onDimChange = () => {
      const val = parseFloat(inp.value);
      if (isNaN(val) || val < 0.1) return;
      const clamped = Math.max(0.1, Math.min(15.0, val));
      const axis = inp.getAttribute("data-axis");
      const oldVal = cal[`size_${axis}`] || 2.0;

      if (cal.rigid.aspect_lock) {
        const ratio = clamped / Math.max(0.05, oldVal);
        cal.size_x = Number(Math.max(0.1, Math.min(20, cal.size_x * ratio)).toFixed(2));
        cal.size_y = Number(Math.max(0.1, Math.min(20, cal.size_y * ratio)).toFixed(2));
        cal.size_z = Number(Math.max(0.1, Math.min(20, cal.size_z * ratio)).toFixed(2));
        cal[`size_${axis}`] = clamped;
        toolbar.querySelector('input[data-axis="x"]').value = cal.size_x;
        toolbar.querySelector('input[data-axis="y"]').value = cal.size_y;
        toolbar.querySelector('input[data-axis="z"]').value = cal.size_z;
      } else {
        cal[`size_${axis}`] = clamped;
      }

      if (cal.mode === "rigid") {
        applyRigidProjection(cal, getCameraAspect(camId));
      }
      renderCubeOverlay(camId);
    };
    inp.addEventListener("input", onDimChange);
    inp.addEventListener("change", onDimChange);
  });

  document.getElementById(`cal-aspect-${camId}`).addEventListener("change", (e) => {
    cal.rigid.aspect_lock = e.target.checked;
  });

  document.getElementById(`cal-mode-${camId}`).addEventListener("change", (e) => {
    cal.mode = e.target.value;
    if (cal.mode === "rigid") {
      applyRigidProjection(cal, getCameraAspect(camId));
    }
    renderCubeOverlay(camId);
  });

  document.getElementById(`cal-hud-${camId}`).addEventListener("change", (e) => {
    cal.show_overlay = e.target.checked;
  });

  document.getElementById(`cal-reset-${camId}`).addEventListener("click", () => {
    const fresh = cloneCalibration({
      enabled: true,
      corners_norm: DEFAULT_CUBE_CORNERS,
      size_x: 2.0,
      size_y: 2.0,
      size_z: 2.0,
      mode: "rigid",
      show_overlay: false,
      rigid: defaultRigidState(),
    }, false);
    fresh.locked_hidden = false;
    applyRigidProjection(fresh, getCameraAspect(camId));
    cubeCalibrations.set(camId, fresh);
    const layer = document.getElementById(`cube-layer-${camId}`);
    if (layer) layer.style.display = "block";
    renderCubeToolbar(camId);
    renderCubeOverlay(camId);
  });

  document.getElementById(`cal-save-${camId}`).addEventListener("click", async () => {
    await saveCameraCube(camId);
  });

  document.getElementById(`cal-clear-${camId}`).addEventListener("click", async () => {
    await clearCameraCube(camId);
  });
}

function renderCubeOverlay(camId) {
  const layer = document.getElementById(`cube-layer-${camId}`);
  if (!layer) return;
  const cal = getOrCreateCal(camId);
  const ar = getCameraAspect(camId);
  const vbW = Math.round(1000 * ar);
  const vbH = 1000;

  let svg = layer.querySelector("svg.cube-overlay-svg");
  if (!svg) {
    layer.innerHTML = `<svg class="cube-overlay-svg" viewBox="0 0 ${vbW} ${vbH}" preserveAspectRatio="xMidYMid meet"></svg>`;
    svg = layer.querySelector("svg.cube-overlay-svg");
  } else {
    svg.setAttribute("viewBox", `0 0 ${vbW} ${vbH}`);
  }

  const sol = cal.mode === "rigid" ? solveRigidCube(cal, ar) : null;
  if (sol) {
    cal.corners_norm = sol.corners;
  }

  const pts = cal.corners_norm;
  const p = (idx) => [pts[idx][0] * vbW, pts[idx][1] * vbH];
  const fPts = [p(0), p(1), p(2), p(3)];
  const tPts = [p(4), p(5), p(6), p(7)];

  const cx = (fPts[0][0] + fPts[1][0] + fPts[2][0] + fPts[3][0]) * 0.25;
  const cy = (fPts[0][1] + fPts[1][1] + fPts[2][1] + fPts[3][1]) * 0.25;
  const tcx = (tPts[0][0] + tPts[1][0] + tPts[2][0] + tPts[3][0]) * 0.25;
  const tcy = (tPts[0][1] + tPts[1][1] + tPts[2][1] + tPts[3][1]) * 0.25;

  let gridSvg = "";
  let axesSvg = "";
  let personSvg = "";

  if (sol) {
    sol.grid.forEach(([a, b]) => {
      gridSvg += `<line x1="${a[0] * vbW}" y1="${a[1] * vbH}" x2="${b[0] * vbW}" y2="${b[1] * vbH}" stroke="rgba(34,211,238,0.35)" stroke-width="2" stroke-dasharray="6 4"/>`;
    });
    const ax = sol.axes;
    if (ax.origin) {
      const ox = ax.origin[0] * vbW, oy = ax.origin[1] * vbH;
      if (ax.x) {
        const xx = ax.x[0] * vbW, xy = ax.x[1] * vbH;
        axesSvg += `<line x1="${ox}" y1="${oy}" x2="${xx}" y2="${xy}" stroke="#ef4444" stroke-width="4"/>`;
        axesSvg += `<text x="${xx + 8}" y="${xy + 6}" fill="#f87171" font-size="24" font-weight="700" stroke="#000" stroke-width="3" paint-order="stroke">X</text>`;
      }
      if (ax.y) {
        const yx = ax.y[0] * vbW, yy = ax.y[1] * vbH;
        axesSvg += `<line x1="${ox}" y1="${oy}" x2="${yx}" y2="${yy}" stroke="#22c55e" stroke-width="4"/>`;
        axesSvg += `<text x="${yx + 8}" y="${yy + 6}" fill="#4ade80" font-size="24" font-weight="700" stroke="#000" stroke-width="3" paint-order="stroke">Y</text>`;
      }
      if (ax.z) {
        const zx = ax.z[0] * vbW, zy = ax.z[1] * vbH;
        axesSvg += `<line x1="${ox}" y1="${oy}" x2="${zx}" y2="${zy}" stroke="#3b82f6" stroke-width="4"/>`;
        axesSvg += `<text x="${zx + 8}" y="${zy - 6}" fill="#60a5fa" font-size="24" font-weight="700" stroke="#000" stroke-width="3" paint-order="stroke">Z</text>`;
      }
    }
    if (sol.person) {
      const [pb, pt] = sol.person;
      personSvg = `
        <line x1="${pb[0] * vbW}" y1="${pb[1] * vbH}" x2="${pt[0] * vbW}" y2="${pt[1] * vbH}" stroke="#facc15" stroke-width="3.5" stroke-dasharray="6 4"/>
        <circle cx="${pt[0] * vbW}" cy="${pt[1] * vbH}" r="8" fill="#facc15" opacity="0.9"/>
        <text x="${pt[0] * vbW + 12}" y="${pt[1] * vbH + 7}" fill="#fde047" font-size="20" font-weight="700" stroke="#000" stroke-width="3" paint-order="stroke">1.7m</text>
      `;
    }
  }

  const polyFloor = fPts.map((pt) => `${pt[0]},${pt[1]}`).join(" ");
  const polyTop = tPts.map((pt) => `${pt[0]},${pt[1]}`).join(" ");

  let pillarsSvg = "";
  for (let i = 0; i < 4; i++) {
    pillarsSvg += `<line x1="${fPts[i][0]}" y1="${fPts[i][1]}" x2="${tPts[i][0]}" y2="${tPts[i][1]}" stroke="#60a5fa" stroke-width="2.5"/>`;
  }

  let handlesSvg = `
    <circle class="cube-center-handle" data-idx="center" cx="${cx}" cy="${cy}" r="14" fill="rgba(255,255,255,0.25)" stroke="#ffffff" stroke-width="2.5"/>
    <text x="${cx + 16}" y="${cy + 5}" fill="#fff" font-size="16" font-weight="600" pointer-events="none" stroke="#000" stroke-width="2.5" paint-order="stroke">Move</text>
    <circle class="cube-hit-target cube-tilt-handle" data-idx="tilt" cx="${tcx}" cy="${tcy}" r="24" fill="transparent"/>
    <circle class="cube-tilt-handle" data-idx="tilt" cx="${tcx}" cy="${tcy}" r="12" fill="#f97316" stroke="#0f172a" stroke-width="2.5"/>
    <text x="${tcx + 15}" y="${tcy + 5}" fill="#fdba74" font-size="16" font-weight="700" pointer-events="none" stroke="#000" stroke-width="2.5" paint-order="stroke">Pitch</text>
  `;
  const names = ["F0", "F1", "F2", "F3", "T0", "T1", "T2", "T3"];
  for (let i = 0; i < 8; i++) {
    const pt = p(i);
    const isFloor = i < 4;
    const fill = isFloor ? "#22d3ee" : "#a78bfa";
    handlesSvg += `
      <circle class="cube-hit-target" data-idx="${i}" cx="${pt[0]}" cy="${pt[1]}" r="26" fill="transparent"/>
      <circle class="cube-handle" data-idx="${i}" cx="${pt[0]}" cy="${pt[1]}" r="11" fill="${fill}" stroke="#0f172a" stroke-width="2.5"/>
      <text x="${pt[0] + 15}" y="${pt[1] - 8}" fill="#f8fafc" font-size="20" font-weight="700" pointer-events="none" stroke="#000" stroke-width="3" paint-order="stroke">${names[i]}</text>
    `;
  }

  svg.innerHTML = `
    <polygon points="${polyFloor}" fill="rgba(34,211,238,0.10)" stroke="#22d3ee" stroke-width="2.8" pointer-events="none"/>
    ${gridSvg}
    <polygon points="${polyTop}" fill="rgba(167,139,250,0.06)" stroke="#a78bfa" stroke-width="2.5" pointer-events="none"/>
    ${pillarsSvg}
    ${axesSvg}
    ${personSvg}
    ${handlesSvg}
  `;

  bindLayerPointerEvents(layer, camId);
}

function bindLayerPointerEvents(layer, camId) {
  if (layer.dataset.bound === "1") return;
  layer.dataset.bound = "1";

  let draggingIdx = null;
  let dragButton = 0;
  let dragStartNorm = null;
  let origCorners = null;
  let origRigid = null;
  let origSizeZ = null;

  const clientToNorm = (ev) => {
    const rect = layer.getBoundingClientRect();
    const x = Math.max(0.005, Math.min(0.995, (ev.clientX - rect.left) / Math.max(1, rect.width)));
    const y = Math.max(0.005, Math.min(0.995, (ev.clientY - rect.top) / Math.max(1, rect.height)));
    return [x, y];
  };

  layer.addEventListener("contextmenu", (ev) => {
    if (ev.target.closest(".cube-handle, .cube-hit-target, .cube-center-handle, .cube-tilt-handle")) {
      ev.preventDefault();
    }
  });

  layer.addEventListener("pointerdown", (ev) => {
    const handle = ev.target.closest(".cube-handle, .cube-hit-target, .cube-center-handle, .cube-tilt-handle");
    if (!handle) return;
    ev.preventDefault();
    ev.stopPropagation();
    const currentCal = getOrCreateCal(camId);
    draggingIdx = handle.getAttribute("data-idx");
    dragButton = ev.button;
    dragStartNorm = clientToNorm(ev);
    origCorners = currentCal.corners_norm.map((c) => [c[0], c[1]]);
    origRigid = currentCal.rigid ? { ...currentCal.rigid } : defaultRigidState();
    origSizeZ = currentCal.size_z;
    layer.setPointerCapture(ev.pointerId);
  });

  layer.addEventListener("pointermove", (ev) => {
    if (draggingIdx === null) return;
    const currentCal = getOrCreateCal(camId);
    const [nx, ny] = clientToNorm(ev);
    const ar = getCameraAspect(camId);

    if (currentCal.mode === "rigid") {
      if (draggingIdx === "tilt" || dragButton === 2) {
        const dx = nx - dragStartNorm[0];
        const dy = ny - dragStartNorm[1];
        // Dragging UP (dy < 0) lowers pitch angle (tilts view up toward horizon);
        // Dragging DOWN (dy > 0) increases pitch angle (steeper ceiling view).
        currentCal.rigid.pitch = Math.round(Math.max(5, Math.min(76, origRigid.pitch + dy * 110)));
        if (draggingIdx === "tilt") {
          currentCal.rigid.roll = Math.round(Math.max(-45, Math.min(45, origRigid.roll + dx * 90)));
        } else {
          let yaw = ((origRigid.yaw + dx * 220 + 180) % 360 + 360) % 360 - 180;
          currentCal.rigid.yaw = Number(yaw.toFixed(1));
        }
        applyRigidProjection(currentCal, ar);
        const pitchEl = document.getElementById(`cal-pitch-${camId}`);
        const pitchValEl = document.getElementById(`cal-pitch-val-${camId}`);
        const rollEl = document.getElementById(`cal-roll-${camId}`);
        const yawEl = document.getElementById(`cal-yaw-${camId}`);
        if (pitchEl) pitchEl.value = currentCal.rigid.pitch;
        if (pitchValEl) pitchValEl.textContent = `${Math.round(currentCal.rigid.pitch)}°`;
        if (rollEl) rollEl.value = currentCal.rigid.roll;
        if (yawEl) yawEl.value = currentCal.rigid.yaw;
      } else if (draggingIdx === "center") {
        currentCal.rigid.anchorU = Math.max(0.05, Math.min(0.95, origRigid.anchorU + (nx - dragStartNorm[0])));
        currentCal.rigid.anchorV = Math.max(0.15, Math.min(0.95, origRigid.anchorV + (ny - dragStartNorm[1])));
        applyRigidProjection(currentCal, ar);
      } else {
        const idx = parseInt(draggingIdx, 10);
        dragRigidCorner(currentCal, idx, nx, ny, ar, origRigid, origSizeZ);
        const yawEl = document.getElementById(`cal-yaw-${camId}`);
        if (yawEl) yawEl.value = currentCal.rigid.yaw;
        const zEl = document.querySelector(`#cube-toolbar-${camId} input[data-axis="z"]`);
        if (zEl) zEl.value = currentCal.size_z;
      }
    } else {
      if (draggingIdx === "center") {
        const dx = nx - dragStartNorm[0], dy = ny - dragStartNorm[1];
        for (let i = 0; i < 8; i++) {
          currentCal.corners_norm[i] = [
            Math.max(0.005, Math.min(0.995, origCorners[i][0] + dx)),
            Math.max(0.005, Math.min(0.995, origCorners[i][1] + dy)),
          ];
        }
      } else {
        currentCal.corners_norm[parseInt(draggingIdx, 10)] = [nx, ny];
      }
    }
    renderCubeOverlay(camId);
  });

  layer.addEventListener("wheel", (ev) => {
    const onHandle = ev.target.closest(".cube-center-handle, .cube-handle, .cube-hit-target");
    if (!onHandle) return;
    ev.preventDefault();
    ev.stopPropagation();
    const currentCal = getOrCreateCal(camId);
    const factor = ev.deltaY > 0 ? 0.90 : 1.11;
    scaleCubeCorners(currentCal, factor, getCameraAspect(camId));
    renderCubeOverlay(camId);
  }, { passive: false });

  const endDrag = (ev) => {
    if (draggingIdx !== null) {
      try { layer.releasePointerCapture(ev.pointerId); } catch (e) {}
    }
    draggingIdx = null;
    dragStartNorm = null;
    origCorners = null;
    origRigid = null;
  };
  layer.addEventListener("pointerup", endDrag);
  layer.addEventListener("pointercancel", endDrag);
}

async function saveCameraCube(camId) {
  const cal = getOrCreateCal(camId);
  const stat = document.getElementById(`cal-stat-${camId}`);
  if (stat) stat.textContent = "Saving...";
  try {
    // Hide cube from video once saved until Reset is clicked
    cal.show_overlay = false;
    cal.locked_hidden = true;

    const res = await fetch(`/api/cameras/${camId}/calibration`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        enabled: true,
        corners_norm: cal.corners_norm,
        size_x: cal.size_x,
        size_y: cal.size_y,
        size_z: cal.size_z,
        mode: cal.mode,
        show_overlay: false,
        rigid: cal.rigid,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);

    if (data.snapped_corners_norm && cal.mode !== "rigid") {
      cal.corners_norm = data.snapped_corners_norm;
    }
    cal.status_text = `Saved (Err:${data.reproj_err_px}px | Z:${data.cam_height_m}m)`;

    const btn = document.getElementById(`btn-cube-${camId}`);
    if (btn) {
      btn.classList.add("calibrated");
      btn.classList.remove("active");
    }
    const cam = cameras.find((c) => c.id === camId);
    if (cam) cam.calibration = data.calibration;

    // Immediately hide interactive cube & toolbar so video is clean until Reset
    activeCalEditors.delete(camId);
    const layer = document.getElementById(`cube-layer-${camId}`);
    const toolbar = document.getElementById(`cube-toolbar-${camId}`);
    if (layer) layer.style.display = "none";
    if (toolbar) toolbar.style.display = "none";
  } catch (err) {
    cal.locked_hidden = false;
    if (stat) stat.textContent = "Save failed";
    alert(`Failed to save calibration: ${err.message}`);
  }
}

async function clearCameraCube(camId) {
  try {
    await fetch(`/api/cameras/${camId}/calibration`, { method: "DELETE" });
    cubeCalibrations.delete(camId);
    const cam = cameras.find((c) => c.id === camId);
    if (cam) cam.calibration = null;
    const btn = document.getElementById(`btn-cube-${camId}`);
    if (btn) btn.classList.remove("calibrated");
    toggleCubeCalibrator(camId);
  } catch (err) {
    alert(`Failed to clear calibration: ${err.message}`);
  }
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#039;");
}

document.addEventListener("DOMContentLoaded", init);
