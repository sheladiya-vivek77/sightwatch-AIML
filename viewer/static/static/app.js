let currentGridN = 2;
let cameras = [];
let pollInterval = null;
const activeSockets = new Map(); // camId -> WebSocket

const gridContainer = document.getElementById("gridContainer");
const activeCamCountEl = document.getElementById("activeCamCount");
const gridLabelEl = document.getElementById("gridLabel");
const resolutionSelect = document.getElementById("resolutionSelect");
const gridButtons = document.getElementById("gridButtons");

// Modal Elements
const cameraModal = document.getElementById("cameraModal");
const modalTitle = document.getElementById("modalTitle");
const cameraIdInput = document.getElementById("cameraIdInput");
const cameraNameInput = document.getElementById("cameraNameInput");
const cameraUrlInput = document.getElementById("cameraUrlInput");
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
}

async function fetchCamerasAndSettings() {
  try {
    const res = await fetch("/api/cameras");
    const data = await res.json();
    cameras = data.cameras || [];
    if (data.settings) {
      currentGridN = data.settings.grid_n || 2;
      if (data.settings.target_width && resolutionSelect) {
        resolutionSelect.value = String(data.settings.target_width);
      }
    }
    updateGridDimensionUI();
    renderGrid();
  } catch (err) {
    console.error("Failed to load camera data:", err);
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

  // Keep existing active elements to prevent flickering or teardown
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
        // Reuse existing card and video canvas
        const card = existingCards.get(cam.id);
        gridContainer.appendChild(card);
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

  // Close sockets for cameras no longer in current view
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

  card.innerHTML = `
    <div class="card-overlay-top">
      <div class="card-title-group">
        <span class="status-dot ${statusClass}" id="dot-${cam.id}"></span>
        <span class="card-title">${escapeHtml(cam.name)}</span>
      </div>
      <div class="card-actions">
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

    <!-- High-Performance Canvas Stream with Image Fallback -->
    <canvas class="camera-stream-canvas" id="canvas-${cam.id}"></canvas>
    <img class="camera-stream-img" id="img-${cam.id}" style="display:none;" alt="${escapeHtml(cam.name)}">

    <div class="card-overlay-bottom">
      <span class="stats-badge" id="fps-${cam.id}">${cam.fps} FPS</span>
      <span class="res-badge" id="res-${cam.id}">${origRes} → ${scaledRes}</span>
    </div>
  `;

  return card;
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

/**
 * Attaches the high-performance WebSocket stream pipeline to a canvas.
 * Falls back to MJPEG if WebSockets are blocked.
 */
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
        }
        ctx.drawImage(imageBitmap, 0, 0);
        imageBitmap.close();
      } catch (e) {
        // Fallback drawing if bitmap decoding encounters jitter
      }
    };

    ws.onerror = () => {
      useFallbackMJPEG(camId, canvas, fallbackImg);
    };

    ws.onclose = () => {
      activeSockets.delete(camId);
      // Auto reconnect after brief pause if slot is still displayed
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
      });
    } catch (e) {}
  }, 2000);
}

window.toggleMaximize = function (camId) {
  const card = document.getElementById(`card-${camId}`);
  if (card) {
    card.classList.toggle("fullscreen-tile");
  }
};

function openAddModal(suggestedSlot) {
  modalTitle.textContent = "Add RTSP Stream";
  cameraIdInput.value = "";
  cameraNameInput.value = `Camera ${suggestedSlot || cameras.length + 1}`;
  cameraUrlInput.value = "";
  cameraModal.classList.add("active");
  cameraUrlInput.focus();
}

window.openEditModal = function (camId) {
  const cam = cameras.find((c) => c.id === camId);
  if (!cam) return;
  modalTitle.textContent = "Edit RTSP Stream";
  cameraIdInput.value = cam.id;
  cameraNameInput.value = cam.name;
  cameraUrlInput.value = cam.raw_url || cam.url;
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

  resolutionSelect.addEventListener("change", async (e) => {
    const targetWidth = parseInt(e.target.value, 10);

    // Optimistically update badge resolution immediately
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

  addCameraBtn.addEventListener("click", () => openAddModal());
  modalCloseBtn.addEventListener("click", closeModal);
  modalCancelBtn.addEventListener("click", closeModal);

  useTestFeedBtn.addEventListener("click", () => {
    const nextIdx = cameras.length + 1;
    cameraUrlInput.value = `test:${nextIdx}`;
  });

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
      
      // If editing an existing stream, refresh its socket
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
    }
  });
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
