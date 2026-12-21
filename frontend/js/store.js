// Application state + a tiny event bus. The server pushes everything over /ws/events.

const bus = new EventTarget();

export const store = {
  cameras: [],            // ordered camera info objects (server get_info())
  byId: new Map(),
  settings: {},
  stats: {},              // camId -> compact 1 Hz status (server get_stats())
  sys: null,              // server CPU / memory
  system: null,           // version, models, thresholds
  gpu: null,              // remote GPU worker status (server gpu.status())
  alerts: [],             // newest first
  unread: 0,
  online: false,
  clockOffset: 0,         // server clock - browser clock (seconds)
};

export function on(type, fn) {
  const handler = (e) => fn(e.detail);
  bus.addEventListener(type, handler);
  return () => bus.removeEventListener(type, handler);
}

export function emit(type, detail) {
  bus.dispatchEvent(new CustomEvent(type, { detail }));
}

export function setCameras(list) {
  store.cameras = Array.isArray(list) ? list : [];
  store.byId = new Map(store.cameras.map((c) => [c.id, c]));
  emit('cameras', store.cameras);
}

/** Optimistic local change (the server confirms with a 'cameras' push). */
export function patchCamera(id, patch) {
  const cam = store.byId.get(id);
  if (!cam) return;
  Object.assign(cam, patch);
  emit('camera', cam);
}

export function setStats(cams, sys) {
  store.stats = cams || {};
  if (sys) store.sys = sys;
  emit('stats', store.stats);
}

export function setGpu(gpu) {
  if (gpu === undefined) return;
  store.gpu = gpu || null;
  emit('gpu', store.gpu);
}

export function setSettings(settings) {
  store.settings = settings || {};
  emit('settings', store.settings);
}

export function setAlerts(oldestFirst) {
  store.alerts = (oldestFirst || []).slice().reverse();
  store.unread = 0;
  emit('alerts', store.alerts);
}

export function addAlert(alert) {
  if (!alert) return;
  store.alerts.unshift(alert);
  if (store.alerts.length > 300) store.alerts.length = 300;
  emit('alert', alert);
}

/** An alert changed on the server (e.g. reviewed as real / false alarm). */
export function updateAlert(alert) {
  if (!alert || !alert.event_id) return;
  const i = store.alerts.findIndex((a) => a.event_id === alert.event_id);
  if (i < 0) return;
  store.alerts[i] = alert;
  emit('alert_update', alert);
}

export function setOnline(online) {
  if (store.online === online) return;
  store.online = online;
  emit('online', online);
}
