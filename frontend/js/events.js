// /ws/events: camera list, 1 Hz status and alerts pushed by the server (reconnects automatically).
import { store, emit, setAlerts, setCameras, setGpu, setOnline, setSettings, setStats, addAlert, updateAlert } from './store.js';

let ws = null;
let retry = 0;
let timer = 0;
let watchdog = 0;

function wsUrl(path) {
  return `${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}${path}`;
}

export function connectEvents() {
  clearTimeout(timer);
  try {
    ws = new WebSocket(wsUrl('/ws/events'));
  } catch {
    scheduleReconnect();
    return;
  }

  ws.onmessage = (e) => {
    kick();
    let m;
    try {
      m = JSON.parse(e.data);
    } catch {
      return;
    }
    switch (m.t) {
      case 'hello':
        retry = 0;
        store.system = m.system || null;
        if (m.system && m.system.server_time) store.clockOffset = m.system.server_time - Date.now() / 1000;
        setSettings(m.settings);
        setAlerts(m.alerts);
        setCameras(m.cameras);
        setStats(m.stats, null);
        setGpu(m.gpu);
        setOnline(true);
        emit('hello', m);
        break;
      case 'cameras':
        if (m.settings) setSettings(m.settings);
        setCameras(m.cameras);
        break;
      case 'stats':
        setStats(m.cams, m.sys);
        setGpu(m.gpu);
        break;
      case 'gpu':
        setGpu(m.gpu);
        break;
      case 'alert':
        addAlert(m.alert);
        break;
      case 'alert_update':
        updateAlert(m.alert);
        break;
      case 'alerts_cleared':
        setAlerts([]);
        break;
      default:
        break;
    }
  };

  ws.onclose = () => {
    clearTimeout(watchdog);
    ws = null;
    setOnline(false);
    scheduleReconnect();
  };
  ws.onerror = () => { /* onclose follows */ };
}

// The server sends stats every second: silence for 5 s means a dead connection (e.g. laptop sleep).
function kick() {
  clearTimeout(watchdog);
  watchdog = setTimeout(() => {
    if (ws) ws.close();
  }, 5000);
}

function scheduleReconnect() {
  clearTimeout(timer);
  const delay = Math.min(8000, 400 * 2 ** retry++);
  timer = setTimeout(connectEvents, delay);
}

window.addEventListener('online', () => {
  if (!ws) {
    retry = 0;
    connectEvents();
  }
});
