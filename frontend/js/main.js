// SightWatch web console: bootstraps the UI modules and wires the top bar + keyboard shortcuts.
import { connectEvents } from './events.js';
import { icon } from './icons.js';
import { on, store } from './store.js';
import { $, prefs, setHidden, setText, toggleClass } from './util.js';
import { streams } from './video/stream-client.js';
import { Alerts } from './ui/alerts.js';
import { CameraDialog } from './ui/camera-dialog.js';
import { closeMenu } from './ui/dialogs.js';
import { Grid, LAYOUTS } from './ui/grid.js';
import { SettingsPanel, gpuStatus, loadPrefs } from './ui/settings.js';
import { Sidebar } from './ui/sidebar.js';

let display = loadPrefs();
streams.setOptions({ overlays: display.overlays, fit: display.fit, quality: display.quality });

const cameraDialog = new CameraDialog($('#cameraDialog'));

const grid = new Grid($('#grid'), $('#emptyState'), {
  onAdd: (src) => cameraDialog.open(null, typeof src === 'string' ? src : null),
  onEdit: (id) => cameraDialog.open(id),
  prefs: () => display,
});

const sidebar = new Sidebar($('#sidebar'), {
  onSelect: (id) => grid.reveal(id),
  onFocus: (id) => grid.reveal(id, { focus: true }),
  onAdd: () => cameraDialog.open(),
  visibleIds: () => grid.visibleIds(),
});

const alerts = new Alerts($('#alertsDrawer'), $('#alertsBadge'), {
  reveal: (id, o) => grid.reveal(id, o),
  flash: (id) => grid.flash(id),
});

const settings = new SettingsPanel($('#settingsPanel'), $('#settingsBtn'), {
  getPrefs: () => display,
  setPrefs: (patch) => {
    display = { ...display, ...patch };
    prefs.set('display', display);
    streams.setOptions({ overlays: display.overlays, fit: display.fit, quality: display.quality });
    grid.prefsChanged();
  },
  getMuted: () => alerts.muted,
  setMuted: (m) => alerts.setMuted(m),
  showShortcuts,
});

/* ------------------------------------------------------------------ top bar */
$('#sidebarToggle').innerHTML = icon('sidebar', 18);
$('#settingsBtn').innerHTML = icon('settings', 18);
$('#labelLink').innerHTML = `${icon('tag', 15)}<span>Label</span>`;
$('#alertsBtn').insertAdjacentHTML('afterbegin', icon('bell', 18));
$('#addCameraBtn').innerHTML = `${icon('plus', 16)}<span>Add camera</span>`;
$('#pagePrev').innerHTML = icon('chevronLeft', 16);
$('#pageNext').innerHTML = icon('chevronRight', 16);

const layoutPicker = $('#layoutPicker');
layoutPicker.innerHTML = LAYOUTS.map((l) => `
  <button class="seg icon-seg" data-layout="${l.id}" role="radio" title="${l.label} (${l.key})" aria-label="${l.label}">${icon(l.icon, 18)}</button>`).join('');
layoutPicker.addEventListener('click', (e) => {
  const b = e.target.closest('[data-layout]');
  if (b) grid.setLayout(b.dataset.layout);
});

$('#pagePrev').addEventListener('click', () => grid.setPage(grid.page - 1));
$('#pageNext').addEventListener('click', () => grid.setPage(grid.page + 1));
$('#addCameraBtn').addEventListener('click', () => cameraDialog.open());
$('#alertsBtn').addEventListener('click', () => alerts.toggle());
$('#soundBtn').addEventListener('click', () => alerts.setMuted(!alerts.muted));
$('#fullscreenBtn').addEventListener('click', toggleFullscreen);
$('#sidebarToggle').addEventListener('click', toggleSidebar);

function renderSound() {
  const b = $('#soundBtn');
  b.innerHTML = icon(alerts.muted ? 'volumeOff' : 'volume', 18);
  b.title = alerts.muted ? 'Alert sound off (M)' : 'Alert sound on (M)';
  toggleClass(b, 'muted', alerts.muted);
}
on('muted', renderSound);
renderSound();

function renderFullscreenBtn() {
  const fs = !!document.fullscreenElement;
  $('#fullscreenBtn').innerHTML = icon(fs ? 'fullscreenExit' : 'fullscreen', 18);
  $('#fullscreenBtn').title = fs ? 'Exit fullscreen (F)' : 'Fullscreen (F)';
}
document.addEventListener('fullscreenchange', () => {
  renderFullscreenBtn();
  toggleClass(document.body, 'is-fullscreen', !!document.fullscreenElement);
});
renderFullscreenBtn();

function toggleFullscreen() {
  if (document.fullscreenElement) document.exitFullscreen().catch(() => {});
  else document.documentElement.requestFullscreen().catch(() => {});
}

let sidebarOpen = prefs.get('sidebar', window.innerWidth > 1100);
function applySidebar() {
  toggleClass($('#app'), 'sidebar-collapsed', !sidebarOpen);
  toggleClass($('#sidebarToggle'), 'active', sidebarOpen);
}
function toggleSidebar() {
  sidebarOpen = !sidebarOpen;
  prefs.set('sidebar', sidebarOpen);
  applySidebar();
}
applySidebar();

grid.addEventListener('change', () => {
  layoutPicker.querySelectorAll('[data-layout]').forEach((b) => {
    const active = !grid.focusId && b.dataset.layout === grid.layout;
    b.classList.toggle('active', active);
    b.setAttribute('aria-checked', String(active));
  });
  const pages = grid.pageCount;
  setHidden($('#pager'), pages <= 1 || !!grid.focusId);
  setText($('#pageLabel'), `${grid.page + 1} / ${pages}`);
  $('#pagePrev').disabled = grid.page <= 0;
  $('#pageNext').disabled = grid.page >= pages - 1;
  sidebar.markVisible();
});

/* ------------------------------------------------------------------ status */
let everOnline = false;
function renderConnection() {
  const pill = $('#connPill');
  const ok = store.online;
  const video = streams.open;
  const state = ok && video ? 'live' : ok || video ? 'partial' : 'down';
  pill.dataset.state = state;
  setText(pill.querySelector('.conn-text'), state === 'live' ? 'Live' : state === 'partial' ? 'Connecting' : 'Offline');
  setHidden($('#connBanner'), ok || !everOnline);
}
on('online', (ok) => {
  if (ok) everOnline = true;
  renderConnection();
});
streams.addEventListener('conn', renderConnection);

function renderSummary() {
  const cams = store.cameras;
  let live = 0;
  for (const c of cams) if (store.stats[c.id] && store.stats[c.id].st === 'LIVE') live++;
  setText($('#camSummary'), cams.length ? `${live}/${cams.length} live` : '');
  const sys = store.sys;
  setText($('#cpuMetric'), sys && typeof sys.cpu === 'number' ? `CPU ${Math.round(sys.cpu)}%${sys.rss_mb ? ` · ${sys.rss_mb} MB` : ''}` : '');
}
on('stats', renderSummary);
on('cameras', renderSummary);

// GPU server (e.g. Google Colab): the pill shows while Settings › "Use a GPU server" is on.
const GPU_PILL_STATE = { online: 'live', connecting: 'partial', offline: 'down' };
function shortGpuName(name) {
  return String(name || '').replace(/^(NVIDIA\s+)?(Tesla\s+|GeForce\s+)?/i, '').split('-')[0].trim() || 'GPU';
}
function renderGpu() {
  const g = store.gpu;
  const pill = $('#gpuPill');
  setHidden(pill, !(g && g.enabled));
  if (!g || !g.enabled) return;
  let state = GPU_PILL_STATE[g.state] || 'partial';
  // how busy the GPU is: NVIDIA's utilisation, else the share of time the models ran
  const busy = g.util != null ? g.util : g.busy;
  let text = g.state === 'online'
    ? `GPU ${shortGpuName(g.gpu)}${busy != null ? ` · ${busy}%` : ''}${g.rtt ? ` · ${g.rtt} ms` : ''}`
    : g.state === 'connecting' ? 'GPU connecting' : 'GPU offline';
  if (!g.configured) {                       // this PC runs the AI meanwhile
    [state, text] = ['partial', g.url ? 'GPU server: needs key' : 'GPU server: set URL'];
  } else if (g.key_rejected) {
    [state, text] = ['down', 'GPU: key rejected'];
  } else if (g.state === 'online' && g.gpu === 'CPU') {
    [state, text] = ['partial', 'Server has no GPU'];
  }
  pill.dataset.state = state;
  setText(pill.querySelector('.conn-text'), text);
  const s = gpuStatus(g);
  pill.title = `GPU server: ${s.text}${s.detail ? `\n${s.detail}` : ''}`;
}
on('gpu', renderGpu);
$('#gpuPill').addEventListener('click', (e) => {
  e.stopPropagation();
  settings.open('gpu');
});
on('hello', () => {
  streams.setOptions({ clockOffset: store.clockOffset });
});

/* ------------------------------------------------------------------ shortcuts */
const SHORTCUTS = [
  ['1 – 5', 'Layouts: single, 2×2, 1+5, 3×3, 4×4'],
  ['← / →', 'Previous / next page'],
  ['Enter / double-click', 'Focus the selected camera'],
  ['Esc', 'Close panel · leave focus view'],
  ['F', 'Fullscreen'],
  ['A', 'Alerts'],
  ['M', 'Mute / unmute alert sound'],
  ['N', 'Add camera'],
  ['[', 'Show / hide camera list'],
  ['?', 'This help'],
];

function showShortcuts() {
  const dlg = $('#shortcutsDialog');
  dlg.innerHTML = `
    <form method="dialog" class="dialog-form">
      <header class="dialog-head"><h2 id="shortcutsTitle">Keyboard shortcuts</h2>
        <button class="icon-btn sm" value="close" aria-label="Close">${icon('x', 16)}</button></header>
      <div class="dialog-body"><dl class="shortcut-list">
        ${SHORTCUTS.map(([k, d]) => `<div><dt>${k.split(' / ').map((x) => `<kbd>${x}</kbd>`).join(' / ')}</dt><dd>${d}</dd></div>`).join('')}
      </dl></div>
    </form>`;
  dlg.showModal();
}

function typing(e) {
  const t = e.target;
  return t && (t.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName));
}

document.addEventListener('keydown', (e) => {
  if (e.defaultPrevented || e.ctrlKey || e.metaKey || e.altKey) return;
  if (document.querySelector('dialog[open]')) return; // dialogs handle their own keys
  if (e.key === 'Escape') {
    closeMenu();
    if (settings.close()) return;
    if (alerts.close()) return;
    const calibrating = [...grid.tiles.values()].find((t) => t.editor);
    if (calibrating) {
      calibrating.closeCalibration();
      return;
    }
    grid.unfocus();
    return;
  }
  if (typing(e)) return;
  const layout = LAYOUTS.find((l) => l.key === e.key);
  if (layout) {
    grid.setLayout(layout.id);
  } else if (e.key === 'ArrowRight') {
    grid.setPage(grid.page + 1);
  } else if (e.key === 'ArrowLeft') {
    grid.setPage(grid.page - 1);
  } else if (e.key === 'f' || e.key === 'F') {
    toggleFullscreen();
  } else if (e.key === 'a' || e.key === 'A') {
    alerts.toggle();
  } else if (e.key === 'm' || e.key === 'M') {
    alerts.setMuted(!alerts.muted);
  } else if (e.key === 'n' || e.key === 'N') {
    cameraDialog.open();
  } else if (e.key === '[') {
    toggleSidebar();
  } else if (e.key === '?') {
    showShortcuts();
  } else {
    return;
  }
  e.preventDefault();
});

connectEvents();
renderConnection();
