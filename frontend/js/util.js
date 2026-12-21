// Small DOM + formatting helpers shared by the UI modules.

export const $ = (sel, root = document) => root.querySelector(sel);
export const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

/** Element builder: h('button', {class: 'btn', onclick}, 'Label', childNode) */
export function h(tag, attrs, ...children) {
  const el = document.createElement(tag);
  if (attrs) {
    for (const [k, v] of Object.entries(attrs)) {
      if (v == null || v === false) continue;
      if (k === 'class') el.className = v;
      else if (k === 'html') el.innerHTML = v;
      else if (k === 'dataset') Object.assign(el.dataset, v);
      else if (k === 'style' && typeof v === 'object') Object.assign(el.style, v);
      else if (k.startsWith('on') && typeof v === 'function') el.addEventListener(k.slice(2), v);
      else if (v === true) el.setAttribute(k, '');
      else el.setAttribute(k, String(v));
    }
  }
  for (const c of children.flat(Infinity)) {
    if (c == null || c === false) continue;
    el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return el;
}

const ESC = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' };
export const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ESC[c]);

export const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

export function debounce(fn, ms) {
  let t = 0;
  const d = (...args) => {
    clearTimeout(t);
    t = setTimeout(() => fn(...args), ms);
  };
  d.cancel = () => clearTimeout(t);
  return d;
}

/** Only touch the DOM when the value really changes (cheap at 1-2 Hz for many tiles). */
export function setText(el, text) {
  if (el && el.textContent !== text) el.textContent = text;
}
export function toggleClass(el, cls, on) {
  if (el && el.classList.contains(cls) !== !!on) el.classList.toggle(cls, !!on);
}
export function setHidden(el, hidden) {
  if (el && el.hidden !== !!hidden) el.hidden = !!hidden;
}

export function fmtTime(ts) {
  if (!ts) return '';
  return new Date(ts * 1000).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
}

export function fmtDateTime(ts) {
  if (!ts) return '';
  const d = new Date(ts * 1000);
  const today = new Date();
  const sameDay = d.toDateString() === today.toDateString();
  return sameDay ? fmtTime(ts) : d.toLocaleString([], { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' });
}

export function fmtAgo(ts) {
  const s = Math.max(0, Date.now() / 1000 - ts);
  if (s < 10) return 'just now';
  if (s < 60) return `${Math.floor(s)}s ago`;
  if (s < 3600) return `${Math.floor(s / 60)}m ago`;
  if (s < 86400) return `${Math.floor(s / 3600)}h ago`;
  return `${Math.floor(s / 86400)}d ago`;
}

export function fmtBitrate(kbps) {
  if (!kbps) return '0 kb/s';
  return kbps >= 1000 ? `${(kbps / 1000).toFixed(1)} Mb/s` : `${Math.round(kbps)} kb/s`;
}

export const fmt2 = (v) => (typeof v === 'number' && isFinite(v) ? v.toFixed(2) : '–');

/** Alert snapshot path (relative, may use backslashes) -> URL served by /media/. */
export function mediaUrl(path) {
  if (!path) return null;
  return '/media/' + String(path).replace(/\\/g, '/').split('/').filter(Boolean).map(encodeURIComponent).join('/');
}

/** Persistent UI preferences (per browser). */
const PREFIX = 'sightwatch.';
export const prefs = {
  get(key, fallback) {
    try {
      const raw = localStorage.getItem(PREFIX + key);
      return raw == null ? fallback : JSON.parse(raw);
    } catch {
      return fallback;
    }
  },
  set(key, value) {
    try {
      localStorage.setItem(PREFIX + key, JSON.stringify(value));
    } catch { /* private mode / quota */ }
  },
};

/* ---------------------------------------------------------------- alerts */
const KINDS = {
  fall_unresponsive: { label: 'Person down', tone: 'critical', group: 'fall' },
  fall_confirmed: { label: 'Fall detected', tone: 'danger', group: 'fall' },
  fall: { label: 'Fall detected', tone: 'danger', group: 'fall' },
  possible_fall: { label: 'Possible fall', tone: 'warning', group: 'fall' },
  near_fall: { label: 'Near fall', tone: 'warning', group: 'fall' },
  fall_recovered: { label: 'Recovered', tone: 'info', group: 'fall' },
  vandalism: { label: 'Vandalism', tone: 'danger', group: 'vandalism' },
  smoking: { label: 'Smoking', tone: 'warning', group: 'smoking' },
};

export function alertMeta(a) {
  const known = KINDS[a.kind];
  if (known) return known;
  const kind = String(a.kind || 'event');
  const tone = a.severity === 'critical' ? 'critical'
    : a.severity === 'alert' ? 'danger'
    : a.severity === 'info' ? 'info' : 'warning';
  return {
    label: kind.replace(/_/g, ' ').replace(/^\w/, (c) => c.toUpperCase()),
    tone,
    group: kind.includes('fall') ? 'fall' : 'other',
  };
}

export function alertFacts(a) {
  const d = a.details || {};
  if (a.kind === 'smoking') {
    const f = [`score ${fmt2(d.combo)}`, `threshold ${d.threshold ?? '–'}`];
    if (d.rule) f.push(d.rule);
    if (d.person_px) f.push(`person ${d.person_px}px`);
    return f;
  }
  if (a.kind === 'vandalism') {
    return [`p ${fmt2(d.smoothed_p)}`, `threshold ${d.threshold ?? '–'}`];
  }
  const out = [];
  if (a.track_id != null) out.push(`track #${a.track_id}`);
  if (d.torso_angle != null) out.push(`torso ${Math.round(d.torso_angle)}°`);
  if (d.onset_drop != null) out.push(`drop ${Math.round(d.onset_drop * 100)}%`);
  if (d.stay_down_s != null) out.push(`down ${d.stay_down_s}s`);
  return out;
}

export function alertKey(a) {
  return a.event_id || `${a.camera_id}_${a.kind}_${a.ts}`;
}
