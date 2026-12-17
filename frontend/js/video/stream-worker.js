// Video worker: owns the /ws/live socket, decodes JPEG frames off the main thread and draws them
// (plus AI overlays) straight into the tiles' OffscreenCanvases.
//
// Flow control: every received frame is acknowledged once it is drawn or skipped, and the server
// keeps at most 2 frames in flight per camera. A busy browser therefore gets fewer, *fresh*
// frames instead of a growing backlog. Only the newest frame waiting per camera is decoded.
import { paint, overlayFlags } from './render.js';

const LADDER = [320, 480, 640, 800, 960, 1280, 1600, 1920, 2560, 3840];
const QUALITY_FACTOR = { auto: 1, saver: 0.6 };
const HEADER_BYTES = 20; // u32 seq | u16 w | u16 h | u16 srcW | u16 srcH | f64 ts
const td = new TextDecoder();

let url = '';
let ws = null;
let open = false;
let retry = 0;
let retryTimer = 0;
let syncTimer = 0;
let hidden = false;
let lastSub = '';
const opts = { overlays: true, fit: 'contain', quality: 'auto', clockOffset: 0, topInset: 40 };

const views = new Map(); // key -> view
const cams = new Map();  // camId -> camera state

function snap(w) {
  for (const s of LADDER) if (s >= w) return s;
  return LADDER[LADDER.length - 1];
}

function post(msg, transfer) {
  self.postMessage(msg, transfer || []);
}

function camState(id) {
  let c = cams.get(id);
  if (!c) {
    c = {
      id, views: new Set(), bmp: null, ov: null, decoding: false, pending: null,
      w: 0, h: 0, srcW: 0, srcH: 0, frames: 0, bytes: 0, lat: 0, latN: 0, flags: '', seq: -1,
    };
    cams.set(id, c);
  }
  return c;
}

function dropCam(c) {
  if (c.bmp) c.bmp.close();
  c.bmp = null;
  c.pending = null;
  cams.delete(c.id);
}

/* ------------------------------------------------------------------ socket */
function connect() {
  clearTimeout(retryTimer);
  try {
    ws = new WebSocket(url);
  } catch {
    scheduleReconnect();
    return;
  }
  ws.binaryType = 'arraybuffer';
  ws.onopen = () => {
    open = true;
    retry = 0;
    lastSub = '';
    for (const c of cams.values()) c.pending = null;
    syncSubs();
    post({ type: 'conn', open: true });
  };
  ws.onmessage = (e) => {
    if (typeof e.data === 'string') onText(e.data);
    else onBinary(e.data);
  };
  ws.onclose = () => {
    open = false;
    ws = null;
    post({ type: 'conn', open: false });
    scheduleReconnect();
  };
  ws.onerror = () => { /* onclose follows */ };
}

function scheduleReconnect() {
  clearTimeout(retryTimer);
  retryTimer = setTimeout(connect, Math.min(5000, 250 * 2 ** retry++));
}

function send(obj) {
  if (open && ws) ws.send(JSON.stringify(obj));
}

function ack(camId) {
  send({ op: 'ack', cam: camId });
}

/* ------------------------------------------------------------------ subscriptions */
function scheduleSync() {
  if (!syncTimer) syncTimer = setTimeout(() => { syncTimer = 0; syncSubs(); }, 40);
}

function syncSubs() {
  const want = {};
  if (!hidden) {
    for (const v of views.values()) {
      if (!v.want) continue;
      const w = opts.quality === 'max' ? 3840 : snap(Math.max(240, v.want * (QUALITY_FACTOR[opts.quality] || 1)));
      if (!(v.cam in want) || want[v.cam] < w) want[v.cam] = w;
    }
  }
  const key = Object.keys(want).sort().map((k) => `${k}:${want[k]}`).join('|');
  if (key === lastSub) return;
  lastSub = key;
  send({ op: 'sub', cams: want });
}

/* ------------------------------------------------------------------ frames */
function onBinary(buf) {
  const u8 = new Uint8Array(buf);
  if (u8.length < 2 + HEADER_BYTES || u8[0] !== 1) return;
  const idLen = u8[1];
  const id = td.decode(u8.subarray(2, 2 + idLen));
  const off = 2 + idLen;
  const dv = new DataView(buf, off, HEADER_BYTES);
  const c = cams.get(id);
  if (!c || !c.views.size) {
    ack(id);
    return;
  }
  const pkt = {
    buf,
    off: off + HEADER_BYTES,
    seq: dv.getUint32(0, true),
    w: dv.getUint16(4, true),
    h: dv.getUint16(6, true),
    srcW: dv.getUint16(8, true),
    srcH: dv.getUint16(10, true),
    ts: dv.getFloat64(12, true),
  };
  c.bytes += buf.byteLength;
  if (c.decoding) {
    if (c.pending) ack(id); // replaced before it was decoded
    c.pending = pkt;
    return;
  }
  decode(c, pkt);
}

async function decode(c, pkt) {
  c.decoding = true;
  let bmp = null;
  try {
    bmp = await createImageBitmap(new Blob([new Uint8Array(pkt.buf, pkt.off)], { type: 'image/jpeg' }));
  } catch { /* truncated / corrupt frame: skip it */ }

  if (bmp) {
    if (cams.get(c.id) !== c) {
      bmp.close();
    } else {
      c.frames++;
      const lat = (Date.now() / 1000 - pkt.ts + opts.clockOffset) * 1000;
      if (lat > -1000 && lat < 60000) {
        c.lat += Math.max(0, lat);
        c.latN++;
      }
      if (pkt.w !== c.w || pkt.h !== c.h || pkt.srcW !== c.srcW || pkt.srcH !== c.srcH) {
        c.w = pkt.w; c.h = pkt.h; c.srcW = pkt.srcW; c.srcH = pkt.srcH;
        post({ type: 'meta', cam: c.id, w: c.w, h: c.h, srcW: c.srcW, srcH: c.srcH });
      }
      if (c.bmp) c.bmp.close();
      c.bmp = bmp;
      c.seq = pkt.seq;
      drawCam(c);
    }
  }
  ack(c.id);
  c.decoding = false;
  const next = c.pending;
  if (next && cams.get(c.id) === c) {
    c.pending = null;
    decode(c, next);
  }
}

/* ------------------------------------------------------------------ overlays */
function onText(text) {
  let m;
  try {
    m = JSON.parse(text);
  } catch {
    return;
  }
  if (!m || m.t !== 'ov') return;
  const c = cams.get(m.cam);
  if (!c) return;
  c.ov = m;
  const flags = overlayFlags(m);
  if (flags !== c.flags) {
    c.flags = flags;
    post({ type: 'flags', cam: c.id, flags });
  }
  // A frame being decoded will draw the new overlay anyway; otherwise (paused video) redraw now.
  if (!c.decoding) drawCam(c);
}

/* ------------------------------------------------------------------ drawing */
function drawCam(c) {
  for (const v of c.views) draw(v, c);
}

function draw(v, c) {
  if (!c.bmp || !v.w || !v.h) return;
  const ov = opts.overlays ? c.ov : null;
  if (v.ctx) {
    paint(v.ctx, v.w, v.h, c.bmp, ov, v.dpr, opts.fit, opts.topInset);
  } else {
    // Fallback (no OffscreenCanvas): hand a copy of the frame to the page to draw.
    createImageBitmap(c.bmp).then((copy) => post({ type: 'frame', key: v.key, bmp: copy, ov }, [copy]), () => {});
  }
}

/* ------------------------------------------------------------------ stats */
let lastStats = performance.now();
setInterval(() => {
  const now = performance.now();
  const dt = Math.max(0.001, (now - lastStats) / 1000);
  lastStats = now;
  const out = {};
  for (const c of cams.values()) {
    out[c.id] = {
      fps: c.frames / dt,
      kbps: (c.bytes * 8) / 1000 / dt,
      lat: c.latN ? c.lat / c.latN : null,
      w: c.w, h: c.h, srcW: c.srcW, srcH: c.srcH,
    };
    c.frames = 0;
    c.bytes = 0;
    c.lat = 0;
    c.latN = 0;
  }
  post({ type: 'stats', cams: out, open });
}, 1000);

/* ------------------------------------------------------------------ page -> worker */
self.onmessage = (e) => {
  const m = e.data;
  switch (m.type) {
    case 'init':
      url = m.url;
      Object.assign(opts, m.opts || {});
      connect();
      break;
    case 'attach': {
      const v = { key: m.key, cam: m.cam, canvas: m.canvas || null, ctx: null, w: 0, h: 0, dpr: 1, want: 0 };
      if (v.canvas) v.ctx = v.canvas.getContext('2d', { alpha: false });
      views.set(m.key, v);
      camState(m.cam).views.add(v);
      break;
    }
    case 'resize': {
      const v = views.get(m.key);
      if (!v) break;
      v.w = Math.max(1, Math.round(m.w));
      v.h = Math.max(1, Math.round(m.h));
      v.dpr = m.dpr || 1;
      if (v.canvas && (v.canvas.width !== v.w || v.canvas.height !== v.h)) {
        v.canvas.width = v.w;
        v.canvas.height = v.h;
        if (v.ctx) {
          v.ctx.fillStyle = '#05070a';
          v.ctx.fillRect(0, 0, v.w, v.h);
        }
      }
      const c = cams.get(v.cam);
      if (c) draw(v, c);
      break;
    }
    case 'want': {
      const v = views.get(m.key);
      if (v && v.want !== m.width) {
        v.want = m.width;
        scheduleSync();
      }
      break;
    }
    case 'detach': {
      const v = views.get(m.key);
      if (!v) break;
      views.delete(m.key);
      const c = cams.get(v.cam);
      if (c) {
        c.views.delete(v);
        if (!c.views.size) dropCam(c);
      }
      scheduleSync();
      break;
    }
    case 'opts': {
      const before = opts.quality;
      Object.assign(opts, m.opts || {});
      if (opts.quality !== before) scheduleSync();
      for (const c of cams.values()) drawCam(c);
      break;
    }
    case 'visibility':
      hidden = !!m.hidden;
      scheduleSync();
      break;
    default:
      break;
  }
};
