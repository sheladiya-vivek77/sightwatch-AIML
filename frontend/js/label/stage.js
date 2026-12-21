// The picture area: plays a video (or shows an image), and when paused shows the exact frame from
// the server with its boxes drawn on a canvas. Boxes are drawn, moved and resized here.
//
// Frame numbers are the server's (OpenCV) frame indices. The browser seeks to the middle of a frame
// ((f + 0.5) / fps) and reads floor(t * fps) back, so the two agree; the picture shown while paused
// is always the server's own decode of frame f, which is what the export writes.

import { lapi } from './api.js';

const HANDLE_PX = 7;
const MIN_BOX_PX = 4;
const MAX_ZOOM = 16;
const MAX_CANVAS_PX = 8192;      // backing size cap for the box canvas when zoomed in

export class Stage {
  constructor({ wrap, box, video, img, canvas, badge, zoomBadge }, hooks) {
    Object.assign(this, { wrap, box, video, img, canvas, badge, zoomBadge, hooks });
    this.ctx = canvas.getContext('2d');
    this.item = null;
    this.pid = null;
    this.f = 0;
    this.playing = false;
    this.frameOnly = false;        // the browser can't play this video: step through server frames
    this.boxes = [];
    this.selId = null;
    this.drag = null;
    this.hover = null;
    this.rate = 1;
    this._raf = 0;
    this._timer = 0;
    this._imgF = -1;               // frame currently shown in <img>
    this._want = -1;               // frame being fetched
    this._loading = false;
    // zoom: the media box is scaled by `zoom` and shifted by (tx, ty) px inside the stage
    this.zoom = 1;
    this.tx = 0;
    this.ty = 0;
    this.base = { L: 0, T: 0, w: 0, h: 0 };   // fitted (unzoomed) position and size
    this.pan = null;

    new ResizeObserver(() => this.layout()).observe(wrap);
    // mouse wheel / trackpad pinch: zoom about the pointer
    wrap.addEventListener('wheel', (e) => {
      if (!this.item) return;
      e.preventDefault();
      const dy = e.deltaMode === 1 ? e.deltaY * 33 : e.deltaY;
      this.zoomAt(this.zoom * Math.exp(-dy * (e.ctrlKey ? 0.01 : 0.0018)), e.clientX, e.clientY);
    }, { passive: false });
    // pan: drag with the right or middle mouse button, or Alt + left button
    wrap.addEventListener('pointerdown', (e) => {
      if (!this.item || !(e.button === 1 || e.button === 2 || (e.button === 0 && e.altKey))) return;
      if (this.zoom <= 1) return;
      e.preventDefault();
      e.stopPropagation();
      this.pan = { x: e.clientX, y: e.clientY, tx: this.tx, ty: this.ty, id: e.pointerId };
      wrap.setPointerCapture(e.pointerId);
      wrap.classList.add('panning');
    }, true);
    wrap.addEventListener('pointermove', (e) => {
      if (!this.pan) return;
      this.tx = this.pan.tx + e.clientX - this.pan.x;
      this.ty = this.pan.ty + e.clientY - this.pan.y;
      this._applyZoom();
    });
    const endPan = (e) => {
      if (!this.pan) return;
      try { wrap.releasePointerCapture(this.pan.id); } catch { /* released */ }
      this.pan = null;
      wrap.classList.remove('panning');
    };
    wrap.addEventListener('pointerup', endPan);
    wrap.addEventListener('pointercancel', endPan);
    wrap.addEventListener('contextmenu', (e) => e.preventDefault());
    wrap.addEventListener('auxclick', (e) => e.preventDefault());
    zoomBadge?.addEventListener('click', () => this.resetZoom());
    video.addEventListener('pause', () => { if (this.playing && !this.frameOnly) this._stopped(); });
    video.addEventListener('ended', () => { if (!this.frameOnly) this._stopped(); });
    video.addEventListener('error', () => this._videoFailed());
    video.addEventListener('loadedmetadata', () => {
      if (this.item && !this.frameOnly && !this.playing) this._seekVideo(this.f);
    });
    img.addEventListener('load', () => this._imgLoaded());
    img.addEventListener('error', () => { this._loading = false; this._next(); });

    canvas.addEventListener('pointerdown', (e) => this._down(e));
    canvas.addEventListener('pointermove', (e) => this._move(e));
    canvas.addEventListener('pointerup', (e) => this._up(e));
    canvas.addEventListener('pointercancel', (e) => this._up(e));
    canvas.addEventListener('pointerleave', () => { this.hover = null; this.draw(); });
  }

  // ------------------------------------------------------------------ media
  load(pid, item, f = 0) {
    this.pause(true);
    this.pid = pid;
    this.item = item;
    this.frameOnly = false;
    this.boxes = [];
    this.selId = null;
    this._imgF = -1;
    this._want = -1;
    this.f = Math.max(0, Math.min(f, (item.frames || 1) - 1));
    this.zoom = 1;
    this.img.classList.add('off');
    if (item.kind === 'video') {
      this.video.classList.remove('off');
      this.video.src = lapi.mediaUrl(pid, item.id);
      this.video.playbackRate = this.rate;
    } else {
      this.video.removeAttribute('src');
      this.video.load();
      this.video.classList.add('off');
    }
    this.layout();
    this._showFrame(this.f);
  }

  unload() {
    this.pause(true);
    this.item = null;
    this.video.removeAttribute('src');
    this.video.load();
    this.img.removeAttribute('src');
    this.boxes = [];
    this.draw();
  }

  _videoFailed() {
    if (!this.item || this.item.kind !== 'video' || this.frameOnly || !this.video.getAttribute('src')) return;
    this.frameOnly = true;
    this.playing = false;
    this.video.classList.add('off');
    this.hooks.onNotice?.("This browser can't play this video format, so frames come from the server (playback is slower).");
    this._showFrame(this.f);
  }

  layout() {
    const it = this.item;
    const W = this.wrap.clientWidth, H = this.wrap.clientHeight;
    if (!it || !W || !H) return;
    const a = (it.w || 16) / (it.h || 9);
    let w = W, h = W / a;
    if (h > H) { h = H; w = H * a; }
    this.base = { L: (W - w) / 2, T: (H - h) / 2, w, h };
    Object.assign(this.box.style, { left: `${this.base.L}px`, top: `${this.base.T}px`, width: `${w}px`, height: `${h}px` });
    this._applyZoom();
  }

  // ------------------------------------------------------------------ zoom
  /** Zoom to z keeping the picture point under (clientX, clientY) where it is. */
  zoomAt(z, clientX, clientY) {
    z = Math.max(1, Math.min(MAX_ZOOM, z));
    if (Math.abs(z - this.zoom) < 1e-4) return;
    const r = this.wrap.getBoundingClientRect();
    const mx = clientX - r.left, my = clientY - r.top;
    const qx = (mx - this.base.L - this.tx) / this.zoom, qy = (my - this.base.T - this.ty) / this.zoom;
    this.zoom = z;
    this.tx = mx - this.base.L - z * qx;
    this.ty = my - this.base.T - z * qy;
    this._applyZoom();
  }

  /** Zoom by a factor about the middle of the stage (keyboard + / -). */
  zoomBy(k) {
    const r = this.wrap.getBoundingClientRect();
    this.zoomAt(this.zoom * k, r.left + r.width / 2, r.top + r.height / 2);
  }

  resetZoom() {
    this.zoom = 1;
    this._applyZoom();
  }

  _applyZoom() {
    const { w, h } = this.base;
    const z = this.zoom;
    // the zoomed picture's edges never come further in than the fitted picture's: no new gaps,
    // and zooming about the mouse is never pushed around by this
    if (z <= 1) { this.tx = 0; this.ty = 0; } else {
      this.tx = Math.min(0, Math.max((1 - z) * w, this.tx));
      this.ty = Math.min(0, Math.max((1 - z) * h, this.ty));
    }
    this.box.style.transformOrigin = '0 0';
    this.box.style.transform = z === 1 ? '' : `translate(${this.tx}px, ${this.ty}px) scale(${z})`;
    // sharp box lines when zoomed: a bigger backing canvas (capped)
    const dpr = window.devicePixelRatio || 1;
    this._res = Math.max(dpr, Math.min(dpr * z, MAX_CANVAS_PX / Math.max(1, w), MAX_CANVAS_PX / Math.max(1, h)));
    const cw = Math.round(w * this._res), ch = Math.round(h * this._res);
    if (this.canvas.width !== cw || this.canvas.height !== ch) { this.canvas.width = cw; this.canvas.height = ch; }
    if (this.zoomBadge) {
      this.zoomBadge.hidden = z === 1;
      this.zoomBadge.textContent = `${Math.round(z * 100)}%  ·  0 to reset`;
    }
    this.wrap.classList.toggle('zoomed', z > 1);
    this.draw();
  }

  get fps() { return this.item?.fps || 25; }
  get frames() { return this.item?.frames || 1; }
  get isVideo() { return this.item?.kind === 'video'; }
  timeOf(f) { return f / this.fps; }

  // ------------------------------------------------------------------ playback
  seek(f, { exact = true } = {}) {
    if (!this.item) return;
    f = Math.max(0, Math.min(Math.round(f), this.frames - 1));
    if (this.playing) this.pause();
    this.f = f;
    if (this.isVideo && !this.frameOnly) this._seekVideo(f);
    if (exact) this._showFrame(f);
    this.hooks.onFrame(f, false);
  }

  seekTime(t, opts) { this.seek(Math.floor(t * this.fps + 1e-6), opts); }

  step(d) { this.seek(this.f + d); }

  _seekVideo(f) {
    const t = (f + 0.5) / this.fps;
    if (Math.abs(this.video.currentTime - t) > 0.25 / this.fps) this.video.currentTime = t;
  }

  play() {
    if (!this.isVideo || this.playing) return;
    if (this.f >= this.frames - 1) this.seek(0);
    this.playing = true;
    this.selId = null;
    this.drag = null;
    this.hooks.onPlay(true);
    this.draw();
    if (this.frameOnly) {
      const tick = () => {
        if (!this.playing) return;
        if (this.f >= this.frames - 1) { this.pause(); return; }
        if (!this._loading) {
          this.f += 1;
          this._showFrame(this.f);
          this.hooks.onFrame(this.f, true);
        }
        this._timer = setTimeout(tick, 1000 / Math.min(this.fps * this.rate, 15));
      };
      tick();
      return;
    }
    this.img.classList.add('off');
    this.video.play().catch(() => this._stopped());
    const loop = () => {
      if (!this.playing) return;
      const f = Math.min(this.frames - 1, Math.floor(this.video.currentTime * this.fps + 1e-6));
      if (f !== this.f) {
        this.f = f;
        this.hooks.onFrame(f, true);
      }
      this._raf = requestAnimationFrame(loop);
    };
    this._raf = requestAnimationFrame(loop);
  }

  pause(silent = false) {
    if (!this.playing) return;
    if (this.frameOnly) {
      clearTimeout(this._timer);
      this.playing = false;
      if (!silent) { this.hooks.onPlay(false); this.hooks.onFrame(this.f, false); }
      this.draw();
      return;
    }
    this.video.pause();
    this._stopped(silent);
  }

  toggle() { if (this.playing) this.pause(); else this.play(); }

  setRate(r) {
    this.rate = r;
    this.video.playbackRate = r;
  }

  _stopped(silent = false) {
    cancelAnimationFrame(this._raf);
    if (!this.playing) return;
    this.playing = false;
    this.f = Math.min(this.frames - 1, Math.floor(this.video.currentTime * this.fps + 1e-6));
    this._seekVideo(this.f);
    this._showFrame(this.f);
    if (!silent) {
      this.hooks.onPlay(false);
      this.hooks.onFrame(this.f, false);
    }
    this.draw();
  }

  // ------------------------------------------------------------------ exact frame picture
  _showFrame(f) {
    if (!this.item) return;
    this._want = f;
    if (this._imgF === f && this.img.getAttribute('src')) {
      if (!this.playing || this.frameOnly) this.img.classList.remove('off');
      return;
    }
    // the playing video shows roughly the right picture until the exact frame arrives
    if (this.isVideo && !this.frameOnly) this.img.classList.add('off');
    this._next();
  }

  _next() {
    if (this._loading || this._want < 0 || !this.item) return;
    if (this._want === this._imgF) return;
    this._loading = true;
    this._loadingF = this._want;
    const w = this.item.w > 1920 ? 1920 : 0;
    this.img.src = lapi.frameUrl(this.pid, this.item.id, this._want, w);
  }

  _imgLoaded() {
    this._loading = false;
    this._imgF = this._loadingF;
    if ((!this.playing || this.frameOnly) && this._imgF === this.f) this.img.classList.remove('off');
    this.badge.hidden = true;
    if (this._want !== this._imgF) this._next();
  }

  // ------------------------------------------------------------------ boxes
  setBoxes(boxes, selId = this.selId) {
    this.boxes = boxes;
    this.selId = boxes.some((b) => b.id === selId) ? selId : null;
    this.draw();
  }

  select(id) {
    this.selId = id;
    this.draw();
  }

  _pt(e) {
    const r = this.canvas.getBoundingClientRect();
    return {
      x: Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)),
      y: Math.min(1, Math.max(0, (e.clientY - r.top) / r.height)),
      W: r.width, H: r.height,
    };
  }

  _handleAt(b, p) {
    const xs = { l: b.x, c: b.x + b.w / 2, r: b.x + b.w };
    const ys = { t: b.y, m: b.y + b.h / 2, b: b.y + b.h };
    for (const [hy, y] of Object.entries(ys)) {
      for (const [hx, x] of Object.entries(xs)) {
        if (hx === 'c' && hy === 'm') continue;
        if (Math.abs((p.x - x) * p.W) <= HANDLE_PX && Math.abs((p.y - y) * p.H) <= HANDLE_PX) return hy + hx;
      }
    }
    return null;
  }

  _hit(p) {
    const inside = this.boxes.filter((b) => p.x >= b.x && p.x <= b.x + b.w && p.y >= b.y && p.y <= b.y + b.h);
    inside.sort((a, b) => a.w * a.h - b.w * b.h);   // smallest first: nested boxes stay reachable
    return inside[0] || null;
  }

  _down(e) {
    if (!this.item || e.button !== 0 || e.altKey || this.pan) return;
    if (this.playing) { this.pause(); return; }
    const p = this._pt(e);
    const before = this.boxes.map((b) => ({ ...b }));
    const sel = this.boxes.find((b) => b.id === this.selId);
    const handle = sel && this._handleAt(sel, p);
    if (handle) {
      this.drag = { mode: 'resize', handle, b: sel, o: { ...sel }, before };
    } else {
      const hit = this._hit(p);
      if (hit) {
        this.selId = hit.id;
        this.hooks.onSelect(hit.id);
        this.drag = { mode: 'move', b: hit, o: { ...hit }, p0: p, before };
      } else {
        const cls = this.hooks.activeClass();
        if (!cls) { this.hooks.onNotice?.('Add a label on the right first, then draw boxes with it.'); return; }
        const b = { id: Math.random().toString(16).slice(2, 8), cls, x: p.x, y: p.y, w: 0, h: 0 };
        this.boxes.push(b);
        this.selId = b.id;
        this.drag = { mode: 'new', b, p0: p, before };
      }
    }
    this.canvas.setPointerCapture(e.pointerId);
    this.draw();
  }

  _move(e) {
    const p = this._pt(e);
    this.hover = p;
    const d = this.drag;
    if (!d) {
      this._cursor(p);
      this.draw();
      return;
    }
    const b = d.b;
    if (d.mode === 'new') {
      b.x = Math.min(d.p0.x, p.x); b.y = Math.min(d.p0.y, p.y);
      b.w = Math.abs(p.x - d.p0.x); b.h = Math.abs(p.y - d.p0.y);
    } else if (d.mode === 'move') {
      b.x = Math.min(1 - b.w, Math.max(0, d.o.x + p.x - d.p0.x));
      b.y = Math.min(1 - b.h, Math.max(0, d.o.y + p.y - d.p0.y));
    } else {
      let x0 = d.o.x, y0 = d.o.y, x1 = d.o.x + d.o.w, y1 = d.o.y + d.o.h;
      if (d.handle.includes('l')) x0 = p.x;
      if (d.handle.includes('r')) x1 = p.x;
      if (d.handle[0] === 't') y0 = p.y;
      if (d.handle[0] === 'b') y1 = p.y;
      b.x = Math.min(x0, x1); b.w = Math.abs(x1 - x0);
      b.y = Math.min(y0, y1); b.h = Math.abs(y1 - y0);
    }
    d.changed = true;
    this.draw();
  }

  _up(e) {
    const d = this.drag;
    if (!d) return;
    this.drag = null;
    try { this.canvas.releasePointerCapture(e.pointerId); } catch { /* already released */ }
    const p = this._pt(e);
    if (d.b.w * p.W < MIN_BOX_PX || d.b.h * p.H < MIN_BOX_PX) {
      if (d.mode === 'new') {
        const i = this.boxes.indexOf(d.b);   // in place: the page holds the same array
        if (i >= 0) this.boxes.splice(i, 1);
        this.selId = null;
        this.hooks.onSelect(null);
        this.draw();
        return;
      }
      Object.assign(d.b, d.o);          // resized to nothing: undo the drag
    }
    if (d.mode === 'new') this.hooks.onSelect(d.b.id);
    if (d.changed) this.hooks.onBoxes(this.boxes, d.before);
    this.draw();
  }

  _cursor(p) {
    let c = 'crosshair';
    const sel = this.boxes.find((b) => b.id === this.selId);
    const h = sel && this._handleAt(sel, p);
    if (h) c = { tl: 'nwse-resize', br: 'nwse-resize', tr: 'nesw-resize', bl: 'nesw-resize', tc: 'ns-resize', bc: 'ns-resize', ml: 'ew-resize', mr: 'ew-resize' }[h];
    else if (this._hit(p)) c = 'move';
    this.canvas.style.cursor = this.playing ? 'pointer' : c;
  }

  draw() {
    const { ctx, canvas } = this;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (!this.item || this.playing) return;
    const res = this._res || window.devicePixelRatio || 1;
    ctx.scale(res, res);
    const W = canvas.width / res, H = canvas.height / res;
    const k = 1 / this.zoom;           // lines, labels and handles keep their on-screen size
    const colors = this.hooks.colors();
    const names = this.hooks.names();
    ctx.font = `600 ${11 * k}px system-ui, sans-serif`;
    ctx.textBaseline = 'top';
    for (const b of this.boxes) {
      const sel = b.id === this.selId;
      const col = colors[b.cls] || '#94a3b8';
      const x = b.x * W, y = b.y * H, w = b.w * W, h = b.h * H;
      ctx.fillStyle = col + (sel ? '30' : '1c');
      ctx.fillRect(x, y, w, h);
      ctx.lineWidth = (sel ? 2.5 : 1.75) * k;
      ctx.strokeStyle = col;
      ctx.strokeRect(x, y, w, h);
      const label = names[b.cls] || '?';
      const tw = ctx.measureText(label).width + 8 * k;
      const lh = 16 * k;
      const ly = y >= lh ? y - lh : y;
      ctx.fillStyle = col;
      ctx.fillRect(x - (sel ? 1.25 : 0.9) * k, ly, tw, lh);
      ctx.fillStyle = '#fff';
      ctx.fillText(label, x + 3 * k, ly + 2 * k);
      if (sel) {
        ctx.fillStyle = '#fff';
        const hs = 7 * k;
        for (const [hx, hy] of [[x, y], [x + w / 2, y], [x + w, y], [x, y + h / 2], [x + w, y + h / 2], [x, y + h], [x + w / 2, y + h], [x + w, y + h]]) {
          ctx.fillRect(hx - hs / 2, hy - hs / 2, hs, hs);
          ctx.strokeRect(hx - hs / 2, hy - hs / 2, hs, hs);
        }
      }
    }
    const p = this.hover;
    if (p && !this.drag && !this._hit(p) && this.hooks.activeClass()) {   // crosshair guide for drawing
      ctx.strokeStyle = 'rgba(255,255,255,0.45)';
      ctx.lineWidth = k;
      ctx.setLineDash([4 * k, 4 * k]);
      ctx.beginPath();
      ctx.moveTo(p.x * W, 0); ctx.lineTo(p.x * W, H);
      ctx.moveTo(0, p.y * H); ctx.lineTo(W, p.y * H);
      ctx.stroke();
      ctx.setLineDash([]);
    }
  }
}
