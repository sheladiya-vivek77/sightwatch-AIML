// One camera tile: video canvas (drawn by the worker), header with controls, live status footer.
import { api } from '../api.js';
import { icon } from '../icons.js';
import { patchCamera, store } from '../store.js';
import { debounce, fmtBitrate, h, setHidden, setText, toggleClass } from '../util.js';
import { streams } from '../video/stream-client.js';
import { fitRect } from '../video/render.js';
import { CubeEditor } from './calibration.js';
import { confirmDialog, openMenu } from './dialogs.js';
import { toast } from './toast.js';

const AI = [
  { key: 'fall', api: 'fall_guard', field: 'fall_guard_enabled', icon: 'person', name: 'Fall detection' },
  { key: 'vandal', api: 'vandalism', field: 'vandalism_enabled', icon: 'shield', name: 'Vandalism detection' },
  { key: 'smoke', api: 'smoking', field: 'smoking_enabled', icon: 'smoke', name: 'Smoking detection' },
];

const STATE_LABEL = {
  CONNECTING: 'Connecting…',
  RECONNECTING: 'Reconnecting…',
  STOPPED: 'Starting…',
};

/** How many of a camera's frames a model checks: chk = checks per second, fps = the camera's frame rate.
 *  -> {short: 'every frame' | '1 in 3', long: tooltip line} or null. */
function coverage(chk, fps) {
  if (!chk || !fps) return null;
  const n = fps / chk;
  if (n <= 1.15) return { short: 'every frame', long: `Checks every frame (${chk.toFixed(chk < 10 ? 1 : 0)} a second)` };
  const k = Math.round(n);
  return { short: `1 in ${k}`, long: `Checks 1 frame in ${k} (${chk.toFixed(chk < 10 ? 1 : 0)} of ${fps.toFixed(0)} a second)` };
}

export class Tile {
  /** ctx: {onFocus(id), isFocused(id), onEdit(id), prefs()} */
  constructor(cam, ctx) {
    this.camId = cam.id;
    this.ctx = ctx;
    this.size = { w: 0, h: 0, dpr: 1 };
    this.hasFrame = false;
    this.alertUntil = 0;
    this.flags = '';
    this.editor = null;
    this._build();
    this.update(cam);

    this.handle = streams.attach(cam.id, this.canvas);
    this.ro = new ResizeObserver((entries) => this._onResize(entries[0]));
    try {
      this.ro.observe(this.canvas, { box: 'device-pixel-content-box' });
    } catch {
      this.ro.observe(this.canvas);
    }
    this._sendWant = debounce(() => this._want(), 120);
  }

  cam() {
    return store.byId.get(this.camId) || this._cam;
  }

  /* ------------------------------------------------------------------ DOM */
  _build() {
    this.canvas = h('canvas', { class: 'tile-canvas' });
    this.nameEl = h('span', { class: 'tile-name' });
    this.dotEl = h('span', { class: 'live-dot' });
    this.tagEl = h('span', { class: 'tile-tag' });
    this.pausedEl = h('span', { class: 'tile-tag warn', hidden: true }, 'Paused');

    this.aiBtns = {};
    const aiGroup = h('div', { class: 'tile-ai-toggles' });
    for (const ai of AI) {
      const b = h('button', {
        class: `tile-btn ai-btn ai-${ai.key}`,
        html: icon(ai.icon, 16),
        onclick: (e) => { e.stopPropagation(); this._toggleAi(ai); },
      });
      this.aiBtns[ai.key] = b;
      aiGroup.append(b);
    }

    this.playBtn = h('button', { class: 'tile-btn', title: 'Pause / resume', onclick: (e) => { e.stopPropagation(); this._playback('toggle_pause'); } });
    this.restartBtn = h('button', { class: 'tile-btn', title: 'Restart video', html: icon('restart', 16), onclick: (e) => { e.stopPropagation(); this._playback('restart'); } });
    this.cubeBtn = h('button', { class: 'tile-btn', title: 'Fall Guard 3D calibration', html: icon('cube', 16), onclick: (e) => { e.stopPropagation(); this.toggleCalibration(); } });
    this.focusBtn = h('button', { class: 'tile-btn', onclick: (e) => { e.stopPropagation(); this.ctx.onFocus(this.camId); } });
    this.moreBtn = h('button', { class: 'tile-btn', title: 'More', 'aria-haspopup': 'menu', html: icon('more', 16), onclick: (e) => { e.stopPropagation(); this._menu(); } });

    this.top = h('div', { class: 'tile-top' },
      h('div', { class: 'tile-title' }, this.dotEl, this.nameEl, this.tagEl, this.pausedEl),
      h('div', { class: 'tile-actions' }, aiGroup, h('span', { class: 'tile-sep' }),
        this.playBtn, this.restartBtn, this.cubeBtn, this.focusBtn, this.moreBtn));

    this.chips = {
      fall: h('span', { class: 'chip ai-chip', hidden: true }),
      vandal: h('span', { class: 'chip ai-chip', hidden: true }),
      smoke: h('span', { class: 'chip ai-chip', hidden: true }),
    };
    this.statsEl = h('span', { class: 'tile-stats mono' });
    this.bottom = h('div', { class: 'tile-bottom' },
      h('div', { class: 'tile-chips' }, this.chips.fall, this.chips.vandal, this.chips.smoke),
      this.statsEl);

    this.stateText = h('span', null, 'Connecting…');
    this.stateEl = h('div', { class: 'tile-state' }, h('span', { class: 'spinner' }), this.stateText);

    this.el = h('div', {
      class: 'tile',
      tabindex: '0',
      dataset: { cam: this.camId },
      ondblclick: (e) => {
        if (!e.target.closest('button, input, select, .cube-panel, .cube-layer')) this.ctx.onFocus(this.camId);
      },
      onkeydown: (e) => {
        if (e.key === 'Enter' && e.target === this.el) this.ctx.onFocus(this.camId);
      },
    }, this.canvas, this.stateEl, this.top, this.bottom);
  }

  /* ------------------------------------------------------------------ data */
  update(cam) {
    if (!cam) return;
    this._cam = cam;
    setText(this.nameEl, cam.name);
    const src = cam.source === 'rtsp' ? 'RTSP' : cam.source === 'file' ? 'File' : 'Test';
    setText(this.tagEl, src);
    for (const ai of AI) {
      const on = !!cam[ai.field];
      const b = this.aiBtns[ai.key];
      toggleClass(b, 'on', on);
      b.setAttribute('aria-pressed', String(on));
      b.title = `${ai.name}: ${on ? 'on' : 'off'} (click to turn ${on ? 'off' : 'on'})`;
    }
    const isFile = !!cam.is_video_file;
    setHidden(this.playBtn, !isFile);
    setHidden(this.restartBtn, !isFile);
    this.playBtn.innerHTML = icon(cam.paused ? 'play' : 'pause', 16);
    setHidden(this.pausedEl, !cam.paused);
    const calibrated = !!(cam.calibration && cam.calibration.enabled !== false);
    toggleClass(this.cubeBtn, 'on', calibrated);
    this.cubeBtn.title = calibrated ? 'Fall Guard 3D calibration (calibrated)' : 'Fall Guard 3D calibration';
    const focused = this.ctx.isFocused(this.camId);
    this.focusBtn.innerHTML = icon(focused ? 'minimize' : 'maximize', 16);
    this.focusBtn.title = focused ? 'Back to grid (Esc)' : 'Focus (double-click)';
  }

  /** 1 Hz from the server: connection state, camera fps, AI status. */
  updateStats(st) {
    if (!st) return;
    const live = st.st === 'LIVE';
    toggleClass(this.dotEl, 'live', live && !st.paused);
    toggleClass(this.dotEl, 'warn', st.st === 'RECONNECTING' || st.st === 'CONNECTING');
    this.serverState = st;
    const showState = !this.hasFrame || (!live && st.st !== 'STOPPED');
    setHidden(this.stateEl, !showState);
    if (showState) setText(this.stateText, STATE_LABEL[st.st] || 'Waiting for video…');
    toggleClass(this.stateEl, 'warn', st.st === 'RECONNECTING');

    const ai = st.ai || {};
    this._chip(this.chips.fall, ai.fall, () => 'Fall', 'fall');
    this._chip(this.chips.vandal, ai.vandal, (a) => `Vandalism ${num(a.p)}`, 'vandal', st.fps);
    this._chip(this.chips.smoke, ai.smoke, (a) => `Smoking ${num(a.c)}`, 'smoke', st.fps);
    for (const k of ['fall', 'vandal', 'smoke']) {
      const a = ai[k];
      toggleClass(this.aiBtns[k], 'loading', !!(a && a.on && (a.st === 'loading' || a.st === 'waiting')));
      toggleClass(this.aiBtns[k], 'error', !!(a && a.on && a.st === 'error'));
    }
    this._renderStats();
  }

  _chip(el, a, text, kind, fps) {
    const on = !!(a && a.on);
    setHidden(el, !on);
    if (!on) return;
    let cls = 'chip ai-chip';
    let label;
    if (a.st === 'loading') {
      label = `${text(a).split(' ')[0]} · loading`;
      cls += ' muted';
      el.title = '';
    } else if (a.st === 'waiting') {
      label = `${text(a).split(' ')[0]} · waiting for GPU`;
      cls += ' muted';
      el.title = a.err
        ? `The GPU server is offline and this PC cannot run the model: ${a.err}`
        : 'Waiting for the GPU server (offline, or still loading this model)';
    } else if (a.st === 'error') {
      label = `${text(a).split(' ')[0]} · error`;
      cls += ' danger';
      el.title = a.err || 'Model failed to load';
    } else {
      label = text(a);
      const score = kind === 'vandal' ? a.p : kind === 'smoke' ? a.c : null;
      if (a.flag || (score != null && a.thr && score >= a.thr)) cls += ' danger';
      else if (score != null && a.thr && score >= a.thr * 0.6) cls += ' warn';
      else cls += ' ok';
      const cov = coverage(a.chk, fps);
      if (a.be === 'gpu') {
        cls += ' gpu';
        if (cov) label += ` · ${cov.short}`;
        el.title = [a.ms ? `On the GPU server: ${a.ms} ms per check (model ${a.gms || 0} ms, the rest is network)` : 'On the GPU server',
          cov && cov.long].filter(Boolean).join('\n');
      } else {
        el.title = [a.ms ? `On this PC: ${a.ms} ms per check` : '', cov && cov.long].filter(Boolean).join('\n');
      }
    }
    if (el.className !== cls) el.className = cls;
    setText(el, label);
  }

  /** 1 Hz from the video worker: received fps, bitrate, latency, frame size. */
  updateClientStats(cs) {
    this.clientStats = cs;
    if (cs && cs.w && !this.hasFrame) {
      this.hasFrame = true;
      if (this.serverState) this.updateStats(this.serverState);
      else setHidden(this.stateEl, true);
    }
    this._renderStats();
  }

  _renderStats() {
    const prefs = this.ctx.prefs();
    setHidden(this.statsEl, !prefs.showStats);
    if (!prefs.showStats) return;
    const st = this.serverState;
    const cs = this.clientStats;
    const parts = [];
    // a video file waiting for the GPU server to check every frame plays slower: say why
    if (st && st.fps) parts.push(`${st.fps.toFixed(0)} fps${st.ai_wait ? ' (checking every frame)' : ''}`);
    if (cs && cs.srcW) {
      parts.push(cs.w && cs.w !== cs.srcW ? `${cs.srcW}×${cs.srcH} → ${cs.w}w` : `${cs.srcW}×${cs.srcH}`);
    } else if (st && st.res && st.res[0]) {
      parts.push(`${st.res[0]}×${st.res[1]}`);
    }
    if (st && st.var) parts.push(st.var === '1' ? 'sub' : 'main');
    if (cs && cs.kbps) parts.push(fmtBitrate(cs.kbps));
    if (cs && cs.lat != null) parts.push(`${Math.round(cs.lat)} ms`);
    setText(this.statsEl, parts.join(' · '));
  }

  onMeta() {
    this.hasFrame = true;
    if (this.serverState) this.updateStats(this.serverState);
    else setHidden(this.stateEl, true);
    this._sendWant();
    if (this.editor) this.editor.layout();
  }

  setFlags(flags) {
    this.flags = flags;
    this._applyAlertClass();
  }

  flashAlert(ms = 12000) {
    this.alertUntil = Date.now() + ms;
    this._applyAlertClass();
    clearTimeout(this._alertTimer);
    this._alertTimer = setTimeout(() => this._applyAlertClass(), ms + 50);
  }

  _applyAlertClass() {
    toggleClass(this.el, 'is-alert', !!this.flags || Date.now() < this.alertUntil);
  }

  /* ------------------------------------------------------------------ sizing */
  aspect() {
    const m = streams.meta.get(this.camId);
    if (m && m.srcW && m.srcH) return m.srcW / m.srcH;
    const st = this.serverState;
    if (st && st.res && st.res[0] && st.res[1]) return st.res[0] / st.res[1];
    return 16 / 9;
  }

  /** Displayed video rectangle in CSS pixels, relative to the tile. */
  videoRect() {
    const cw = this.canvas.clientWidth, ch = this.canvas.clientHeight;
    if (!cw || !ch) return null;
    const ar = this.aspect();
    return fitRect(cw, ch, ar * 1000, 1000, this.ctx.prefs().fit);
  }

  _onResize(entry) {
    let w, hgt, dpr;
    const dev = entry.devicePixelContentBoxSize && entry.devicePixelContentBoxSize[0];
    const css = entry.contentBoxSize && entry.contentBoxSize[0];
    if (dev && css && css.inlineSize > 0) {
      w = dev.inlineSize;
      hgt = dev.blockSize;
      dpr = dev.inlineSize / css.inlineSize;
    } else {
      dpr = window.devicePixelRatio || 1;
      w = Math.round(entry.contentRect.width * dpr);
      hgt = Math.round(entry.contentRect.height * dpr);
    }
    if (!w || !hgt) return;
    this.size = { w, h: hgt, dpr };
    this.handle.resize(w, hgt, dpr);
    this._sendWant();
    if (this.editor) this.editor.layout();
  }

  /** Ask the server for the width this tile actually displays (device pixels). */
  _want() {
    const { w, h: hgt } = this.size;
    if (!w || !hgt) return;
    const ar = this.aspect();
    const displayW = this.ctx.prefs().fit === 'cover' ? Math.max(w, hgt * ar) : Math.min(w, hgt * ar);
    this.handle.want(displayW);
  }

  refreshWant() {
    this._sendWant();
  }

  /* ------------------------------------------------------------------ actions */
  async _toggleAi(ai) {
    const cam = this.cam();
    const next = !cam[ai.field];
    patchCamera(this.camId, { [ai.field]: next });
    this.update(this.cam());
    try {
      await api.setAi(this.camId, ai.api, next);
      if (next && ai.key === 'smoke') {
        toast({ tone: 'info', title: 'Smoking detection on', body: 'The model loads in the background and scores one frame every 2 s (CPU heavy).', timeout: 5000 });
      }
    } catch (err) {
      patchCamera(this.camId, { [ai.field]: !next });
      this.update(this.cam());
      toast({ tone: 'danger', title: `Could not change ${ai.name.toLowerCase()}`, body: err.message });
    }
  }

  async _playback(action) {
    try {
      const res = await api.playback(this.camId, action);
      patchCamera(this.camId, { paused: !!res.paused });
      this.update(this.cam());
    } catch (err) {
      toast({ tone: 'danger', title: 'Playback control failed', body: err.message });
    }
  }

  _menu() {
    const cam = this.cam();
    openMenu(this.moreBtn, [
      { label: 'Edit camera', icon: 'edit', onClick: () => this.ctx.onEdit(this.camId) },
      { label: this.ctx.isFocused(this.camId) ? 'Back to grid' : 'Focus', icon: 'maximize', onClick: () => this.ctx.onFocus(this.camId) },
      { label: 'Calibrate Fall Guard', icon: 'cube', onClick: () => this.toggleCalibration(true) },
      { label: 'Open in classic view', icon: 'external', onClick: () => window.open('/classic', '_blank', 'noopener') },
      'sep',
      { label: 'Remove camera', icon: 'trash', danger: true, onClick: () => this._remove(cam) },
    ]);
  }

  async _remove(cam) {
    const ok = await confirmDialog({
      title: `Remove “${cam.name}”?`,
      body: 'The camera is removed from SightWatch, including its AI settings and calibration.',
      confirmLabel: 'Remove camera',
      danger: true,
    });
    if (!ok) return;
    try {
      await api.deleteCamera(this.camId);
      toast({ tone: 'info', title: 'Camera removed', body: cam.name });
    } catch (err) {
      toast({ tone: 'danger', title: 'Could not remove camera', body: err.message });
    }
  }

  toggleCalibration(forceOpen = false) {
    if (this.editor && !forceOpen) {
      this.closeCalibration();
      return;
    }
    if (!this.ctx.isFocused(this.camId)) this.ctx.onFocus(this.camId, { keep: true });
    if (!this.editor) {
      this.editor = new CubeEditor({
        el: this.el,
        camId: this.camId,
        cam: () => this.cam(),
        aspect: () => this.aspect(),
        videoRect: () => this.videoRect(),
        onClose: () => this.closeCalibration(),
      });
    }
    this.el.classList.add('calibrating');
    toggleClass(this.cubeBtn, 'active', true);
    this.editor.open();
  }

  closeCalibration() {
    if (!this.editor) return;
    this.editor.destroy();
    this.editor = null;
    this.el.classList.remove('calibrating');
    toggleClass(this.cubeBtn, 'active', false);
  }

  destroy() {
    this.ro.disconnect();
    this._sendWant.cancel();
    clearTimeout(this._alertTimer);
    this.closeCalibration();
    this.handle.detach();
    this.el.remove();
  }
}

const num = (v) => (typeof v === 'number' ? v.toFixed(2) : '–');
