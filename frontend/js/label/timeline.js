// Timeline under the picture: ruler, labelled clips (in lanes when they overlap), annotated-frame
// ticks, the pending start/end range and the playhead. Click or drag to seek; click a clip to
// select it; drag the ends of the selected clip to trim it. Ctrl + wheel zooms.

import { h } from '../util.js';

export function fmtT(t, frac = 2) {
  if (!isFinite(t)) t = 0;
  const m = Math.floor(t / 60);
  const s = t - m * 60;
  const hh = Math.floor(m / 60);
  const ss = s.toFixed(frac).padStart(frac ? 3 + frac : 2, '0');
  return hh ? `${hh}:${String(m % 60).padStart(2, '0')}:${ss}` : `${m}:${ss}`;
}

const TICK_STEPS = [0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600];

export class Timeline {
  constructor(root, hooks) {
    this.root = root;
    this.hooks = hooks;
    this.zoom = 1;
    this.dur = 0;
    this.inner = h('div', { class: 'tl-inner' });
    this.ruler = h('div', { class: 'tl-ruler' });
    this.lanes = h('div', { class: 'tl-lanes' });
    this.keys = h('div', { class: 'tl-keys' });
    this.range = h('div', { class: 'tl-range', hidden: true });
    this.head = h('div', { class: 'tl-head' });
    this.inner.append(this.ruler, this.lanes, this.keys, this.range, this.head);
    root.append(this.inner);
    this.data = { segs: [], keys: [], colors: {}, names: {}, sel: null, inT: null, outT: null };
    this.drag = null;

    this.inner.addEventListener('pointerdown', (e) => this._down(e));
    this.inner.addEventListener('pointermove', (e) => this._move(e));
    this.inner.addEventListener('pointerup', (e) => this._up(e));
    this.inner.addEventListener('pointercancel', (e) => this._up(e));
    root.addEventListener('wheel', (e) => {
      if (!e.ctrlKey && !e.metaKey) return;
      e.preventDefault();
      this.setZoom(this.zoom * (e.deltaY < 0 ? 1.25 : 0.8), e.clientX);
    }, { passive: false });
    new ResizeObserver(() => this._ruler()).observe(root);
  }

  setDuration(dur) {
    this.dur = Math.max(dur, 0.001);
    this.setZoom(1);
  }

  setZoom(z, anchorX) {
    const old = this.zoom;
    this.zoom = Math.min(200, Math.max(1, z));
    const r = this.root.getBoundingClientRect();
    const ax = anchorX == null ? null : anchorX - r.left;
    const frac = ax == null ? null : (this.root.scrollLeft + ax) / (r.width * old);
    this.inner.style.width = `${this.zoom * 100}%`;
    if (frac != null) this.root.scrollLeft = frac * r.width * this.zoom - ax;
    this._ruler();
    this.hooks.onZoom?.(this.zoom);
  }

  pct(t) { return `${(100 * t) / this.dur}%`; }

  _t(e) {
    const r = this.inner.getBoundingClientRect();
    return Math.min(this.dur, Math.max(0, ((e.clientX - r.left) / r.width) * this.dur));
  }

  _ruler() {
    const width = this.root.clientWidth * this.zoom;
    if (!width || !this.dur) return;
    const step = TICK_STEPS.find((s) => (s / this.dur) * width >= 70) || 3600;
    const frag = [];
    for (let t = 0; t <= this.dur + 1e-9; t += step) {
      frag.push(h('div', { class: 'tl-tick', style: { left: this.pct(t) } }, h('span', null, fmtT(t, step < 1 ? 1 : 0))));
    }
    this.ruler.replaceChildren(...frag);
  }

  /** data: {segs, keys: [{f, empty}], fps, colors, names, sel, inT, outT} */
  render(data) {
    this.data = data;
    const segs = [...data.segs].sort((a, b) => a.start - b.start || a.end - b.end);
    const laneEnd = [];
    const els = [];
    for (const s of segs) {
      let lane = laneEnd.findIndex((e) => e <= s.start + 1e-6);
      if (lane < 0) { lane = laneEnd.length; laneEnd.push(0); }
      laneEnd[lane] = s.end;
      const col = data.colors[s.cls] || '#64748b';
      const el = h('div', {
        class: `tl-seg${s.id === data.sel ? ' sel' : ''}`,
        title: `${data.names[s.cls] || '?'}: ${fmtT(s.start)} – ${fmtT(s.end)}`,
        dataset: { id: s.id },
        style: { left: this.pct(s.start), width: this.pct(s.end - s.start), top: `${3 + lane * 17}px`, background: col },
      }, data.names[s.cls] || '');
      if (s.id === data.sel) el.append(h('div', { class: 'tl-handle l', dataset: { h: 'l' } }), h('div', { class: 'tl-handle r', dataset: { h: 'r' } }));
      els.push(el);
    }
    this.lanes.style.height = `${Math.max(1, laneEnd.length) * 17 + 6}px`;
    this.lanes.replaceChildren(...els);
    const fps = data.fps || 25;
    this.keys.replaceChildren(...data.keys.map((k) => h('div', {
      class: `tl-key${k.empty ? ' empty' : ''}`, style: { left: this.pct((k.f + 0.5) / fps) },
    })));
    const { inT, outT } = data;
    if (inT != null || outT != null) {
      const a = inT ?? 0;
      const b = outT ?? a;
      this.range.hidden = false;
      this.range.classList.toggle('open-end', outT == null);
      Object.assign(this.range.style, { left: this.pct(Math.min(a, b)), width: this.pct(Math.abs(b - a)) });
    } else {
      this.range.hidden = true;
    }
  }

  setTime(t, follow = false) {
    this.head.style.left = this.pct(t);
    if (follow && this.zoom > 1) {
      const x = (t / this.dur) * this.inner.clientWidth;
      const vw = this.root.clientWidth;
      if (x < this.root.scrollLeft + 20 || x > this.root.scrollLeft + vw - 40) this.root.scrollLeft = x - vw * 0.2;
    }
  }

  _down(e) {
    if (e.button !== 0) return;
    const handle = e.target.closest('.tl-handle');
    const segEl = e.target.closest('.tl-seg');
    const t = this._t(e);
    if (handle) {
      const seg = this.data.segs.find((s) => s.id === segEl.dataset.id);
      this.drag = { mode: 'trim', side: handle.dataset.h, seg: { ...seg } };
    } else if (segEl) {
      this.hooks.onSelectSeg(segEl.dataset.id);
      return;
    } else {
      this.drag = { mode: 'seek' };
      this.hooks.onSeek(t, false);
    }
    this.inner.setPointerCapture(e.pointerId);
  }

  _move(e) {
    const d = this.drag;
    if (!d) return;
    const t = this._t(e);
    if (d.mode === 'seek') {
      this.hooks.onSeek(t, false);
    } else {
      if (d.side === 'l') d.seg.start = Math.min(t, d.seg.end - 0.1);
      else d.seg.end = Math.max(t, d.seg.start + 0.1);
      d.moved = true;
      this.hooks.onTrim(d.seg, false);
    }
  }

  _up(e) {
    const d = this.drag;
    if (!d) return;
    this.drag = null;
    try { this.inner.releasePointerCapture(e.pointerId); } catch { /* released */ }
    if (d.mode === 'seek') this.hooks.onSeek(this._t(e), true);
    else if (d.moved) this.hooks.onTrim(d.seg, true);
  }
}
