// Interactive 3D reference-cube editor for Fall Guard calibration, drawn over a tile's video.
import { api } from '../api.js';
import { icon } from '../icons.js';
import { h, esc } from '../util.js';
import { toast } from './toast.js';
import {
  applyRigidProjection, cloneCalibration, dragRigidCorner, freshCalibration, scaleCube, solveRigidCube,
} from './cube-math.js';

const HANDLE_NAMES = ['F0', 'F1', 'F2', 'F3', 'T0', 'T1', 'T2', 'T3'];

export class CubeEditor {
  /** tile: {el, camId, cam(), aspect(), videoRect(), onClose()} */
  constructor(tile) {
    this.tile = tile;
    this.cal = null;
    this.mode = 'summary'; // 'summary' (saved calibration) | 'edit'
    this.drag = null;

    this.layer = h('div', { class: 'cube-layer', hidden: true });
    this.svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    this.svg.setAttribute('class', 'cube-svg');
    this.svg.setAttribute('preserveAspectRatio', 'none');
    this.layer.append(this.svg);
    this.panel = h('div', { class: 'cube-panel', hidden: true });
    tile.el.append(this.layer, this.panel);
    this._bindPointer();
  }

  get ar() {
    return this.tile.aspect() || 16 / 9;
  }

  open() {
    const saved = this.tile.cam().calibration;
    if (saved && saved.enabled !== false) {
      this.mode = 'summary';
      this.cal = cloneCalibration(saved, true);
      if (this.cal.mode === 'rigid') applyRigidProjection(this.cal, this.ar);
    } else {
      this.mode = 'edit';
      this.cal = freshCalibration(this.ar);
    }
    this.panel.hidden = false;
    this.layout();
    this.render();
  }

  close() {
    this.layer.hidden = true;
    this.panel.hidden = true;
    this.drag = null;
  }

  destroy() {
    this.layer.remove();
    this.panel.remove();
  }

  /** Keep the SVG layer exactly over the displayed video. */
  layout() {
    const r = this.tile.videoRect();
    if (!r) return;
    Object.assign(this.layer.style, { left: `${r.x}px`, top: `${r.y}px`, width: `${r.w}px`, height: `${r.h}px` });
    this.svg.setAttribute('viewBox', `0 0 ${Math.round(1000 * this.ar)} 1000`);
  }

  render() {
    this.layer.hidden = this.mode !== 'edit';
    this._renderPanel();
    if (this.mode === 'edit') this._renderSvg();
  }

  /* ------------------------------------------------------------------ panel */
  _renderPanel() {
    const cal = this.cal;
    const p = this.panel;
    if (this.mode === 'summary') {
      p.innerHTML = `
        <div class="cube-row">
          <span class="cube-title">${icon('cube', 15)} 3D reference active</span>
          <span class="muted">X ${cal.size_x} m · Y ${cal.size_y} m · Z ${cal.size_z} m</span>
          <span class="spacer"></span>
          <button class="btn sm" data-act="adjust">Adjust</button>
          <button class="btn sm" data-act="reset">Start over</button>
          <button class="btn sm danger-ghost" data-act="remove">Remove</button>
          <button class="btn sm ghost" data-act="close">Close</button>
        </div>`;
      p.onclick = (e) => this._onAction(e);
      return;
    }
    const r = cal.rigid;
    p.innerHTML = `
      <div class="cube-row">
        <span class="cube-title">${icon('cube', 15)} Fall Guard calibration</span>
        <span class="muted cube-hint">Drag corners to match a known floor area · right-drag tilts · wheel scales</span>
        <span class="spacer"></span>
        <span class="cube-status" data-ref="status">${esc(cal.status_text || 'Draft')}</span>
      </div>
      <div class="cube-row">
        <span class="cube-group">Size
          <button class="icon-btn xs" data-act="shrink" title="Smaller">−</button>
          <button class="icon-btn xs" data-act="grow" title="Larger">+</button>
        </span>
        <label class="cube-num">X <input type="number" step="0.1" min="0.1" max="15" value="${cal.size_x}" data-axis="x"> m</label>
        <label class="cube-num">Y <input type="number" step="0.1" min="0.1" max="15" value="${cal.size_y}" data-axis="y"> m</label>
        <label class="cube-num">Z <input type="number" step="0.1" min="0.1" max="15" value="${cal.size_z}" data-axis="z"> m</label>
        <label class="check"><input type="checkbox" data-ref="lock" ${r.aspect_lock ? 'checked' : ''}> Lock ratio</label>
        <select class="select sm" data-ref="mode" title="Geometry">
          <option value="rigid" ${cal.mode === 'rigid' ? 'selected' : ''}>Rigid cube</option>
          <option value="free_8" ${cal.mode === 'free_8' ? 'selected' : ''}>Free 8 points</option>
        </select>
      </div>
      <div class="cube-row sliders">
        ${slider('pitch', 'Pitch', 5, 76, r.pitch)}
        ${slider('roll', 'Roll', -45, 45, r.roll)}
        ${slider('yaw', 'Yaw', -180, 180, r.yaw)}
        ${slider('fov', 'FOV', 45, 120, r.fov)}
      </div>
      <div class="cube-row">
        <label class="check"><input type="checkbox" data-ref="hud" ${cal.show_overlay ? 'checked' : ''}> Show cube on live video</label>
        <span class="spacer"></span>
        <button class="btn sm ghost" data-act="close">Cancel</button>
        <button class="btn sm" data-act="reset">Reset</button>
        ${this.tile.cam().calibration ? '<button class="btn sm danger-ghost" data-act="remove">Remove</button>' : ''}
        <button class="btn sm primary" data-act="save">Save calibration</button>
      </div>`;
    p.onclick = (e) => this._onAction(e);

    p.querySelectorAll('input[type="range"]').forEach((el) => {
      el.addEventListener('input', () => {
        cal.rigid[el.dataset.key] = parseFloat(el.value);
        el.nextElementSibling.textContent = `${Math.round(el.value)}°`;
        if (cal.mode !== 'rigid') {
          cal.mode = 'rigid';
          p.querySelector('[data-ref="mode"]').value = 'rigid';
        }
        applyRigidProjection(cal, this.ar);
        this._dirty();
      });
    });
    p.querySelectorAll('input[type="number"]').forEach((inp) => {
      const onDim = () => {
        const val = parseFloat(inp.value);
        if (!isFinite(val) || val < 0.1) return;
        const v = Math.min(15, val);
        const axis = inp.dataset.axis;
        const old = cal[`size_${axis}`] || 2;
        if (cal.rigid.aspect_lock) {
          const k = v / Math.max(0.05, old);
          for (const a of ['x', 'y', 'z']) {
            cal[`size_${a}`] = a === axis ? v : Number(Math.max(0.1, Math.min(20, cal[`size_${a}`] * k)).toFixed(2));
            const other = p.querySelector(`input[data-axis="${a}"]`);
            if (a !== axis && other) other.value = cal[`size_${a}`];
          }
        } else {
          cal[`size_${axis}`] = v;
        }
        if (cal.mode === 'rigid') applyRigidProjection(cal, this.ar);
        this._dirty();
      };
      inp.addEventListener('input', onDim);
      inp.addEventListener('change', onDim);
    });
    p.querySelector('[data-ref="lock"]').addEventListener('change', (e) => { cal.rigid.aspect_lock = e.target.checked; });
    p.querySelector('[data-ref="hud"]').addEventListener('change', (e) => { cal.show_overlay = e.target.checked; });
    p.querySelector('[data-ref="mode"]').addEventListener('change', (e) => {
      cal.mode = e.target.value;
      if (cal.mode === 'rigid') applyRigidProjection(cal, this.ar);
      this._dirty();
    });
  }

  _dirty() {
    this.cal.status_text = 'Unsaved changes';
    const st = this.panel.querySelector('[data-ref="status"]');
    if (st) st.textContent = this.cal.status_text;
    this._renderSvg();
  }

  _syncPanelValues() {
    const p = this.panel;
    const r = this.cal.rigid;
    for (const key of ['pitch', 'roll', 'yaw', 'fov']) {
      const el = p.querySelector(`input[data-key="${key}"]`);
      if (el) {
        el.value = r[key];
        el.nextElementSibling.textContent = `${Math.round(r[key])}°`;
      }
    }
    const z = p.querySelector('input[data-axis="z"]');
    if (z) z.value = this.cal.size_z;
  }

  async _onAction(e) {
    const btn = e.target.closest('[data-act]');
    if (!btn) return;
    const act = btn.dataset.act;
    if (act === 'close') {
      this.tile.onClose();
    } else if (act === 'adjust') {
      this.mode = 'edit';
      this.cal.status_text = 'Saved';
      this.render();
    } else if (act === 'reset') {
      this.mode = 'edit';
      this.cal = freshCalibration(this.ar);
      this.render();
    } else if (act === 'shrink' || act === 'grow') {
      scaleCube(this.cal, act === 'grow' ? 1.15 : 0.87, this.ar);
      this._dirty();
    } else if (act === 'save') {
      await this._save(btn);
    } else if (act === 'remove') {
      await this._remove(btn);
    }
  }

  async _save(btn) {
    const cal = this.cal;
    btn.disabled = true;
    try {
      const res = await api.saveCalibration(this.tile.camId, {
        enabled: true,
        corners_norm: cal.corners_norm,
        size_x: cal.size_x,
        size_y: cal.size_y,
        size_z: cal.size_z,
        mode: cal.mode,
        show_overlay: !!cal.show_overlay,
        rigid: cal.rigid,
      });
      toast({
        tone: 'success',
        title: 'Calibration saved',
        body: `Fit error ${res.reproj_err_px}px · camera height ≈ ${res.cam_height_m} m`,
      });
      this.tile.onClose();
    } catch (err) {
      toast({ tone: 'danger', title: 'Could not save calibration', body: err.message });
      btn.disabled = false;
    }
  }

  async _remove(btn) {
    btn.disabled = true;
    try {
      await api.clearCalibration(this.tile.camId);
      toast({ tone: 'info', title: 'Calibration removed' });
      this.tile.onClose();
    } catch (err) {
      toast({ tone: 'danger', title: 'Could not remove calibration', body: err.message });
      btn.disabled = false;
    }
  }

  /* ------------------------------------------------------------------ svg */
  _renderSvg() {
    const cal = this.cal;
    const ar = this.ar;
    const W = Math.round(1000 * ar), H = 1000;
    const sol = cal.mode === 'rigid' ? solveRigidCube(cal, ar) : null;
    if (sol) cal.corners_norm = sol.corners;
    const pts = cal.corners_norm.map((q) => [q[0] * W, q[1] * H]);
    const floor = pts.slice(0, 4), top = pts.slice(4);
    const centroid = (a) => [a.reduce((s, q) => s + q[0], 0) / a.length, a.reduce((s, q) => s + q[1], 0) / a.length];
    const [cx, cy] = centroid(floor);
    const [tx, ty] = centroid(top);
    const P = (q) => `${q[0].toFixed(1)},${q[1].toFixed(1)}`;
    let s = `<polygon points="${floor.map(P).join(' ')}" fill="rgba(34,211,238,0.12)" stroke="#22d3ee" stroke-width="3" pointer-events="none"/>`;
    if (sol) {
      for (const [a, b] of sol.grid) {
        s += `<line x1="${a[0] * W}" y1="${a[1] * H}" x2="${b[0] * W}" y2="${b[1] * H}" stroke="rgba(34,211,238,0.4)" stroke-width="2" stroke-dasharray="7 5" pointer-events="none"/>`;
      }
    }
    s += `<polygon points="${top.map(P).join(' ')}" fill="rgba(167,139,250,0.06)" stroke="#a78bfa" stroke-width="2.5" pointer-events="none"/>`;
    for (let i = 0; i < 4; i++) {
      s += `<line x1="${floor[i][0]}" y1="${floor[i][1]}" x2="${top[i][0]}" y2="${top[i][1]}" stroke="#60a5fa" stroke-width="2.5" pointer-events="none"/>`;
    }
    if (sol && sol.axes.origin) {
      const o = sol.axes.origin;
      for (const [k, c] of [['x', '#ef4444'], ['y', '#22c55e'], ['z', '#3b82f6']]) {
        const q = sol.axes[k];
        if (!q) continue;
        s += `<line x1="${o[0] * W}" y1="${o[1] * H}" x2="${q[0] * W}" y2="${q[1] * H}" stroke="${c}" stroke-width="5" pointer-events="none"/>`;
        s += `<text x="${q[0] * W + 8}" y="${q[1] * H + 6}" class="cube-label" fill="${c}">${k.toUpperCase()}</text>`;
      }
    }
    if (sol && sol.person) {
      const [pb, pt] = sol.person;
      s += `<line x1="${pb[0] * W}" y1="${pb[1] * H}" x2="${pt[0] * W}" y2="${pt[1] * H}" stroke="#facc15" stroke-width="3.5" stroke-dasharray="7 5" pointer-events="none"/>`;
      s += `<circle cx="${pt[0] * W}" cy="${pt[1] * H}" r="8" fill="#facc15" pointer-events="none"/>`;
      s += `<text x="${pt[0] * W + 12}" y="${pt[1] * H + 7}" class="cube-label" fill="#fde047">1.7 m</text>`;
    }
    // handles: move (centre), tilt (top centre), 8 corners
    s += `<circle class="cube-hit" data-h="center" cx="${cx}" cy="${cy}" r="28" fill="transparent"/>`;
    s += `<circle class="cube-handle center" data-h="center" cx="${cx}" cy="${cy}" r="14"/>`;
    s += `<text x="${cx + 18}" y="${cy + 6}" class="cube-label" fill="#fff" pointer-events="none">Move</text>`;
    s += `<circle class="cube-hit" data-h="tilt" cx="${tx}" cy="${ty}" r="26" fill="transparent"/>`;
    s += `<circle class="cube-handle tilt" data-h="tilt" cx="${tx}" cy="${ty}" r="12"/>`;
    s += `<text x="${tx + 16}" y="${ty + 6}" class="cube-label" fill="#fdba74" pointer-events="none">Tilt</text>`;
    pts.forEach((q, i) => {
      s += `<circle class="cube-hit" data-h="${i}" cx="${q[0]}" cy="${q[1]}" r="28" fill="transparent"/>`;
      s += `<circle class="cube-handle ${i < 4 ? 'floor' : 'top'}" data-h="${i}" cx="${q[0]}" cy="${q[1]}" r="11"/>`;
      s += `<text x="${q[0] + 15}" y="${q[1] - 9}" class="cube-label" fill="#f8fafc" pointer-events="none">${HANDLE_NAMES[i]}</text>`;
    });
    this.svg.innerHTML = s;
  }

  _bindPointer() {
    const layer = this.layer;
    const toNorm = (ev) => {
      const rect = layer.getBoundingClientRect();
      return [
        Math.max(0.005, Math.min(0.995, (ev.clientX - rect.left) / Math.max(1, rect.width))),
        Math.max(0.005, Math.min(0.995, (ev.clientY - rect.top) / Math.max(1, rect.height))),
      ];
    };
    layer.addEventListener('contextmenu', (ev) => {
      if (ev.target.closest('[data-h]')) ev.preventDefault();
    });
    layer.addEventListener('pointerdown', (ev) => {
      const handle = ev.target.closest('[data-h]');
      if (!handle || !this.cal) return;
      ev.preventDefault();
      ev.stopPropagation();
      this.drag = {
        id: handle.getAttribute('data-h'),
        button: ev.button,
        start: toNorm(ev),
        corners: this.cal.corners_norm.map((c) => [c[0], c[1]]),
        rigid: { ...this.cal.rigid },
        sizeZ: this.cal.size_z,
      };
      layer.setPointerCapture(ev.pointerId);
    });
    layer.addEventListener('pointermove', (ev) => {
      const d = this.drag;
      if (!d) return;
      const cal = this.cal;
      const [nx, ny] = toNorm(ev);
      const ar = this.ar;
      if (cal.mode === 'rigid') {
        if (d.id === 'tilt' || d.button === 2) {
          const dx = nx - d.start[0], dy = ny - d.start[1];
          cal.rigid.pitch = Math.round(Math.max(5, Math.min(76, d.rigid.pitch + dy * 110)));
          if (d.id === 'tilt') {
            cal.rigid.roll = Math.round(Math.max(-45, Math.min(45, d.rigid.roll + dx * 90)));
          } else {
            const yaw = (((d.rigid.yaw + dx * 220 + 180) % 360) + 360) % 360 - 180;
            cal.rigid.yaw = Number(yaw.toFixed(1));
          }
          applyRigidProjection(cal, ar);
        } else if (d.id === 'center') {
          cal.rigid.anchorU = Math.max(0.05, Math.min(0.95, d.rigid.anchorU + (nx - d.start[0])));
          cal.rigid.anchorV = Math.max(0.15, Math.min(0.95, d.rigid.anchorV + (ny - d.start[1])));
          applyRigidProjection(cal, ar);
        } else {
          dragRigidCorner(cal, parseInt(d.id, 10), nx, ny, ar, d.rigid, d.sizeZ);
        }
        this._syncPanelValues();
      } else if (d.id === 'center') {
        const dx = nx - d.start[0], dy = ny - d.start[1];
        cal.corners_norm = d.corners.map((c) => [
          Math.max(0.005, Math.min(0.995, c[0] + dx)),
          Math.max(0.005, Math.min(0.995, c[1] + dy)),
        ]);
      } else if (d.id !== 'tilt') {
        cal.corners_norm[parseInt(d.id, 10)] = [nx, ny];
      }
      this._dirty();
    });
    layer.addEventListener('wheel', (ev) => {
      if (!ev.target.closest('[data-h]') || !this.cal) return;
      ev.preventDefault();
      scaleCube(this.cal, ev.deltaY > 0 ? 0.9 : 1.11, this.ar);
      this._dirty();
    }, { passive: false });
    const end = (ev) => {
      if (this.drag) {
        try { layer.releasePointerCapture(ev.pointerId); } catch { /* already released */ }
      }
      this.drag = null;
    };
    layer.addEventListener('pointerup', end);
    layer.addEventListener('pointercancel', end);
  }
}

function slider(key, label, min, max, value) {
  return `<label class="cube-slider">${label}
    <input type="range" min="${min}" max="${max}" step="1" value="${value}" data-key="${key}">
    <span class="mono">${Math.round(value)}°</span></label>`;
}
