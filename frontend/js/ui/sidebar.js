// Camera list (search, status, drag to reorder) + server / model status panel.
import { api } from '../api.js';
import { icon } from '../icons.js';
import { on, store } from '../store.js';
import { esc, h, setText, toggleClass } from '../util.js';
import { toast } from './toast.js';

export class Sidebar {
  /** deps: {onSelect(id), onFocus(id), onAdd(), visibleIds()} */
  constructor(root, deps) {
    this.root = root;
    this.deps = deps;
    this.query = '';
    this.items = new Map();
    root.innerHTML = `
      <div class="sb-section sb-head">
        <span class="sb-title">Cameras</span>
        <span class="sb-count" data-ref="count">0</span>
        <span class="spacer"></span>
        <button class="icon-btn sm" data-ref="add" title="Add camera (N)" aria-label="Add camera">${icon('plus', 16)}</button>
      </div>
      <label class="sb-search">${icon('search', 15)}<input type="search" placeholder="Search cameras" aria-label="Search cameras" data-ref="search"></label>
      <ul class="cam-list" data-ref="list" aria-label="Camera list"></ul>
      <div class="sb-foot" data-ref="foot"></div>`;
    this.list = root.querySelector('[data-ref="list"]');
    this.countEl = root.querySelector('[data-ref="count"]');
    this.foot = root.querySelector('[data-ref="foot"]');
    root.querySelector('[data-ref="add"]').addEventListener('click', () => deps.onAdd());
    root.querySelector('[data-ref="search"]').addEventListener('input', (e) => {
      this.query = e.target.value.trim().toLowerCase();
      this.renderList();
    });
    this._bindDnD();

    on('cameras', () => this.renderList());
    on('camera', () => this.renderList());
    on('stats', () => {
      this.updateStatus();
      this.renderSystemMetrics();
    });
    on('hello', () => this.renderSystem());
  }

  renderList() {
    const cams = store.cameras;
    setText(this.countEl, String(cams.length));
    const q = this.query;
    const shown = q ? cams.filter((c) => c.name.toLowerCase().includes(q) || c.id.toLowerCase().includes(q)) : cams;
    const keep = new Set();
    shown.forEach((cam, i) => {
      keep.add(cam.id);
      let li = this.items.get(cam.id);
      if (!li) {
        li = this._item(cam);
        this.items.set(cam.id, li);
      }
      this._fillItem(li, cam);
      if (this.list.children[i] !== li) this.list.insertBefore(li, this.list.children[i] || null);
    });
    for (const [id, li] of this.items) {
      if (!keep.has(id)) {
        li.remove();
        if (!store.byId.has(id)) this.items.delete(id);
      }
    }
    if (!shown.length) {
      if (!this.emptyEl) this.emptyEl = h('li', { class: 'cam-list-empty' });
      this.emptyEl.textContent = cams.length ? 'No camera matches your search.' : 'No cameras configured.';
      this.list.append(this.emptyEl);
    } else if (this.emptyEl) {
      this.emptyEl.remove();
    }
    this.markVisible();
    this.updateStatus();
  }

  _item(cam) {
    const li = h('li', { class: 'cam-item', draggable: 'true', tabindex: '0', dataset: { id: cam.id } });
    li.innerHTML = `
      <span class="ci-dot"></span>
      <span class="ci-text"><span class="ci-name"></span><span class="ci-sub mono"></span></span>
      <span class="ci-ai">
        <span class="ci-ai-ic" data-ai="fall" title="Fall detection">${icon('person', 13)}</span>
        <span class="ci-ai-ic" data-ai="vandal" title="Vandalism detection">${icon('shield', 13)}</span>
        <span class="ci-ai-ic" data-ai="smoke" title="Smoking detection">${icon('smoke', 13)}</span>
      </span>`;
    li.addEventListener('click', () => this.deps.onSelect(cam.id));
    li.addEventListener('dblclick', () => this.deps.onFocus(cam.id));
    li.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') this.deps.onFocus(cam.id);
    });
    return li;
  }

  _fillItem(li, cam) {
    setText(li.querySelector('.ci-name'), cam.name);
    li.title = cam.name;
    toggleClass(li.querySelector('[data-ai="fall"]'), 'on', cam.fall_guard_enabled);
    toggleClass(li.querySelector('[data-ai="vandal"]'), 'on', cam.vandalism_enabled);
    toggleClass(li.querySelector('[data-ai="smoke"]'), 'on', cam.smoking_enabled);
  }

  updateStatus() {
    for (const [id, li] of this.items) {
      const st = store.stats[id];
      const cam = store.byId.get(id);
      if (!st || !cam) continue;
      const dot = li.querySelector('.ci-dot');
      const live = st.st === 'LIVE';
      toggleClass(dot, 'live', live && !st.paused);
      toggleClass(dot, 'warn', st.st === 'RECONNECTING' || st.st === 'CONNECTING');
      toggleClass(dot, 'idle', st.st === 'STOPPED');
      const src = cam.source === 'rtsp' ? 'RTSP' : cam.source === 'file' ? 'File' : 'Test';
      const parts = [src];
      if (st.res && st.res[0]) parts.push(`${st.res[0]}×${st.res[1]}`);
      if (live) parts.push(st.paused ? 'paused' : `${Math.round(st.fps)} fps`);
      else parts.push(st.st === 'STOPPED' ? 'idle' : st.st.toLowerCase());
      setText(li.querySelector('.ci-sub'), parts.join(' · '));
      const flagged = st.ai && ((st.ai.vandal && st.ai.vandal.flag) || (st.ai.smoke && st.ai.smoke.flag));
      toggleClass(li, 'alerting', !!flagged);
    }
  }

  markVisible() {
    const vis = this.deps.visibleIds();
    for (const [id, li] of this.items) toggleClass(li, 'on-screen', vis.has(id));
  }

  /* ------------------------------------------------------------------ drag to reorder */
  _bindDnD() {
    let dragId = null;
    this.list.addEventListener('dragstart', (e) => {
      const li = e.target.closest('.cam-item');
      if (!li || this.query) {
        e.preventDefault();
        return;
      }
      dragId = li.dataset.id;
      li.classList.add('dragging');
      e.dataTransfer.effectAllowed = 'move';
      e.dataTransfer.setData('text/plain', dragId);
    });
    this.list.addEventListener('dragend', () => {
      dragId = null;
      this.list.querySelectorAll('.dragging, .drop-before, .drop-after').forEach((el) => el.classList.remove('dragging', 'drop-before', 'drop-after'));
    });
    this.list.addEventListener('dragover', (e) => {
      if (!dragId) return;
      const li = e.target.closest('.cam-item');
      if (!li || li.dataset.id === dragId) return;
      e.preventDefault();
      const r = li.getBoundingClientRect();
      const after = e.clientY > r.top + r.height / 2;
      this.list.querySelectorAll('.drop-before, .drop-after').forEach((el) => el.classList.remove('drop-before', 'drop-after'));
      li.classList.add(after ? 'drop-after' : 'drop-before');
    });
    this.list.addEventListener('drop', async (e) => {
      const li = e.target.closest('.cam-item');
      if (!dragId || !li || li.dataset.id === dragId) return;
      e.preventDefault();
      const after = li.classList.contains('drop-after');
      const ids = store.cameras.map((c) => c.id).filter((id) => id !== dragId);
      let idx = ids.indexOf(li.dataset.id);
      if (after) idx += 1;
      ids.splice(idx, 0, dragId);
      try {
        await api.reorder(ids);
      } catch (err) {
        toast({ tone: 'danger', title: 'Could not reorder cameras', body: err.message });
      }
    });
  }

  /* ------------------------------------------------------------------ system panel */
  renderSystem() {
    const sys = store.system;
    if (!sys) return;
    const m = sys.models || {};
    const row = (name, value, title = '') => `<div class="sys-row" title="${esc(title)}"><span>${esc(name)}</span><span class="mono">${esc(value)}</span></div>`;
    this.foot.innerHTML = `
      <div class="sys-block">
        <div class="sys-title">${icon('cpu', 13)} Server</div>
        <div class="sys-meter"><span>CPU</span><div class="meter"><div class="meter-fill" data-ref="cpuBar"></div></div><span class="mono" data-ref="cpuVal">–</span></div>
        ${row('Memory', '–', 'SightWatch process resident memory').replace('<span class="mono">–</span>', '<span class="mono" data-ref="mem">–</span>')}
        ${row('AI threads', `${sys.ai_threads} of ${sys.cpu_count} cores`, 'SW_AI_THREADS limits the cores used by the AI models')}
      </div>
      <div class="sys-block">
        <div class="sys-title">${icon('layers', 13)} Models</div>
        ${m.fall ? row('Fall', `${m.fall.engine}`, m.fall.name) : ''}
        ${m.vandalism ? row('Vandalism', m.vandalism.available ? `thr ${m.vandalism.threshold}` : 'missing', m.vandalism.name || '') : ''}
        ${m.smoking ? row('Smoking', `${m.smoking.detect} / ${m.smoking.filter}`, `${m.smoking.name}: detect / alert-filter thresholds`) : ''}
      </div>
      <div class="sys-version mono">SightWatch ${esc(sys.version || '')}</div>`;
    this.renderSystemMetrics();
  }

  renderSystemMetrics() {
    const s = store.sys;
    if (!s) return;
    const bar = this.foot.querySelector('[data-ref="cpuBar"]');
    if (bar && typeof s.cpu === 'number') {
      bar.style.width = `${Math.min(100, s.cpu)}%`;
      toggleClass(bar, 'hot', s.cpu > 85);
      setText(this.foot.querySelector('[data-ref="cpuVal"]'), `${Math.round(s.cpu)}%`);
    }
    if (s.rss_mb) setText(this.foot.querySelector('[data-ref="mem"]'), `${s.rss_mb} MB`);
  }
}
