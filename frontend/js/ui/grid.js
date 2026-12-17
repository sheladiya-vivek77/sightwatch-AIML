// Video wall: layouts, paging, focus mode. Tiles are reused across renders (their canvases stay
// connected to the video worker); tiles that leave the screen are destroyed and unsubscribed.
import { icon } from '../icons.js';
import { on, store } from '../store.js';
import { clamp, h, prefs, setHidden } from '../util.js';
import { streams } from '../video/stream-client.js';
import { Tile } from './tile.js';

export const LAYOUTS = [
  { id: '1', n: 1, label: 'Single view', icon: 'l1', key: '1' },
  { id: '4', n: 4, label: '2 × 2', icon: 'l4', key: '2' },
  { id: '6', n: 6, label: '1 + 5', icon: 'l6', key: '3' },
  { id: '9', n: 9, label: '3 × 3', icon: 'l9', key: '4' },
  { id: '16', n: 16, label: '4 × 4', icon: 'l16', key: '5' },
];

function layoutFromGridN(n) {
  return { 1: '1', 2: '4', 3: '9', 4: '16' }[n] || '4';
}

export class Grid extends EventTarget {
  /** deps: {onAdd(), onEdit(id), prefs()} */
  constructor(root, emptyEl, deps) {
    super();
    this.root = root;
    this.emptyEl = emptyEl;
    this.deps = deps;
    this.layout = prefs.get('layout', null);
    this.page = 0;
    this.focusId = null;
    this.ready = false;
    this.tiles = new Map();
    this.placeholders = [];
    this.tileCtx = {
      onFocus: (id, o) => this.focus(id, o),
      isFocused: (id) => this.focusId === id,
      onEdit: (id) => this.deps.onEdit(id),
      prefs: () => this.deps.prefs(),
    };

    on('cameras', () => {
      if (!this.layout) this.layout = layoutFromGridN(store.settings.grid_n);
      this.ready = true;
      this.render();
    });
    on('camera', (cam) => this.tiles.get(cam.id)?.update(cam));
    on('stats', (stats) => {
      for (const [id, t] of this.tiles) t.updateStats(stats[id]);
    });
    streams.addEventListener('stats', (e) => {
      for (const [id, t] of this.tiles) t.updateClientStats(e.detail[id]);
    });
    streams.addEventListener('meta', (e) => this.tiles.get(e.detail.cam)?.onMeta());
    streams.addEventListener('flags', (e) => this.tiles.get(e.detail.cam)?.setFlags(e.detail.flags));
    this._renderEmpty();
  }

  get layoutDef() {
    return LAYOUTS.find((l) => l.id === this.layout) || LAYOUTS[1];
  }

  get perPage() {
    return this.focusId ? 1 : this.layoutDef.n;
  }

  get pageCount() {
    return Math.max(1, Math.ceil(store.cameras.length / this.layoutDef.n));
  }

  visibleIds() {
    return new Set(this.tiles.keys());
  }

  render() {
    const cams = store.cameras;
    if (this.focusId && !store.byId.has(this.focusId)) this.focusId = null;
    const n = this.layoutDef.n;
    this.page = clamp(this.page, 0, this.pageCount - 1);
    const visible = this.focusId ? [store.byId.get(this.focusId)] : cams.slice(this.page * n, this.page * n + n);
    const ids = new Set(visible.map((c) => c.id));

    for (const [id, t] of this.tiles) {
      if (!ids.has(id)) {
        t.destroy();
        this.tiles.delete(id);
      }
    }

    const children = [];
    for (const cam of visible) {
      let t = this.tiles.get(cam.id);
      if (!t) {
        t = new Tile(cam, this.tileCtx);
        this.tiles.set(cam.id, t);
        if (store.stats[cam.id]) t.updateStats(store.stats[cam.id]);
      } else {
        t.update(cam);
      }
      children.push(t.el);
    }
    if (!this.focusId && cams.length) {
      for (let i = 0; i < n - visible.length; i++) children.push(this._placeholder(i));
    }

    this.root.dataset.layout = this.focusId ? 'focus' : this.layout;
    // Reorder in place: moving a node keeps its canvas connected to the worker.
    children.forEach((el, i) => {
      if (this.root.children[i] !== el) this.root.insertBefore(el, this.root.children[i] || null);
    });
    while (this.root.children.length > children.length) this.root.lastElementChild.remove();

    setHidden(this.root, this.ready && !cams.length);
    setHidden(this.emptyEl, !this.ready || cams.length > 0);
    this.dispatchEvent(new Event('change'));
  }

  _placeholder(i) {
    if (!this.placeholders[i]) {
      this.placeholders[i] = h('button', {
        class: 'tile-empty',
        title: 'Add camera',
        onclick: () => this.deps.onAdd(),
        html: `${icon('plus', 20)}<span>Add camera</span>`,
      });
    }
    return this.placeholders[i];
  }

  _renderEmpty() {
    this.emptyEl.innerHTML = `
      <div class="empty-card">
        <div class="empty-icon">${icon('camera', 28)}</div>
        <h2>No cameras yet</h2>
        <p>Add an RTSP camera, upload a recorded video, or start with the built-in test pattern.</p>
        <div class="empty-actions">
          <button class="btn primary" data-src="rtsp">${icon('link', 15)} Add RTSP camera</button>
          <button class="btn" data-src="file">${icon('upload', 15)} Upload video</button>
          <button class="btn ghost" data-src="test">${icon('pattern', 15)} Test pattern</button>
        </div>
      </div>`;
    this.emptyEl.addEventListener('click', (e) => {
      const b = e.target.closest('[data-src]');
      if (b) this.deps.onAdd(b.dataset.src);
    });
  }

  setLayout(id) {
    if (!LAYOUTS.some((l) => l.id === id)) return;
    const firstIndex = this.page * this.layoutDef.n;
    this.layout = id;
    prefs.set('layout', id);
    this.focusId = null;
    this.page = Math.floor(firstIndex / this.layoutDef.n);
    this.render();
    this._refreshTiles();
  }

  setPage(p) {
    const next = clamp(p, 0, this.pageCount - 1);
    if (next === this.page && !this.focusId) return;
    this.page = next;
    this.focusId = null;
    this.render();
  }

  focus(id, { keep = false } = {}) {
    if (this.focusId === id && !keep) {
      this.unfocus();
      return;
    }
    if (!store.byId.has(id)) return;
    this.focusId = id;
    this.render();
    this._refreshTiles();
  }

  unfocus() {
    if (!this.focusId) return false;
    const id = this.focusId;
    this.focusId = null;
    const idx = store.cameras.findIndex((c) => c.id === id);
    if (idx >= 0) this.page = Math.floor(idx / this.layoutDef.n);
    this.render();
    this._refreshTiles();
    this.tiles.get(id)?.el.focus({ preventScroll: true });
    return true;
  }

  /** Bring a camera on screen (switching page if needed) and highlight it. */
  reveal(id, { focus = false } = {}) {
    const idx = store.cameras.findIndex((c) => c.id === id);
    if (idx < 0) return;
    if (focus) {
      this.focus(id, { keep: true });
    } else if (!this.tiles.has(id)) {
      this.focusId = null;
      this.page = Math.floor(idx / this.layoutDef.n);
      this.render();
      this._refreshTiles();
    }
    const t = this.tiles.get(id);
    if (t) {
      t.el.classList.remove('pulse');
      void t.el.offsetWidth; // restart the animation
      t.el.classList.add('pulse');
      t.el.focus({ preventScroll: true });
    }
  }

  flash(id) {
    this.tiles.get(id)?.flashAlert();
  }

  /** Display preferences changed (fit / stats): recompute demand + overlays. */
  prefsChanged() {
    for (const t of this.tiles.values()) {
      t.refreshWant();
      t.updateClientStats(t.clientStats);
      t.editor?.layout();
    }
  }

  _refreshTiles() {
    for (const t of this.tiles.values()) t.update(t.cam());
  }
}
