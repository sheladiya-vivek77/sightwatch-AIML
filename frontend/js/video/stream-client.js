// Page side of the video pipeline: hands tile canvases to the worker and relays its events.
import { paint } from './render.js';

const OFFSCREEN = typeof HTMLCanvasElement !== 'undefined'
  && 'transferControlToOffscreen' in HTMLCanvasElement.prototype
  && typeof OffscreenCanvas !== 'undefined';

class StreamClient extends EventTarget {
  constructor() {
    super();
    this.opts = { overlays: true, fit: 'contain', quality: 'auto', clockOffset: 0, topInset: 40 };
    this.views = new Map();      // key -> {cam, canvas, ctx, last, ov, w, h, dpr} (ctx only in fallback mode)
    this.meta = new Map();       // camId -> {w, h, srcW, srcH}
    this.stats = {};             // camId -> {fps, kbps, lat, ...} (browser side, 1 Hz)
    this.open = false;
    this.nextKey = 1;
    this.worker = new Worker(new URL('./stream-worker.js', import.meta.url), { type: 'module', name: 'sightwatch-video' });
    this.worker.onmessage = (e) => this._onMessage(e.data);
    this.worker.onerror = (e) => console.error('[video worker]', e.message || e);
    const url = `${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws/live`;
    this.worker.postMessage({ type: 'init', url, opts: this.opts });
    document.addEventListener('visibilitychange', () => {
      this.worker.postMessage({ type: 'visibility', hidden: document.hidden });
    });
  }

  get offscreen() {
    return OFFSCREEN;
  }

  /** Connect a tile canvas to a camera. Returns a handle for size / demand updates. */
  attach(cam, canvas) {
    const key = this.nextKey++;
    const view = { key, cam, canvas, ctx: null, last: null, ov: null, w: 0, h: 0, dpr: 1 };
    if (OFFSCREEN) {
      const off = canvas.transferControlToOffscreen();
      this.worker.postMessage({ type: 'attach', key, cam, canvas: off }, [off]);
    } else {
      view.ctx = canvas.getContext('2d', { alpha: false });
      this.worker.postMessage({ type: 'attach', key, cam, canvas: null });
    }
    this.views.set(key, view);
    const w = this.worker;
    return {
      key,
      resize: (width, height, dpr) => {
        view.w = width;
        view.h = height;
        view.dpr = dpr;
        if (!OFFSCREEN) {
          canvas.width = width;
          canvas.height = height;
          this._paintFallback(view);
        }
        w.postMessage({ type: 'resize', key, w: width, h: height, dpr });
      },
      want: (width) => w.postMessage({ type: 'want', key, width: Math.round(width) }),
      detach: () => {
        w.postMessage({ type: 'detach', key });
        if (view.last) view.last.close();
        this.views.delete(key);
      },
    };
  }

  setOptions(patch) {
    Object.assign(this.opts, patch);
    this.worker.postMessage({ type: 'opts', opts: this.opts });
    if (!OFFSCREEN) for (const v of this.views.values()) this._paintFallback(v);
  }

  _paintFallback(view) {
    if (view.ctx && view.last && view.w) {
      paint(view.ctx, view.w, view.h, view.last, this.opts.overlays ? view.ov : null, view.dpr, this.opts.fit, this.opts.topInset);
    }
  }

  _emit(type, detail) {
    this.dispatchEvent(new CustomEvent(type, { detail }));
  }

  _onMessage(m) {
    switch (m.type) {
      case 'meta':
        this.meta.set(m.cam, m);
        this._emit('meta', m);
        break;
      case 'stats':
        this.stats = m.cams || {};
        this._emit('stats', this.stats);
        break;
      case 'flags':
        this._emit('flags', m);
        break;
      case 'conn':
        this.open = !!m.open;
        this._emit('conn', m);
        break;
      case 'frame': {
        const view = this.views.get(m.key);
        if (!view) {
          m.bmp.close();
          break;
        }
        if (view.last) view.last.close();
        view.last = m.bmp;
        view.ov = m.ov;
        this._paintFallback(view);
        break;
      }
      default:
        break;
    }
  }
}

export const streams = new StreamClient();
