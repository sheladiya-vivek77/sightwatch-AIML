// Settings panel: display preferences (this browser), server-wide switches and the GPU server.
import { api } from '../api.js';
import { icon } from '../icons.js';
import { on, setGpu, store } from '../store.js';
import { esc, fmtBitrate, prefs, setHidden, setText } from '../util.js';
import { toast } from './toast.js';

export const DEFAULT_PREFS = { quality: 'auto', fit: 'contain', overlays: true, showStats: true };

export function loadPrefs() {
  return { ...DEFAULT_PREFS, ...prefs.get('display', {}) };
}

const QUALITY = [
  { id: 'saver', label: 'Data saver', hint: 'Smaller streams for remote or busy links' },
  { id: 'auto', label: 'Auto', hint: 'Matches each tile’s size on screen' },
  { id: 'max', label: 'Maximum', hint: 'Always the camera’s full resolution' },
];
const FIT = [
  { id: 'contain', label: 'Fit', hint: 'Show the whole picture' },
  { id: 'cover', label: 'Fill', hint: 'Fill the tile (edges may be cropped)' },
];
const MODEL_NAMES = { vandal: 'Vandalism', smoke: 'Smoking' };

function hostOf(url) {
  try {
    return new URL(/^[a-z]+:\/\//i.test(url) ? url : `https://${url}`).host;
  } catch {
    return url || 'the GPU server';
  }
}

/** What was pasted -> {url, key}. Takes a Server URL (key inside as #key=…), with or without its
 *  "Server URL:" label, and also the two lines older notebooks printed: "Address: …" and "Token: …". */
function parsePasted(text) {
  const t = String(text || '').trim();
  const address = /Address:\s*(\S+)/i.exec(t);
  if (address) {
    const token = /Token:\s*(\S+)/i.exec(t);
    return { url: address[1], key: token ? token[1] : null };
  }
  return { url: t.replace(/^Server URL:\s*/i, ''), key: null };
}

/** Where vandalism and smoking run, in words: {tone: idle|ok|warn|bad, text, detail}.
 *  "Use a GPU server" off, or on without a URL: this PC runs them. */
export function gpuStatus(g) {
  if (!g || !g.enabled) {
    return { tone: 'idle', text: 'Off: vandalism and smoking run on this PC', detail: '' };
  }
  if (!g.url) {
    return { tone: 'warn', text: 'Paste the Server URL', detail: 'Until then vandalism and smoking run on this PC.' };
  }
  if (!g.has_token) {
    return { tone: 'warn', text: 'Access key missing',
      detail: 'Paste the whole Server URL (it ends in #key=…) or type the key below. Until then this PC runs vandalism and smoking.' };
  }
  if (g.state === 'online') {
    const models = Object.entries(g.models || {})
      .filter(([, s]) => s !== 'off')
      .map(([k, s]) => `${MODEL_NAMES[k] || k} ${s}`)
      .join(' · ');
    const chk = g.checks || {};
    const per = (v) => (v >= 10 ? Math.round(v) : v.toFixed(1));
    const checks = [chk.vandal ? `vandalism ${per(chk.vandal)}` : '', chk.smoke ? `smoking ${per(chk.smoke)}` : '']
      .filter(Boolean).join(', ');
    const rate = (checks ? ` · checks a second: ${checks}` : '') + (g.up_kbps ? ` · sending ${fmtBitrate(g.up_kbps)}` : '')
      + (g.util != null ? ` · GPU busy ${g.util}%` : g.busy != null ? ` · models busy ${g.busy}% of the time` : '');
    if (g.gpu === 'CPU') {   // e.g. a Colab notebook started without a GPU runtime: slower than this PC
      return { tone: 'warn', text: 'Connected, but the server has no GPU',
        detail: `${models} · In Colab: Runtime › Change runtime type › T4 GPU, then run the notebook again` };
    }
    return { tone: 'ok', text: `Connected to ${g.gpu || 'the GPU server'}${g.rtt ? ` · ${g.rtt} ms` : ''}`, detail: models + rate };
  }
  if (g.state === 'connecting') return { tone: 'warn', text: `Connecting to ${hostOf(g.url)}…`, detail: '' };
  if (g.key_rejected) {
    return { tone: 'bad', text: 'Access key rejected',
      detail: `Each notebook run makes a new key: paste its Server URL again, or type the key below. ${
        g.fallback ? 'This PC runs vandalism and smoking meanwhile.' : 'Vandalism and smoking are paused meanwhile.'}` };
  }
  return {
    tone: 'bad',
    text: `Offline: ${g.err || 'not reachable'}`,
    detail: g.fallback ? 'This PC runs vandalism and smoking until it is back.' : 'Vandalism and smoking are paused until it is back.',
  };
}

export class SettingsPanel {
  /** deps: {getPrefs(), setPrefs(patch), getMuted(), setMuted(bool), showShortcuts()} */
  constructor(panel, button, deps) {
    this.panel = panel;
    this.button = button;
    this.deps = deps;
    this._gpuUrlShown = '';
    button.addEventListener('click', (e) => {
      e.stopPropagation();
      this.toggle();
    });
    document.addEventListener('pointerdown', (e) => {
      if (!panel.hidden && !panel.contains(e.target) && !button.contains(e.target)) this.close();
    }, true);
    on('settings', () => !panel.hidden && this.render());
    on('muted', () => !panel.hidden && this.render());
    on('gpu', () => !panel.hidden && this._renderGpu());
    window.addEventListener('resize', () => !panel.hidden && this._position());
  }

  toggle() {
    if (this.panel.hidden) this.open();
    else this.close();
  }

  /** section: optional data-section to bring into view (e.g. 'gpu'). */
  open(section) {
    this.render();
    this.panel.hidden = false;
    this.button.classList.add('active');
    this._position();
    const el = section && this.panel.querySelector(`[data-section="${section}"]`);
    if (el) {
      el.scrollIntoView({ block: 'nearest' });
      const url = el.querySelector('[data-gpu="url"]');
      const key = el.querySelector('[data-gpu="key"]');
      if (url && !url.closest('[hidden]') && !url.value) url.focus();
      else if (key && !key.closest('[hidden]')) key.focus();
    }
  }

  close() {
    if (this.panel.hidden) return false;
    this.panel.hidden = true;
    this.button.classList.remove('active');
    return true;
  }

  _position() {
    const r = this.button.getBoundingClientRect();
    this.panel.style.top = `${r.bottom + 8}px`;
    this.panel.style.right = `${Math.max(8, innerWidth - r.right)}px`;
  }

  render() {
    const typed = this._gpuTyped();          // keep a URL / key being typed across re-renders
    const p = this.deps.getPrefs();
    const fallAll = !!store.settings.fall_guard_global;
    const g = store.gpu || {};
    const seg = (name, opts, value) => `
      <div class="segmented full" role="radiogroup">
        ${opts.map((o) => `<button class="seg${o.id === value ? ' active' : ''}" data-seg="${name}" data-val="${o.id}" title="${o.hint}" role="radio" aria-checked="${o.id === value}">${o.label}</button>`).join('')}
      </div>`;
    const sw = (name, checked, label, hint) => `
      <label class="switch-row">
        <span><span class="sw-label">${label}</span>${hint ? `<span class="sw-hint">${hint}</span>` : ''}</span>
        <input type="checkbox" class="switch" data-sw="${name}" ${checked ? 'checked' : ''}>
      </label>`;
    this._gpuUrlShown = g.url || '';
    this.panel.innerHTML = `
      <div class="sp-section">
        <div class="sp-title">Video</div>
        <div class="sp-field"><span class="sp-label">Stream quality</span>${seg('quality', QUALITY, p.quality)}</div>
        <div class="sp-field"><span class="sp-label">Picture</span>${seg('fit', FIT, p.fit)}</div>
        ${sw('overlays', p.overlays, 'AI overlays', 'Boxes, skeletons and alert banners on the video')}
        ${sw('showStats', p.showStats, 'Stream details', 'fps, resolution, bitrate and latency on tiles')}
      </div>
      <div class="sp-section">
        <div class="sp-title">Alerts</div>
        ${sw('sound', !this.deps.getMuted(), 'Alert sound', 'Chime when a detection arrives')}
        ${sw('fallAll', fallAll, 'Fall detection on all cameras', 'Server-wide switch (also applies to new cameras)')}
        <button class="btn sm full" data-act="test">${icon('bell', 14)} Send a test alert</button>
      </div>
      <div class="sp-section" data-section="gpu">
        <div class="sp-title">GPU server</div>
        ${sw('gpuEnabled', !!g.enabled, 'Use a GPU server', 'Run vandalism and smoking detection on Google Colab or another computer with a GPU. Off: this PC runs them.')}
        <div class="gpu-fields" data-gpu-fields${g.enabled ? '' : ' hidden'}>
          <label class="sp-field"><span class="sp-label">Server URL</span>
            <input class="input input-sm" data-gpu="url" type="text" inputmode="url" spellcheck="false" autocomplete="off"
              placeholder="https://name.trycloudflare.com/#key=…" value="${esc(g.url || '')}"></label>
          <label class="sp-field" data-gpu-keyfield hidden><span class="sp-label">Access key</span>
            <input class="input input-sm" data-gpu="key" type="password" spellcheck="false" autocomplete="new-password"
              placeholder="Token, or the part after #key="></label>
          ${sw('gpuFallback', g.fallback !== false, 'Use this PC while the server is offline', 'Otherwise vandalism and smoking pause until it is back')}
          ${sw('gpuFilesWait', g.files_wait === true, 'Videos wait for every check', 'On: a video file pauses while the GPU server catches up, so every frame is checked and each play gives the same result. Off: videos play smoothly and get as many checks as the server can take, like live cameras.')}
        </div>
        <div class="gpu-status" data-gpu-status data-tone="idle">
          <span class="conn-dot"></span><span><span class="gs-text"></span><span class="gs-detail"></span></span>
        </div>
        <p class="sp-note">Run <code>gpu_worker/SightWatch_GPU_Worker.ipynb</code> in Google Colab and paste the
          Server URL it prints. It connects as soon as you paste it.</p>
      </div>
      <div class="sp-section sp-links">
        <button class="btn ghost sm" data-act="shortcuts">${icon('keyboard', 14)} Keyboard shortcuts</button>
        <a class="btn ghost sm" href="/classic" target="_blank" rel="noopener">${icon('external', 14)} Classic interface</a>
      </div>`;

    this.panel.querySelectorAll('[data-seg]').forEach((b) => b.addEventListener('click', () => {
      this.deps.setPrefs({ [b.dataset.seg]: b.dataset.val });
      this.render();
    }));
    this.panel.querySelectorAll('[data-sw]').forEach((el) => el.addEventListener('change', async () => {
      const name = el.dataset.sw;
      if (name === 'sound') {
        this.deps.setMuted(!el.checked);
      } else if (name === 'fallAll') {
        el.disabled = true;
        try {
          await api.settings({ fall_guard_global: el.checked });
        } catch (err) {
          el.checked = !el.checked;
          toast({ tone: 'danger', title: 'Could not change Fall Guard', body: err.message });
        }
        el.disabled = false;
      } else if (name === 'gpuEnabled') {
        await this._gpuEnable(el);
      } else if (name === 'gpuFallback') {
        el.disabled = true;
        if (!(await this._gpuSave({ fallback: el.checked }))) el.checked = !el.checked;
        el.disabled = false;
      } else if (name === 'gpuFilesWait') {
        el.disabled = true;
        if (!(await this._gpuSave({ files_wait: el.checked }))) el.checked = !el.checked;
        el.disabled = false;
      } else {
        this.deps.setPrefs({ [name]: el.checked });
      }
    }));
    this.panel.querySelector('[data-act="test"]').addEventListener('click', async () => {
      try {
        await api.testAlert();
      } catch (err) {
        toast({ tone: 'danger', title: 'Test alert failed', body: err.message });
      }
    });
    this.panel.querySelector('[data-act="shortcuts"]').addEventListener('click', () => {
      this.close();
      this.deps.showShortcuts();
    });

    // The Server URL and the access key are saved (and connected to) on paste, Enter, or leaving the field.
    const urlEl = this.panel.querySelector('[data-gpu="url"]');
    const keyEl = this.panel.querySelector('[data-gpu="key"]');
    const pasted = (e) => {
      const text = e.clipboardData && e.clipboardData.getData('text');
      if (text) e.preventDefault();          // a paste replaces the field instead of joining its text
      return text;
    };
    urlEl.addEventListener('paste', (e) => {
      const text = pasted(e);
      if (text) this._gpuSaveUrl(text);
    });
    keyEl.addEventListener('paste', (e) => {
      const text = pasted(e);
      if (!text) return;
      if (/:\/\/|#key=|Address:/i.test(text)) {
        this._gpuSaveUrl(text);              // the whole Server URL pasted into this field
      } else {
        keyEl.value = text.trim();
        this._gpuSaveKey();
      }
    });
    for (const [el, save] of [[urlEl, () => this._gpuSaveUrl()], [keyEl, () => this._gpuSaveKey()]]) {
      el.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') {
          e.preventDefault();
          save();
        }
      });
      el.addEventListener('change', save);
    }

    if (typed) {
      if (typed.url !== null) urlEl.value = typed.url;
      keyEl.value = typed.key;
      if (typed.focus) this.panel.querySelector(`[data-gpu="${typed.focus}"]`).focus();
    }
    this._renderGpu();
  }

  /** A Server URL or key typed but not saved yet (null when there is nothing to keep). */
  _gpuTyped() {
    const url = this.panel.querySelector('[data-gpu="url"]');
    const key = this.panel.querySelector('[data-gpu="key"]');
    if (!url || !key) return null;
    const focus = document.activeElement === url ? 'url' : document.activeElement === key ? 'key' : null;
    const urlEdited = url.value !== this._gpuUrlShown;
    if (!urlEdited && !key.value && !focus) return null;
    return { url: urlEdited ? url.value : null, key: key.value, focus };
  }

  /** 1 Hz: status line and switches only, so typing in the URL field is never interrupted. */
  _renderGpu() {
    const box = this.panel.querySelector('[data-gpu-status]');
    if (!box) return;
    const g = store.gpu || {};
    const s = gpuStatus(g);
    box.dataset.tone = s.tone;
    setText(box.querySelector('.gs-text'), s.text);
    setText(box.querySelector('.gs-detail'), s.detail);
    setHidden(box.querySelector('.gs-detail'), !s.detail);
    const enabled = this.panel.querySelector('[data-sw="gpuEnabled"]');
    if (!enabled.disabled) enabled.checked = !!g.enabled;    // not while a change is being saved
    setHidden(this.panel.querySelector('[data-gpu-fields]'), !enabled.checked);
    // The key field only shows when the URL came without a usable key (or while it is being typed in).
    const keyEl = this.panel.querySelector('[data-gpu="key"]');
    const needKey = !!(g.url && (!g.has_token || g.key_rejected));
    setHidden(this.panel.querySelector('[data-gpu-keyfield]'),
      !(needKey || keyEl.value || document.activeElement === keyEl));
    const fallback = this.panel.querySelector('[data-sw="gpuFallback"]');
    if (!fallback.disabled) fallback.checked = g.fallback !== false;
    const wait = this.panel.querySelector('[data-sw="gpuFilesWait"]');
    if (!wait.disabled) wait.checked = g.files_wait === true;
  }

  /** "Use a GPU server" switch. On without a URL is allowed: this PC runs the models until one is pasted. */
  async _gpuEnable(el) {
    el.disabled = true;
    setHidden(this.panel.querySelector('[data-gpu-fields]'), !el.checked);
    if (!(await this._gpuSave({ enabled: el.checked }))) el.checked = !el.checked;
    el.disabled = false;
    this._renderGpu();
    const url = this.panel.querySelector('[data-gpu="url"]');
    if (el.checked && !url.value) url.focus();
  }

  /** text: what was pasted (default: what is in the URL field). */
  async _gpuSaveUrl(text) {
    const el = this.panel.querySelector('[data-gpu="url"]');
    const { url, key } = parsePasted(text === undefined ? el.value : text);
    el.value = url;
    if (!key && url === this._gpuUrlShown) return;            // unchanged
    if (await this._gpuSave({ url, token: key || undefined })) {
      el.value = this._gpuUrlShown;                           // shown without its #key
      const keyEl = this.panel.querySelector('[data-gpu="key"]');
      keyEl.value = '';
      if (document.activeElement === keyEl) keyEl.blur();     // a URL pasted into the key field
      this._renderGpu();
    }
  }

  async _gpuSaveKey() {
    const el = this.panel.querySelector('[data-gpu="key"]');
    const key = el.value.trim();
    if (key && (await this._gpuSave({ token: key }))) {
      el.value = '';
      el.blur();                             // done: the field hides again once the key works
      this._renderGpu();
    }
  }

  async _gpuSave(patch) {
    try {
      const status = await api.gpuWorker(patch);
      this._gpuUrlShown = status.url || '';
      setGpu(status);
      return true;
    } catch (err) {
      toast({ tone: 'danger', title: 'GPU server', body: err.message });
      return false;
    }
  }
}
