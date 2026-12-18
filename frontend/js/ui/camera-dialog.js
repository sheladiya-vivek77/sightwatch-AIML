// Add / edit camera dialog: RTSP URL, video upload (with progress) or test pattern + AI switches.
import { api, uploadVideo } from '../api.js';
import { icon } from '../icons.js';
import { store } from '../store.js';
import { esc } from '../util.js';
import { toast } from './toast.js';

const AI_FIELDS = [
  { field: 'fall_guard_enabled', icon: 'person', title: 'Fall detection', hint: 'Pose model at ~8 fps. Falls, people down, unresponsive persons.' },
  { field: 'vandalism_enabled', icon: 'shield', title: 'Vandalism detection', hint: 'VideoMAE on 16-frame clips: one every 1.3 s on this PC, one ending at every frame on a GPU server.' },
  { field: 'smoking_enabled', icon: 'smoke', title: 'Smoking detection', hint: 'SigLIP + trained classifier: one frame every 2 s on this PC (CPU heavy), every frame a GPU server can take. Uses the main stream.' },
];

function sourceOf(url) {
  if (!url) return 'rtsp';
  if (url.startsWith('test:')) return 'test';
  if (/^rtsps?:\/\//i.test(url)) return 'rtsp';
  return 'file';
}

export class CameraDialog {
  constructor(dlg) {
    this.dlg = dlg;
    this.upload = null;
    dlg.addEventListener('close', () => this._abortUpload());
    dlg.addEventListener('cancel', (e) => {
      if (this.busy) e.preventDefault();
    });
  }

  /** open() to add, open(camId) to edit, open(null, 'file') to preselect a source. */
  open(camId = null, source = null) {
    const cam = camId ? store.byId.get(camId) : null;
    this.cam = cam;
    this.busy = false;
    const n = store.cameras.length + 1;
    const src = source || (cam ? sourceOf(cam.url) : 'rtsp');
    const v = {
      name: cam ? cam.name : `Camera ${n}`,
      url: cam ? cam.url : '',
      fall_guard_enabled: cam ? cam.fall_guard_enabled : !!store.settings.fall_guard_global,
      vandalism_enabled: cam ? cam.vandalism_enabled : false,
      smoking_enabled: cam ? cam.smoking_enabled : false,
    };
    const fileUrl = src === 'file' && cam ? cam.url : '';
    this.dlg.innerHTML = `
      <form class="dialog-form" novalidate>
        <header class="dialog-head">
          <h2 id="cameraDialogTitle">${cam ? 'Edit camera' : 'Add camera'}</h2>
          <button type="button" class="icon-btn sm" data-act="close" aria-label="Close">${icon('x', 16)}</button>
        </header>
        <div class="dialog-body">
          <label class="field">
            <span class="field-label">Name</span>
            <input class="input" name="name" required maxlength="80" value="${esc(v.name)}" autocomplete="off">
          </label>

          <div class="field">
            <span class="field-label">Source</span>
            <div class="segmented full" role="tablist">
              <button type="button" class="seg" data-src="rtsp" role="tab">${icon('link', 14)} Network stream</button>
              <button type="button" class="seg" data-src="file" role="tab">${icon('film', 14)} Video file</button>
              <button type="button" class="seg" data-src="test" role="tab">${icon('pattern', 14)} Test pattern</button>
            </div>
          </div>

          <div class="src-pane" data-pane="rtsp">
            <label class="field">
              <span class="field-label">Stream URL</span>
              <input class="input mono" name="url" placeholder="rtsp://user:password@192.168.1.20:554/stream1" value="${esc(sourceOf(v.url) === 'rtsp' ? v.url : '')}" autocomplete="off" spellcheck="false">
              <span class="field-hint">rtsp:// or rtsps://. Nx Witness URLs on port 7001 are switched to rtsps:// automatically, and URLs with <code>stream=0</code>/<code>stream=1</code> switch between main and sub stream by tile size.${cam && /:\*\*\*@/.test(v.url) ? ' The password is hidden; leave <code>***</code> to keep it.' : ''}</span>
            </label>
          </div>

          <div class="src-pane" data-pane="file">
            <div class="dropzone" data-ref="drop" tabindex="0">
              <input type="file" accept="video/*,.mkv,.avi,.mov,.m4v" hidden data-ref="file">
              <div class="dz-idle">${icon('upload', 22)}<div><strong>Drop a video here</strong> or <span class="link">choose a file</span></div><div class="muted">MP4, AVI, MOV, MKV, WEBM · plays in a loop</div></div>
              <div class="dz-progress" hidden><div class="dz-name mono" data-ref="fname"></div><div class="progress"><div class="progress-fill" data-ref="bar"></div></div><div class="muted mono" data-ref="pct">0%</div></div>
            </div>
            <label class="field">
              <span class="field-label">…or a path on the server</span>
              <input class="input mono" name="path" placeholder="video:C:\\videos\\lobby.mp4" value="${esc(fileUrl)}" autocomplete="off" spellcheck="false">
            </label>
          </div>

          <div class="src-pane" data-pane="test">
            <p class="muted">A synthetic 1920×1080 moving pattern at 25 fps — handy for checking the wall and the network without a camera.</p>
          </div>

          <div class="field">
            <span class="field-label">AI analytics</span>
            <div class="ai-options">
              ${AI_FIELDS.map((a) => `
                <label class="ai-option">
                  <span class="ai-option-icon">${icon(a.icon, 18)}</span>
                  <span class="ai-option-text"><span class="ai-option-title">${a.title}</span><span class="ai-option-hint">${a.hint}</span></span>
                  <input type="checkbox" class="switch" name="${a.field}" ${v[a.field] ? 'checked' : ''}>
                </label>`).join('')}
            </div>
          </div>
          <div class="form-error" data-ref="error" hidden></div>
        </div>
        <footer class="dialog-foot">
          <button type="button" class="btn ghost" data-act="close">Cancel</button>
          <button type="submit" class="btn primary" data-ref="save">${cam ? 'Save changes' : 'Add camera'}</button>
        </footer>
      </form>`;

    this.form = this.dlg.querySelector('form');
    this.errorEl = this.dlg.querySelector('[data-ref="error"]');
    this._setSource(src);
    this.dlg.querySelectorAll('[data-src]').forEach((b) => b.addEventListener('click', () => this._setSource(b.dataset.src)));
    this.dlg.querySelectorAll('[data-act="close"]').forEach((b) => b.addEventListener('click', () => this.close()));
    this.form.addEventListener('submit', (e) => {
      e.preventDefault();
      this._submit();
    });
    this._bindUpload();
    this.dlg.showModal();
    const focusEl = src === 'rtsp' && !cam ? this.form.url : this.form.name;
    focusEl.focus();
    if (focusEl === this.form.name) focusEl.select();
  }

  close() {
    if (this.busy) return;
    this.dlg.close();
  }

  _setSource(src) {
    this.source = src;
    this.dlg.querySelectorAll('[data-src]').forEach((b) => {
      const on = b.dataset.src === src;
      b.classList.toggle('active', on);
      b.setAttribute('aria-selected', String(on));
    });
    this.dlg.querySelectorAll('[data-pane]').forEach((p) => { p.hidden = p.dataset.pane !== src; });
    this._error('');
  }

  _error(msg) {
    this.errorEl.hidden = !msg;
    this.errorEl.textContent = msg || '';
  }

  _bindUpload() {
    const drop = this.dlg.querySelector('[data-ref="drop"]');
    const input = this.dlg.querySelector('[data-ref="file"]');
    drop.addEventListener('click', () => !this.upload && input.click());
    drop.addEventListener('keydown', (e) => {
      if ((e.key === 'Enter' || e.key === ' ') && !this.upload) {
        e.preventDefault();
        input.click();
      }
    });
    drop.addEventListener('dragover', (e) => {
      e.preventDefault();
      drop.classList.add('over');
    });
    drop.addEventListener('dragleave', () => drop.classList.remove('over'));
    drop.addEventListener('drop', (e) => {
      e.preventDefault();
      drop.classList.remove('over');
      const f = e.dataTransfer.files && e.dataTransfer.files[0];
      if (f) this._upload(f);
    });
    input.addEventListener('change', () => input.files[0] && this._upload(input.files[0]));
  }

  async _upload(file) {
    const drop = this.dlg.querySelector('[data-ref="drop"]');
    const idle = drop.querySelector('.dz-idle');
    const prog = drop.querySelector('.dz-progress');
    const bar = drop.querySelector('[data-ref="bar"]');
    const pct = drop.querySelector('[data-ref="pct"]');
    drop.querySelector('[data-ref="fname"]').textContent = file.name;
    idle.hidden = true;
    prog.hidden = false;
    drop.classList.remove('done', 'failed');
    this._error('');
    const ctrl = new AbortController();
    this.upload = ctrl;
    this._setBusy(true, 'Uploading…');
    try {
      const res = await uploadVideo(file, (f) => {
        bar.style.width = `${(f * 100).toFixed(1)}%`;
        pct.textContent = `${Math.round(f * 100)}% of ${(file.size / 1048576).toFixed(1)} MB`;
      }, ctrl.signal);
      this.form.path.value = res.url;
      if (!this.cam && /^Camera \d+$/.test(this.form.name.value)) {
        this.form.name.value = file.name.replace(/\.[^.]+$/, '').slice(0, 80);
      }
      bar.style.width = '100%';
      pct.textContent = `Uploaded · ${(res.bytes / 1048576).toFixed(1)} MB`;
      drop.classList.add('done');
    } catch (err) {
      drop.classList.add('failed');
      pct.textContent = err.message;
    } finally {
      this.upload = null;
      this._setBusy(false);
    }
  }

  _abortUpload() {
    if (this.upload) this.upload.abort();
  }

  _setBusy(busy, label) {
    this.busy = busy;
    const save = this.dlg.querySelector('[data-ref="save"]');
    if (!save) return;
    save.disabled = busy;
    save.textContent = busy ? (label || 'Saving…') : (this.cam ? 'Save changes' : 'Add camera');
  }

  async _submit() {
    if (this.busy) return;
    const f = this.form;
    const name = f.name.value.trim();
    if (!name) {
      this._error('Please enter a camera name.');
      f.name.focus();
      return;
    }
    let url;
    if (this.source === 'rtsp') {
      url = f.url.value.trim().replace(/^["']|["']$/g, '');
      if (!/^rtsps?:\/\/.+/i.test(url)) {
        this._error('Enter a stream URL starting with rtsp:// or rtsps://');
        f.url.focus();
        return;
      }
      if (/^rtsp:\/\//i.test(url) && /:7001(\/|$|\?)/.test(url)) url = `rtsps://${url.slice(7)}`;
    } else if (this.source === 'file') {
      url = f.path.value.trim().replace(/^["']|["']$/g, '');
      if (!url) {
        this._error('Upload a video or enter a path on the server.');
        return;
      }
      url = url.replace(/^file:(\/\/)?/i, '');
      if (!url.startsWith('video:')) url = `video:${url}`;
    } else {
      url = this.cam && this.cam.url.startsWith('test:') ? this.cam.url : `test:${store.cameras.length + 1}`;
    }
    const payload = { name, url };
    if (this.cam) payload.id = this.cam.id;
    for (const a of AI_FIELDS) payload[a.field] = f[a.field].checked;

    this._setBusy(true);
    try {
      await api.saveCamera(payload);
      this.busy = false;
      this.dlg.close();
      toast({ tone: 'success', title: this.cam ? 'Camera updated' : 'Camera added', body: name, timeout: 3000 });
    } catch (err) {
      this._error(err.message);
      this._setBusy(false);
    }
  }
}
