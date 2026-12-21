// Alerts: slide-out history drawer (filters, snapshots), toasts, sound, unread badge.
import { api } from '../api.js';
import { icon } from '../icons.js';
import { emit, on, store } from '../store.js';
import { alertFacts, alertKey, alertMeta, esc, fmtDateTime, h, mediaUrl, prefs, setHidden, setText } from '../util.js';
import { confirmDialog } from './dialogs.js';
import { toast } from './toast.js';

const FILTERS = [
  { id: 'all', label: 'All' },
  { id: 'fall', label: 'Falls' },
  { id: 'vandalism', label: 'Vandalism' },
  { id: 'smoking', label: 'Smoking' },
];

// Real / False alarm: for AI detections (not tests, not "recovered" notices). Smoking reviews also
// send the flagged person's crop to the Label studio project "Smoking alert review".
export function reviewable(a) {
  return !!a.event_id && !a.test && alertMeta(a).tone !== 'info';
}

const VERDICT_TEXT = { real: 'Marked real', false: 'Marked false alarm' };

let audioCtx = null;

function unlockAudio() {
  try {
    audioCtx = audioCtx || new (window.AudioContext || window.webkitAudioContext)();
    if (audioCtx.state === 'suspended') audioCtx.resume();
  } catch { /* no audio */ }
}
document.addEventListener('pointerdown', unlockAudio, { once: true, capture: true });
document.addEventListener('keydown', unlockAudio, { once: true, capture: true });

export function chime(tone) {
  try {
    unlockAudio();
    if (!audioCtx) return;
    const urgent = tone === 'critical' || tone === 'danger';
    const notes = urgent ? [988, 740, 988] : [784, 587];
    const t0 = audioCtx.currentTime + 0.02;
    notes.forEach((freq, i) => {
      const osc = audioCtx.createOscillator();
      const gain = audioCtx.createGain();
      osc.type = urgent ? 'square' : 'sine';
      osc.frequency.value = freq;
      const start = t0 + i * 0.17;
      gain.gain.setValueAtTime(0.0001, start);
      gain.gain.exponentialRampToValueAtTime(urgent ? 0.12 : 0.18, start + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.0001, start + 0.15);
      osc.connect(gain).connect(audioCtx.destination);
      osc.start(start);
      osc.stop(start + 0.16);
    });
  } catch { /* ignore */ }
}

export class Alerts {
  /** deps: {reveal(id, opts), flash(id)} */
  constructor(drawer, badge, deps) {
    this.drawer = drawer;
    this.badge = badge;
    this.deps = deps;
    this.filter = 'all';
    this.isOpen = false;
    this.muted = prefs.get('muted', false);

    drawer.innerHTML = `
      <div class="drawer-head">
        <div class="drawer-title">${icon('bell', 16)}<span>Alerts</span><span class="sb-count" data-ref="total">0</span></div>
        <div class="drawer-actions">
          <button class="btn xs ghost" data-ref="clear" title="Clear alert history">Clear</button>
          <button class="icon-btn sm" data-ref="close" title="Close (Esc)" aria-label="Close alerts">${icon('x', 16)}</button>
        </div>
      </div>
      <div class="drawer-filters" role="tablist" data-ref="filters">
        ${FILTERS.map((f) => `<button class="filter-chip${f.id === 'all' ? ' active' : ''}" data-filter="${f.id}" role="tab">${f.label} <span class="mono" data-count="${f.id}">0</span></button>`).join('')}
      </div>
      <div class="drawer-list" data-ref="list"></div>`;
    this.list = drawer.querySelector('[data-ref="list"]');
    this.totalEl = drawer.querySelector('[data-ref="total"]');
    drawer.querySelector('[data-ref="close"]').addEventListener('click', () => this.close());
    drawer.querySelector('[data-ref="clear"]').addEventListener('click', () => this.clear());
    drawer.querySelector('[data-ref="filters"]').addEventListener('click', (e) => {
      const b = e.target.closest('[data-filter]');
      if (!b) return;
      this.filter = b.dataset.filter;
      drawer.querySelectorAll('.filter-chip').forEach((c) => c.classList.toggle('active', c === b));
      this.renderList();
    });
    this.list.addEventListener('click', (e) => {
      const rv = e.target.closest('[data-verdict]');
      if (rv) {
        e.stopPropagation();
        const item = rv.closest('[data-key]');
        const a = store.alerts.find((x) => alertKey(x) === item.dataset.key);
        if (a) this.review(a, rv.dataset.verdict || null);
        return;
      }
      const item = e.target.closest('[data-cam]');
      if (item) this.deps.reveal(item.dataset.cam, { focus: true });
    });
    this.list.addEventListener('keydown', (e) => {
      if ((e.key === 'Enter' || e.key === ' ') && e.target.matches('.alert-item')) {
        e.preventDefault();
        this.deps.reveal(e.target.dataset.cam, { focus: true });
      }
    });

    on('alerts', () => {
      this.renderList();
      this._badge();
    });
    on('alert', (a) => this.onAlert(a));
    on('alert_update', (a) => {
      const old = this.list.querySelector(`[data-key="${CSS.escape(alertKey(a))}"]`);
      if (old) old.replaceWith(this._item(a));
    });
    setInterval(() => this.isOpen && this._refreshTimes(), 30000);
  }

  toggle() {
    if (this.isOpen) this.close();
    else this.open();
  }

  open() {
    this.isOpen = true;
    this.drawer.classList.add('open');
    this.drawer.setAttribute('aria-hidden', 'false');
    store.unread = 0;
    this._badge();
    this.renderList();
    emit('drawer', true);
  }

  close() {
    if (!this.isOpen) return false;
    this.isOpen = false;
    this.drawer.classList.remove('open');
    this.drawer.setAttribute('aria-hidden', 'true');
    emit('drawer', false);
    return true;
  }

  setMuted(muted) {
    this.muted = muted;
    prefs.set('muted', muted);
    emit('muted', muted);
  }

  /** verdict: 'real' | 'false' | null (undo) */
  async review(a, verdict) {
    try {
      const res = await api.reviewAlert(a.event_id, verdict);
      const rv = res.alert && res.alert.review;
      if (rv && rv.note) toast({ tone: 'info', title: VERDICT_TEXT[verdict], body: rv.note });
      else if (verdict && a.kind === 'smoking' && rv && rv.items && rv.items.length) {
        toast({
          tone: 'success',
          title: VERDICT_TEXT[verdict],
          body: `Added to the Label studio project "Smoking alert review" as ${verdict === 'real' ? 'smoking' : 'not smoking'}.`,
          timeout: 4000,
        });
      }
    } catch (err) {
      toast({ tone: 'danger', title: 'Could not save the review', body: err.message });
    }
  }

  async clear() {
    if (!store.alerts.length) return;
    const ok = await confirmDialog({
      title: 'Clear alert history?',
      body: 'This removes the alert list for everyone using this server. Saved snapshots stay on disk.',
      confirmLabel: 'Clear alerts',
      danger: true,
    });
    if (!ok) return;
    try {
      await api.clearAlerts();
    } catch (err) {
      toast({ tone: 'danger', title: 'Could not clear alerts', body: err.message });
    }
  }

  onAlert(a) {
    const meta = alertMeta(a);
    const cam = store.byId.get(a.camera_id);
    const camName = a.camera_name || (cam && cam.name) || a.camera_id;
    if (!this.isOpen) store.unread += 1;
    this._badge();
    if (this.isOpen) this._prepend(a);
    else this._updateCounts();

    if (meta.tone !== 'info') this.deps.flash(a.camera_id);
    if (!this.muted && meta.tone !== 'info') chime(meta.tone);

    const facts = alertFacts(a);
    toast({
      tone: meta.tone,
      title: `${meta.label}${a.test ? ' (test)' : ''}`,
      body: camName,
      meta: facts.join(' · '),
      image: mediaUrl(a.details && a.details.snapshot),
      timeout: meta.tone === 'critical' ? 20000 : meta.tone === 'info' ? 4000 : 9000,
      actions: [
        { label: 'View camera', primary: true, onClick: () => this.deps.reveal(a.camera_id, { focus: true }) },
        ...(reviewable(a) ? [{ label: 'False alarm', onClick: () => this.review(a, 'false') }] : []),
        { label: 'Dismiss' },
      ],
    });
  }

  _badge() {
    const n = store.unread;
    setHidden(this.badge, n === 0);
    setText(this.badge, n > 99 ? '99+' : String(n));
  }

  _matches(a) {
    return this.filter === 'all' || alertMeta(a).group === this.filter;
  }

  _updateCounts() {
    const counts = { all: 0, fall: 0, vandalism: 0, smoking: 0 };
    for (const a of store.alerts) {
      counts.all++;
      const g = alertMeta(a).group;
      if (g in counts) counts[g]++;
    }
    for (const [k, v] of Object.entries(counts)) setText(this.drawer.querySelector(`[data-count="${k}"]`), String(v));
    setText(this.totalEl, String(store.alerts.length));
  }

  renderList() {
    this._updateCounts();
    if (!this.isOpen) return;
    const items = store.alerts.filter((a) => this._matches(a)).slice(0, 200);
    this.list.replaceChildren(...items.map((a) => this._item(a)));
    if (!items.length) {
      this.list.append(h('div', { class: 'drawer-empty', html: `${icon('check', 22)}<div>No ${this.filter === 'all' ? '' : esc(FILTERS.find((f) => f.id === this.filter).label.toLowerCase()) + ' '}alerts.</div><div class="muted">Detections from Fall Guard, vandalism and smoking AI appear here.</div>` }));
    }
  }

  _prepend(a) {
    this._updateCounts();
    if (!this._matches(a)) return;
    this.list.querySelector('.drawer-empty')?.remove();
    this.list.prepend(this._item(a, true));
    while (this.list.children.length > 200) this.list.lastElementChild.remove();
  }

  _item(a, fresh = false) {
    const meta = alertMeta(a);
    const cam = store.byId.get(a.camera_id);
    const camName = a.camera_name || (cam && cam.name) || a.camera_id;
    const snap = mediaUrl(a.details && a.details.snapshot);
    const el = h('div', {
      class: `alert-item tone-${meta.tone}${fresh ? ' fresh' : ''}`,
      dataset: { cam: a.camera_id, key: alertKey(a) },
      title: 'Show this camera',
      role: 'button',
      tabindex: '0',
    });
    const v = a.review && a.review.verdict;
    let review = '';
    if (reviewable(a)) {
      review = v
        ? `<span class="alert-review done"><span class="rv-state rv-${v}">${icon(v === 'real' ? 'check' : 'x', 12)}${VERDICT_TEXT[v]}</span><button class="rv-btn link" data-verdict="" title="Clear this review">Undo</button></span>`
        : `<span class="alert-review"><button class="rv-btn" data-verdict="real" title="The alert was right">${icon('check', 12)}Real</button><button class="rv-btn" data-verdict="false" title="Nothing happened: teach the model">${icon('x', 12)}False alarm</button></span>`;
    }
    el.innerHTML = `
      <span class="alert-bar"></span>
      <span class="alert-main">
        <span class="alert-line"><span class="tag tone-${meta.tone}">${esc(meta.label)}${a.test ? ' · test' : ''}</span><span class="alert-time mono" data-ts="${a.ts || ''}">${esc(fmtDateTime(a.ts))}</span></span>
        <span class="alert-cam">${esc(camName)}</span>
        <span class="alert-facts">${esc(alertFacts(a).join(' · '))}</span>
        ${review}
      </span>
      ${snap ? `<img class="alert-thumb" src="${esc(snap)}" alt="" loading="lazy" onerror="this.remove()">` : ''}`;
    return el;
  }

  _refreshTimes() {
    this.list.querySelectorAll('.alert-time[data-ts]').forEach((el) => {
      const ts = parseFloat(el.dataset.ts);
      if (ts) setText(el, fmtDateTime(ts));
    });
  }
}
