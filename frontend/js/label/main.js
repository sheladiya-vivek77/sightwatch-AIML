// Label studio: projects with their own labels; trim videos into labelled clips; draw labelled boxes
// on frames and images; export a training zip (YOLO / clip folders / frame + crop folders).

import { icon } from '../icons.js';
import { $, h, esc } from '../util.js';
import { toast } from '../ui/toast.js';
import { confirmDialog, openMenu } from '../ui/dialogs.js';
import { lapi, uploadFile } from './api.js';
import { Stage } from './stage.js';
import { Timeline, fmtT } from './timeline.js';

const S = {
  projects: [],
  P: null,            // open project (classes, items, segments; frames live in frameIdx)
  item: null,
  f: 0,
  playing: false,
  active: null,       // label id used for new boxes and clips
  selSeg: null,
  selBox: null,
  inT: null,
  outT: null,
  cur: null,          // annotation of the frame on screen: {item, f, boxes, tags, done}
  skip: localStorage.getItem('sw.label.skip') || 's1',          // f<N> frames or s<seconds>
  carry: localStorage.getItem('sw.label.carry') !== '0',        // copy boxes to the next empty frame
  carryTo: null,      // {item, f, boxes, from}: boxes to copy when that frame opens
  uploading: [],      // [{name, progress}]
};
const frameIdx = new Map();          // "item:f" -> {item, f, boxes, tags, done}
const fkey = (iid, f) => `${iid}:${f}`;
const undoStack = [];

// ============================================================ helpers
const classes = () => S.P?.classes || [];
const clsById = (id) => classes().find((c) => c.id === id);
const colorMap = () => Object.fromEntries(classes().map((c) => [c.id, c.color]));
const nameMap = () => Object.fromEntries(classes().map((c) => [c.id, c.name]));
const itemSegs = (iid) => (S.P?.segments || []).filter((s) => s.item === iid).sort((a, b) => a.start - b.start);
const itemFrames = (iid) => [...frameIdx.values()].filter((r) => r.item === iid).sort((a, b) => a.f - b.f);
const curF = () => (S.item?.kind === 'image' ? 0 : S.f);
const fps = () => S.item?.fps || 25;
const isVideo = () => S.item?.kind === 'video';
const fmtDur = (s) => (s >= 3600 ? fmtT(s, 0) : s >= 60 ? fmtT(s, 0) : `${s.toFixed(1)} s`);
const fmtBytes = (b) => (b > 1 << 30 ? `${(b / (1 << 30)).toFixed(2)} GB` : b > 1 << 20 ? `${(b / (1 << 20)).toFixed(1)} MB` : `${Math.max(1, Math.round(b / 1024))} KB`);
const plural = (n, w, pl = `${w}s`) => `${n} ${n === 1 ? w : pl}`;
const note = (title, tone = 'info', body) => toast({ tone, title, body, timeout: tone === 'danger' ? 8000 : 3500 });

function setSave(state, msg) {
  const el = $('#saveState');
  el.classList.toggle('err', state === 'error');
  el.textContent = { saving: 'Saving…', saved: 'All changes saved', error: msg || 'Not saved, retrying…', idle: '' }[state] || '';
}

// ============================================================ stage + timeline
const stage = new Stage({
  wrap: $('#stageWrap'), box: $('#mediaBox'), video: $('#video'), img: $('#frameImg'),
  canvas: $('#boxCanvas'), badge: $('#stageBadge'), zoomBadge: $('#zoomBadge'),
}, {
  onFrame(f, playing) {
    const changed = f !== S.f;
    S.f = f;
    updateTime(playing);
    if (!playing) {
      if (changed || !S.cur || S.cur.f !== curF()) loadCur();
      renderFrame();
      renderKeys();
      saveUrl();
    }
  },
  onPlay(p) {
    S.playing = p;
    $('#playBtn').innerHTML = icon(p ? 'pause' : 'play', 18);
    $('#playBtn').setAttribute('aria-label', p ? 'Pause' : 'Play');
    if (p) S.selBox = null;
    renderFrame();
  },
  onBoxes(boxes, before) {
    pushUndo({ boxes: before, tags: [...S.cur.tags], done: S.cur.done });
    S.cur.boxes = boxes;
    if (boxes.length) S.cur.done = false;     // "nothing to box" no longer applies
    scheduleSave();
    renderFrame();
  },
  onSelect(id) {
    S.selBox = id;
    if (id && S.selSeg) clearTrim();
    renderBoxList();
  },
  activeClass: () => S.active,
  colors: colorMap,
  names: nameMap,
  onNotice: (msg) => note(msg),
});

const timeline = new Timeline($('#timeline'), {
  onSeek: (t) => stage.seekTime(t),
  onSelectSeg: (id) => selectSeg(id),
  onTrim(seg, final) {
    const s = S.P.segments.find((x) => x.id === seg.id);
    if (!s) return;
    const old = { ...s };
    s.start = Math.max(0, +seg.start.toFixed(3));
    s.end = Math.min(S.item.duration || s.end, +seg.end.toFixed(3));
    S.inT = s.start;
    S.outT = s.end;
    renderTimeline();
    renderTrim();
    if (final) saveSeg(s, old);
  },
  onZoom: (z) => { $('#zoomLabel').textContent = `${z < 10 ? z.toFixed(1).replace(/\.0$/, '') : Math.round(z)}×`; },
});

function updateTime(playing = S.playing) {
  if (!S.item) return;
  const t = S.f / fps();
  $('#timeLabel').textContent = isVideo() ? `${fmtT(t)} / ${fmtT(S.item.duration || 0)}` : 'Image';
  $('#frameLabel').textContent = isVideo() ? `frame ${S.f + 1} of ${S.item.frames}` : `${S.item.w}×${S.item.h}`;
  timeline.setTime(t, playing);
}

// ============================================================ frame annotations
function loadCur() {
  if (!S.item) { S.cur = null; return; }
  const row = frameIdx.get(fkey(S.item.id, curF()));
  S.cur = {
    item: S.item.id,
    f: curF(),
    boxes: row ? row.boxes.map((b) => ({ ...b })) : [],
    tags: row ? [...row.tags] : [],
    done: !!(row && row.done && !row.boxes.length && !row.tags.length),   // explicit "nothing to box"
  };
  if (S.selBox && !S.cur.boxes.some((b) => b.id === S.selBox)) S.selBox = null;
  stage.setBoxes(S.cur.boxes, S.selBox);
  applyCarry();
}

// ============================================================ step / skip, copying boxes forward
const skipFrames = () => {
  const v = S.skip;
  return Math.max(1, v[0] === 'f' ? parseInt(v.slice(1), 10) : Math.round(parseFloat(v.slice(1)) * fps()));
};
const skipText = () => (S.skip[0] === 'f' ? `${S.skip.slice(1)} fr` : `${S.skip.slice(1)} s`);

/** Step d frames (arrow keys, step and skip buttons). The boxes of the frame being left are
 * copied to the new frame if it has nothing on it yet (Copy boxes forward). */
function stepBy(d) {
  if (!S.item || !isVideo()) return;
  const target = Math.max(0, Math.min(S.item.frames - 1, S.f + d));
  if (target === S.f) return;
  S.carryTo = null;
  if (S.carry && S.cur && S.cur.boxes.length && !frameIdx.has(fkey(S.item.id, target))) {
    S.carryTo = { item: S.item.id, f: target, from: S.cur.f, boxes: S.cur.boxes.map((b) => ({ ...b })) };
  }
  stage.seek(target);
}

function applyCarry() {
  const c = S.carryTo;
  if (!c || !S.cur || c.item !== S.cur.item || c.f !== S.cur.f) return;
  S.carryTo = null;
  if (S.cur.boxes.length || S.cur.tags.length || S.cur.done) return;     // something is already here
  pushUndo(snapCur());
  S.cur.boxes = c.boxes.map((b) => ({ ...b, id: Math.random().toString(16).slice(2, 8) }));
  S.selBox = null;
  stage.setBoxes(S.cur.boxes, null);
  scheduleSave();
  const ago = Math.abs(c.f - c.from) / fps();
  note(`${plural(c.boxes.length, 'box', 'boxes')} copied from ${fmtT(c.from / fps())}`, 'info',
    `Drag them to where things are now${ago >= 1 ? ` (${ago.toFixed(1)} s later)` : ''}; Delete removes one, Ctrl+Z removes all.`);
}

function setSkip(v) {
  S.skip = v;
  localStorage.setItem('sw.label.skip', v);
  $('#skipSel').value = v;
  $('#skipBackBtn').textContent = `−${skipText()}`;
  $('#skipFwdBtn').textContent = `+${skipText()}`;
}

function setCarry(on) {
  S.carry = on;
  localStorage.setItem('sw.label.carry', on ? '1' : '0');
  $('#carryChk').checked = on;
}

function snapCur() {
  return { boxes: S.cur.boxes.map((b) => ({ ...b })), tags: [...S.cur.tags], done: S.cur.done };
}

function pushUndo(before) {
  undoStack.push({ item: S.cur.item, f: S.cur.f, ...before });
  if (undoStack.length > 300) undoStack.shift();
}

async function doUndo() {
  const u = undoStack.pop();
  if (!u) { note('Nothing to undo.'); return; }
  if (!S.P.items.some((i) => i.id === u.item)) return;
  if (u.item !== S.item?.id) selectItem(u.item, u.f);
  else if (u.f !== curF()) stage.seek(u.f);
  S.cur.boxes = u.boxes;
  S.cur.tags = u.tags;
  S.cur.done = u.done;
  stage.setBoxes(S.cur.boxes);
  scheduleSave();
  renderFrame();
}

const pending = new Map();
let saveTimer = 0;
let saving = false;

function scheduleSave() {
  const c = S.cur;
  const payload = {
    item: c.item, f: c.f, tags: [...c.tags], done: c.done,
    boxes: c.boxes.map(({ id, cls, x, y, w, h }) => ({ id, cls, x, y, w, h })),
  };
  const k = fkey(c.item, c.f);
  pending.set(k, payload);
  if (payload.boxes.length || payload.tags.length || payload.done) frameIdx.set(k, { ...payload, done: true });
  else frameIdx.delete(k);
  setSave('saving');
  clearTimeout(saveTimer);
  saveTimer = setTimeout(flush, 350);
  renderKeys();
  renderMedia();
  renderClasses();
  renderTimeline();
}

async function flush() {
  clearTimeout(saveTimer);
  if (saving) { saveTimer = setTimeout(flush, 150); return; }
  if (!pending.size || !S.P) { if (!pending.size) setSave('saved'); return; }
  saving = true;
  const pid = S.P.id;
  const batch = [...pending.entries()];
  pending.clear();
  let failed = null;
  for (const [k, payload] of batch) {
    try {
      await lapi.putFrame(pid, payload);
    } catch (e) {
      if (e.status === 404 || e.status === 400) {     // gone or invalid: don't retry forever
        note('An annotation could not be saved', 'danger', e.message);
        continue;
      }
      if (!pending.has(k)) pending.set(k, payload);
      failed = e;
    }
  }
  saving = false;
  if (failed) {
    setSave('error', `Not saved: ${failed.message} Retrying…`);
    saveTimer = setTimeout(flush, 3000);
  } else if (pending.size) {
    saveTimer = setTimeout(flush, 100);
  } else {
    setSave('saved');
  }
}

window.addEventListener('beforeunload', (e) => {
  if (pending.size || saving) { flush(); e.preventDefault(); e.returnValue = ''; }
});

function deleteSelectedBox() {
  if (!S.selBox || !S.cur) return;
  const i = S.cur.boxes.findIndex((b) => b.id === S.selBox);
  if (i < 0) return;
  pushUndo(snapCur());
  S.cur.boxes.splice(i, 1);
  S.selBox = null;
  stage.setBoxes(S.cur.boxes, null);
  scheduleSave();
  renderFrame();
}

function relabelBox(id, cls) {
  const b = S.cur?.boxes.find((x) => x.id === id);
  if (!b || b.cls === cls) return;
  pushUndo(snapCur());
  b.cls = cls;
  stage.draw();
  scheduleSave();
  renderFrame();
}

function toggleTag(cls) {
  if (!S.cur || S.playing) return;
  pushUndo(snapCur());
  const i = S.cur.tags.indexOf(cls);
  if (i >= 0) S.cur.tags.splice(i, 1); else { S.cur.tags.push(cls); S.cur.done = false; }
  scheduleSave();
  renderFrame();
}

function toggleEmpty() {
  if (!S.cur || S.playing) return;
  if (S.cur.boxes.length) { note('This frame has boxes. Delete them first to mark it as having nothing to box.'); return; }
  pushUndo(snapCur());
  S.cur.done = !S.cur.done;
  scheduleSave();
  renderFrame();
}

// ============================================================ clips (segments)
function clearTrim() {
  S.selSeg = null;
  S.inT = null;
  S.outT = null;
  renderTrim();
  renderTimeline();
  renderSegs();
}

function selectSeg(id) {
  const s = S.P.segments.find((x) => x.id === id);
  if (!s) return;
  S.selSeg = id;
  S.inT = s.start;
  S.outT = s.end;
  S.selBox = null;
  stage.select(null);
  if (s.item !== S.item?.id) selectItem(s.item);
  stage.seekTime(s.start);
  renderTrim();
  renderTimeline();
  renderSegs();
}

async function saveSeg(s, old) {
  try {
    const row = await lapi.putSeg(S.P.id, { id: s.id, item: s.item, start: s.start, end: s.end, cls: s.cls });
    Object.assign(s, row);
  } catch (e) {
    if (old) Object.assign(s, old);
    note("The clip couldn't be saved", 'danger', e.message);
  }
  if (S.selSeg === s.id) { S.inT = s.start; S.outT = s.end; }
  renderTimeline(); renderTrim(); renderSegs(); renderMedia(); renderClasses();
}

function markIn() {
  if (!isVideo()) return;
  const t = S.f / fps();
  if (S.selSeg) {
    const s = S.P.segments.find((x) => x.id === S.selSeg);
    if (t > s.end - 0.1) { note('The start must be before the end of the clip.'); return; }
    const old = { ...s };
    s.start = +t.toFixed(3);
    saveSeg(s, old);
    return;
  }
  S.inT = t;
  if (S.outT != null && S.outT <= t + 0.05) S.outT = null;
  renderTrim();
  renderTimeline();
}

function markOut() {
  if (!isVideo()) return;
  const t = Math.min(S.item.duration, (S.f + 1) / fps());   // the end of the frame on screen
  if (S.selSeg) {
    const s = S.P.segments.find((x) => x.id === S.selSeg);
    if (t < s.start + 0.1) { note('The end must be after the start of the clip.'); return; }
    const old = { ...s };
    s.end = +t.toFixed(3);
    saveSeg(s, old);
    return;
  }
  if (S.inT != null && t <= S.inT + 0.05) { note('The end must be after the start. Move forward, then press O.'); return; }
  S.outT = t;
  renderTrim();
  renderTimeline();
}

/** Leave the selected clip and start a new one (N). */
function newClip() {
  if (!isVideo()) return;
  clearTrim();
  note('New clip: go to where it starts and press I, then to where it ends and press O, then Enter.');
}

async function saveClip() {
  if (S.selSeg) { clearTrim(); return; }
  if (S.inT == null || S.outT == null) { note('Set the start (I) and the end (O) of the clip first.'); return; }
  if (!S.active) { note('Pick a label for the clip on the right.'); return; }
  try {
    const row = await lapi.putSeg(S.P.id, { item: S.item.id, start: +S.inT.toFixed(3), end: +S.outT.toFixed(3), cls: S.active });
    S.P.segments.push(row);
    const n = itemSegs(S.item.id).length;
    note(`Clip saved: ${clsById(row.cls)?.name} ${fmtT(row.start)} – ${fmtT(row.end)} (${plural(n, 'clip')} in this video)`,
      'success', 'For the next one: go to its start, press I, its end, O, then Enter.');
    S.inT = null;
    S.outT = null;
  } catch (e) {
    note("The clip couldn't be saved", 'danger', e.message);
  }
  renderTrim(); renderTimeline(); renderSegs(); renderMedia(); renderClasses();
}

async function deleteSeg(id) {
  const s = S.P.segments.find((x) => x.id === id);
  if (!s) return;
  try {
    await lapi.delSeg(S.P.id, id);
  } catch (e) {
    if (e.status !== 404) { note("The clip couldn't be deleted", 'danger', e.message); return; }
  }
  S.P.segments = S.P.segments.filter((x) => x.id !== id);
  if (S.selSeg === id) { S.selSeg = null; S.inT = null; S.outT = null; }
  renderTrim(); renderTimeline(); renderSegs(); renderMedia(); renderClasses();
  toast({
    tone: 'info', title: `Clip deleted (${clsById(s.cls)?.name || 'label'} ${fmtT(s.start)} – ${fmtT(s.end)})`, timeout: 6000,
    actions: [{ label: 'Undo', primary: true, onClick: async () => {
      try {
        const row = await lapi.putSeg(S.P.id, { item: s.item, start: s.start, end: s.end, cls: s.cls });
        S.P.segments.push(row);
        renderTimeline(); renderSegs(); renderMedia(); renderClasses();
      } catch (e) { note("The clip couldn't be restored", 'danger', e.message); }
    } }],
  });
}

// ============================================================ labels (classes)
function setActive(id, apply = true) {
  if (id === S.active && !apply) return;
  S.active = id;
  if (apply && S.selBox) relabelBox(S.selBox, id);
  else if (apply && S.selSeg) {
    const s = S.P.segments.find((x) => x.id === S.selSeg);
    if (s && s.cls !== id) { const old = { ...s }; s.cls = id; saveSeg(s, old); }
  }
  renderClasses();
  renderTrim();
  stage.draw();
}

async function saveClasses(list, confirmMsg) {
  if (confirmMsg && !(await confirmDialog(confirmMsg))) return false;
  await flush();
  try {
    const P = await lapi.patch(S.P.id, { classes: list });
    applyProject(P, true);
    return true;
  } catch (e) {
    note("Labels couldn't be saved", 'danger', e.message);
    renderClasses();
    return false;
  }
}

function classUsage(cid) {
  const clips = S.P.segments.filter((s) => s.cls === cid).length;
  let boxes = 0, tags = 0;
  for (const r of frameIdx.values()) {
    boxes += r.boxes.filter((b) => b.cls === cid).length;
    tags += r.tags.includes(cid) ? 1 : 0;
  }
  return { clips, boxes, tags };
}

function renameClass(c) {
  const nameEl = document.querySelector(`.class-row[data-id="${c.id}"] .class-name`);
  if (!nameEl) return;
  const input = h('input', { class: 'input sm', value: c.name, maxlength: 40, 'aria-label': 'Label name' });
  nameEl.replaceChildren(input);
  input.focus();
  input.select();
  let done = false;
  const commit = async (save) => {
    if (done) return;
    done = true;
    const v = input.value.trim();
    if (save && v && v !== c.name) await saveClasses(classes().map((x) => (x.id === c.id ? { ...x, name: v } : x)));
    else renderClasses();
  };
  input.addEventListener('keydown', (e) => {
    e.stopPropagation();
    if (e.key === 'Enter') commit(true);
    if (e.key === 'Escape') commit(false);
  });
  input.addEventListener('blur', () => commit(true));
}

// ============================================================ rendering
function renderProjects() {
  const sel = $('#projectSel');
  sel.replaceChildren(...S.projects.map((p) => h('option', { value: p.id, selected: p.id === S.P?.id }, p.name)));
  const has = S.projects.length > 0;
  sel.hidden = !has;
  $('#projectMenuBtn').hidden = !S.P;
  $('#exportBtn').disabled = !S.P;
}

function renderMedia() {
  if (!S.P) return;
  const list = $('#mediaList');
  const rows = [];
  for (const u of S.uploading) {
    rows.push(h('div', { class: 'media-row uploading' },
      h('span', { html: icon('upload', 16) }),
      h('div', null, h('div', { class: 'media-name' }, u.name),
        h('div', { class: 'progress' }, h('div', { class: 'progress-fill', style: { width: `${Math.round(u.progress * 100)}%` } }))),
      h('span')));
  }
  const segCount = {}, boxCount = {};
  for (const s of S.P.segments) segCount[s.item] = (segCount[s.item] || 0) + 1;
  for (const r of frameIdx.values()) boxCount[r.item] = (boxCount[r.item] || 0) + r.boxes.length;
  for (const it of S.P.items) {
    const meta = it.kind === 'video' ? `${fmtDur(it.duration)} · ${it.w}×${it.h}` : `${it.w}×${it.h}`;
    rows.push(h('div', {
      class: `media-row${it.id === S.item?.id ? ' active' : ''}`, role: 'button', tabindex: 0, title: it.name,
      onclick: () => selectItem(it.id),
      onkeydown: (e) => { if (e.key === 'Enter') selectItem(it.id); },
    },
    h('span', { html: icon(it.kind === 'video' ? 'film' : 'image', 16) }),
    h('div', { style: { minWidth: 0 } },
      h('div', { class: 'media-name' }, it.name),
      h('div', { class: 'media-meta' }, meta,
        segCount[it.id] ? h('span', { class: 'count-pill', title: 'Clips' }, plural(segCount[it.id], 'clip')) : null,
        boxCount[it.id] ? h('span', { class: 'count-pill', title: 'Boxes' }, plural(boxCount[it.id], 'box', 'boxes')) : null)),
    h('button', {
      class: 'icon-btn xs media-del', title: 'Remove from project', 'aria-label': `Remove ${it.name}`, html: icon('trash', 13),
      onclick: (e) => { e.stopPropagation(); removeItem(it); },
    })));
  }
  if (!rows.length) rows.push(h('div', { class: 'lab-empty-note' }, 'No videos or images yet. Add some to start labelling.'));
  list.replaceChildren(...rows);
  $('#mediaCount').textContent = S.P.items.length ? String(S.P.items.length) : '';
}

function renderClasses() {
  if (!S.P) return;
  const list = $('#classList');
  const usage = {};
  for (const c of classes()) usage[c.id] = classUsage(c.id);
  const rows = classes().map((c, i) => {
    const u = usage[c.id];
    const parts = [u.clips && plural(u.clips, 'clip'), u.boxes && plural(u.boxes, 'box', 'boxes'), u.tags && plural(u.tags, 'frame')].filter(Boolean);
    const color = h('input', { type: 'color', value: c.color, 'aria-label': `Colour of ${c.name}`,
      onclick: (e) => e.stopPropagation(),
      onchange: (e) => saveClasses(classes().map((x) => (x.id === c.id ? { ...x, color: e.target.value } : x))) });
    const row = h('div', {
      class: `class-row${c.id === S.active ? ' active' : ''}`, role: 'button', tabindex: 0,
      dataset: { id: c.id },
      title: `Use "${c.name}" for new boxes and clips${i < 9 ? ` (key ${i + 1} also relabels the selected box or clip)` : ''}. Double-click to rename.`,
      onclick: () => setActive(c.id, false),
      ondblclick: () => renameClass(c),
    },
    h('span', { class: 'class-key' }, i < 9 ? String(i + 1) : ''),
    h('span', { class: 'swatch', style: { background: c.color } }, color),
    h('span', { class: 'class-name' }, c.name),
    h('span', { class: 'class-count' }, parts.join(' · ')),
    h('span', { class: 'class-acts' },
      h('button', { class: 'icon-btn xs', title: 'Rename', 'aria-label': `Rename ${c.name}`, html: icon('edit', 12),
        onclick: (e) => { e.stopPropagation(); renameClass(c); } }),
      h('button', { class: 'icon-btn xs', title: 'Delete label', 'aria-label': `Delete ${c.name}`, html: icon('trash', 12),
        onclick: (e) => {
          e.stopPropagation();
          const used = [u.clips && plural(u.clips, 'clip'), u.boxes && plural(u.boxes, 'box', 'boxes'), u.tags && plural(u.tags, 'frame label')].filter(Boolean);
          saveClasses(classes().filter((x) => x.id !== c.id), {
            title: `Delete the label "${c.name}"?`,
            body: used.length ? `Its ${used.join(', ')} will be deleted too. This can't be undone.` : 'Nothing uses it yet.',
            confirmLabel: 'Delete label', danger: true,
          }).then((ok) => { if (ok && S.active === c.id) S.active = classes()[0]?.id || null; renderClasses(); });
        } })));
    return row;
  });
  if (!rows.length) rows.push(h('div', { class: 'lab-empty-note' }, 'Add the things you want the model to learn, e.g. "smoking", "vandalism", "normal".'));
  list.replaceChildren(...rows);
}

function renderSegs() {
  const panel = $('#clipPanel');
  panel.hidden = !isVideo();
  if (!isVideo()) return;
  const segs = itemSegs(S.item.id);
  $('#clipCount').textContent = segs.length ? String(segs.length) : '';
  const names = nameMap(), colors = colorMap();
  const rows = segs.map((s, i) => h('div', {
    class: `ann-row${s.id === S.selSeg ? ' sel' : ''}`, onclick: () => selectSeg(s.id),
    title: 'Edit this clip: I / O move its start / end, 1–9 change its label',
  },
  h('span', { class: 'dot', style: { background: colors[s.cls] } }),
  h('div', { class: 'ann-main' }, h('span', null, h('span', { class: 'mono muted' }, `#${i + 1} `), names[s.cls] || '?'),
    h('span', { class: 'mono' }, `${fmtT(s.start)} – ${fmtT(s.end)} · ${(s.end - s.start).toFixed(1)} s`)),
  h('button', { class: 'icon-btn xs', title: 'Delete clip', 'aria-label': 'Delete clip', html: icon('trash', 12),
    onclick: (e) => { e.stopPropagation(); deleteSeg(s.id); } })));
  if (!rows.length) {
    rows.push(h('div', { class: 'lab-empty-note' },
      'Mark where something happens: go to its start and press I, go to its end and press O, then press Enter. Repeat for every time it happens: a video can have any number of clips, and they may overlap.'));
  }
  $('#segList').replaceChildren(...rows);
}

function renderBoxList() {
  if (!S.cur) { $('#boxList').replaceChildren(); return; }
  const names = nameMap(), colors = colorMap();
  $('#boxList').replaceChildren(...S.cur.boxes.map((b, i) => {
    const sel = h('select', { class: 'select sm', 'aria-label': 'Box label', onclick: (e) => e.stopPropagation(),
      onchange: (e) => relabelBox(b.id, e.target.value) },
    classes().map((c) => h('option', { value: c.id, selected: c.id === b.cls }, c.name)));
    return h('div', {
      class: `ann-row${b.id === S.selBox ? ' sel' : ''}`,
      onclick: () => { S.selBox = b.id; stage.select(b.id); clearTrimIfAny(); renderBoxList(); },
    },
    h('span', { class: 'dot', style: { background: colors[b.cls] } }),
    h('div', { class: 'ann-main' }, sel, h('span', { class: 'mono' },
      `#${i + 1} · ${Math.round(b.w * S.item.w)}×${Math.round(b.h * S.item.h)}`)),
    h('button', { class: 'icon-btn xs', title: 'Delete box (Delete)', 'aria-label': `Delete box ${names[b.cls] || ''}`, html: icon('trash', 12),
      onclick: (e) => { e.stopPropagation(); S.selBox = b.id; deleteSelectedBox(); } }));
  }));
}

function clearTrimIfAny() { if (S.selSeg) clearTrim(); }

function renderFrame() {
  if (!S.item || !S.cur) return;
  $('#frameTitle').textContent = isVideo() ? `frame ${curF() + 1} · ${fmtT(curF() / fps())}` : '';
  const hint = $('#frameHint');
  if (S.playing) hint.textContent = 'Pause (Space) to draw boxes on a frame.';
  else if (!classes().length) hint.textContent = 'Add a label first.';
  else if (!S.cur.boxes.length) hint.textContent = `Drag on the picture to draw a "${clsById(S.active)?.name || ''}" box. Pick another label with 1–9.`;
  else hint.textContent = 'Drag a box to move it, its handles to resize. Delete removes the selected box; 1–9 changes its label.';
  renderBoxList();
  const colors = colorMap();
  const chips = classes().map((c) => {
    const on = S.cur.tags.includes(c.id);
    return h('button', {
      class: `tag-chip${on ? ' on' : ''}`, style: on ? { background: c.color } : null, disabled: S.playing,
      title: `The whole frame shows "${c.name}" (for image classifiers)`, onclick: () => toggleTag(c.id),
    }, h('span', { class: 'dot', style: { background: colors[c.id] } }), c.name);
  });
  $('#tagRow').replaceChildren(...(chips.length ? [h('div', { class: 'lab-hint' }, 'Whole-frame labels (no box needed):'), ...chips] : []));
  const eb = $('#emptyBtn');
  eb.disabled = S.playing || S.cur.boxes.length > 0;
  eb.classList.toggle('on', S.cur.done);
  eb.innerHTML = S.cur.done ? `${icon('check', 14)}<span>Checked: nothing to box here</span> <kbd>E</kbd>`
    : '<span>Nothing to box here</span> <kbd>E</kbd>';
  eb.title = 'Marks the frame as a "nothing here" example for detection (E). Detectors learn from these too.';
}

function renderKeys() {
  if (!S.item) return;
  const rows = itemFrames(S.item.id);
  $('#keyCount').textContent = rows.length ? String(rows.length) : '';
  const names = nameMap();
  const f = curF();
  $('#keyList').replaceChildren(...(rows.length ? rows.map((r) => {
    const what = [r.boxes.length && plural(r.boxes.length, 'box', 'boxes'),
      r.tags.length && r.tags.map((t) => names[t]).join(', '), !r.boxes.length && !r.tags.length && 'nothing to box'].filter(Boolean).join(' · ');
    return h('div', { class: `ann-row${r.f === f ? ' cur' : ''}`, onclick: () => stage.seek(r.f) },
      h('span', { class: 'dot', style: { background: r.boxes.length || r.tags.length ? 'var(--info)' : 'var(--muted)' } }),
      h('div', { class: 'ann-main' }, isVideo() ? h('span', { class: 'mono' }, `${fmtT(r.f / fps())} · #${r.f + 1}`) : null, h('span', null, what)),
      h('span'));
  }) : [h('div', { class: 'lab-empty-note' }, isVideo() ? 'Frames you draw boxes on are listed here.' : 'Draw boxes on the image.')]));
  renderTimeline();
}

function renderTrim() {
  const bar = $('#trimBar');
  bar.hidden = !isVideo();
  if (!isVideo()) return;
  const editing = !!S.selSeg;
  bar.classList.toggle('editing', editing);
  $('#inLabel').textContent = S.inT != null ? fmtT(S.inT) : '–';
  $('#outLabel').textContent = S.outT != null ? fmtT(S.outT) : '–';
  $('#durLabel').textContent = S.inT != null && S.outT != null ? `${(S.outT - S.inT).toFixed(2)} s` : '';
  const seg = editing && S.P.segments.find((x) => x.id === S.selSeg);
  const segs = itemSegs(S.item.id);
  $('#trimMode').textContent = editing
    ? `Editing clip #${segs.findIndex((x) => x.id === S.selSeg) + 1} of ${segs.length}`
    : `New clip #${segs.length + 1}`;
  $('#newClipBtn').hidden = !segs.length;
  $('#newClipBtn').classList.toggle('attn', editing);
  const c = clsById(seg ? seg.cls : S.active);
  $('#trimCls').replaceChildren(...(c ? [h('span', { class: 'muted' }, editing ? 'Label:' : 'as'),
    h('span', { class: 'dot', style: { background: c.color } }), h('b', null, c.name)] : [h('span', { class: 'muted' }, 'no label')]));
  $('#trimCancelBtn').hidden = !(editing || S.inT != null || S.outT != null);
  $('#segDeleteBtn').hidden = !editing;
  const save = $('#saveClipBtn');
  save.innerHTML = editing ? 'Done <kbd>Enter</kbd>' : 'Save clip <kbd>Enter</kbd>';
  save.disabled = !editing && (S.inT == null || S.outT == null || !S.active);
  $('#markInBtn').title = editing ? "Move this clip's start here (I)" : 'Clip starts here (I)';
  $('#markOutBtn').title = editing ? "Move this clip's end here (O)" : 'Clip ends here (O)';
}

function renderTimeline() {
  if (!isVideo()) return;
  const segs = itemSegs(S.item.id);
  timeline.render({
    segs, fps: fps(), colors: colorMap(), names: nameMap(), sel: S.selSeg,
    keys: itemFrames(S.item.id).map((r) => ({ f: r.f, empty: !r.boxes.length && !r.tags.length })),
    inT: S.selSeg ? null : S.inT, outT: S.selSeg ? null : S.outT,
  });
  timeline.setTime(S.f / fps());
}

function renderStageEmpty() {
  const empty = $('#stageEmpty');
  const none = !S.item;
  empty.hidden = !none;
  $('#mediaBox').hidden = none;
  $('#transport').hidden = none || !isVideo();
  $('#timeline').hidden = none || !isVideo();
  $('#trimBar').hidden = none || !isVideo();
  $('#framePanel').hidden = none;
  if (none) {
    empty.replaceChildren(h('div', {
      class: 'dropzone', role: 'button', tabindex: 0, onclick: () => $('#fileInput').click(),
      onkeydown: (e) => { if (e.key === 'Enter') $('#fileInput').click(); },
    }, h('div', { class: 'dz-idle' }, h('span', { html: icon('upload', 28) }),
      h('b', null, 'Add videos or images to label'),
      h('span', { class: 'muted' }, 'Drop files here or click to choose. Or use "Add" to pick videos already uploaded to SightWatch.'))));
  }
}

function renderAll() {
  renderProjects();
  renderMedia();
  renderClasses();
  renderStageEmpty();
  renderSegs();
  renderTrim();
  renderFrame();
  renderKeys();
  updateTime();
}

// ============================================================ projects + items
function applyProject(P, keepView = false) {
  const prevItem = S.item?.id;
  S.P = P;
  frameIdx.clear();
  for (const r of P.frames) frameIdx.set(fkey(r.item, r.f), r);
  delete P.frames;
  if (!classes().some((c) => c.id === S.active)) S.active = classes()[0]?.id || null;
  const p = S.projects.find((x) => x.id === P.id);
  if (p) p.name = P.name;
  if (keepView && prevItem && P.items.some((i) => i.id === prevItem)) {
    S.item = P.items.find((i) => i.id === prevItem);
    loadCur();
    renderAll();
    renderTimeline();
    return;
  }
  renderAll();
}

async function loadProjects() {
  const { projects } = await lapi.projects();
  S.projects = projects;
  renderProjects();
}

async function openProject(pid, itemId, f) {
  await flush();
  stage.unload();
  S.item = null;
  S.cur = null;
  S.selSeg = null; S.selBox = null; S.inT = null; S.outT = null;
  undoStack.length = 0;
  let P;
  try {
    P = await lapi.project(pid);
  } catch (e) {
    note("The project couldn't be opened", 'danger', e.message);
    return;
  }
  localStorage.setItem('sw.label.project', pid);
  $('#welcome').hidden = true;
  $('#labBody').hidden = false;
  applyProject(P);
  const it = P.items.find((i) => i.id === itemId) || P.items[0];
  if (it) selectItem(it.id, it.id === itemId ? f || 0 : 0);
  else saveUrl();
}

function selectItem(id, f = 0) {
  const it = S.P.items.find((i) => i.id === id);
  if (!it) return;
  if (S.item?.id !== id) {
    S.selSeg = null; S.inT = null; S.outT = null;
  }
  S.selBox = null;
  S.item = it;
  S.playing = false;
  $('#playBtn').innerHTML = icon('play', 18);
  stage.load(S.P.id, it, f);
  S.f = stage.f;
  if (isVideo()) timeline.setDuration(it.duration || it.frames / fps());
  loadCur();
  renderAll();
  renderTimeline();
  saveUrl();
}

async function removeItem(it) {
  const segs = S.P.segments.filter((s) => s.item === it.id).length;
  const boxes = itemFrames(it.id).reduce((n, r) => n + r.boxes.length, 0);
  const ok = await confirmDialog({
    title: `Remove "${it.name}" from this project?`,
    body: `${segs || boxes ? `Its ${plural(segs, 'clip')} and ${plural(boxes, 'box', 'boxes')} are deleted. ` : ''}`
      + (it.src?.startsWith('uploads/') ? 'The video stays in SightWatch uploads.' : 'The file uploaded to this project is deleted.'),
    confirmLabel: 'Remove', danger: true,
  });
  if (!ok) return;
  await flush();
  try {
    await lapi.delItem(S.P.id, it.id);
  } catch (e) {
    if (e.status !== 404) { note("Couldn't remove it", 'danger', e.message); return; }
  }
  S.P.items = S.P.items.filter((x) => x.id !== it.id);
  S.P.segments = S.P.segments.filter((s) => s.item !== it.id);
  for (const k of [...frameIdx.keys()]) if (k.startsWith(`${it.id}:`)) frameIdx.delete(k);
  if (S.item?.id === it.id) {
    stage.unload();
    S.item = null;
    S.cur = null;
    const next = S.P.items[0];
    if (next) { selectItem(next.id); return; }
  }
  renderAll();
}

async function uploadFiles(files) {
  if (!S.P) { note('Create a project first.'); return; }
  const ok = [...files].filter((f) => /\.(mp4|avi|mov|mkv|webm|m4v|jpe?g|png|bmp|webp)$/i.test(f.name));
  if (ok.length < files.length) note(`${files.length - ok.length} file(s) skipped: only videos and images can be added.`);
  const pid = S.P.id;
  for (const file of ok) {
    const u = { name: file.name, progress: 0 };
    S.uploading.push(u);
    renderMedia();
    try {
      const item = await uploadFile(pid, file, (p) => { u.progress = p; renderMedia(); });
      if (S.P?.id === pid) {
        S.P.items.push(item);
        if (!S.item) selectItem(item.id);
      }
    } catch (e) {
      note(`"${file.name}" couldn't be added`, 'danger', e.message);
    }
    S.uploading = S.uploading.filter((x) => x !== u);
    renderMedia();
  }
}

let urlTimer = 0;
function saveUrl() {
  clearTimeout(urlTimer);
  urlTimer = setTimeout(() => {
    const q = new URLSearchParams();
    if (S.P) q.set('p', S.P.id);
    if (S.item) q.set('i', S.item.id);
    if (S.item && isVideo()) q.set('f', String(S.f));
    history.replaceState(null, '', `/label${q.toString() ? `?${q}` : ''}`);
  }, 300);
}

// ============================================================ dialogs
const dlg = $('#labDialog');

function showDialog(title, body, foot, cls = '') {
  dlg.className = `dialog ${cls}`;
  dlg.replaceChildren(h('form', { method: 'dialog', class: 'dialog-form', onsubmit: (e) => e.preventDefault() },
    h('header', { class: 'dialog-head' }, h('h2', null, title),
      h('button', { class: 'icon-btn sm', type: 'button', 'aria-label': 'Close', html: icon('x', 16), onclick: () => dlg.close() })),
    h('div', { class: 'dialog-body' }, body),
    foot ? h('footer', { class: 'dialog-foot' }, foot) : null));
  if (!dlg.open) dlg.showModal();
}

function newProjectDialog() {
  const name = h('input', { class: 'input', placeholder: 'e.g. Smoking at building entrances', maxlength: 60, required: true });
  const labels = h('input', { class: 'input', placeholder: 'e.g. smoking, normal', maxlength: 400 });
  const err = h('div', { class: 'form-error', hidden: true });
  const create = h('button', { class: 'btn primary', type: 'submit' }, 'Create project');
  const submit = async () => {
    err.hidden = true;
    create.disabled = true;
    try {
      const P = await lapi.create(name.value, labels.value.split(',').map((s) => s.trim()).filter(Boolean));
      dlg.close();
      await loadProjects();
      openProject(P.id);
    } catch (e) {
      err.textContent = e.message;
      err.hidden = false;
    }
    create.disabled = false;
  };
  showDialog('New labelling project', [
    h('label', { class: 'field' }, h('span', { class: 'field-label' }, 'Project name'), name),
    h('label', { class: 'field' }, h('span', { class: 'field-label' }, 'Labels'), labels,
      h('span', { class: 'field-hint' }, 'What the model should learn, separated by commas. Include a "normal" label for ordinary footage if you\'re training a classifier. You can add more later.')),
    err,
  ], [h('button', { class: 'btn ghost', type: 'button', onclick: () => dlg.close() }, 'Cancel'), create]);
  dlg.querySelector('form').addEventListener('submit', submit);
  name.focus();
}

function renameProjectDialog() {
  const name = h('input', { class: 'input', value: S.P.name, maxlength: 60 });
  const save = h('button', { class: 'btn primary', type: 'submit' }, 'Rename');
  showDialog('Rename project', [h('label', { class: 'field' }, h('span', { class: 'field-label' }, 'Project name'), name)],
    [h('button', { class: 'btn ghost', type: 'button', onclick: () => dlg.close() }, 'Cancel'), save], 'sm');
  dlg.querySelector('form').addEventListener('submit', async () => {
    try {
      const P = await lapi.patch(S.P.id, { name: name.value });
      S.P.name = P.name;
      const p = S.projects.find((x) => x.id === P.id);
      if (p) p.name = P.name;
      renderProjects();
      dlg.close();
    } catch (e) { note("Couldn't rename", 'danger', e.message); }
  });
  name.focus();
  name.select();
}

async function deleteProject() {
  const n = S.P.items.length;
  const ok = await confirmDialog({
    title: `Delete the project "${S.P.name}"?`,
    body: `All its labels, clips, boxes and exports are deleted${n ? `, with the files uploaded to it` : ''}. Videos picked from SightWatch uploads stay. This can't be undone.`,
    confirmLabel: 'Delete project', danger: true,
  });
  if (!ok) return;
  pending.clear();
  try {
    await lapi.remove(S.P.id);
  } catch (e) { note("Couldn't delete the project", 'danger', e.message); return; }
  localStorage.removeItem('sw.label.project');
  stage.unload();
  S.P = null; S.item = null; S.cur = null;
  await loadProjects();
  if (S.projects.length) openProject(S.projects[0].id);
  else showWelcome();
}

async function pickUploadsDialog() {
  let uploads;
  try {
    ({ uploads } = await lapi.uploads());
  } catch (e) { note("Couldn't list uploads", 'danger', e.message); return; }
  const have = new Set(S.P.items.map((i) => i.src));
  const checks = [];
  const rows = uploads.map((u) => {
    const added = have.has(`uploads/${u.file}`);
    const cb = h('input', { type: 'checkbox', value: u.file, disabled: added });
    checks.push(cb);
    return h('label', { class: 'check-row' }, cb, h('span', null, u.name,
      h('small', null, `${fmtBytes(u.bytes)} · ${new Date(u.mtime * 1000).toLocaleString()}${added ? ' · already in this project' : ''}`)));
  });
  const add = h('button', { class: 'btn primary', type: 'submit' }, 'Add selected');
  showDialog('Add videos from SightWatch uploads', [
    h('p', { class: 'lab-hint' }, 'These are the videos uploaded for the camera wall. They are used where they are, without copying.'),
    h('div', { class: 'upl-list' }, rows.length ? rows : h('div', { class: 'lab-empty-note' }, 'No uploads yet.')),
  ], [h('button', { class: 'btn ghost', type: 'button', onclick: () => dlg.close() }, 'Cancel'), add], 'wide');
  dlg.querySelector('form').addEventListener('submit', async () => {
    const files = checks.filter((c) => c.checked).map((c) => c.value);
    if (!files.length) { dlg.close(); return; }
    add.disabled = true;
    add.textContent = 'Adding…';
    let first = null;
    for (const f of files) {
      try {
        const it = await lapi.link(S.P.id, f);
        S.P.items.push(it);
        first = first || it;
      } catch (e) { note(`Couldn't add ${f}`, 'danger', e.message); }
    }
    dlg.close();
    if (first && !S.item) selectItem(first.id);
    renderMedia();
  });
}

function helpDialog() {
  const k = (keys, what) => [h('span', null, ...keys.map((x) => h('kbd', null, x))), h('span', null, what)];
  showDialog('Keyboard shortcuts', [h('div', { class: 'shortcut-grid' },
    k(['Space'], 'Play / pause'),
    k(['←', '→'], 'Previous / next frame'),
    k(['Shift', '←', '→'], 'Skip back / forward by the skip size (set beside the skip buttons)'),
    k(['C'], 'Copy boxes forward on / off: stepping to an empty frame copies the boxes you left'),
    k(['Home', 'End'], 'First / last frame'),
    k(['I'], 'Clip starts here (or move the selected clip\'s start)'),
    k(['O'], 'Clip ends here (or move the selected clip\'s end)'),
    k(['Enter'], 'Save the clip (then mark the next one: a video can have any number)'),
    k(['N'], 'New clip (leave the selected clip without changing it)'),
    k(['1', '…', '9'], 'Pick a label (also relabels the selected box or clip)'),
    k(['Delete'], 'Delete the selected box'),
    k(['E'], 'Mark the frame "nothing to box here"'),
    k(['[', ']'], 'Previous / next annotated frame'),
    k(['PgUp', 'PgDn'], 'Previous / next video or image'),
    k(['Ctrl', 'Z'], 'Undo a box or frame-label change'),
    k(['Esc'], 'Cancel the clip / deselect'),
    k(['wheel'], 'Zoom the picture in / out where the mouse points (also + and −)'),
    k(['right-drag'], 'Move around a zoomed picture (also middle-drag or Alt + drag)'),
    k(['0'], 'Fit the whole picture again'),
    k(['Ctrl', 'wheel'], 'Zoom the timeline (on the timeline)'),
  )], null);
}

// ------------------------------------------------------------ export
let exportPoll = 0;

async function exportDialog() {
  if (!S.P) return;
  await flush();
  const segs = S.P.segments.length;
  let boxes = 0, tagged = 0;
  for (const r of frameIdx.values()) { boxes += r.boxes.length; tagged += r.tags.length ? 1 : 0; }
  const fmt = (key, title, desc, avail, why) => {
    const cb = h('input', { type: 'checkbox', name: 'fmt', value: key, checked: avail, disabled: !avail });
    return h('label', { class: 'check-row' }, cb, h('span', null, h('b', null, title), h('small', null, avail ? desc : why)));
  };
  const name = h('input', { class: 'input', value: S.P.name, maxlength: 48 });
  const val = h('input', { class: 'input', type: 'number', min: 0, max: 50, step: 5, value: 20 });
  const ffps = h('input', { class: 'input', type: 'number', min: 0.5, max: 30, step: 0.5, value: 2 });
  const pad = h('input', { class: 'input', type: 'number', min: 0, max: 100, step: 5, value: 10 });
  const status = h('div', { class: 'field' });
  const history = h('div', { class: 'field' });
  const start = h('button', { class: 'btn primary', type: 'submit', html: `${icon('download', 15)}<span>Export dataset</span>` });
  const cancel = h('button', { class: 'btn ghost', type: 'button', hidden: true }, 'Cancel export');
  showDialog('Export a training dataset', [
    h('p', { class: 'lab-hint' }, `${plural(S.P.items.length, 'video or image', 'videos or images')}, ${plural(segs, 'clip')}, ${plural(boxes, 'box', 'boxes')}, ${plural(tagged, 'labelled frame')}.`),
    h('div', { class: 'field' }, h('span', { class: 'field-label' }, 'Include'),
      fmt('detect', 'Object detection (YOLO)', 'Frames with boxes, plus frames marked "nothing to box". Trains a detector that finds and boxes things.', boxes > 0, 'Draw boxes to enable this.'),
      fmt('clips', 'Video clips', 'Each trimmed clip as an .mp4 in a folder per label. Trains video classifiers like the vandalism model (VideoMAE).', segs > 0, 'Trim clips to enable this.'),
      fmt('frames', 'Frames', 'Still frames from each clip (at the rate below) and frames with whole-frame labels, in a folder per label. Trains image classifiers.', segs > 0 || tagged > 0, 'Trim clips or label whole frames to enable this.'),
      fmt('crops', 'Box crops', 'The inside of every box, in a folder per label. Trains crop classifiers like the smoking model.', boxes > 0, 'Draw boxes to enable this.')),
    h('div', { class: 'form-grid' },
      h('label', { class: 'field' }, h('span', { class: 'field-label' }, 'Dataset name'), name),
      h('label', { class: 'field' }, h('span', { class: 'field-label' }, 'Held out for testing (%)'), val,
        h('span', { class: 'field-hint' }, 'Split by video, never by frame')),
      h('label', { class: 'field' }, h('span', { class: 'field-label' }, 'Frames per second from clips'), ffps),
      h('label', { class: 'field' }, h('span', { class: 'field-label' }, 'Extra space around crops (%)'), pad)),
    status,
    h('div', { class: 'field' }, h('span', { class: 'field-label' }, 'Train it in Colab'),
      h('ol', { class: 'steps' },
        h('li', null, 'Download the zip below and upload it to a folder in your Google Drive.'),
        h('li', null, 'Open the training notebook in Colab (File › Upload notebook), with a GPU runtime.'),
        h('li', null, 'Set DATASET_ZIP to the zip\'s path in Drive and TASK to what you want to train, then Run all.'),
        h('li', null, 'The trained model is saved back to Drive.')),
      h('a', { class: 'btn sm', href: lapi.notebookUrl, download: 'SightWatch_Train.ipynb', html: `${icon('download', 14)}<span>Download training notebook</span>` })),
    history,
  ], [cancel, h('button', { class: 'btn ghost', type: 'button', onclick: () => dlg.close() }, 'Close'), start], 'wide');

  const pid = S.P.id;
  const renderStatus = (st) => {
    const job = st.job;
    const parts = [];
    if (job && job.state === 'running') {
      parts.push(h('span', { class: 'field-label' }, `Exporting… ${Math.round((job.progress || 0) * 100)}%`),
        h('div', { class: 'progress' }, h('div', { class: 'progress-fill', style: { width: `${Math.round((job.progress || 0) * 100)}%` } })),
        h('span', { class: 'field-hint' }, job.message || ''));
    } else if (job && job.state === 'error') {
      parts.push(h('div', { class: 'form-error' }, job.message));
    } else if (job && job.state === 'done' && job.report) {
      parts.push(h('span', { class: 'field-label' }, `Ready: ${job.file} (${fmtBytes(job.bytes || 0)})`), reportTable(job.report),
        h('a', { class: 'btn primary sm', href: lapi.exportUrl(pid, job.file), download: job.file, html: `${icon('download', 14)}<span>Download zip</span>` }));
      if (job.report.warnings?.length) parts.push(h('ul', { class: 'warn-list' }, job.report.warnings.map((w) => h('li', null, w))));
    }
    status.replaceChildren(...parts);
    const running = job && job.state === 'running';
    start.disabled = running;
    cancel.hidden = !running;
    const ex = st.exports || [];
    history.replaceChildren(...(ex.length ? [h('span', { class: 'field-label' }, 'Exports of this project'),
      ...ex.map((e) => h('div', { class: 'export-row' },
        h('span', { html: icon('layers', 14) }),
        h('span', { class: 'grow mono', title: e.file }, e.file),
        h('span', { class: 'muted' }, fmtBytes(e.bytes)),
        h('a', { class: 'btn xs', href: lapi.exportUrl(pid, e.file), download: e.file }, 'Download'),
        h('button', { class: 'btn xs danger-ghost', type: 'button', onclick: async () => {
          if (!(await confirmDialog({ title: 'Delete this export?', body: e.file, confirmLabel: 'Delete', danger: true }))) { dlg.open || exportDialog(); return; }
          try { await lapi.exportDelete(pid, e.file); } catch (err) { note("Couldn't delete", 'danger', err.message); }
          if (!dlg.open) exportDialog(); else poll();
        } }, 'Delete')))] : []));
    return running;
  };
  const poll = async () => {
    clearTimeout(exportPoll);
    if (!dlg.open) return;
    try {
      const st = await lapi.exportStatus(pid);
      if (renderStatus(st)) exportPoll = setTimeout(poll, 600);
    } catch (e) {
      status.replaceChildren(h('div', { class: 'form-error' }, e.message));
    }
  };
  dlg.addEventListener('close', () => clearTimeout(exportPoll), { once: true });
  cancel.addEventListener('click', async () => { await lapi.exportCancel(pid).catch(() => {}); poll(); });
  dlg.querySelector('form').addEventListener('submit', async () => {
    const formats = [...dlg.querySelectorAll('input[name=fmt]:checked')].map((c) => c.value);
    if (!formats.length) { note('Pick at least one thing to include.'); return; }
    try {
      await lapi.exportStart(pid, {
        name: name.value.trim() || S.P.name, formats,
        val: Math.min(50, Math.max(0, +val.value || 0)) / 100,
        frame_fps: Math.min(30, Math.max(0.5, +ffps.value || 2)),
        crop_pad: Math.min(100, Math.max(0, +pad.value || 0)) / 100,
      });
    } catch (e) {
      status.replaceChildren(h('div', { class: 'form-error' }, e.message));
      return;
    }
    poll();
  });
  poll();
}

function reportTable(rep) {
  const TITLES = { detect: 'Detection', clips: 'Clips', frames: 'Frames', crops: 'Crops' };
  const rows = [];
  for (const [fmt, sp] of Object.entries(rep.counts || {})) {
    const labels = [...new Set([...Object.keys(sp.train || {}), ...Object.keys(sp.val || {})])];
    labels.forEach((l, i) => rows.push(h('tr', null,
      h('td', null, i === 0 ? TITLES[fmt] || fmt : ''), h('td', null, l),
      h('td', { class: 'n' }, String(sp.train?.[l] || 0)), h('td', { class: 'n' }, String(sp.val?.[l] || 0)))));
  }
  return h('table', { class: 'report-table' },
    h('thead', null, h('tr', null, h('th', null, ''), h('th', null, ''), h('th', null, 'Train'), h('th', null, 'Test'))),
    h('tbody', null, rows));
}

// ============================================================ welcome
function showWelcome() {
  $('#labBody').hidden = true;
  const w = $('#welcome');
  w.hidden = false;
  renderProjects();
  w.replaceChildren(h('div', { class: 'welcome-card' },
    h('h1', null, 'Label studio'),
    h('p', null, 'Make training data for new models from your own footage.'),
    h('ol', { class: 'welcome-steps' },
      h('li', null, 'Create a project and name the things to learn (e.g. "smoking", "normal").'),
      h('li', null, 'Add videos or images: upload them, or pick ones already in SightWatch.'),
      h('li', null, 'Trim videos into labelled clips, and/or draw labelled boxes on frames.'),
      h('li', null, 'Export a dataset zip, put it in Google Drive, and train it with the Colab notebook.')),
    h('div', null, h('button', { class: 'btn primary', onclick: newProjectDialog, html: `${icon('plus', 15)}<span>New project</span>` }))));
}

// ============================================================ wiring
function bind() {
  $('#newProjectBtn').innerHTML = `${icon('plus', 14)}<span>New project</span>`;
  $('#projectMenuBtn').innerHTML = icon('more', 16);
  $('#helpBtn').innerHTML = icon('keyboard', 18);
  $('#liveLink').innerHTML = `${icon('camera', 15)}<span>Live view</span>`;
  $('#exportBtn').innerHTML = `${icon('download', 15)}<span>Export</span>`;
  $('#addMediaBtn').innerHTML = `${icon('plus', 13)}<span>Add</span>`;
  $('#playBtn').innerHTML = icon('play', 18);
  $('#stepBackBtn').innerHTML = icon('stepBack', 15);
  $('#stepFwdBtn').innerHTML = icon('stepFwd', 15);
  $('.trim-icon').innerHTML = icon('scissors', 16);

  $('#newProjectBtn').addEventListener('click', newProjectDialog);
  $('#projectSel').addEventListener('change', (e) => openProject(e.target.value));
  $('#projectMenuBtn').addEventListener('click', (e) => openMenu(e.currentTarget, [
    { label: 'Rename project', icon: 'edit', onClick: renameProjectDialog },
    { label: 'Delete project', icon: 'trash', danger: true, onClick: deleteProject },
  ]));
  $('#helpBtn').addEventListener('click', helpDialog);
  $('#exportBtn').addEventListener('click', exportDialog);
  $('#addMediaBtn').addEventListener('click', (e) => openMenu(e.currentTarget, [
    { label: 'Upload videos or images…', icon: 'upload', onClick: () => $('#fileInput').click() },
    { label: 'From SightWatch uploads…', icon: 'film', onClick: pickUploadsDialog },
  ]));
  $('#fileInput').addEventListener('change', (e) => { uploadFiles(e.target.files); e.target.value = ''; });

  $('#playBtn').addEventListener('click', () => stage.toggle());
  $('#stepBackBtn').addEventListener('click', () => stepBy(-1));
  $('#stepFwdBtn').addEventListener('click', () => stepBy(1));
  $('#skipBackBtn').addEventListener('click', () => stepBy(-skipFrames()));
  $('#skipFwdBtn').addEventListener('click', () => stepBy(skipFrames()));
  $('#skipSel').addEventListener('change', (e) => { setSkip(e.target.value); e.target.blur(); });
  $('#carryChk').addEventListener('change', (e) => { setCarry(e.target.checked); e.target.blur(); });
  if (![...$('#skipSel').options].some((o) => o.value === S.skip)) S.skip = 's1';
  setSkip(S.skip);
  setCarry(S.carry);
  $('#rateSel').addEventListener('change', (e) => stage.setRate(+e.target.value));
  $('#zoomInBtn').addEventListener('click', () => timeline.setZoom(timeline.zoom * 2));
  $('#zoomOutBtn').addEventListener('click', () => timeline.setZoom(timeline.zoom / 2));
  $('#markInBtn').addEventListener('click', markIn);
  $('#markOutBtn').addEventListener('click', markOut);
  $('#saveClipBtn').addEventListener('click', saveClip);
  $('#trimCancelBtn').addEventListener('click', clearTrim);
  $('#newClipBtn').addEventListener('click', newClip);
  $('#segDeleteBtn').addEventListener('click', () => S.selSeg && deleteSeg(S.selSeg));
  $('#emptyBtn').addEventListener('click', toggleEmpty);
  $('#classAddForm').addEventListener('submit', async (e) => {
    e.preventDefault();
    const input = $('#classAddInput');
    const v = input.value.trim();
    if (!v) return;
    if (await saveClasses([...classes(), { name: v }])) {
      input.value = '';
      const c = classes().find((x) => x.name.toLowerCase() === v.toLowerCase());
      if (c) setActive(c.id, false);
    }
  });

  // drag and drop files anywhere
  let depth = 0;
  const overlay = $('#dropOverlay');
  const hasFiles = (e) => [...(e.dataTransfer?.types || [])].includes('Files');
  window.addEventListener('dragenter', (e) => { if (hasFiles(e) && S.P) { depth++; overlay.hidden = false; e.preventDefault(); } });
  window.addEventListener('dragover', (e) => { if (hasFiles(e)) e.preventDefault(); });
  window.addEventListener('dragleave', () => { depth = Math.max(0, depth - 1); if (!depth) overlay.hidden = true; });
  window.addEventListener('drop', (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    depth = 0;
    overlay.hidden = true;
    if (S.P) uploadFiles(e.dataTransfer.files);
  });

  document.addEventListener('keydown', onKey);
}

function onKey(e) {
  if (e.target.closest?.('input, select, textarea') || document.querySelector('dialog[open]')) return;
  if (!S.P || !S.item) {
    if (e.key === '?') helpDialog();
    return;
  }
  const k = e.key;
  if ((e.ctrlKey || e.metaKey) && k.toLowerCase() === 'z') { e.preventDefault(); doUndo(); return; }
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  const big = e.shiftKey ? skipFrames() : 1;
  const act = {
    ' ': () => stage.toggle(),
    ArrowLeft: () => stepBy(-big),
    ArrowRight: () => stepBy(big),
    c: () => { setCarry(!S.carry); note(`Copy boxes forward: ${S.carry ? 'on' : 'off'}`); },
    C: () => { setCarry(!S.carry); note(`Copy boxes forward: ${S.carry ? 'on' : 'off'}`); },
    Home: () => stage.seek(0),
    End: () => stage.seek(S.item.frames - 1),
    i: markIn, I: markIn, o: markOut, O: markOut,
    Enter: saveClip,
    n: newClip, N: newClip,
    Escape: () => {
      if (S.selBox) { S.selBox = null; stage.select(null); renderBoxList(); } else clearTrim();
    },
    Delete: deleteSelectedBox,
    Backspace: deleteSelectedBox,
    e: toggleEmpty, E: toggleEmpty,
    '[': () => jumpKey(-1),
    ']': () => jumpKey(1),
    PageUp: () => jumpItem(-1),
    PageDown: () => jumpItem(1),
    '?': helpDialog,
    0: () => stage.resetZoom(),
    '+': () => stage.zoomBy(1.5), '=': () => stage.zoomBy(1.5),
    '-': () => stage.zoomBy(1 / 1.5),
  }[k];
  if (act) {
    e.preventDefault();
    act();
    return;
  }
  if (/^[1-9]$/.test(k)) {
    const c = classes()[+k - 1];
    if (c) { e.preventDefault(); setActive(c.id); }
  }
}

function jumpKey(dir) {
  const rows = itemFrames(S.item.id);
  const f = curF();
  const r = dir > 0 ? rows.find((x) => x.f > f) : [...rows].reverse().find((x) => x.f < f);
  if (r) stage.seek(r.f);
  else note(dir > 0 ? 'No annotated frames after this one.' : 'No annotated frames before this one.');
}

function jumpItem(dir) {
  const i = S.P.items.findIndex((x) => x.id === S.item.id);
  const n = S.P.items[i + dir];
  if (n) selectItem(n.id);
}

async function boot() {
  bind();
  try {
    await loadProjects();
  } catch (e) {
    note("Couldn't load projects", 'danger', e.message);
    return;
  }
  const q = new URLSearchParams(location.search);
  const want = q.get('p') || localStorage.getItem('sw.label.project');
  const p = S.projects.find((x) => x.id === want) || S.projects[0];
  if (p) openProject(p.id, q.get('i'), +(q.get('f') || 0));
  else showWelcome();
}

boot();
