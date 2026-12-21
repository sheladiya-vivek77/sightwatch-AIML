// Draws a decoded frame + the AI overlay (boxes, skeletons, 3D HUD, alert banners) on a 2D canvas.
// Used inside the video worker (OffscreenCanvas) and, as a fallback, on the main thread.
// Overlay coordinates arrive normalised (0..1) so they are independent of the streamed size.

const STATE_COLOR = { normal: '#22c55e', falling: '#f59e0b', down: '#ef4444' };
const BONES = [[0, 1], [0, 2], [1, 3], [2, 4], [5, 6], [5, 7], [7, 9], [6, 8], [8, 10],
  [5, 11], [6, 12], [11, 12], [11, 13], [13, 15], [12, 14], [14, 16]];
const FONT_FAMILY = 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif';
const BG = '#05070a';

const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

/** Video rectangle inside a canvas for 'contain' (letterbox) or 'cover' (crop) fitting. */
export function fitRect(cw, ch, bw, bh, fit) {
  const s = fit === 'cover' ? Math.max(cw / bw, ch / bh) : Math.min(cw / bw, ch / bh);
  const w = Math.round(bw * s);
  const h = Math.round(bh * s);
  return { x: Math.round((cw - w) / 2), y: Math.round((ch - h) / 2), w, h };
}

/** Which alert banners an overlay message implies ('' when calm). */
export function overlayFlags(ov) {
  const f = [];
  if (ov && ov.fall && ov.fall.on && ov.fall.alert) f.push('fall');
  if (ov && ov.vandal && ov.vandal.flag) f.push('vandal');
  if (ov && ov.smoke && ov.smoke.flag) f.push('smoke');
  return f.join(',');
}

export function paint(ctx, cw, ch, bmp, ov, dpr, fit, topInset) {
  const r = fitRect(cw, ch, bmp.width, bmp.height, fit);
  if (r.x > 0 || r.y > 0) {
    ctx.fillStyle = BG;
    ctx.fillRect(0, 0, cw, ch);
  }
  ctx.drawImage(bmp, r.x, r.y, r.w, r.h);
  if (ov) drawOverlay(ctx, ov, r, dpr || 1, cw, ch, topInset || 0);
}

function drawOverlay(ctx, ov, r, dpr, cw, ch, topInset) {
  const fall = ov.fall;
  const smoke = ov.smoke;
  const vandal = ov.vandal;
  const hasFall = fall && (fall.hud || (fall.on && fall.people && fall.people.length));
  const hasSmoke = smoke && smoke.people && smoke.people.length;
  const flags = overlayFlags(ov);
  if (!hasFall && !hasSmoke && !flags) return;

  // visual scale: device pixels, a bit larger on big tiles, a bit smaller on tiny ones
  const k = dpr * clamp(r.w / dpr / 760, 0.8, 1.35);
  const X = (x) => r.x + x * r.w;
  const Y = (y) => r.y + y * r.h;

  ctx.save();
  ctx.lineJoin = 'round';
  ctx.lineCap = 'round';
  ctx.beginPath();
  ctx.rect(Math.max(0, r.x), Math.max(0, r.y), Math.min(cw, r.w), Math.min(ch, r.h));
  ctx.clip();

  if (fall && fall.hud) drawHud(ctx, fall.hud, X, Y, k);
  if (fall && fall.on && fall.people) {
    for (const p of fall.people) drawPerson(ctx, p, X, Y, k);
  }
  if (hasSmoke) {
    for (const p of smoke.people) drawSmoker(ctx, p, smoke.thr, X, Y, k);
  }

  if (vandal && vandal.flag) {
    ctx.strokeStyle = 'rgba(239, 68, 68, 0.95)';
    ctx.lineWidth = 5 * k;
    const vx = Math.max(0, r.x), vy = Math.max(0, r.y);
    ctx.strokeRect(vx + 2.5 * k, vy + 2.5 * k, Math.min(cw, r.w) - 5 * k, Math.min(ch, r.h) - 5 * k);
  }

  const banners = [];
  if (fall && fall.on && fall.alert) banners.push(['FALL DETECTED', '#dc2626']);
  if (vandal && vandal.flag) banners.push([`VANDALISM SUSPECTED  ${num(vandal.p)}`, '#dc2626']);
  if (smoke && smoke.flag) banners.push([`SMOKING DETECTED  ${num(smoke.c)}`, '#ea580c']);
  let by = Math.max(r.y, topInset * dpr) + 8 * dpr;
  for (const [text, color] of banners) {
    by += drawBanner(ctx, text, color, r.x + r.w / 2, by, dpr) + 6 * dpr;
  }
  ctx.restore();
}

const num = (v) => (typeof v === 'number' ? v.toFixed(2) : '–');

function drawPerson(ctx, p, X, Y, k) {
  const color = STATE_COLOR[p.s] || '#94a3b8';
  const [x1, y1, x2, y2] = p.b;
  const left = X(x1), top = Y(y1);
  const w = X(x2) - left, h = Y(y2) - top;

  if (p.k) {
    ctx.strokeStyle = 'rgba(34, 211, 238, 0.85)';
    ctx.lineWidth = 2 * k;
    ctx.beginPath();
    for (const [a, b] of BONES) {
      const A = p.k[a], B = p.k[b];
      if (!A || !B || A[2] < 0.4 || B[2] < 0.4 || A[0] <= 0 || B[0] <= 0) continue;
      ctx.moveTo(X(A[0]), Y(A[1]));
      ctx.lineTo(X(B[0]), Y(B[1]));
    }
    ctx.stroke();
    ctx.fillStyle = '#fde047';
    for (const q of p.k) {
      if (q[2] < 0.4 || q[0] <= 0) continue;
      ctx.beginPath();
      ctx.arc(X(q[0]), Y(q[1]), 2.4 * k, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  if (p.u) {
    ctx.strokeStyle = '#facc15';
    ctx.lineWidth = 1.5 * k;
    ctx.setLineDash([5 * k, 4 * k]);
    ctx.beginPath();
    ctx.moveTo(X(p.u[0][0]), Y(p.u[0][1]));
    ctx.lineTo(X(p.u[1][0]), Y(p.u[1][1]));
    ctx.stroke();
    ctx.setLineDash([]);
  }

  ctx.strokeStyle = color;
  ctx.lineWidth = (p.s === 'normal' ? 2 : 3) * k;
  ctx.strokeRect(left, top, w, h);
  if (p.l) label(ctx, p.l, left, top, color, p.s === 'down' ? '#fff' : '#0a0d12', k);
}

function drawSmoker(ctx, p, thr, X, Y, k) {
  // ok: confirmed smoker (alerting) · hit: over the threshold, not confirmed yet · sm: too small to alert
  const c = p.c || 0;
  const hit = p.hit != null ? p.hit : c >= (thr || 0.74);
  const ok = p.ok != null ? p.ok : hit;
  const color = ok ? '#ef4444' : hit ? '#f97316' : !p.sm && c >= 0.5 ? '#f59e0b' : '#94a3b8';
  const [x1, y1, x2, y2] = p.b;
  const left = X(x1), top = Y(y1);
  ctx.strokeStyle = color;
  ctx.lineWidth = (ok ? 3 : 2) * k;
  if (!ok) ctx.setLineDash(p.sm ? [2 * k, 4 * k] : [6 * k, 4 * k]);
  ctx.strokeRect(left, top, X(x2) - left, Y(y2) - top);
  ctx.setLineDash([]);
  label(ctx, `smoke ${c.toFixed(2)}${p.sm ? ' · small' : ''}`, left, top, color, ok ? '#fff' : '#0a0d12', k);
}

function drawHud(ctx, hud, X, Y, k) {
  const poly = (pts) => {
    ctx.beginPath();
    pts.forEach((p, i) => (i ? ctx.lineTo(X(p[0]), Y(p[1])) : ctx.moveTo(X(p[0]), Y(p[1]))));
    ctx.closePath();
  };
  if (hud.floor && hud.floor.length === 4) {
    poly(hud.floor);
    ctx.fillStyle = 'rgba(34, 211, 238, 0.10)';
    ctx.fill();
    ctx.strokeStyle = '#22d3ee';
    ctx.lineWidth = 2 * k;
    ctx.stroke();
  }
  if (hud.grid && hud.grid.length) {
    ctx.strokeStyle = 'rgba(34, 211, 238, 0.35)';
    ctx.lineWidth = 1.2 * k;
    ctx.setLineDash([5 * k, 4 * k]);
    ctx.beginPath();
    for (const g of hud.grid) {
      ctx.moveTo(X(g[0]), Y(g[1]));
      ctx.lineTo(X(g[2]), Y(g[3]));
    }
    ctx.stroke();
    ctx.setLineDash([]);
  }
  if (hud.top && hud.top.length === 4) {
    poly(hud.top);
    ctx.strokeStyle = '#a78bfa';
    ctx.lineWidth = 1.8 * k;
    ctx.stroke();
    if (hud.floor && hud.floor.length === 4) {
      ctx.strokeStyle = '#60a5fa';
      ctx.beginPath();
      for (let i = 0; i < 4; i++) {
        ctx.moveTo(X(hud.floor[i][0]), Y(hud.floor[i][1]));
        ctx.lineTo(X(hud.top[i][0]), Y(hud.top[i][1]));
      }
      ctx.stroke();
    }
  }
  const ax = hud.axes;
  if (ax && ax.origin) {
    const o = ax.origin;
    for (const [key, color] of [['x', '#ef4444'], ['y', '#22c55e'], ['z', '#3b82f6']]) {
      const p = ax[key];
      if (!p) continue;
      ctx.strokeStyle = color;
      ctx.lineWidth = 2.5 * k;
      ctx.beginPath();
      ctx.moveTo(X(o[0]), Y(o[1]));
      ctx.lineTo(X(p[0]), Y(p[1]));
      ctx.stroke();
      ctx.font = `700 ${Math.round(11 * k)}px ${FONT_FAMILY}`;
      ctx.fillStyle = color;
      ctx.fillText(key.toUpperCase(), X(p[0]) + 4 * k, Y(p[1]) - 4 * k);
    }
  }
}

function label(ctx, text, x, y, bg, fg, k) {
  ctx.font = `600 ${Math.round(11 * k)}px ${FONT_FAMILY}`;
  const pad = 4 * k;
  const th = 16 * k;
  const tw = ctx.measureText(text).width + pad * 2;
  const ty = y - th < 0 ? y : y - th;
  ctx.fillStyle = bg;
  ctx.fillRect(x, ty, tw, th);
  ctx.fillStyle = fg;
  ctx.textBaseline = 'middle';
  ctx.textAlign = 'left';
  ctx.fillText(text, x + pad, ty + th / 2 + 0.5 * k);
}

function drawBanner(ctx, text, color, cx, y, dpr) {
  const s = dpr;
  ctx.font = `700 ${Math.round(12.5 * s)}px ${FONT_FAMILY}`;
  const tw = ctx.measureText(text).width;
  const padX = 12 * s;
  const hgt = 26 * s;
  const w = tw + padX * 2;
  const x = cx - w / 2;
  ctx.fillStyle = color;
  ctx.shadowColor = 'rgba(0,0,0,0.45)';
  ctx.shadowBlur = 8 * s;
  ctx.beginPath();
  if (ctx.roundRect) ctx.roundRect(x, y, w, hgt, 6 * s);
  else ctx.rect(x, y, w, hgt);
  ctx.fill();
  ctx.shadowBlur = 0;
  ctx.shadowColor = 'transparent';
  ctx.fillStyle = '#fff';
  ctx.textBaseline = 'middle';
  ctx.textAlign = 'left';
  ctx.fillText(text, x + padX, y + hgt / 2 + 0.5 * s);
  return hgt;
}
