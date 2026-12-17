// Toast notifications (bottom-right stack, newest on top, auto-dismiss, max 5 visible).
import { icon } from '../icons.js';
import { h } from '../util.js';

const MAX = 5;
const TONE_ICON = { success: 'check', info: 'info', warning: 'alert', danger: 'alert', critical: 'alert' };

/**
 * toast({tone, title, body, meta, image, actions: [{label, onClick, primary}], timeout})
 * Returns a function that dismisses the toast.
 */
export function toast({ tone = 'info', title, body, meta, image, actions = [], timeout = 6000 } = {}) {
  const root = document.getElementById('toasts');
  if (!root) return () => {};
  let timer = 0;
  const el = h('div', { class: `toast tone-${tone}`, role: tone === 'critical' || tone === 'danger' ? 'alert' : 'status' });
  const dismiss = () => {
    clearTimeout(timer);
    if (!el.isConnected) return;
    el.classList.add('leaving');
    setTimeout(() => el.remove(), 180);
  };

  // Native append() would render a null child as the text "null"; skip the optional parts instead.
  el.append(...[
    h('div', { class: 'toast-icon', html: icon(TONE_ICON[tone] || 'info', 18) }),
    h('div', { class: 'toast-body' },
      title ? h('div', { class: 'toast-title' }, title) : null,
      body ? h('div', { class: 'toast-text' }, body) : null,
      meta ? h('div', { class: 'toast-meta' }, meta) : null,
      actions.length ? h('div', { class: 'toast-actions' },
        actions.map((a) => h('button', {
          class: `btn xs ${a.primary ? 'primary' : 'ghost'}`,
          onclick: () => { a.onClick?.(); dismiss(); },
        }, a.label))) : null),
    image ? h('img', { class: 'toast-thumb', src: image, alt: '', loading: 'lazy', onerror: (e) => e.target.remove() }) : null,
    h('button', { class: 'toast-close', 'aria-label': 'Dismiss', html: icon('x', 14), onclick: dismiss }),
  ].filter(Boolean));

  el.addEventListener('mouseenter', () => clearTimeout(timer));
  el.addEventListener('mouseleave', () => {
    if (timeout) timer = setTimeout(dismiss, 2500);
  });

  root.prepend(el);
  while (root.children.length > MAX) root.lastElementChild.remove();
  if (timeout) timer = setTimeout(dismiss, timeout);
  return dismiss;
}
