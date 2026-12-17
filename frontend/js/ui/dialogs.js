// Confirm dialog + floating context menu.
import { icon } from '../icons.js';
import { h, esc } from '../util.js';

/** Promise<boolean>; uses the native <dialog> (focus trap, Esc to cancel). */
export function confirmDialog({ title, body, confirmLabel = 'Confirm', danger = false }) {
  const dlg = document.getElementById('confirmDialog');
  dlg.innerHTML = `
    <form method="dialog" class="dialog-form">
      <header class="dialog-head"><h2>${esc(title)}</h2></header>
      <div class="dialog-body"><p class="confirm-text">${esc(body || '')}</p></div>
      <footer class="dialog-foot">
        <button class="btn ghost" value="cancel">Cancel</button>
        <button class="btn ${danger ? 'danger' : 'primary'}" value="ok">${esc(confirmLabel)}</button>
      </footer>
    </form>`;
  return new Promise((resolve) => {
    dlg.addEventListener('close', () => resolve(dlg.returnValue === 'ok'), { once: true });
    dlg.returnValue = '';
    dlg.showModal();
    dlg.querySelector(`button[value="${danger ? 'cancel' : 'ok'}"]`).focus();
  });
}

let openMenuEl = null;

export function closeMenu() {
  if (openMenuEl) {
    openMenuEl.remove();
    openMenuEl = null;
  }
}

/** items: [{label, icon, onClick, danger, disabled} | 'sep'] */
export function openMenu(anchor, items) {
  closeMenu();
  const menu = h('div', { class: 'menu', role: 'menu' });
  for (const it of items) {
    if (it === 'sep') {
      menu.append(h('div', { class: 'menu-sep' }));
      continue;
    }
    menu.append(h('button', {
      class: `menu-item${it.danger ? ' danger' : ''}`,
      role: 'menuitem',
      disabled: !!it.disabled,
      onclick: (e) => {
        e.stopPropagation();
        closeMenu();
        it.onClick?.();
      },
      html: `${it.icon ? icon(it.icon, 15) : ''}<span>${esc(it.label)}</span>`,
    }));
  }
  document.body.append(menu);
  const r = anchor.getBoundingClientRect();
  const mw = menu.offsetWidth, mh = menu.offsetHeight;
  let left = r.right - mw;
  let top = r.bottom + 6;
  if (left < 8) left = 8;
  if (top + mh > innerHeight - 8) top = Math.max(8, r.top - mh - 6);
  Object.assign(menu.style, { left: `${left}px`, top: `${top}px` });
  openMenuEl = menu;
  menu.querySelector('.menu-item:not([disabled])')?.focus();
}

document.addEventListener('pointerdown', (e) => {
  if (openMenuEl && !openMenuEl.contains(e.target)) closeMenu();
}, true);
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && openMenuEl) {
    closeMenu();
    e.stopPropagation();
  }
}, true);
window.addEventListener('blur', closeMenu);
window.addEventListener('resize', closeMenu);
