// What opens over the page: popovers and menus, dialogs, and toasts.

import { h } from './dom.js';
import { icon } from './icons.js';

/** The popover that is open: { el, close }, or null. */
let open = null;

export const popoverOpen = () => !!open;
export const closePopover = () => open?.close();

/**
 * Shows `content` in a popover next to `anchor`, an element, a rectangle or a point { x, y }, which
 * it lies under, or over where there is no room. It closes on Escape, on a click elsewhere (not if
 * `modal`), and for the next one.
 */
export function popover(anchor, content, { align = 'start', className, modal = false, onClose } = {}) {
  // Measured first: the anchor may be in the popover that closes for this one.
  const at = anchor instanceof Element ? anchor.getBoundingClientRect() : DOMRect.fromRect(anchor);
  closePopover();
  const el = h('div', { class: ['pop', className], role: 'dialog' }, content);
  document.body.append(el);
  const place = () => {
    const { offsetWidth: width, offsetHeight: height } = el;
    const x = { start: at.left, center: (at.left + at.right - width) / 2, end: at.right - width }[align];
    const under = at.bottom + 6;
    const y = under + height > innerHeight - 8 ? Math.max(8, at.top - height - 6) : under;
    el.style.left = `${Math.max(8, Math.min(x, innerWidth - width - 8))}px`;
    el.style.top = `${y}px`;
  };
  place();
  // What it holds may change, and its size with it.
  const size = new ResizeObserver(place);
  size.observe(el);

  const listening = new AbortController();
  const close = () => {
    open = null;
    listening.abort();
    size.disconnect();
    el.remove();
    onClose?.();
  };
  open = { el, close };
  // Capturing, these do not hear the press or the key that opened it: it is on its way back up.
  const options = { capture: true, signal: listening.signal };
  window.addEventListener('resize', close, options);
  document.addEventListener('keydown', closeOnEscape(close), options);
  if (modal) return;
  const inAnchor = (target) => anchor instanceof Element && anchor.contains(target);
  document.addEventListener('pointerdown', (e) => {
    if (!el.contains(e.target) && !inAnchor(e.target)) close();
  }, options);
}

const closeOnEscape = (close) => (e) => {
  if (e.key !== 'Escape') return;
  e.stopPropagation();
  close();
};

/** A menu, of items { label, icon, sub, onClick, checked, disabled }, headings { head } and lines ('sep'). */
export function menu(anchor, items, options) {
  const list = h('div', { role: 'menu' }, items.map((it) => {
    if (it === 'sep') return h('div', { class: 'menu-sep' });
    if (it.head) return h('div', { class: 'menu-head' }, it.head);
    return h('button', {
      class: ['menu-item', it.checked && 'checked'],
      role: 'menuitem',
      disabled: it.disabled,
      onclick: () => {
        closePopover();
        it.onClick();
      },
    }, it.icon, h('span', { class: 'label' }, it.label), it.sub && h('span', { class: 'sub' }, it.sub));
  }));
  popover(anchor, list, options);
  list.querySelector('.menu-item:not(:disabled)')?.focus({ preventScroll: true });
}

/**
 * A dialog over the page, which waits for it. `actions` are its buttons: { label, primary, danger,
 * onClick }; one closes the dialog unless its onClick returns false. Returns what closes it.
 */
export function dialog({ title, body, actions = [], wide = false, onClose }) {
  closePopover();
  const listening = new AbortController();
  const close = () => {
    listening.abort();
    scrim.remove();
    onClose?.();
  };
  const buttons = actions.map(({ label, primary, danger, onClick }) => h('button', {
    class: ['btn', primary && 'primary', danger && 'danger'],
    onclick: async () => {
      if ((await onClick?.()) !== false) close();
    },
  }, label));
  const box = h('div', { class: ['dialog', wide && 'wide'], role: 'dialog', 'aria-modal': 'true', 'aria-label': title, tabindex: -1 },
    h('div', { class: 'dialog-head' },
      h('h2', {}, title), h('button', { class: 'icon-btn sm', title: 'Close', onclick: close }, icon('x'))),
    h('div', { class: 'dialog-body' }, body),
    buttons.length > 0 && h('div', { class: 'dialog-foot' }, buttons));
  const scrim = h('div', {
    class: 'scrim',
    onpointerdown: (e) => {
      if (e.target === scrim) close();
    },
  }, box);
  document.addEventListener('keydown', closeOnEscape(close), { capture: true, signal: listening.signal });
  document.body.append(scrim);
  // The next Tab goes on in the dialog, not in the page under it.
  box.focus({ preventScroll: true });
  return close;
}

/** Whether a dialog is open. */
export const dialogOpen = () => !!document.querySelector('.scrim');

const TOAST_MS = 3200;
const ERROR_MS = 5000;
let toasts = null;

/** A line of text at the bottom of the page that goes away by itself. */
export function toast(text, { error = false } = {}) {
  if (!toasts) {
    toasts = h('div', { class: 'toasts', role: 'status' });
    document.body.append(toasts);
  }
  const el = h('div', { class: ['toast', error && 'error'] }, text);
  toasts.append(el);
  setTimeout(() => el.remove(), error ? ERROR_MS : TOAST_MS);
}

/** Says what went wrong. */
export const toastError = (err) => toast(err.message, { error: true });
