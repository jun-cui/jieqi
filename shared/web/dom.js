// Small DOM helpers shared by both apps: element builders, menus, dialogs,
// toasts, and JSON requests to the app's own server.

const SVG_NS = 'http://www.w3.org/2000/svg';

function apply(el, attrs) {
  for (const [k, v] of Object.entries(attrs ?? {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === 'class') el.setAttribute('class', Array.isArray(v) ? v.filter(Boolean).join(' ') : v);
    else if (k === 'style' && typeof v === 'object') Object.assign(el.style, v);
    else if (k === 'dataset') Object.assign(el.dataset, v);
    else if (k.startsWith('on') && typeof v === 'function') el.addEventListener(k.slice(2), v);
    else if (k === 'html') el.innerHTML = v;
    else if (k === 'value' && 'value' in el) el.value = v;
    else if (k === 'checked' && 'checked' in el) el.checked = !!v;
    else el.setAttribute(k, v === true ? '' : v);
  }
}

function append(el, children) {
  for (const c of children.flat(Infinity)) {
    if (c === null || c === undefined || c === false) continue;
    el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
}

/** An HTML element: h('div', { class: 'x', onclick }, child, ...). */
export function h(tag, attrs, ...children) {
  const el = document.createElement(tag);
  if (attrs instanceof Node || typeof attrs !== 'object' || Array.isArray(attrs)) children.unshift(attrs);
  else apply(el, attrs);
  append(el, children);
  return el;
}

/** An SVG element. */
export function s(tag, attrs, ...children) {
  const el = document.createElementNS(SVG_NS, tag);
  apply(el, attrs);
  append(el, children);
  return el;
}

export const $ = (sel, root = document) => root.querySelector(sel);

/** Replace an element's children. */
export function fill(el, ...children) {
  el.textContent = '';
  append(el, children);
  return el;
}

/**
 * Give an element these children in this order, without touching those already in place. An open
 * dropdown, the focus, or a click that is only half done is lost when its element is taken off the
 * page, even if it is put back at once, so what is drawn again and again is drawn with this.
 */
export function arrange(el, ...children) {
  const want = children.flat(Infinity).filter(Boolean);
  const keep = new Set(want);
  for (const c of [...el.childNodes]) if (!keep.has(c)) c.remove();
  let at = el.firstChild;
  for (const c of want) {
    if (c === at) at = at.nextSibling;
    else el.insertBefore(c, at);
  }
  return el;
}

// ------------------------------------------------------------------ Requests

export async function api(path, body, method) {
  const init = body === undefined && !method ? {} : {
    method: method ?? 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body ?? {}),
  };
  const res = await fetch(path, init);
  let data = null;
  try {
    data = await res.json();
  } catch {
    // no body
  }
  if (!res.ok) throw new Error(data?.error ?? `${res.status} ${res.statusText}`);
  return data;
}

// ------------------------------------------------------------------ Toasts

let toastBox = null;
export function toast(text, { error = false, ms = 3200 } = {}) {
  if (!toastBox) {
    toastBox = h('div', { class: 'toasts', role: 'status' });
    document.body.append(toastBox);
  }
  const t = h('div', { class: ['toast', error && 'error'] }, text);
  toastBox.append(t);
  setTimeout(() => t.remove(), error ? ms * 1.6 : ms);
}

// ------------------------------------------------------------------ Popovers

let openPop = null;

export function closePopover() {
  if (!openPop) return;
  const p = openPop;
  openPop = null;
  p.size.disconnect();
  p.el.remove();
  document.removeEventListener('pointerdown', p.outside, true);
  document.removeEventListener('keydown', p.key, true);
  window.removeEventListener('resize', p.close);
  p.onClose?.();
}

/**
 * Show `content` in a popover next to `anchor` (an element or { x, y }).
 * Closes on Escape, on a click outside, or when another one opens.
 */
export function popover(anchor, content, { align = 'start', onClose, className = '', modal = false } = {}) {
  // Measured first: the anchor may be in the popover that closes for this one.
  const rect = anchor instanceof Element ? anchor.getBoundingClientRect() : { left: anchor.x, right: anchor.x, top: anchor.y, bottom: anchor.y };
  closePopover();
  const el = h('div', { class: ['pop', className], role: 'dialog' }, content);
  document.body.append(el);
  const place = () => {
    const w = el.offsetWidth;
    const hgt = el.offsetHeight;
    const x = align === 'end' ? rect.right - w : align === 'center' ? (rect.left + rect.right) / 2 - w / 2 : rect.left;
    let y = rect.bottom + 6;
    if (y + hgt > innerHeight - 8) y = Math.max(8, rect.top - hgt - 6);
    el.style.left = `${Math.max(8, Math.min(x, innerWidth - w - 8))}px`;
    el.style.top = `${y}px`;
  };
  place();
  // Its content may change, and its size with it.
  const size = new ResizeObserver(place);
  size.observe(el);
  const p = {
    el,
    size,
    onClose,
    close: () => closePopover(),
    outside: (e) => {
      if (modal) return;
      if (!el.contains(e.target) && !(anchor instanceof Element && anchor.contains(e.target))) closePopover();
    },
    key: (e) => {
      if (e.key === 'Escape') {
        e.stopPropagation();
        closePopover();
      }
    },
  };
  openPop = p;
  setTimeout(() => {
    if (openPop !== p) return;
    document.addEventListener('pointerdown', p.outside, true);
    document.addEventListener('keydown', p.key, true);
    window.addEventListener('resize', p.close);
  });
  return el;
}

export const popoverOpen = () => !!openPop;

/**
 * A menu: items are { label, icon, sub, onClick, checked, disabled } or 'sep' or { head }.
 */
export function menu(anchor, items, options = {}) {
  const list = items.filter(Boolean).map((it) => {
    if (it === 'sep') return h('div', { class: 'menu-sep' });
    if (it.head) return h('div', { class: 'menu-head' }, it.head);
    return h('button', {
      class: ['menu-item', it.checked && 'checked'],
      disabled: it.disabled,
      onclick: () => {
        closePopover();
        it.onClick?.();
      },
    }, it.icon ?? null, h('span', { class: 'label' }, it.label), it.sub ? h('span', { class: 'sub' }, it.sub) : null);
  });
  const el = popover(anchor, list, options);
  el.querySelector('.menu-item:not(:disabled)')?.focus({ preventScroll: true });
  return el;
}

// ------------------------------------------------------------------ Dialogs

/**
 * A modal dialog. `actions` are { label, primary, danger, onClick } where onClick may
 * return false to keep the dialog open. Returns { el, close }.
 */
export function dialog({ title, body, actions = [], wide = false, onClose }) {
  closePopover();
  const scrim = h('div', { class: 'scrim' });
  const close = () => {
    scrim.remove();
    document.removeEventListener('keydown', onKey, true);
    onClose?.();
  };
  const onKey = (e) => {
    if (e.key === 'Escape') {
      e.stopPropagation();
      close();
    }
  };
  const foot = actions.length
    ? h('div', { class: 'dialog-foot' }, actions.map((a) => h('button', {
      class: ['btn', a.primary && 'primary', a.danger && 'danger'],
      onclick: async () => {
        if ((await a.onClick?.()) !== false) close();
      },
    }, a.label)))
    : null;
  const box = h('div', { class: ['dialog', wide && 'wide'], role: 'dialog', 'aria-modal': 'true' },
    h('div', { class: 'dialog-head' }, h('h2', {}, title), h('button', { class: 'icon-btn sm', title: 'Close', onclick: close, html: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M6 6l12 12M18 6L6 18"/></svg>' })),
    h('div', { class: 'dialog-body' }, body),
    foot);
  scrim.append(box);
  scrim.addEventListener('pointerdown', (e) => {
    if (e.target === scrim) close();
  });
  document.addEventListener('keydown', onKey, true);
  document.body.append(scrim);
  return { el: box, close };
}

/** A segmented control. options: [[value, label]]. */
export function segmented(options, value, onChange) {
  const wrap = h('div', { class: 'seg', role: 'radiogroup' });
  const draw = (v) => {
    fill(wrap, options.map(([val, label, title]) => h('button', {
      class: val === v ? 'on' : null,
      title: title ?? null,
      role: 'radio',
      'aria-checked': String(val === v),
      onclick: () => {
        draw(val);
        onChange(val);
      },
    }, label)));
  };
  draw(value);
  return wrap;
}

/**
 * The control for an engine option as the engine's hello describes it (spec 7): a checkbox, a
 * list of choices, a number kept to the option's range, or text. `set` gets each new value.
 */
export function optionControl(o, value, set) {
  if (o.kind === 'boolean') return h('input', { type: 'checkbox', checked: !!value, onchange: (e) => set(e.target.checked) });
  if (o.kind === 'choice') {
    return h('select', { onchange: (e) => set(e.target.value) },
      (o.choices ?? []).map((c) => h('option', { value: c, selected: c === value }, c)));
  }
  if (o.kind === 'integer' || o.kind === 'number') {
    return h('input', {
      type: 'number', value, min: o.min ?? null, max: o.max ?? null, step: o.kind === 'integer' ? 1 : 'any', style: { width: '96px' },
      onchange: (e) => {
        let v = Number(e.target.value);
        if (!Number.isFinite(v)) return;
        if (o.kind === 'integer') v = Math.round(v);
        if (Number.isFinite(o.min)) v = Math.max(o.min, v);
        if (Number.isFinite(o.max)) v = Math.min(o.max, v);
        e.target.value = v;
        set(v);
      },
    });
  }
  return h('input', { type: 'text', value: value ?? '', style: { width: '180px' }, onchange: (e) => set(e.target.value) });
}

/**
 * The fields of a game clock: minutes and seconds for the whole game, seconds added by every move,
 * and usual clocks to pick from ([[baseMs, incMs]]). `set(baseMs, incMs)` gets each new clock.
 */
export function clockFields(baseMs, incMs, usual, set) {
  const input = (title) => h('input', { type: 'number', min: 0, step: 'any', title, onchange: () => take(read()) });
  const [min, sec, inc] = [input('Minutes for the game'), input('Seconds for the game'), input('Seconds added by every move')];
  const read = () => [
    Math.max(1000, Math.round((Number(min.value) || 0) * 60000 + (Number(sec.value) || 0) * 1000)),
    Math.max(0, Math.round((Number(inc.value) || 0) * 1000)),
  ];
  const picks = usual.map((c) => h('button', { onclick: () => take(c) }, clockLabel(...c)));
  const show = ([base, add]) => {
    min.value = Math.floor(base / 60000);
    sec.value = (base % 60000) / 1000;
    inc.value = add / 1000;
    picks.forEach((b, i) => b.classList.toggle('on', usual[i][0] === base && usual[i][1] === add));
  };
  const take = (clock) => {
    show(clock);
    set(...clock);
  };
  show([baseMs, incMs]);
  const unit = (text) => h('span', { class: 'unit' }, text);
  return h('div', { class: 'clock-fields' }, min, unit('min'), sec, unit('s +'), inc, unit('s a move'), h('div', { class: 'picks' }, picks));
}

/** Download text as a file. */
export function download(name, text, type = 'application/json') {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const a = h('a', { href: url, download: name });
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

export function formatNodes(n) {
  if (!Number.isFinite(n)) return '';
  if (n >= 1e9) return `${(n / 1e9).toFixed(n >= 1e10 ? 0 : 1)}G`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(n >= 1e7 ? 0 : 1)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(n >= 1e4 ? 0 : 1)}K`;
  return String(Math.round(n));
}

/** The time left on a clock: "9:58", "1:02:03", and tenths in the last ten seconds, "0:07.4". */
export function formatClock(ms) {
  const t = Math.max(0, ms);
  if (t < 10000) return `0:0${(Math.floor(t / 100) / 10).toFixed(1)}`;
  const two = (n) => String(n).padStart(2, '0');
  const s = Math.floor(t / 1000);
  const m = Math.floor(s / 60);
  return m < 60 ? `${m}:${two(s % 60)}` : `${Math.floor(m / 60)}:${two(m % 60)}:${two(s % 60)}`;
}

/** A game clock in words: "10 min + 5 s", "30 s + 0.3 s", "5 min". */
export function clockLabel(baseMs, incMs) {
  const base = baseMs >= 60000 && baseMs % 30000 === 0 ? `${baseMs / 60000} min` : `${baseMs / 1000} s`;
  return incMs ? `${base} + ${incMs / 1000} s` : base;
}

export function formatMs(ms) {
  if (!Number.isFinite(ms)) return '';
  if (ms < 1000) return `${Math.round(ms)}ms`;
  if (ms < 60000) return `${(ms / 1000).toFixed(ms < 10000 ? 1 : 0)}s`;
  const m = Math.floor(ms / 60000);
  const sec = Math.round((ms % 60000) / 1000);
  if (m < 60) return `${m}:${String(sec).padStart(2, '0')}`;
  return `${Math.floor(m / 60)}h${String(m % 60).padStart(2, '0')}`;
}
