// Buttons with icons, and controls for settings: each shows a value, and `set` gets every new one.

import { h } from './dom.js';
import { clockLabel } from './text.js';

/** A button that shows an icon, with a title that says what it does. */
export const iconButton = (image, title, onclick, className) => h('button', { class: ['icon-btn', className], title, onclick }, image);

/** The heading over the rows of settings of one subject. */
export const heading = (text) => h('div', { class: 'section-title' }, text);

/** A row of settings: a label, with a hint under it if there is one, and its controls on the right. */
export const row = (label, hint, ...controls) => h('div', { class: 'row' },
  h('div', { class: 'label' }, label, hint && h('small', {}, hint)), h('div', { class: 'ctl' }, controls));

export const checkbox = (value, set) => h('input', { type: 'checkbox', checked: value, onchange: (e) => set(e.target.checked) });

/** A checkbox with its label beside it. */
export const check = (label, value, set) => h('label', { class: 'check' }, checkbox(value, set), label);

/** A list to choose from: `options` are [value, label], and `value` is the one chosen. */
export const select = (options, value, set, attrs = {}) => h('select', { ...attrs, onchange: (e) => set(e.target.value) },
  options.map(([v, label]) => h('option', { value: v, selected: v === value }, label)));

/** The same as a row of buttons, for a few short choices; the values may be anything. */
export function segmented(options, value, set) {
  const show = (chosen) => buttons.forEach((button, i) => {
    const on = options[i][0] === chosen;
    button.classList.toggle('on', on);
    button.setAttribute('aria-checked', on);
  });
  const buttons = options.map(([v, label]) => h('button', {
    role: 'radio',
    onclick: () => {
      show(v);
      set(v);
    },
  }, label));
  show(value);
  return h('div', { class: 'seg', role: 'radiogroup' }, buttons);
}

/** A field for a number from `min` to `max`, a whole one unless `step` is 'any'. */
export function numberField(value, { min = -Infinity, max = Infinity, step = 1, width = 96, ...attrs }, set) {
  const el = h('input', {
    type: 'number',
    min: Number.isFinite(min) ? min : null,
    max: Number.isFinite(max) ? max : null,
    step,
    value,
    style: { width: `${width}px` },
    ...attrs,
    onchange: () => {
      const typed = Number(el.value);
      el.value = Math.min(max, Math.max(min, step === 'any' ? typed : Math.round(typed)));
      set(Number(el.value));
    },
  });
  return el;
}

/** The control for an engine option, as the engine describes it in its hello (spec 7, section 5.3). */
export function optionControl({ kind, choices = [], min, max }, value, set) {
  if (kind === 'boolean') return checkbox(!!value, set);
  if (kind === 'choice') return select(choices.map((c) => [c, c]), value, set);
  if (kind === 'integer' || kind === 'number') return numberField(value, { min, max, step: kind === 'integer' ? 1 : 'any' }, set);
  return h('input', { type: 'text', value: value ?? '', style: { width: '180px' }, onchange: (e) => set(e.target.value) });
}

/**
 * The fields of a game clock: minutes and seconds for the whole game, seconds added by every move,
 * and the `usual` clocks to pick from ([[baseMs, incMs]]). `set` gets baseMs and incMs.
 */
export function clockFields(baseMs, incMs, usual, set) {
  const field = (title) => h('input', { type: 'number', min: 0, step: 'any', title, onchange: () => take(read()) });
  const [min, sec, inc] = [field('Minutes for the game'), field('Seconds for the game'), field('Seconds added by every move')];
  const read = () => [
    Math.max(1000, Math.round(min.value * 60000 + sec.value * 1000)),
    Math.max(0, Math.round(inc.value * 1000)),
  ];
  const picks = usual.map((clock) => h('button', { onclick: () => take(clock) }, clockLabel(...clock)));
  const show = ([base, add]) => {
    min.value = Math.floor(base / 60000);
    sec.value = (base % 60000) / 1000;
    inc.value = add / 1000;
    picks.forEach((pick, i) => pick.classList.toggle('on', usual[i][0] === base && usual[i][1] === add));
  };
  const take = (clock) => {
    show(clock);
    set(...clock);
  };
  show([baseMs, incMs]);
  const unit = (text) => h('span', { class: 'unit' }, text);
  return h('div', { class: 'clock-fields' },
    min, unit('min'), sec, unit('s +'), inc, unit('s a move'), h('div', { class: 'picks' }, picks));
}
