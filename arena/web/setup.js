// The form for a new match.

import { check, clockFields, iconButton, numberField, optionControl, row, segmented, select } from 'jieqi-shared/web/controls.js';
import { fill, h } from 'jieqi-shared/web/dom.js';
import { icon } from 'jieqi-shared/web/icons.js';
import { popover, toastError } from 'jieqi-shared/web/popups.js';
import { api } from 'jieqi-shared/web/server.js';
import { RULESETS } from 'jieqi-shared/web/text.js';
import { LIMIT_NUMBERS, NUMBERS, engineOf, normalizeConfig } from './config.js';

const LIMITS = [['nodes', 'Nodes a move'], ['depth', 'Depth'], ['time', 'Time a move'], ['clock', 'Game clock']];
const USUAL_CLOCKS = [[10000, 100], [60000, 600], [180000, 2000], [300000, 3000], [600000, 5000]];
const OPENINGS = [['paired', 'Paired'], ['random', 'Random']];
const OPENINGS_HINT = {
  paired: 'Every layout twice, colors swapped: most of the luck cancels out.',
  random: 'A fresh secret layout every game.',
};
/** The bounds a sequential test begins with. */
const USUAL_SPRT = { elo0: 0, elo1: 5 };
const CLOCK_HINT = 'For the whole game, and what every move adds. The engines divide it up themselves; '
  + 'one that runs out of time loses.';

const field = (label, ...controls) => (
  h('div', { class: 'field' }, h('span', { class: 'lbl' }, label), h('div', { class: 'ctl' }, controls)));
const unit = (text) => h('span', { class: 'unit' }, text);

/** A field for the number `name` of `values`, in the range it has in `numbers` (config.js). */
function number(values, name, numbers, width) {
  const { min, max } = numbers[name];
  return numberField(values[name], { min, max, width }, (value) => {
    values[name] = value;
  });
}

/** The fields of a limit, for its kind. */
function limitFields(limit) {
  const one = (name, text) => [number(limit, name, LIMIT_NUMBERS, 110), unit(text)];
  if (limit.kind === 'nodes') return one('nodes', 'nodes');
  if (limit.kind === 'depth') return one('depth', 'moves deep');
  if (limit.kind === 'time') return one('timeMs', 'ms');
  return clockFields(limit.baseMs, limit.incMs, USUAL_CLOCKS, (baseMs, incMs) => Object.assign(limit, { baseMs, incMs }));
}

export class Setup {
  constructor(app) {
    this.app = app;
    this.engines = [];
    /** The settings in the form. Until it is opened, those of the last match, or null. */
    this.config = null;
    this.hellos = {};
    this.start = h('button', { class: 'btn primary', onclick: () => this._start() }, icon('play'), 'Start');
    this.why = h('span', { class: 'faint' }, 'A match is running.');
    this.problem = h('span', { class: 'err' });
    this.form = h('div', { class: 'form' });
    this.el = h('div', { class: 'setup' }, h('h1', {}, 'New match'), this.form);
  }

  /** Looks for engines again: one may have been added, or built anew. */
  async open() {
    let engines;
    try {
      engines = await api('/api/engines');
    } catch (err) {
      toastError(err);
      return;
    }
    if (JSON.stringify(engines) === JSON.stringify(this.engines)) return;
    this.engines = engines;
    // The newest of those in engines/ are usually the ones to try. They stand in for any that is gone.
    const newest = engines.toSorted((a, b) => (b.source === 'found') - (a.source === 'found') || b.modified - a.modified);
    const cores = navigator.hardwareConcurrency || 4;
    this.config = normalizeConfig({ concurrency: Math.floor(cores / 2), ...this.config });
    this.config.engines = this.config.engines.map((engine, i) => (
      engines.some(({ id }) => id === engine.id) ? engine : engineOf(engine.key, newest[i] ?? newest[0])));
    this._build();
  }

  render() {
    const busy = this.app.current?.busy ?? false;
    this.start.disabled = busy;
    this.why.classList.toggle('hidden', !busy);
  }

  async _start() {
    this.start.disabled = true;
    this.problem.textContent = '';
    try {
      const { elo0, elo1 } = this.config.sprt ?? USUAL_SPRT;
      if (elo1 <= elo0) throw new Error('The second Elo of the SPRT has to be above the first.');
      const { id } = await api('/api/start', { config: this.config });
      await this.app.open(id);
    } catch (err) {
      this.problem.textContent = err.message;
    }
    this.render();
  }

  // ---------------------------------------------------------------- The fields

  _build() {
    const { config } = this;
    fill(this.form,
      field('Engines', this._enginePick(0), h('span', { class: 'vs' }, 'vs'), this._enginePick(1)),
      field('Games', number(config, 'games', NUMBERS, 110), unit('played'), number(config, 'concurrency', NUMBERS, 70), unit('at a time')),
      this._limits(),
      this._openings(),
      field('Rules', select(RULESETS, config.rules, (rules) => this._set({ rules }))),
      field('Move cap', number(config, 'maxMoves', NUMBERS, 90), unit('moves, then a draw')),
      this._stopEarly(),
      h('div', { class: 'go' }, this.problem, this.why, this.start));
  }

  _set(changes) {
    Object.assign(this.config, changes);
  }

  /** The choice of A (0) or B (1). Another engine begins with its options as usual. */
  _enginePick(i) {
    const { engines } = this.config;
    const { id, key } = engines[i];
    const choose = (chosen) => {
      engines[i] = engineOf(key, { id: chosen });
    };
    return h('div', { class: 'engine-pick' },
      h('span', { class: ['key', key] }, key),
      select(this.engines.map((engine) => [engine.id, engine.name]), id, choose),
      iconButton(icon('sliders'), 'Engine options', (e) => this._openOptions(e.currentTarget, engines[i]), 'sm'));
  }

  /** The limit of both engines and, if it is given one, B's own, which is of the same kind. */
  _limits() {
    const { limits } = this.config;
    const fields = h('span', { class: 'part' });
    const clockHint = h('div', { class: 'hint' }, CLOCK_HINT);
    const fieldsOfB = h('span', { class: 'part' });
    const limitOfB = field('Limit for B', fieldsOfB);
    const show = () => {
      if (limits.B) limits.B.kind = limits.kind;
      fill(fields, limitFields(limits));
      fill(fieldsOfB, limits.B && limitFields(limits.B));
      clockHint.classList.toggle('hidden', limits.kind !== 'clock');
      limitOfB.classList.toggle('hidden', !limits.B);
    };
    show();
    const kind = select(LIMITS, limits.kind, (chosen) => {
      limits.kind = chosen;
      show();
    });
    const own = check('Give B a different limit', !!limits.B, (on) => {
      limits.B = on ? { ...limits } : null;
      show();
    });
    return [field('Limit', kind, fields), clockHint, limitOfB, h('div', { class: 'hint' }, own)];
  }

  _openings() {
    const { config } = this;
    const seed = h('input', {
      placeholder: 'seed (optional)', value: config.seed, style: { width: '150px' }, oninput: () => this._set({ seed: seed.value }),
    });
    const hint = h('div', { class: 'hint' });
    const show = (openings) => {
      this._set({ openings });
      seed.classList.toggle('hidden', openings !== 'paired');
      hint.textContent = OPENINGS_HINT[openings];
    };
    show(config.openings);
    return [field('Openings', segmented(OPENINGS, config.openings, show), seed), hint];
  }

  _stopEarly() {
    const bounds = h('span', { class: 'part' });
    const show = (sprt) => {
      this._set({ sprt });
      const elo = (name) => numberField(sprt[name], { step: 'any', width: 70 }, (value) => {
        sprt[name] = value;
      });
      fill(bounds, sprt && [elo('elo0'), unit('to'), elo('elo1'), unit('Elo, α = β = 0.05')]);
    };
    show(this.config.sprt);
    return field('Stop early', check('SPRT', !!this.config.sprt, (on) => show(on ? { ...USUAL_SPRT } : null)), bounds);
  }

  /** The options an engine is given before each game. */
  async _openOptions(anchor, { id, options }) {
    try {
      this.hellos[id] ??= await api('/api/engines/hello', { id });
    } catch (err) {
      toastError(err);
      return;
    }
    const { name, version, net, options: offered } = this.hellos[id];
    const rows = offered.filter(({ kind }) => kind !== 'action').map((option) => {
      const set = (value) => {
        options[option.name] = value;
      };
      const control = optionControl(option, options[option.name] ?? option.default, set);
      return row(option.label ?? option.name, h('span', { class: 'mono' }, option.name), control);
    });
    popover(anchor, h('div', { class: 'engine-options' },
      h('div', { class: 'rows' }, rows.length ? rows : h('p', { class: 'faint' }, 'This engine has no options.')),
      h('p', { class: 'faint' }, [name, version, net && `net ${net}`].filter(Boolean).join(' · '))), { align: 'end' });
  }
}
