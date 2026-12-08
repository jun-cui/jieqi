// The position editor: pieces, dark pieces (only on their own starting
// points), the side to move, the pools, the ruleset, and a live list of what
// would make the position invalid (spec 3, section 5).

import {
  Position, START_JPS, RED, BLACK, DARK, GENERAL, POOL_TYPES, FULL_COUNT, isDarkHome, inPalace, sideIndex, sideName, parseRuleset,
} from 'jieqi-standard';
import { h, fill, toast } from '/shared/dom.js';
import { icon } from '/shared/icons.js';
import { glyph } from '/shared/board.js';
import { XIANGQI_JPS, XIANGQI_RULES, sideLabel } from './jieqi.js';

const RULESETS = [
  ['jieqi', 'Jieqi'],
  ['jieqi+open-capture', 'Jieqi, captures told to both'],
  ['jieqi+confined', 'Xiangqi movement (confined)'],
  ['jieqi+open-capture+confined', 'Confined, captures told to both'],
];
const TYPES = [GENERAL, 2, 3, 4, 5, 6, 7];

export class Editor {
  constructor(app, pos, rules) {
    this.app = app;
    this.pos = pos.clone();
    this.pos.layout = null;
    this.rules = parseRuleset(rules).id;
    this.pos.confined = this.rules.includes('confined');
    this.tool = null;
    this.autoPools = true;
    this.deal = app.tree.hasLayout;
    this.el = h('div', { class: 'editor' });
    this.render();
  }

  // -------------------------------------------------------------- Changes

  changed() {
    if (this.autoPools) this.fillPools();
    this.pos.confined = this.rules.includes('confined');
    this.app.renderBoard();
    this.render();
  }

  fillPools() {
    for (const side of [RED, BLACK]) {
      const pool = this.pos.pools[sideIndex(side)];
      for (const t of POOL_TYPES) {
        let shown = 0;
        for (let p = 0; p < 90; p++) if (this.pos.board[p] === side * t) shown++;
        pool[t] = Math.max(0, FULL_COUNT[t] - shown);
      }
    }
  }

  place(p, code) {
    const b = this.pos.board;
    const side = Math.sign(code);
    if (Math.abs(code) === DARK && !isDarkHome(side, p)) {
      toast(`A dark piece can only stand on one of ${sideLabel(side)}'s starting points`, { error: true });
      return;
    }
    if (Math.abs(code) === GENERAL) {
      if (!inPalace(side, p)) {
        toast('A General stays in its palace', { error: true });
        return;
      }
      for (let q = 0; q < 90; q++) if (b[q] === code) b[q] = 0;
    }
    b[p] = b[p] === code ? 0 : code;
    this.changed();
  }

  onClick(p, button) {
    if (p < 0) return;
    if (button === 2 || this.tool === 'erase') {
      if (this.pos.board[p]) {
        this.pos.board[p] = 0;
        this.changed();
      }
      return;
    }
    if (this.tool) this.place(p, this.tool);
  }

  onDrag(from, to) {
    const b = this.pos.board;
    const code = b[from];
    if (to === from) return;
    if (to < 0) {
      b[from] = 0;
      this.changed();
      return;
    }
    const side = Math.sign(code);
    if (Math.abs(code) === DARK && !isDarkHome(side, to)) {
      toast('A dark piece can only stand on one of its starting points', { error: true });
      return;
    }
    if (Math.abs(code) === GENERAL && !inPalace(side, to)) {
      toast('A General stays in its palace', { error: true });
      return;
    }
    b[to] = code;
    b[from] = 0;
    this.changed();
  }

  load(text, rules = this.rules) {
    try {
      const pos = Position.parse(text.trim(), { validate: false });
      pos.layout = null;
      this.pos = pos;
      this.rules = rules;
      this.autoPools = false;
      this.changed();
    } catch (err) {
      toast(err.message, { error: true });
    }
  }

  problems() {
    return this.pos.problems();
  }

  // -------------------------------------------------------------- Panel

  render() {
    const style = this.app.settings.glyphs;
    const tool = (code, label) => h('button', {
      class: ['ptool', code > 0 ? 'red' : 'black', Math.abs(code) === DARK && 'dark', this.tool === code && 'on'],
      title: label,
      onclick: () => {
        this.tool = this.tool === code ? null : code;
        this.render();
      },
    }, Math.abs(code) === DARK ? '' : glyph(Math.sign(code), Math.abs(code), style));
    const palette = h('div', { class: 'palette' },
      [RED, BLACK].map((side) => h('div', { class: 'prow' },
        TYPES.map((t) => tool(side * t, '')),
        tool(side * DARK, 'Dark piece'),
        side === BLACK ? h('button', {
          class: ['ptool', 'eraser', this.tool === 'erase' && 'on'], title: 'Remove pieces',
          onclick: () => {
            this.tool = this.tool === 'erase' ? null : 'erase';
            this.render();
          },
        }, icon('trash')) : null)));

    const turn = h('div', { class: 'seg' }, [[RED, 'Red'], [BLACK, 'Black']].map(([side, label]) => h('button', {
      class: this.pos.turn === side ? 'on' : null,
      onclick: () => {
        this.pos.turn = side;
        this.changed();
      },
    }, label)));

    const rules = h('select', {
      onchange: (e) => {
        this.rules = e.target.value;
        this.changed();
      },
    }, RULESETS.map(([id, label]) => h('option', { value: id, selected: id === this.rules }, label)));

    const pools = [RED, BLACK].map((side) => {
      const pool = this.pos.pools[sideIndex(side)];
      return h('div', { class: 'line' }, h('span', { class: 'lbl' }, `${sideLabel(side)} hidden`),
        h('div', { class: 'pool-edit' }, POOL_TYPES.map((t) => h('div', { class: 'pe' },
          h('span', { class: ['chip-piece', sideName(side), !pool[t] && 'zero'] }, h('span', { class: 'g' }, glyph(side, t, style))),
          h('span', { class: 'cnt' }, String(pool[t])),
          this.autoPools ? null : h('div', { class: 'steps' },
            h('button', { title: 'One fewer', onclick: () => { pool[t] = Math.max(0, pool[t] - 1); this.changed(); } }, '−'),
            h('button', { title: 'One more', onclick: () => { pool[t] = Math.min(FULL_COUNT[t], pool[t] + 1); this.changed(); } }, '+'))))));
    });

    const problems = this.problems();
    const jps = h('textarea', { rows: 2, spellcheck: 'false', value: this.pos.toJPS(), onchange: (e) => this.load(e.target.value) });
    const hasDark = this.pos.board.some((v) => Math.abs(v) === DARK);

    fill(this.el,
      palette,
      h('p', { class: 'faint', style: { margin: '-6px 0 0', fontSize: '12.5px' } }, 'Pick a piece and click the board. Drag pieces to move them, off the board or right-click to remove.'),
      h('div', { class: 'line' }, h('span', { class: 'lbl' }, 'To move'), turn),
      h('div', { class: 'line' }, h('span', { class: 'lbl' }, 'Rules'), rules),
      h('div', { class: 'line' }, h('span', { class: 'lbl' }, 'Set up'),
        h('button', { class: 'btn', onclick: () => this.load(START_JPS, 'jieqi') }, 'Jieqi'),
        h('button', { class: 'btn', onclick: () => this.load(XIANGQI_JPS, XIANGQI_RULES) }, 'Xiangqi'),
        h('button', { class: 'btn', onclick: () => this.load('4g4/9/9/9/9/9/9/9/9/4G4 r - - 0 1') }, 'Empty')),
      ...pools,
      h('label', { class: 'check' }, h('input', {
        type: 'checkbox', checked: this.autoPools,
        onchange: (e) => {
          this.autoPools = e.target.checked;
          this.changed();
        },
      }), 'Hidden identities: everything not on the board'),
      hasDark ? h('label', { class: 'check' }, h('input', {
        type: 'checkbox', checked: this.deal,
        onchange: (e) => {
          this.deal = e.target.checked;
        },
      }), 'Deal the hidden identities (reveals come out at random)') : null,
      problems.length ? h('ul', { class: 'problems' }, problems.map((p) => h('li', {}, p))) : h('div', { class: 'ok' }, 'The position is valid.'),
      jps,
      h('div', { class: 'actions' },
        h('button', { class: 'btn', onclick: () => this.app.endEdit(null) }, 'Cancel'),
        h('button', { class: 'btn primary', disabled: problems.length > 0, onclick: () => this.app.endEdit(this) }, 'Done')));
  }
}
