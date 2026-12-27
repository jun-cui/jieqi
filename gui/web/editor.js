// The position editor: pieces, dark pieces (only on their own starting points), the side to move,
// the hidden identities, the ruleset, and a live list of what would make the position invalid
// (spec 3, section 5).

import {
  Position, START_JPS, RED, BLACK, DARK, GENERAL, POOL_TYPES, FULL_COUNT, inPalace, isDarkHome, sideName,
} from 'jieqi-standard';
import { h, fill } from 'jieqi-shared/web/dom.js';
import { icon } from 'jieqi-shared/web/icons.js';
import { glyph } from 'jieqi-shared/web/board.js';
import { check, segmented, select } from 'jieqi-shared/web/controls.js';
import { toast, toastError } from 'jieqi-shared/web/popups.js';
import { RULESETS } from 'jieqi-shared/web/text.js';
import { deal, sideLabel } from './jieqi.js';
import { GameTree } from './tree.js';

const EMPTY_JPS = '4g4/9/9/9/9/9/9/9/9/4G4 r - - 0 1';
const BOTH = [RED, BLACK];
/** The tool that takes pieces off; the others are the pieces to put on the board. */
const ERASER = 'eraser';

/** Why `piece` cannot stand on point `p`, or null if it can. */
function misplaced(piece, p) {
  const side = Math.sign(piece);
  if (Math.abs(piece) === DARK && !isDarkHome(side, p)) return `A dark piece can only stand on one of ${sideLabel(side)}'s starting points`;
  if (Math.abs(piece) === GENERAL && !inPalace(side, p)) return 'A General stays in its palace';
  return null;
}

export class Editor {
  /** @param {GameTree} tree  the game whose position on the board is edited */
  constructor(app, tree) {
    this.app = app;
    this.pos = tree.current.game.position.clone();
    this.pos.layout = null;
    this.rules = tree.rules.id;
    this.tool = null;
    /** Whether the hidden identities are all that the board does not show, or are set by hand. */
    this.autoPools = true;
    /** Whether they are dealt when the position is done. */
    this.dealt = tree.hasLayout;
    this.el = h('div', { class: 'editor' });
    this._render();
  }

  /** The game that starts from the position as it is set up. */
  newTree() {
    return new GameTree(this.dealt && this._hasDark ? deal(this.pos) : this.pos, { rules: this.rules });
  }

  get _hasDark() {
    return this.pos.board.some((piece) => Math.abs(piece) === DARK);
  }

  /** Takes over a position written as JPS. */
  load(text) {
    try {
      this.pos = Position.parse(text.trim(), { validate: false });
    } catch (err) {
      toastError(err);
      return;
    }
    this.pos.layout = null;
    this.autoPools = false;
    this._changed();
  }

  // ---------------------------------------------------------------- On the board

  onClick({ point, button }) {
    if (point < 0) return;
    const { tool } = this;
    if (button === 2 || tool === ERASER || this.pos.board[point] === tool) this._remove(point);
    else if (tool && this._fits(tool, point)) this._put(tool, point);
  }

  onDrag({ from, to }) {
    const { board } = this.pos;
    const piece = board[from];
    if (to < 0) this._remove(from);
    else if (to !== from && this._fits(piece, to)) {
      board[from] = 0;
      this._put(piece, to);
    }
  }

  /** Whether `piece` can stand on `p`; says why if it cannot. */
  _fits(piece, p) {
    const why = misplaced(piece, p);
    if (why) toast(why, { error: true });
    return !why;
  }

  _put(piece, p) {
    const { board } = this.pos;
    // A side has one General, so another one goes.
    if (Math.abs(piece) === GENERAL) {
      board.forEach((other, q) => {
        if (other === piece) board[q] = 0;
      });
    }
    board[p] = piece;
    this._changed();
  }

  _remove(p) {
    this.pos.board[p] = 0;
    this._changed();
  }

  _changed() {
    if (this.autoPools) this._fillPools();
    this.app.stage.render();
    this._render();
  }

  _fillPools() {
    const { pos } = this;
    for (const side of BOTH) {
      for (const t of POOL_TYPES) {
        const shown = pos.board.filter((piece) => piece === side * t).length;
        pos.pool(side)[t] = Math.max(0, FULL_COUNT[t] - shown);
      }
    }
  }

  // ---------------------------------------------------------------- In the panel

  /** Changes what is set in the panel. */
  _set(changes) {
    Object.assign(this, changes);
    this._changed();
  }

  _render() {
    const { app, pos } = this;
    const problems = pos.problems();
    const line = (label, ...controls) => h('div', { class: 'line' }, h('span', { class: 'lbl' }, label), controls);
    const button = (label, onclick, attrs) => h('button', { class: 'btn', onclick, ...attrs }, label);
    fill(this.el,
      this._palette(),
      h('p', { class: 'note' },
        'Pick a piece and click the board. Drag pieces to move them, off the board or right-click to remove.'),
      line('To move', segmented(BOTH.map((side) => [side, sideLabel(side)]), pos.turn, (side) => {
        pos.turn = side;
        this._changed();
      })),
      line('Rules', select(RULESETS, this.rules, (rules) => this._set({ rules }))),
      line('Set up', button('Start', () => this.load(START_JPS)), button('Empty', () => this.load(EMPTY_JPS))),
      BOTH.map((side) => line(`${sideLabel(side)} hidden`, this._pool(side))),
      check('Hidden identities: everything not on the board', this.autoPools, (autoPools) => this._set({ autoPools })),
      this._hasDark
        && check('Deal the hidden identities (reveals come out at random)', this.dealt, (dealt) => this._set({ dealt })),
      problems.length
        ? h('ul', { class: 'problems' }, problems.map((problem) => h('li', {}, problem)))
        : h('div', { class: 'ok' }, 'The position is valid.'),
      h('textarea', { rows: 2, spellcheck: 'false', value: pos.toJPS(), onchange: (e) => this.load(e.target.value) }),
      h('div', { class: 'actions' },
        button('Cancel', () => app.endEdit()),
        button('Done', () => app.finishEdit(), { class: 'btn primary', disabled: problems.length > 0 })));
  }

  _palette() {
    const { glyphs } = this.app.settings;
    const button = (tool, classes, title, content) => h('button', {
      class: ['ptool', ...classes, this.tool === tool && 'on'],
      title,
      onclick: () => {
        this.tool = this.tool === tool ? null : tool;
        this._render();
      },
    }, content);
    return h('div', { class: 'palette' }, BOTH.map((side) => h('div', { class: 'prow' },
      [GENERAL, ...POOL_TYPES].map((t) => button(side * t, [sideName(side)], '', glyph(side, t, glyphs))),
      button(side * DARK, [sideName(side), 'dark'], 'Dark piece', ''),
      side === BLACK && button(ERASER, ['eraser'], 'Remove pieces', icon('trash')))));
  }

  /** The hidden identities of `side`, with buttons to change them when they are set by hand. */
  _pool(side) {
    const pool = this.pos.pool(side);
    const step = (t, by, label, title) => h('button', {
      title,
      disabled: pool[t] + by < 0 || pool[t] + by > FULL_COUNT[t],
      onclick: () => {
        pool[t] += by;
        this._changed();
      },
    }, label);
    return h('div', { class: 'pool-edit' }, POOL_TYPES.map((t) => h('div', { class: 'pe' },
      h('span', { class: ['chip-piece', sideName(side), !pool[t] && 'zero'] },
        h('span', { class: 'g' }, glyph(side, t, this.app.settings.glyphs))),
      h('span', { class: 'cnt' }, pool[t]),
      !this.autoPools && h('div', { class: 'steps' }, step(t, -1, '−', 'One fewer'), step(t, 1, '+', 'One more')))));
  }
}
