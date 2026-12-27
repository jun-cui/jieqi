// The panel beside the board, or under it on a phone, and its tabs: the engines, the moves and the
// position; or the editor, while a position is set up.

import { h, fill, arrange } from 'jieqi-shared/web/dom.js';
import { icon } from 'jieqi-shared/web/icons.js';
import { MAX_SLOTS } from './engines.js';
import { movesTab } from './moves-tab.js';
import { positionTab } from './position-tab.js';

const TABS = { engine: 'Engine', moves: 'Moves', position: 'Position' };
/** How often the moves, with the scores of the game, are drawn again while engines work on them. */
const FOLLOW_MS = 1000;

export class Tabs {
  constructor(app) {
    this.app = app;
    this.shown = 'engine';
    this.following = 0;
    const tab = (label, onclick) => h('button', { role: 'tab', onclick }, label);
    this.buttons = Object.entries(TABS).map(([id, label]) => tab(label, () => this.show(id)));
    this.editing = tab('Edit position');
    this.editing.classList.add('on');
    this.adder = h('button', { class: 'btn ghost add-slot', onclick: () => app.engines.add() }, icon('plus'), 'Add an engine');
    this.bar = h('div', { class: 'tabs', role: 'tablist' });
    this.body = h('div', { class: 'tab-body' });
    this.el = h('aside', { class: 'side' }, this.bar, this.body);
  }

  show(tab) {
    this.shown = tab;
    this.render();
  }

  render() {
    const { editor, engines } = this.app;
    if (editor) {
      arrange(this.bar, this.editing);
      arrange(this.body, editor.el);
      return;
    }
    arrange(this.bar, this.buttons);
    Object.keys(TABS).forEach((id, i) => {
      this.buttons[i].classList.toggle('on', id === this.shown);
      this.buttons[i].setAttribute('aria-selected', id === this.shown);
    });
    if (this.shown === 'engine') {
      for (const slot of engines.slots) slot.view.render();
      arrange(this.body, engines.slots.map((slot) => slot.view.el), engines.slots.length < MAX_SLOTS && this.adder);
    } else if (this.shown === 'moves') this._renderMoves();
    else fill(this.body, positionTab(this.app));
  }

  /** The moves, from where they were scrolled to, with the one on the board in view. */
  _renderMoves() {
    const { body } = this;
    const { scrollTop } = body;
    fill(body, movesTab(this.app));
    body.scrollTop = scrollTop;
    const move = body.querySelector('.current')?.getBoundingClientRect();
    if (!move) return;
    const { top, bottom } = body.getBoundingClientRect();
    if (move.top < top) body.scrollTop -= top - move.top;
    else if (move.bottom > bottom) body.scrollTop += move.bottom - bottom;
  }

  /** The scores of the game are changing: the moves are drawn again, though not all the time. */
  follow() {
    this.following ||= setTimeout(() => {
      this.following = 0;
      if (this.shown === 'moves' && !this.app.editor) this._renderMoves();
    }, FOLLOW_MS);
  }
}
