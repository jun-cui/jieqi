// Choosing how a move turns out: what the dark piece that moves turns out to be, with the odds of
// its pool (spec 8), and what a captured dark piece was, or "?" if that was not told.

import { UNKNOWN, sideName } from 'jieqi-standard';
import { h } from 'jieqi-shared/web/dom.js';
import { glyph } from 'jieqi-shared/web/board.js';
import { closePopover, popover } from 'jieqi-shared/web/popups.js';
import { drawIdentity } from './tree.js';

/** One hidden piece to identify: a title, and a button for each identity it can have. */
class Question {
  /** @param hidden  the piece, as GameTree.outcomesOf describes it */
  constructor(title, hidden, glyphs, onAnswer) {
    const { side, items, total, dealt, optional } = hidden;
    this.hidden = hidden;
    this.onAnswer = onAnswer;
    /** The type chosen, or UNKNOWN, or 0 as long as there is none. With one possibility there is nothing to choose. */
    this.answer = items.length === 1 && !optional ? items[0].type : 0;
    /** The buttons, by the letter that is their key. */
    this.buttons = new Map(items.map(({ type, letter, count }) => [letter, this._button(type, {
      class: ['opt', sideName(side), type === dealt && 'dealt'],
      title: `${letter}: ${count} of ${total}${type === dealt ? ', as dealt' : ''}`,
    }, glyph(side, type, glyphs), `${count}/${total}`)]));
    if (optional) this.buttons.set('?', this._button(UNKNOWN, { class: ['opt', 'untold'], title: 'Not told (?)' }, '?', 'not told'));
    this.el = h('div', {}, h('h4', {}, title), h('div', { class: 'opts' }, [...this.buttons.values()]));
  }

  _button(type, attrs, face, note) {
    const button = h('button', { ...attrs, onclick: () => this.choose(type, button) },
      h('span', { class: 'g' }, face), h('span', { class: 'p' }, note));
    return button;
  }

  choose(type, button = null) {
    this.answer = type;
    for (const b of this.buttons.values()) b.classList.toggle('chosen', b === button);
    this.onAnswer();
  }
}

/**
 * Asks how the move to `to` turns out: `reveal` and `capture` are what GameTree.outcomesOf says of
 * it, and `who` makes it, "You" or an engine's name. Resolves with { reveal, captured }, the types
 * it turns up (0 for none), or null if nothing is chosen.
 */
export function pickOutcome(app, { reveal, capture }, { to, who }) {
  const yours = who === 'You';
  const open = () => questions.filter((q) => !q.answer);
  const about = (title, hidden) => hidden && new Question(title, hidden, app.settings.glyphs, () => {
    if (!open().length) closePopover();
  });
  const revealed = about(yours ? 'Revealed as' : `${who} revealed`, reveal);
  const taken = about('The captured piece was', capture);
  const questions = [revealed, taken].filter(Boolean);
  const outcome = () => (open().length ? null : { reveal: revealed?.answer ?? 0, captured: taken?.answer ?? 0 });
  if (!open().length) return outcome();

  const answerAll = (typeFor) => open().forEach((q) => q.choose(typeFor(q.hidden)));
  const asDealt = questions.some(({ hidden }) => hidden.dealt);
  const box = h('div', { class: 'picker' }, questions.map((q) => q.el), h('div', { class: 'foot' },
    h('span', { class: 'faint' }, asDealt ? 'Enter: as dealt (marked)' : `Keys: A E H R C S${capture?.optional ? ', ? for not told' : ''}`),
    h('button', { class: 'btn', onclick: () => answerAll((hidden) => drawIdentity(hidden)) }, 'Random')));

  return new Promise((resolve) => {
    const listening = new AbortController();
    const onClose = () => {
      listening.abort();
      resolve(outcome());
    };
    // An engine's move waits for its outcome: a click elsewhere does not drop it (Escape does).
    popover(app.stage.board.screenRect(to), box, { align: 'center', modal: !yours, onClose });
    // The letters choose, for the first piece that is open; and Enter takes them as they were dealt.
    document.addEventListener('keydown', (e) => {
      const button = open()[0]?.buttons.get(e.key.toUpperCase());
      if (!button && !(e.key === 'Enter' && asDealt)) return;
      e.preventDefault();
      e.stopPropagation();
      if (button) button.click();
      else answerAll((hidden) => hidden.dealt);
    }, { capture: true, signal: listening.signal });
  });
}
