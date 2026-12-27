// The list of a match's games: those in progress, and those played, the last ones first.

import { arrange, h } from 'jieqi-shared/web/dom.js';
import { formatMs } from 'jieqi-shared/web/text.js';
import { markText, reasonText, remarks } from './words.js';

/** How many games are listed before the rest is asked for. */
const FIRST = 150;

/** The columns, each with the class of its cells if a narrow window leaves it out. */
const COLUMNS = { '#': null, Red: null, Black: null, Result: null, How: 'why', Moves: 't', Time: 't' };

export class Games {
  /** @param {(index: number) => void} pick  told which game was clicked */
  constructor(pick) {
    this.pick = pick;
    this.match = null;
    /** The rows by the index of their game: { el, moves, played }. */
    this.rows = new Map();
    this.all = false;
    this.body = h('tbody');
    const heads = Object.entries(COLUMNS).map(([name, className]) => h('th', { class: className }, name));
    this.table = h('table', { class: 'games' }, h('thead', {}, h('tr', {}, heads)), this.body);
    this.starting = h('div', { class: 'empty-page' }, 'The first games are starting…');
    this.more = h('button', {
      class: 'btn ghost more',
      onclick: () => {
        this.all = true;
        this.render(this.match, this.selected);
      },
    });
    this.el = h('div');
  }

  /** Lists the games of `match`, and marks the one that is on the board. */
  render(match, selected) {
    if (match.id !== this.match?.id) {
      this.rows.clear();
      this.all = false;
    }
    this.match = match;
    this.selected = selected;
    const played = match.results.toReversed();
    const listed = this.all ? played : played.slice(0, FIRST);
    const rows = [...match.live.map((game) => this._liveRow(game)), ...listed.map((result) => this._row(result))];
    arrange(this.body, rows.map(({ el }) => el));
    this.more.textContent = `Show all ${played.length} games`;
    arrange(this.el, rows.length ? this.table : match.busy && this.starting, listed.length < played.length && this.more);
    for (const [index, { el }] of this.rows) el.classList.toggle('sel', index === selected);
  }

  /** The row of a game that has been played. */
  _row(result) {
    const { index, red, black, winner, reason, errors, verified, plies, ms } = result;
    const row = this.rows.get(index);
    if (row?.played) return row;
    const wrong = !verified || errors.length > 0;
    return this._add(index, true, { title: remarks(result) || null }, [
      this._engine(red),
      this._engine(black),
      h('td', { class: ['res', winner ?? 'draw'] }, markText(result)),
      h('td', { class: 'why' }, reasonText(reason), wrong && ' ⚠'),
      h('td', { class: 't' }, plies),
      h('td', { class: 't' }, formatMs(ms)),
    ]);
  }

  /** The row of a game in progress, which only its moves change. */
  _liveRow({ index, red, black, moves }) {
    let row = this.rows.get(index);
    if (!row || row.played) {
      const count = h('td', { class: 't' });
      row = this._add(index, false, {}, [
        this._engine(red),
        this._engine(black),
        h('td', {}, h('span', { class: 'live-dot' }), 'live'),
        h('td', { class: 'why' }),
        count,
        h('td', { class: 't' }),
      ]);
      row.moves = count;
    }
    row.moves.textContent = moves.length;
    return row;
  }

  _add(index, played, attrs, cells) {
    const row = { played, el: h('tr', { ...attrs, onclick: () => this.pick(index) }, h('td', { class: 'n' }, index + 1), cells) };
    this.rows.set(index, row);
    return row;
  }

  _engine(key) {
    return h('td', {}, h('span', { class: ['eng', key] }, this.match.nameOf(key)));
  }
}
