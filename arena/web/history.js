// The matches so far, the newest first: open one, go on with it, or delete it.

import { iconButton } from 'jieqi-shared/web/controls.js';
import { arrange, h } from 'jieqi-shared/web/dom.js';
import { icon } from 'jieqi-shared/web/icons.js';
import { dialog, toastError } from 'jieqi-shared/web/popups.js';
import { api } from 'jieqi-shared/web/server.js';
import { counted } from 'jieqi-shared/web/text.js';
import { historyEntry } from './stats.js';
import { eloText, pointsText } from './words.js';

const WHEN = { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' };

export class History {
  constructor(app) {
    this.app = app;
    /** The rows by the name of their match, each { el, shows }, the entry it was made for. */
    this.rows = new Map();
    this.none = h('div', { class: 'empty-page' }, 'No matches yet.');
    this.el = h('div', { class: 'history' });
  }

  render() {
    const { matches, current } = this.app;
    // The server tells of every game of its own match, but sends the list only now and then.
    const entries = matches.map((entry) => (entry.id === current?.id ? historyEntry(current) : entry));
    arrange(this.el, entries.length ? entries.map((entry) => this._row(entry)) : this.none);
  }

  /** The row of a match, made anew only if something in it has changed. */
  _row(entry) {
    const shows = JSON.stringify(entry);
    if (this.rows.get(entry.id)?.shows !== shows) this.rows.set(entry.id, { el: this._draw(entry), shows });
    return this.rows.get(entry.id).el;
  }

  _draw(entry) {
    const { id, created, state, busy, verdict, engines, games, played, W, D, L, elo } = entry;
    const { app } = this;
    return h('div', { class: 'hrow', onclick: () => app.open(id) },
      h('span', { class: 'when' }, new Date(created).toLocaleString([], WHEN)),
      h('span', { class: 'names' }, engines[0], h('span', { class: 'vs' }, 'vs'), engines[1]),
      h('span', { class: 'sc' },
        `${pointsText(W + D / 2)} – ${pointsText(L + D / 2)}`, h('span', { class: 'faint' }, `  ·  ${played}/${games}`)),
      h('span', { class: 'el' }, `${eloText(elo)} Elo`, verdict && h('span', { class: ['verdict', verdict] }, verdict)),
      h('span', { class: 'acts', onclick: (e) => e.stopPropagation() },
        h('span', { class: 'st' }, state),
        !busy && state !== 'finished' && iconButton(icon('play'), 'Continue', () => app.goOn(id), 'sm'),
        !busy && iconButton(icon('trash'), 'Delete', () => confirmDelete(entry), 'sm')));
  }
}

function confirmDelete({ id, engines, played }) {
  dialog({
    title: 'Delete this match?',
    body: h('p', {}, `${engines.join(' vs ')}, ${counted(played, 'game')}. Its folder and every record in it are deleted for good.`),
    actions: [
      { label: 'Cancel' },
      { label: 'Delete', danger: true, onClick: () => api('/api/delete', { id }).catch(toastError) },
    ],
  });
}
