// The Position tab: whose knowledge is in use, what the hidden pieces can be as that view knows
// them, the counters of the game, and the position as text.

import { BLACK, MOVE_LIMIT, POOL_TYPES, RED, sideName } from 'jieqi-standard';
import { h } from 'jieqi-shared/web/dom.js';
import { icon } from 'jieqi-shared/web/icons.js';
import { check, iconButton, segmented } from 'jieqi-shared/web/controls.js';
import { glyph } from 'jieqi-shared/web/board.js';
import { copyText } from './files.js';
import { VIEW_LABELS, poolOf, sideLabel } from './jieqi.js';
import { resultText } from './words.js';

const KNOWN = {
  arbiter: 'Everything is known, including every hidden identity.',
  public: 'What a spectator knows: no captured dark piece is identified.',
  red: 'What Red knows. The engines and the pools use this view.',
  black: 'What Black knows. The engines and the pools use this view.',
};

const block = (title, ...content) => h('section', { class: 'block' }, h('h3', {}, title), content);

export function positionTab(app) {
  const { tree } = app;
  const node = tree.current;
  const view = app.viewFor(node);
  const { position } = tree.viewGame(node, view);
  const jps = position.toJPS();
  const views = Object.entries(VIEW_LABELS).filter(([v]) => v !== 'arbiter' || tree.hasLayout);
  return h('div', { class: 'position' },
    block('Knowledge',
      segmented(views, app.view, (v) => app.setView(v)),
      h('p', { class: 'note' }, KNOWN[view]),
      tree.hasLayout && check('Show hidden identities on the board', app.peek, (on) => app.setPeek(on))),
    block('Hidden pieces', h('div', { class: 'pools' }, [BLACK, RED].map((side) => poolRow(position, side, app.settings.glyphs)))),
    block('Game', h('dl', { class: 'kv' }, facts(app, position).map(([name, value]) => [h('dt', {}, name), h('dd', {}, value)]))),
    block(`Position (${VIEW_LABELS[view]})`, h('div', { class: 'jps' },
      h('code', {}, jps), iconButton(icon('copy'), 'Copy', () => copyText(jps, 'Position copied'), 'sm'))));
}

/** What the dark pieces of `side` can be: how many of each type are left, with the odds. */
function poolRow(position, side, glyphs) {
  const pool = position.pool(side);
  const { total, unknown } = poolOf(position, side);
  return h('div', { class: 'pool-row' },
    h('span', { class: 'lbl' }, sideLabel(side), h('small', {}, `${total} left`)),
    POOL_TYPES.map((t) => h('span', {
      class: ['chip-piece', sideName(side), !pool[t] && 'zero'],
      title: total > 0 && `${pool[t]} of ${total}: each dark piece is this with odds ${Math.round((pool[t] / total) * 1000) / 10}%`,
    }, h('span', { class: 'g' }, glyph(side, t, glyphs)), h('span', { class: 'num' }, pool[t]))),
    unknown > 0 && h('span', { class: 'note', title: 'Captured dark pieces whose identity this view was not told' }, `${unknown} unseen`));
}

/** The game in facts: [name, value]. */
function facts({ tree, players }, { round, limitCount }) {
  const { red, black, event } = tree.tags;
  const result = players.resultAt(tree.current);
  const { who, why } = result ? resultText(result) : {};
  return [
    (red || black) && ['Players', `${red ?? '?'} – ${black ?? '?'}`],
    event && ['Event', event],
    ['Rules', tree.rules.id],
    ['Round', round],
    ['Move limit', `${limitCount} / ${MOVE_LIMIT}`],
    ['Layout', tree.hasLayout ? 'dealt: every hidden identity is set' : 'open: identities are settled as they come up'],
    result && ['Result', `${who} · ${why}`],
  ].filter(Boolean);
}
