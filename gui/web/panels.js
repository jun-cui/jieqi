// The Moves and Position tabs.

import { RED, BLACK, POOL_TYPES, sideIndex, sideName } from 'jieqi-standard';
import { h, s, menu, toast, formatMs } from '/shared/dom.js';
import { icon } from '/shared/icons.js';
import { glyph } from '/shared/board.js';
import { notate, poolOf, sideLabel, VIEW_LABELS } from './jieqi.js';
import { redShare } from './engines.js';
import { timeResult } from './clock.js';

const REASONS = {
  kill: 'kill', trap: 'no legal move', 'perpetual-jiang': 'perpetual jiang', 'perpetual-chase': 'perpetual chase',
  repetition: 'repetition', 'move-limit': 'move limit', 'bare-generals': 'bare Generals', resignation: 'resignation',
  time: 'time', forfeit: 'forfeit', agreement: 'agreement', adjudication: 'adjudication',
};

export function resultText(result) {
  if (!result) return '';
  const who = result.outcome === 'red-win' ? 'Red wins' : result.outcome === 'black-win' ? 'Black wins' : 'Draw';
  return { who, why: REASONS[result.reason] ?? result.reason };
}

// ------------------------------------------------------------------ Moves

function moveLabel(app, node) {
  const { text, reveal } = notate(node.parent.game.position, node.entry.code, app.settings.notation);
  return [text, reveal && app.settings.notation !== 'code' ? h('span', { class: 'rv' }, reveal) : null];
}

function moveMenu(app, node, e) {
  e.preventDefault();
  const tree = app.tree;
  const isMain = tree.isOnMainline(node);
  menu({ x: e.clientX, y: e.clientY }, [
    { label: 'Make main line', icon: icon('check'), disabled: isMain, onClick: () => { tree.promote(node); app.render(); } },
    { label: 'Copy moves to here', icon: icon('copy'), onClick: () => navigator.clipboard.writeText(tree.codes(node).join(' ')).then(() => toast('Moves copied')) },
    'sep',
    { label: 'Delete from here', icon: icon('trash'), onClick: () => app.deleteFrom(node) },
  ]);
}

function variationLine(app, start) {
  const el = h('span', { class: 'vline' });
  let first = true;
  for (let n = start; n; n = n.children[0]) {
    const pos = n.parent.game.position;
    const red = pos.turn === RED;
    if (red || first) el.append(h('span', { class: 'vn' }, `${pos.round}${red ? '.' : '…'}`));
    el.append(h('span', {
      class: ['vm', n === app.tree.current && 'cur'],
      onclick: () => app.goTo(n),
      oncontextmenu: (e) => moveMenu(app, n, e),
    }, moveLabel(app, n)), ' ');
    first = false;
    if (n.children.length > 1) {
      for (const alt of n.children.slice(1)) {
        el.append('(', variationLine(app, alt), ') ');
      }
    }
  }
  return el;
}

function evalGraph(app, line) {
  const pts = [];
  [app.tree.root, ...line].forEach((n, i) => {
    const ev = Object.values(n.evals).find((x) => x?.score);
    if (!ev) return;
    const turn = n.game.position.turn;
    const k = ev.score.kill;
    const red = Number.isInteger(k) && k !== 0 ? ((turn === RED) === k > 0 ? 1 : 0) : redShare(ev.score.ev, turn);
    pts.push([i, red]);
  });
  if (pts.length < 2) return null;
  const n = Math.max(line.length, 1);
  const x = (i) => (i / n) * 100;
  const y = (v) => (1 - v) * 40;
  const d = pts.map(([i, v], k) => `${k ? 'L' : 'M'}${x(i).toFixed(2)},${y(v).toFixed(2)}`).join('');
  const area = `${d}L${x(pts.at(-1)[0]).toFixed(2)},40L${x(pts[0][0]).toFixed(2)},40Z`;
  const cur = app.tree.current;
  const ci = cur === app.tree.root ? 0 : line.indexOf(cur) + 1;
  const svg = s('svg', { viewBox: '0 0 100 40', preserveAspectRatio: 'none' },
    s('path', { d: area, class: 'area' }),
    s('line', { x1: 0, x2: 100, y1: 20, y2: 20, class: 'mid' }),
    s('path', { d, class: 'line' }),
    ci > 0 || cur === app.tree.root ? s('line', { x1: x(ci), x2: x(ci), y1: 0, y2: 40, class: 'now' }) : null);
  svg.addEventListener('click', (e) => {
    const r = svg.getBoundingClientRect();
    const i = Math.round(((e.clientX - r.left) / r.width) * n);
    app.goTo(i <= 0 ? app.tree.root : line[Math.min(i, line.length) - 1]);
  });
  return h('div', { class: 'graph', title: "Red's expected score over the game" }, svg);
}

export function renderMoves(app) {
  const tree = app.tree;
  const line = tree.mainline();
  const wrap = h('div', {});
  const graph = evalGraph(app, line);
  if (graph) wrap.append(graph);
  if (!line.length) {
    wrap.append(h('div', { class: 'moves-empty' }, 'No moves yet.'));
    return wrap;
  }
  const list = h('div', { class: 'moves' });
  if (tree.root.comment) list.append(h('div', { class: 'comment' }, tree.root.comment));
  let row = null;
  const flushVars = [];
  const addRow = (round) => {
    if (row) list.append(row);
    for (const v of flushVars.splice(0)) list.append(v);
    row = h('div', { class: 'mrow' }, h('span', { class: 'no' }, `${round}.`));
    return row;
  };
  for (const n of line) {
    const pos = n.parent.game.position;
    const red = pos.turn === RED;
    if (red || !row) {
      addRow(pos.round);
      if (!red) row.append(h('span', { class: 'mv faint' }, '…'));
    }
    row.append(h('span', {
      class: ['mv', red && 'red-move', n === tree.current && 'cur'],
      onclick: () => app.goTo(n),
      oncontextmenu: (e) => moveMenu(app, n, e),
      title: n.timing?.time_ms === undefined ? n.entry.code : `${n.entry.code} · ${formatMs(n.timing.time_ms)}`,
    }, moveLabel(app, n)));
    const alts = n.parent.children.slice(1);
    if (alts.length) flushVars.push(h('div', { class: 'vars' }, alts.map((a) => variationLine(app, a))));
    if (n.comment) flushVars.push(h('div', { class: 'comment' }, n.comment));
  }
  if (row) list.append(row);
  for (const v of flushVars) list.append(v);
  const last = line.at(-1);
  const result = last.game.result ?? timeResult(last) ?? (tree.meta.result && tree.sameAsLoaded() ? tree.meta.result : null);
  if (result) {
    const r = resultText(result);
    list.append(h('div', { class: 'result-line' }, `${r.who} · ${r.why}`));
  }
  wrap.append(list);
  return wrap;
}

// ------------------------------------------------------------------ Position

function poolRow(app, game, side) {
  const pos = game.position;
  const pool = pos.pools[sideIndex(side)];
  const { total, unknown } = poolOf(pos, side);
  return h('div', { class: 'pool-row' },
    h('span', { class: 'lbl' }, sideLabel(side), h('small', {}, `${total} left`)),
    POOL_TYPES.map((t) => h('span', {
      class: ['chip-piece', sideName(side), !pool[t] && 'zero'],
      title: total ? `${pool[t]} of ${total}: each dark piece is this with odds ${Math.round((pool[t] / total) * 1000) / 10}%` : '',
    }, h('span', { class: 'g' }, glyph(side, t, app.settings.glyphs)), h('span', { class: 'num' }, String(pool[t])))),
    unknown > 0 ? h('span', { class: 'faint', style: { fontSize: '12px' }, title: 'Captured dark pieces whose identity this view was not told' }, `${unknown} unseen`) : null);
}

export function renderInfo(app) {
  const tree = app.tree;
  const node = tree.current;
  const view = app.viewFor(node);
  const game = tree.viewGame(node, view);
  const pos = game.position;
  const wrap = h('div', { class: 'info' });

  const views = ['side', 'red', 'black', 'public', ...(tree.hasLayout ? ['arbiter'] : [])];
  wrap.append(h('div', { class: 'block' },
    h('h3', {}, 'Knowledge'),
    h('div', { class: 'seg' }, views.map((v) => h('button', {
      class: app.view === v ? 'on' : null,
      onclick: () => app.setView(v),
    }, VIEW_LABELS[v]))),
    h('p', { class: 'note' }, view === 'arbiter'
      ? 'Everything is known, including every hidden identity.'
      : view === 'public'
        ? 'What a spectator knows: no captured dark piece is identified.'
        : `What ${view === 'red' ? 'Red' : 'Black'} knows. The engines and the pools use this view.`),
    tree.hasLayout ? h('label', { class: 'check', style: { marginTop: '8px' } },
      h('input', { type: 'checkbox', checked: app.peek, onchange: (e) => app.setPeek(e.target.checked) }),
      'Show hidden identities on the board') : null));

  wrap.append(h('div', { class: 'block' }, h('h3', {}, 'Hidden pieces'), h('div', { class: 'pools' }, poolRow(app, game, BLACK), poolRow(app, game, RED))));

  const tags = tree.meta.tags ?? {};
  const result = node.game.result ?? timeResult(node);
  const r = result ? resultText(result) : null;
  wrap.append(h('div', { class: 'block' },
    h('h3', {}, 'Game'),
    h('dl', { class: 'kv' },
      tags.red || tags.black ? [h('dt', {}, 'Players'), h('dd', {}, `${tags.red ?? '?'} – ${tags.black ?? '?'}`)] : null,
      tags.event ? [h('dt', {}, 'Event'), h('dd', {}, tags.event)] : null,
      h('dt', {}, 'Rules'), h('dd', { class: 'mono' }, tree.rules.id),
      h('dt', {}, 'Round'), h('dd', { class: 'num' }, String(pos.round)),
      h('dt', {}, 'Move limit'), h('dd', { class: 'num' }, `${pos.limitCount} / 120`),
      h('dt', {}, 'Layout'), h('dd', {}, tree.hasLayout ? 'dealt by the app, hidden' : 'reveals are chosen as they happen'),
      r ? [h('dt', {}, 'Result'), h('dd', {}, `${r.who} · ${r.why}`)] : null)));

  const jps = pos.toJPS();
  wrap.append(h('div', { class: 'block' },
    h('h3', {}, `Position (${VIEW_LABELS[view] ?? view})`),
    h('div', { class: 'jps' }, h('code', {}, jps),
      h('button', { class: 'icon-btn sm', title: 'Copy', onclick: () => navigator.clipboard.writeText(jps).then(() => toast('Position copied')) }, icon('copy')))));
  return wrap;
}
