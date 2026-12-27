// The Moves tab: Red's expected score over the game, and the moves, round by round, with their
// variations and comments.

import { RED } from 'jieqi-standard';
import { h, s } from 'jieqi-shared/web/dom.js';
import { icon } from 'jieqi-shared/web/icons.js';
import { menu } from 'jieqi-shared/web/popups.js';
import { formatMs } from 'jieqi-shared/web/text.js';
import { copyText } from './files.js';
import { notate, scoreAt } from './jieqi.js';
import { resultText } from './words.js';

export function movesTab(app) {
  const { tree } = app;
  const line = tree.mainline();
  const result = tree.result();
  const { who, why } = result ? resultText(result) : {};
  return [
    graph(app, [tree.root, ...line]),
    h('div', { class: 'moves' },
      commentOf(tree.root),
      line.length ? rounds(line).map((moves) => roundRow(app, moves)) : h('div', { class: 'faint' }, 'No moves yet.'),
      result && h('div', { class: 'result-line' }, `${who} · ${why}`)),
  ];
}

/** Red's expected score over the positions `nodes` of the game, as far as it is known. A click goes to one. */
function graph(app, nodes) {
  const points = nodes.flatMap((node, i) => {
    const score = scoreAt(node, app.viewFor(node));
    return score ? [{ i, share: score.kill ? Number(score.kill > 0) : score.ev }] : [];
  });
  if (points.length < 2) return null;
  const last = nodes.length - 1;
  const x = (i) => ((i / last) * 100).toFixed(2);
  const line = `M${points.map(({ i, share }) => `${x(i)},${((1 - share) * 40).toFixed(2)}`).join('L')}`;
  const now = nodes.indexOf(app.tree.current);
  const svg = s('svg', {
    viewBox: '0 0 100 40',
    preserveAspectRatio: 'none',
    onclick: (e) => {
      const { left, width } = svg.getBoundingClientRect();
      const i = Math.round(((e.clientX - left) / width) * last);
      app.moves.goTo(nodes[Math.min(Math.max(i, 0), last)]);
    },
  },
  s('path', { d: `${line}L${x(points.at(-1).i)},40L${x(points[0].i)},40Z`, class: 'area' }),
  s('line', { x1: 0, x2: 100, y1: 20, y2: 20, class: 'mid' }),
  s('path', { d: line, class: 'line' }),
  now >= 0 && s('line', { x1: x(now), x2: x(now), y1: 0, y2: 40, class: 'now' }));
  return h('div', { class: 'graph', title: "Red's expected score over the game" }, svg);
}

/** The moves of a line by round, one or two in each. */
function rounds(line) {
  const all = [];
  for (const node of line) {
    if (isRed(node) || !all.length) all.push([]);
    all.at(-1).push(node);
  }
  return all;
}

const isRed = (node) => node.entry.side === RED;
const roundOf = (node) => node.parent.game.position.round;

/** The moves of a round in a row, and under it the other moves played there, and what was said of them. */
const roundRow = (app, moves) => [
  h('div', { class: 'round' },
    h('span', { class: 'no' }, `${roundOf(moves[0])}.`),
    !isRed(moves[0]) && h('span', { class: 'faint' }, '…'),
    moves.map((node) => moveLink(app, node, isRed(node) && 'red'))),
  moves.map((node) => [
    node.parent.children.length > 1
      && h('div', { class: 'variations' }, node.parent.children.slice(1).map((other) => variation(app, other))),
    commentOf(node),
  ]),
];

const commentOf = ({ comment }) => comment && h('div', { class: 'comment' }, comment);

/** A variation from its first move on, with its own variations in brackets. */
function variation(app, start) {
  const parts = [];
  let numbered = false; // whether the round of the next move is clear
  for (let node = start; node; [node] = node.children) {
    if (isRed(node) || !numbered) parts.push(h('span', { class: 'no' }, `${roundOf(node)}${isRed(node) ? '.' : '…'}`));
    parts.push(moveLink(app, node), ' ');
    numbered = true;
    if (node === start) continue;
    for (const other of node.parent.children.slice(1)) {
      parts.push('(', variation(app, other), ') ');
      numbered = false;
    }
  }
  return h('span', { class: 'variation' }, parts);
}

/** A move, which a click goes to; a right click has more. */
function moveLink(app, node, className) {
  const { entry, timing } = node;
  const { text, reveal } = notate(node.parent.game.position, entry.code, app.settings.notation);
  return h('span', {
    class: ['link', className, node === app.tree.current && 'current'],
    title: timing?.time_ms === undefined ? entry.code : `${entry.code} · ${formatMs(timing.time_ms)}`,
    onclick: () => app.moves.goTo(node),
    oncontextmenu: (e) => openMoveMenu(app, node, e),
  }, text, reveal && h('span', { class: 'reveal' }, reveal));
}

function openMoveMenu(app, node, e) {
  e.preventDefault();
  const { tree } = app;
  menu({ x: e.clientX, y: e.clientY }, [
    {
      label: 'Make main line',
      icon: icon('check'),
      disabled: tree.isOnMainline(node),
      onClick: () => {
        tree.promote(node);
        app.render();
      },
    },
    { label: 'Copy moves to here', icon: icon('copy'), onClick: () => copyText(tree.codes(node).join(' '), 'Moves copied') },
    'sep',
    { label: 'Delete from here', icon: icon('trash'), onClick: () => app.moves.remove(node) },
  ]);
}
