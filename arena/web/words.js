// Results, limits and Elo differences in words, as the arena writes them.

import { REASONS, clockLabel, formatMs, formatNodes } from 'jieqi-shared/web/text.js';

const MARKS = { 'red-win': '1–0', 'black-win': '0–1', draw: '½–½' };

/** Red's points and Black's: "1–0". */
export const markText = ({ outcome }) => MARKS[outcome];

/** Why a game ended. The only games the arena adjudicates are those that reach the move cap. */
export const reasonText = (reason) => (reason === 'adjudication' ? 'move cap' : REASONS[reason] ?? reason);

/** What the arbiter remarked on a game, a line for each: why it was lost apart from the board, and the engines' errors. */
export const remarks = ({ note, errors }) => [note, ...errors].filter(Boolean).join('\n');

/** Points: "12", "12.5". */
export const pointsText = (points) => points.toFixed(Number.isInteger(points) ? 0 : 1);

/** An Elo difference: "+12.3"; "–" where there is none, and an infinite one for nothing but wins or losses. */
export function eloText(elo) {
  if (typeof elo !== 'number') return '–';
  return `${elo < 0 ? '−' : '+'}${Math.abs(elo) > 1200 ? '∞' : Math.abs(elo).toFixed(1)}`;
}

/** A limit: "10K nodes", "depth 8", "200ms a move", "1 min + 0.6 s". */
export function limitText({ kind, nodes, depth, timeMs, baseMs, incMs }) {
  if (kind === 'nodes') return `${formatNodes(nodes)} nodes`;
  if (kind === 'depth') return `depth ${depth}`;
  return kind === 'time' ? `${formatMs(timeMs)} a move` : clockLabel(baseMs, incMs);
}
