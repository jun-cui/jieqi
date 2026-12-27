// Helpers on top of jieqi-standard for the GUI: the sides and the views by name, hidden and
// captured pieces, scores in the game, and moves written for people.

import {
  RED, BLACK, DARK, POOL_TYPES, TYPE_LETTERS, belongsTo, displayMove, letterPiece, parseMoveCode, randomLayout, sideName,
} from 'jieqi-standard';
import { redScore } from 'jieqi-shared/web/score.js';

/** The sides by name, each with its label. */
export const SIDES = { red: 'Red', black: 'Black' };

export const sideLabel = (side) => SIDES[sideName(side)];

/** The side to move at a node of the game (tree.js), by name. */
export const turnAt = (node) => sideName(node.game.turn);

/** The knowledge views, and 'side', that of the side to move. */
export const VIEW_LABELS = { side: 'To move', red: 'Red', black: 'Black', public: 'Spectator', arbiter: 'Arbiter' };

/**
 * What the dark pieces of `side` can still be, as `pos` knows it: `items`, [{ type, letter, count }],
 * `total`, how many identities that is, and `unknown`, how many of them belong to captured pieces.
 */
export function poolOf(pos, side) {
  const pool = pos.pool(side);
  const items = POOL_TYPES.filter((t) => pool[t] > 0).map((t) => ({ type: t, letter: TYPE_LETTERS[t], count: pool[t] }));
  const total = items.reduce((n, x) => n + x.count, 0);
  return { items, total, unknown: total - pos.darkCount(side) };
}

/** The position with its hidden identities dealt at random. Those left over are captured pieces', and leave the pools. */
export function deal(pos) {
  const letters = randomLayout(pos);
  const dealt = pos.clone();
  for (const pool of dealt.pools) pool.fill(0);
  for (const letter of letters) {
    const piece = letterPiece(letter);
    dealt.pool(Math.sign(piece))[Math.abs(piece)]++;
  }
  return dealt.setLayout(letters);
}

/**
 * Red's score { ev, kill } at a node of the game, as an engine or its record gave it; null if none did.
 * That of `view`, the one in use, if there is one: the others know other things, and judge by those.
 */
export function scoreAt(node, view) {
  const said = node.evals[view] ?? Object.values(node.evals)[0];
  return said ? redScore(said.score, node.game.turn) : null;
}

/** The captured pieces as `game` knows them, by owner: [{ type (0 if unknown), dark, round }]. */
export function capturedPieces(game) {
  const out = { [RED]: [], [BLACK]: [] };
  const replay = game.start.clone();
  for (const { from, to, move, reveal, captured, capture } of game.history) {
    if (capture) {
      const piece = replay.board[to];
      const dark = Math.abs(piece) === DARK;
      out[Math.sign(piece)].push({ type: dark ? Math.max(captured, 0) : Math.abs(piece), dark, round: replay.round });
    }
    replay.makeMove(move, reveal, captured);
  }
  return out;
}

/**
 * A move for people. `mode`: 'zh' (炮二平五), 'en' (C2.5) or 'code' (h2e2=C). Returns { text, reveal }
 * where `reveal` is the "(X)" part, kept apart so that it can be shown lighter.
 */
export function notate(pos, code, mode) {
  if (mode === 'code') return { text: code, reveal: '' };
  try {
    const [, text, reveal = ''] = /^(.*?)(\([^)]*\))?$/.exec(displayMove(pos, code, { lang: mode }));
    return { text, reveal };
  } catch {
    return { text: code, reveal: '' }; // not a move in this position
  }
}

/** How much of an engine's line is shown. */
const LINE_MOVES = 14;

/**
 * An engine's line in notation: [{ code, text, full }]. Short, as engine lines are usually shown:
 * a dark piece goes by its role (兵九进一, not 暗兵九进一(兵)); `full` has the marker and the
 * reveal the line assumes. Only for showing it, so the moves are made on a copy of the position
 * without the rules' checks, which keeps it cheap enough to run for every line an engine reports.
 */
export function notateLine(start, codes, mode) {
  const pos = start.clone();
  pos.layout = null;
  const out = [];
  for (const code of codes.slice(0, LINE_MOVES)) {
    const { from, move, reveal, captured } = parseMoveCode(code);
    const piece = pos.board[from];
    if (!belongsTo(piece, pos.turn)) break;
    const written = notate(pos, code, mode);
    const dark = Math.abs(piece) === DARK && mode !== 'code';
    out.push({ code, text: dark ? written.text.slice(1) : written.text, full: written.text + written.reveal });
    pos.makeMove(move, reveal, captured);
  }
  return out;
}
