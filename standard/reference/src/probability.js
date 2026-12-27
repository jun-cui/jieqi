// The probability model (spec 8): pools, reveal odds, and tree counts.

import { DARK, POOL_TYPES, TYPE_LETTERS } from './board.js';
import { legalMoves, moveFrom, moveTo } from './movegen.js';
import { decisionCode, UNKNOWN } from './moves.js';

/** Captured dark pieces of `side` whose identities the holder of `pos` does not know. */
export function unknownCaptured(pos, side) {
  return pos.poolSize(side) - pos.darkCount(side);
}

/**
 * Odds of each identity for any one dark piece of `side` (spec 8, Theorem 2):
 * every dark piece is equally likely to be any identity left in the pool.
 * Returns [{ type, letter, count, total, p }] in pool order; exact fractions are count / total.
 */
export function revealOdds(pos, side) {
  const pool = pos.pool(side);
  const total = pos.poolSize(side);
  return POOL_TYPES.filter((t) => pool[t] > 0)
    .map((t) => ({ type: t, letter: TYPE_LETTERS[t], count: pool[t], total, p: pool[t] / total }));
}

/**
 * The chance outcomes of playing `move` in `pos`, with integer weights.
 * Without a layout, a moving dark piece branches on each identity in its pool,
 * and a captured dark piece stays unknown, so the capturer's pool view of the
 * opponent does not change. With a layout, every outcome is fixed.
 */
export function outcomesOf(pos, move) {
  const from = moveFrom(move);
  const to = moveTo(move);
  const side = pos.turn;
  const moverDark = pos.board[from] === side * DARK;
  const targetDark = pos.board[to] === -side * DARK;
  if (pos.layout) {
    return [{ reveal: moverDark ? pos.layout[from] : 0, captured: targetDark ? pos.layout[to] : 0, weight: 1 }];
  }
  const captured = targetDark ? UNKNOWN : 0;
  if (!moverDark) return [{ reveal: 0, captured, weight: 1 }];
  const pool = pos.pool(side);
  const out = [];
  for (const t of POOL_TYPES) if (pool[t] > 0) out.push({ reveal: t, captured, weight: pool[t] });
  return out;
}

/**
 * Tree count (spec 8, section 5): the number of distinct sequences of
 * `depth` moves with their chance outcomes. With a layout the count has no
 * chance branching ("layout" mode); without one it branches on reveals
 * ("chance" mode).
 */
export function treeCount(pos, depth) {
  if (depth === 0) return 1;
  let total = 0;
  for (const m of legalMoves(pos)) total += countFrom(pos, m, depth);
  return total;
}

/** Tree count split by first move: [{ move: "h2e2", count }]. */
export function treeCountByMove(pos, depth) {
  return legalMoves(pos).map((m) => ({ move: decisionCode(m), count: countFrom(pos, m, depth) }));
}

/** The part of a tree count that begins with `move`. */
function countFrom(pos, move, depth) {
  const outcomes = outcomesOf(pos, move);
  if (depth <= 1) return outcomes.length;
  let total = 0;
  for (const o of outcomes) {
    const undo = pos.makeMove(move, o.reveal, o.captured);
    total += treeCount(pos, depth - 1);
    pos.unmakeMove(undo);
  }
  return total;
}
