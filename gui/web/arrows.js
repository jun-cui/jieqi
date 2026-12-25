// What the engines would play, as arrows on the board: the best move of each. Engines that agree on a
// move share its arrow, which has a stripe for each of them.

import { parseMoveCode, colOf, rowOf } from 'jieqi-standard';

/** The best move now in an engine's output (`out` of its panel), as { from, to }, or null. */
export function bestMove(out) {
  try {
    const { from, to } = parseMoveCode(out.candidates[0]?.move ?? out.iterations[0]?.line[0]);
    return { from, to };
  } catch {
    return null;
  }
}

const length = ({ from, to }) => Math.hypot(colOf(from) - colOf(to), rowOf(from) - rowOf(to));

/** The arrows (see Board.setArrows) of the engines given as [{ color, best }]. */
export function engineArrows(engines) {
  const arrows = new Map();
  for (const { color, best } of engines) {
    if (!best) continue;
    const key = `${best.from} ${best.to}`;
    if (!arrows.has(key)) arrows.set(key, { ...best, colors: [] });
    arrows.get(key).colors.push(`c${color}`);
  }
  // Of two moves along the same line the shorter lies on top.
  return [...arrows.values()].sort((a, b) => length(b) - length(a));
}
