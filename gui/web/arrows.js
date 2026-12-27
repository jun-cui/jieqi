// What the engines would play, as arrows on the board: the best move of each. Engines that agree on a
// move share its arrow, which has a stripe for each of them.

import { colOf, rowOf } from 'jieqi-standard';

const length = ({ from, to }) => Math.hypot(colOf(from) - colOf(to), rowOf(from) - rowOf(to));

/** The arrows (see Board.setArrows) of the engines given as [{ color, best }], where `best` is a move { from, to }. */
export function engineArrows(engines) {
  const arrows = new Map();
  for (const { color, best } of engines) {
    const key = `${best.from} ${best.to}`;
    if (!arrows.has(key)) arrows.set(key, { ...best, colors: [] });
    arrows.get(key).colors.push(`c${color}`);
  }
  // Of two moves along the same line the shorter lies on top.
  return [...arrows.values()].sort((a, b) => length(b) - length(a));
}
