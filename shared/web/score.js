// What engines report of a position (spec 7, section 6), as the apps keep it and show it.

import { RED, parseMoveCode } from 'jieqi-standard';

/**
 * A score of the side to move, `turn`, as Red's: { ev, kill }, where Black's kill is negative. It is
 * its own inverse, so it also gives a score of Red's as `turn`'s.
 */
export const redScore = ({ ev, kill }, turn) => (turn === RED ? { ev, kill } : { ev: 1 - ev, kill: kill && -kill });

const isShare = (x) => typeof x === 'number' && x >= 0 && x <= 1;

/** The parts of a score that a record may hold (spec 5, section 3.6); null if it is not a score. */
export function cleanScore(score) {
  const { ev, wdl, kill } = score ?? {};
  if (!isShare(ev)) return null;
  return {
    ev,
    ...(Array.isArray(wdl) && wdl.length === 3 && wdl.every(isShare) && { wdl }),
    ...(Number.isInteger(kill) && kill !== 0 && { kill }),
  };
}

function isMoveCode(text) {
  try {
    return !!parseMoveCode(text);
  } catch {
    return false;
  }
}

/** The moves of a line, up to the first that is not a move code. */
export function cleanLine(line) {
  if (!Array.isArray(line)) return [];
  const end = line.findIndex((code) => !isMoveCode(code));
  return end < 0 ? line : line.slice(0, end);
}
