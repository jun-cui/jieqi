// The other direction of the dialect's moves, for the tests: what a UCI engine reads in a token.

import { DARK, POOL_TYPES, UNKNOWN, formatMoveCode, parsePoint } from 'jieqi-standard';
import { uciPiece } from '../dialect.js';

/**
 * The outcome code (spec 4) of a dialect token played in `pos`, the position before it as its
 * holder sees it. A capture of a dark piece that the token says nothing about is written ":?".
 */
export function tokenToCode(token, pos) {
  const [, fromName, toName, letters] = /^([a-i]\d)([a-i]\d)([a-z]{0,2})$/i.exec(token) ?? [];
  if (!fromName) throw new Error(`"${token}" is not a move of the dialect`);
  const from = parsePoint(fromName);
  const to = parsePoint(toName);
  const side = pos.turn;
  const rest = [...letters].filter((letter) => letter !== 'x');
  /** The type the next letter stands for, if it is one of `owner`'s. */
  const identity = (owner) => {
    const type = uciPiece(rest.shift() ?? '') * owner;
    return POOL_TYPES.includes(type) ? type : 0;
  };
  let reveal = 0;
  let captured = 0;
  if (pos.board[from] === side * DARK) {
    reveal = identity(side);
    if (!reveal) throw new Error(`${token}: a dark piece moved, so its identity must follow, in its side's case`);
  }
  if (pos.board[to] === -side * DARK) {
    captured = rest.length ? identity(-side) : UNKNOWN;
    if (!captured) throw new Error(`${token}: the captured identity must be in the victim's case`);
  }
  if (rest.length) throw new Error(`${token}: no dark piece was captured, so no identity can follow`);
  return formatMoveCode({ from, to, reveal, captured });
}
