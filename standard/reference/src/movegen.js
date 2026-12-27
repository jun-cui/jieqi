// Move generation and General safety (spec 1, rules 3-6).
//
// A move is an integer: from | (to << 7). Generation works on the bare board,
// so it never needs hidden information (rule 6.4).

import {
  RED, BLACK, GENERAL, ADVISOR, ELEPHANT, HORSE, CHARIOT, CANNON, SOLDIER, DARK, POINTS,
  ROLE, RAYS, ORTHO_STEPS, DIAG_STEPS, ELEPHANT_STEPS, HORSE_STEPS, HORSE_ATTACKERS,
  SOLDIER_STEPS, SOLDIER_ATTACKERS, PALACES, belongsTo, inPalace, onOwnSide, sideIndex,
} from './board.js';

export const encodeMove = (from, to) => from | (to << 7);
export const moveFrom = (m) => m & 127;
export const moveTo = (m) => m >> 7;

/** The type a piece moves as: its identity, or its role when dark. */
export function kindAt(board, p) {
  const t = Math.abs(board[p]);
  return t === DARK ? ROLE[p] : t;
}

/** Append the pseudo-legal moves of the piece on p to `out`. */
function pieceMoves(board, p, out, capturesOnly = false) {
  const piece = board[p];
  const side = piece > 0 ? RED : BLACK;
  const dark = Math.abs(piece) === DARK;
  const add = (to) => {
    const target = board[to];
    if (target === 0 ? !capturesOnly : !belongsTo(target, side)) out.push(encodeMove(p, to));
  };
  switch (kindAt(board, p)) {
    case GENERAL:
      for (const to of ORTHO_STEPS[p]) if (inPalace(side, to)) add(to);
      break;
    case ADVISOR:
      // rule 3.3: an Advisor-role dark piece stays in the palace; rule 4.2: a revealed one roams.
      for (const to of DIAG_STEPS[p]) if (!dark || inPalace(side, to)) add(to);
      break;
    case ELEPHANT:
      // rule 4.3: a revealed Elephant may cross the river; the eye must be empty.
      for (const { to, eye } of ELEPHANT_STEPS[p]) {
        if (board[eye] === 0 && (!dark || onOwnSide(side, to))) add(to);
      }
      break;
    case HORSE:
      for (const { to, leg } of HORSE_STEPS[p]) if (board[leg] === 0) add(to);
      break;
    case CHARIOT:
      for (const ray of RAYS[p]) {
        for (const to of ray) {
          add(to);
          if (board[to] !== 0) break;
        }
      }
      break;
    case CANNON:
      for (const ray of RAYS[p]) {
        let i = 0;
        for (; i < ray.length && board[ray[i]] === 0; i++) add(ray[i]);
        // ray[i] is the screen: only the next piece behind it can be captured.
        for (i++; i < ray.length; i++) {
          if (board[ray[i]] === 0) continue;
          add(ray[i]);
          break;
        }
      }
      break;
    case SOLDIER:
      for (const to of SOLDIER_STEPS[sideIndex(side)][p]) add(to);
      break;
    default:
      break;
  }
}

/** All pseudo-legal moves of `side` (movement rules only, General safety ignored). */
export function pseudoMoves(board, side, capturesOnly = false) {
  const out = [];
  for (let p = 0; p < POINTS; p++) {
    if (belongsTo(board[p], side)) pieceMoves(board, p, out, capturesOnly);
  }
  return out;
}

/** The point side's General stands on, or -1 if it is not in its palace. */
export function findGeneral(board, side) {
  for (const p of PALACES[sideIndex(side)]) if (board[p] === side * GENERAL) return p;
  return -1;
}

/**
 * True if side's General is under jiang (rule 6.1), counting facing Generals
 * (rule 6.2).
 */
export function generalInDanger(board, side) {
  const g = findGeneral(board, side);
  if (g < 0) return false;
  const enemy = -side;
  const kindOfEnemy = (p) => (belongsTo(board[p], enemy) ? kindAt(board, p) : 0);
  for (const ray of RAYS[g]) {
    let i = 0;
    while (i < ray.length && board[ray[i]] === 0) i++;
    if (i === ray.length) continue;
    // Each General is in its palace, so only a column can lie open between them.
    const nearest = kindOfEnemy(ray[i]);
    if (nearest === CHARIOT || nearest === GENERAL) return true;
    i++;
    while (i < ray.length && board[ray[i]] === 0) i++;
    if (i < ray.length && kindOfEnemy(ray[i]) === CANNON) return true;
  }
  // No dark piece reaches the other palace in any other role, so these are all revealed.
  for (const { from, leg } of HORSE_ATTACKERS[g]) if (board[from] === enemy * HORSE && board[leg] === 0) return true;
  for (const { to, eye } of ELEPHANT_STEPS[g]) if (board[to] === enemy * ELEPHANT && board[eye] === 0) return true;
  return DIAG_STEPS[g].some((from) => board[from] === enemy * ADVISOR)
    || SOLDIER_ATTACKERS[sideIndex(enemy)][g].some((from) => board[from] === enemy * SOLDIER);
}

/** True if the move does not leave the mover's General in danger (rule 6.3). */
export function isSafe(board, side, m) {
  const from = moveFrom(m);
  const to = moveTo(m);
  const moving = board[from];
  const target = board[to];
  board[to] = moving;
  board[from] = 0;
  const safe = !generalInDanger(board, side);
  board[from] = moving;
  board[to] = target;
  return safe;
}

/** Legal moves for the side to move of a Position. */
export function legalMoves(pos, capturesOnly = false) {
  return pseudoMoves(pos.board, pos.turn, capturesOnly).filter((m) => isSafe(pos.board, pos.turn, m));
}

/** True if the side to move has at least one legal move. */
export function hasLegalMove(pos) {
  return pseudoMoves(pos.board, pos.turn).some((m) => isSafe(pos.board, pos.turn, m));
}

export function isLegalMove(pos, m) {
  const from = moveFrom(m);
  if (!belongsTo(pos.board[from], pos.turn)) return false;
  const moves = [];
  pieceMoves(pos.board, from, moves);
  return moves.includes(m) && isSafe(pos.board, pos.turn, m);
}
