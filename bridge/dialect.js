// The Pikafish Jieqi dialect of UCI, and how it maps onto the standard's formats.
//
// Every UCI Jieqi engine there is (Pikafish's jieqi branches, PikaJieQi, AB-JChess, jqe) writes
// positions and moves the way Pikafish's Jieqi branch does:
//
//   FEN    xxxxkxxxx/9/1x5x1/x1x1x1x1x/9/9/X1X1X1X1X/1X5X1/9/XXXXKXXXX w R2A2C2P5N2B2r2a2c2p5n2b2 0 1
//          board (K A B N R C P, X for a dark piece), side (w is Red), one field of pools (Red's in
//          upper case, then Black's, in the order R A C P N B; "-" when both are empty), the
//          no-capture count and the round
//   move   h2e2      a move of a revealed piece
//          h2e2C     a dark piece moved and turned out to be a Cannon (in the mover's case)
//          b7b0cN    ... and the capturer was told that the dark piece it took was a Horse
//                    (in the victim's case); whoever was not told writes nothing: b7b0c
//          a5a6p     a revealed piece took a dark piece and its side was told it was a Soldier
//
// The pools mean what a JPS's pools mean: the identities the holder cannot yet account for, its
// own dark pieces captured unseen included. The translation is therefore exact both ways.

import {
  RED, BLACK, DARK, ADVISOR, ELEPHANT, HORSE, CHARIOT, CANNON, SOLDIER, POOL_TYPES, UNKNOWN, VIEWS,
  letterPiece, pieceLetter, pointName, parseMoveCode, formatMoveCode, isLegalMove,
} from 'jieqi-standard';

/** The dialect's letter of each type code. */
const LETTERS = ' KABNRCPX';
/** The order the dialect writes pools in. */
const POOL_ORDER = [CHARIOT, ADVISOR, CANNON, SOLDIER, HORSE, ELEPHANT];

/** The views whose positions a FEN can hold: not the arbiter's, for it has no place for the layout. */
export const FEN_VIEWS = VIEWS.filter((view) => view !== 'arbiter');

/** The dialect's letter for a piece, its side times its type: upper case for Red. */
function uciLetter(piece) {
  const letter = LETTERS[Math.abs(piece)];
  return piece > 0 ? letter : letter.toLowerCase();
}

/** Inverse of uciLetter; returns 0 for a letter the dialect does not have. */
export function uciPiece(letter) {
  const type = Math.max(0, LETTERS.indexOf(letter.toUpperCase()));
  return letter === letter.toUpperCase() ? type : -type;
}

/** A position (the standard's Position) as the dialect's FEN. */
export function toFen(pos) {
  const board = pos.boardField().replace(/[a-z]/gi, (letter) => uciLetter(letterPiece(letter)));
  const pool = (side) => POOL_ORDER.filter((type) => pos.pool(side)[type] > 0)
    .map((type) => uciLetter(side * type) + pos.pool(side)[type]).join('');
  return `${board} ${pos.turn === RED ? 'w' : 'b'} ${pool(RED) + pool(BLACK) || '-'} ${pos.limitCount} ${pos.round}`;
}

/**
 * A FEN of the dialect as a JPS. Lenient where engines differ (`r` for Red, pools in any order,
 * missing counters), but every letter must make sense; the result is then checked as any JPS is.
 */
export function fenToJps(fen) {
  // Pikafish writes empty pools as an empty field ("b  0 83"), not as "-".
  const fields = fen.trim().replace(/^(\S+ [wrb]) {2}/, '$1 - ').split(/\s+/);
  const [board, turn, pools = '-', limit = '', round = ''] = fields;
  if (!/^[wrb]$/.test(turn)) throw new Error(`"${turn}" is not a side to move`);
  if (!/^(-|([a-z]\d+)+)$/i.test(pools)) throw new Error(`"${pools}" is not a pool field`);
  const pieceOf = (letter) => {
    const piece = uciPiece(letter);
    if (!piece) throw new Error(`"${letter}" is not a piece letter of the dialect`);
    return piece;
  };
  const counts = new Map();
  for (const [, letter, count] of pools.matchAll(/([a-z])(\d+)/gi)) {
    const piece = pieceOf(letter);
    if (!POOL_TYPES.includes(Math.abs(piece))) throw new Error(`"${letter}" cannot be in a pool`);
    counts.set(piece, (counts.get(piece) ?? 0) + Number(count));
  }
  const pool = (side) => POOL_TYPES.map((type) => side * type).filter((piece) => counts.get(piece) > 0)
    .map((piece) => pieceLetter(piece) + counts.get(piece)).join('') || '-';
  return [
    board.replace(/[a-z]/gi, (letter) => pieceLetter(pieceOf(letter))),
    turn === 'b' ? 'b' : 'r',
    pool(RED),
    pool(BLACK),
    /^\d+$/.test(limit) ? Number(limit) : 0,
    /^[1-9]\d*$/.test(round) ? round : 1,
  ].join(' ');
}

/**
 * The dialect's token for a move as one side saw it: a history entry of the standard's Game
 * ({ side, from, to, reveal, captured }, captured being UNKNOWN when this view was not told).
 *
 * `padReveals`: Pikafish's jieqi_old parser keeps the captured identity of the previous move when a
 * token has a reveal and nothing after it, so a lone reveal is written with an "x" after it
 * (h2e2Cx), as its own GUIs do. Strict parsers (AB-JChess) refuse the "x"; jqe ignores it.
 */
export function toToken({ side, from, to, reveal, captured }, { padReveals = false } = {}) {
  let token = pointName(from) + pointName(to);
  if (reveal) token += uciLetter(side * reveal);
  if (captured > 0) token += uciLetter(-side * captured);
  else if (reveal && padReveals) token += 'x';
  return token;
}

/** The position command for a game (the standard's Game): its start and every move, as its view saw them. */
export function positionCommand(game, { padReveals }) {
  const tokens = game.history.map((entry) => toToken(entry, { padReveals }));
  return ['position fen', toFen(game.start), ...(tokens.length ? ['moves', ...tokens] : [])].join(' ');
}

/** Whether an engine's UCI name is one of the Pikafish jieqi_old family, whose parser needs padded reveals. */
export const isPikafishFamily = (name) => /pika/i.test(name);

/** The four-character decision in an engine's move, or null if it is not one ("(none)", "0000"). */
export function decisionOf(token = '') {
  const [decision, from, to] = /^([a-i]\d)([a-i]\d)/.exec(token) ?? [];
  return decision && from !== to ? decision : null;
}

/**
 * What the bridge uses of a UCI info line, each where the line has it: { string } alone, or depth,
 * nodes, time, nps, multipv, pv, and score as { cp } or { mate }. A score that is only a bound is
 * left out.
 */
export function parseInfo(line) {
  const words = line.split(/\s+/);
  const info = {};
  let i = 1;
  const number = () => (/^-?\d+$/.test(words[i]) ? Number(words[i++]) : undefined);
  while (i < words.length) {
    const word = words[i++];
    if (word === 'string') return { string: words.slice(i).join(' ') };
    if (['depth', 'nodes', 'time', 'nps', 'multipv'].includes(word)) {
      info[word] = number();
    } else if (word === 'score') {
      const score = { [words[i++]]: number() };
      if (!/^(lower|upper)bound$/.test(words[i])) info.score = score;
    } else if (word === 'pv') {
      info.pv = [];
      while (decisionOf(words[i])) info.pv.push(words[i++]);
    }
  }
  return info;
}

/**
 * The expected score (spec 7, section 6) of a UCI score, for the side to move: a logistic of the
 * engine's `cp`, `scale` of them to the unit, and 1 or 0 for a `mate` score. jqe and AB-JChess
 * average their chance nodes in exactly this space, with a scale of 430. Null without a score.
 */
export function evFromScore(score, scale) {
  if (score?.mate !== undefined) return score.mate > 0 ? 1 : 0;
  if (score?.cp === undefined) return null;
  return Math.round(10000 / (1 + Math.exp(-score.cp / scale))) / 10000;
}

/**
 * An engine's main line (UCI's `pv`) as outcome codes (spec 7, section 8), from `start`. A dark
 * piece is assumed to be its likeliest identity, unless the engine wrote one; a dark piece captured
 * is written ":?". The line ends at the first move that is not legal here.
 */
export function lineFromUci(pv, start) {
  const pos = start.clone();
  const line = [];
  for (const token of pv) {
    const { from, to, move } = parseMoveCode(decisionOf(token));
    if (!isLegalMove(pos, move)) break;
    const side = pos.turn;
    const reveal = pos.board[from] === side * DARK ? assumedReveal(token[4], pos.pool(side), side) : 0;
    const captured = pos.board[to] === -side * DARK ? UNKNOWN : 0;
    line.push(formatMoveCode({ from, to, reveal, captured }));
    pos.makeMove(move, reveal, captured);
  }
  return line;
}

/** The identity a line assumes for a dark piece: the one the engine wrote, or else the first of the most numerous. */
function assumedReveal(letter, pool, side) {
  const written = letter ? uciPiece(letter) * side : 0;
  if (pool[written] > 0) return written;
  return POOL_TYPES.reduce((best, type) => (pool[type] > pool[best] ? type : best));
}

/**
 * The UCI go command for a JEP go (spec 7, section 9). `overheadMs` is kept back from every time
 * limit, for the pipes and the bridge; `searchmoves`, if given, restricts the engine to them.
 */
export function goCommand({ infinite, limits = {}, clock }, { turn, overheadMs = 0, searchmoves = [] }) {
  const words = ['go'];
  const whole = (ms = 0) => Math.max(0, Math.round(ms));
  const less = (ms = 0) => Math.max(1, whole(ms - overheadMs));
  if (infinite) words.push('infinite');
  else {
    if (limits.time_ms !== undefined) words.push('movetime', less(limits.time_ms));
    else if (clock) {
      const left = (side, ms) => (side === turn ? less(ms) : whole(ms));
      words.push('wtime', left(RED, clock.red_ms), 'btime', left(BLACK, clock.black_ms));
      words.push('winc', whole(clock.red_inc_ms), 'binc', whole(clock.black_inc_ms));
      if (clock.moves_to_go !== undefined) words.push('movestogo', clock.moves_to_go);
    }
    if (limits.depth !== undefined) words.push('depth', limits.depth);
    if (limits.nodes !== undefined) words.push('nodes', limits.nodes);
    // No limit at all: a second, as the engine kit does.
    if (words.length === 1) words.push('movetime', less(1000));
  }
  if (searchmoves.length) words.push('searchmoves', ...searchmoves);
  return words.join(' ');
}
