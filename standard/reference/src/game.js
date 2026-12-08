// Games: applying move outcomes, ending the game, and repetition (spec 1, rules 8-11).

import {
  RED, BLACK, DARK, GENERAL, ADVISOR, ELEPHANT, HORSE, CHARIOT, CANNON, SOLDIER, TYPE_LETTERS,
  onOwnSide, sideIndex, sideName,
} from './board.js';
import { Position } from './position.js';
import {
  legalMoves, hasLegalMove, generalInDanger, pseudoMoves, pieceMoves, isSafe, kindAt, isLegalMove,
} from './movegen.js';
import { parseMoveCode, formatMoveCode, decisionCode, UNKNOWN } from './moves.js';

export const BASE_RULESET = 'jieqi';
export const KNOWN_MODIFIERS = new Set(['open-capture', 'confined']);
export const MOVE_LIMIT = 120;

export class GameError extends Error {
  /** `forbidden` is set to the offence ('perpetual-jiang' or 'perpetual-chase') for a move rule 9.8 forbids. */
  constructor(message, { forbidden = null } = {}) {
    super(message);
    this.name = 'GameError';
    this.forbidden = forbidden;
  }
}

/** Parse a ruleset ID such as "jieqi", "jieqi+open-capture" or "jieqi+confined" (rule 11). */
export function parseRuleset(id = BASE_RULESET) {
  if (typeof id !== 'string') throw new GameError('ruleset ID must be a string');
  const [base, ...mods] = id.split('+');
  if (base !== BASE_RULESET) throw new GameError(`unknown ruleset "${base}"`);
  const modifiers = new Set();
  for (const m of mods) {
    if (!KNOWN_MODIFIERS.has(m)) throw new GameError(`unknown rule modifier "${m}"`);
    if (modifiers.has(m)) throw new GameError(`rule modifier "${m}" is repeated`);
    modifiers.add(m);
  }
  return { id, base, modifiers };
}

export const OUTCOMES = ['red-win', 'black-win', 'draw'];
export const RULE_REASONS = new Set(['kill', 'trap', 'perpetual-jiang', 'perpetual-chase', 'repetition', 'move-limit', 'bare-generals']);
export const WIN_REASONS = new Set(['kill', 'trap', 'perpetual-jiang', 'perpetual-chase', 'resignation', 'time', 'forfeit', 'adjudication']);
export const DRAW_REASONS = new Set(['repetition', 'move-limit', 'bare-generals', 'agreement', 'adjudication']);

const winFor = (side) => (side === RED ? 'red-win' : 'black-win');

export class Game {
  /**
   * @param {Position} start  Starting position. If it carries a layout, the game
   *                          is an arbiter game and reveals are filled in from it.
   */
  constructor(start = Position.start(), { rules = BASE_RULESET } = {}) {
    this.rules = parseRuleset(rules);
    this.start = start.clone();
    this.start.confined = this.rules.modifiers.has('confined');
    this.position = this.start.clone();
    this.history = [];
    this.result = null;
    // Positions since the last irreversible move (rule 9.2), oldest first.
    this._stretch = [this.position.clone()];
    this._keys = [this.position.key()];
    this._forbidden = null;
    this._checkEnd();
  }

  static fromMoves(start, codes, options) {
    const game = new Game(start, options);
    for (const code of codes) game.play(code);
    return game;
  }

  get turn() {
    return this.position.turn;
  }

  /** The legal moves: those rules 3 to 6 allow, less those rule 9.8 forbids. */
  legalMoves() {
    if (this.result) return [];
    const forbidden = this.forbidden();
    return legalMoves(this.position).filter((m) => !forbidden.has(m));
  }

  legalDecisions() {
    return this.legalMoves().map(decisionCode);
  }

  /**
   * The moves that rules 3 to 6 allow in the current position and rule 9.8 forbids, each with
   * the offence it would commit: Map(move -> 'perpetual-jiang' | 'perpetual-chase'). They do
   * not depend on whether the game is over; after a loss by rule 9.9 they are why.
   */
  forbidden() {
    if (!this._forbidden) this._forbidden = this._findForbidden();
    return this._forbidden;
  }

  /** What playing `input` would need: { moverDark, targetDark }. Throws if illegal. */
  inspect(input) {
    const m = typeof input === 'string' ? parseMoveCode(input) : input;
    const pos = this.position;
    const move = m.from | (m.to << 7);
    if (!Number.isInteger(m.from) || !Number.isInteger(m.to) || !isLegalMove(pos, move)) {
      throw new GameError(`illegal move ${Number.isInteger(move) ? decisionCode(move) : String(input)}`);
    }
    const offence = this.forbidden().get(move);
    if (offence) {
      const what = offence === 'perpetual-jiang' ? 'perpetual jiang (长将)' : 'perpetual chase (长捉)';
      throw new GameError(`forbidden move ${decisionCode(move)}: it repeats the position a third time, `
        + `and ${sideName(pos.turn)} would be the offender by ${what}; another move must be played (rule 9.8)`,
      { forbidden: offence });
    }
    const side = pos.turn;
    return {
      ...m,
      move,
      side,
      moverDark: pos.board[m.from] === side * DARK,
      targetDark: pos.board[m.to] === -side * DARK,
    };
  }

  /**
   * Play a move outcome: a move code string or { from, to, reveal, captured }.
   * In an arbiter game a bare decision is enough: outcomes come from the layout.
   */
  play(input) {
    if (this.result) throw new GameError('the game is already over');
    const m = this.inspect(input);
    const pos = this.position;
    const { side, moverDark, targetDark } = m;
    let reveal = m.reveal || 0;
    let captured = m.captured || 0;
    if (pos.layout) {
      if (moverDark) {
        const truth = pos.layout[m.from];
        if (reveal && reveal !== truth) throw new GameError(`reveal ${TYPE_LETTERS[reveal]} contradicts the layout`);
        reveal = truth;
      }
      if (targetDark) {
        const truth = pos.layout[m.to];
        if (captured > 0 && captured !== truth) throw new GameError(`capture disclosure ${TYPE_LETTERS[captured]} contradicts the layout`);
        captured = truth;
      }
    }
    if (moverDark && !reveal) throw new GameError('a dark piece moved, so the outcome must give its reveal (=X)');
    if (!moverDark && reveal) throw new GameError('the moving piece is revealed already, so there is no reveal');
    if (targetDark && !captured) throw new GameError('a dark piece was captured, so the outcome must give its identity or "?" (:X or :?)');
    if (!targetDark && captured) throw new GameError('no dark piece was captured, so there is no capture disclosure');
    if (captured === UNKNOWN && this.rules.modifiers.has('open-capture')) {
      throw new GameError('under open-capture every capture disclosure is public; "?" is not allowed');
    }
    if (moverDark && pos.pools[sideIndex(side)][reveal] <= 0) {
      throw new GameError(`reveal ${TYPE_LETTERS[reveal]} is impossible: that identity is not in the pool`);
    }
    if (captured > 0 && pos.pools[sideIndex(-side)][captured] <= 0) {
      throw new GameError(`capture disclosure ${TYPE_LETTERS[captured]} is impossible: that identity is not in the pool`);
    }
    const target = pos.board[m.to];
    pos.makeMove(m.move, reveal, captured);
    const entry = {
      index: this.history.length,
      side,
      from: m.from,
      to: m.to,
      move: m.move,
      reveal,
      captured,
      capture: target !== 0,
      code: formatMoveCode({ from: m.from, to: m.to, reveal, captured }),
      jiang: generalInDanger(pos.board, -side, pos.confined),
    };
    this.history.push(entry);
    if (moverDark || target !== 0) {
      this._stretch = [pos.clone()];
      this._keys = [pos.key()];
    } else {
      this._stretch.push(pos.clone());
      this._keys.push(pos.key());
    }
    this._checkEnd();
    return entry;
  }

  /** End the game for a reason outside the board: resignation, agreement, time, forfeit, adjudication. */
  end(outcome, reason, extra = {}) {
    if (this.result) throw new GameError('the game is already over');
    if (!OUTCOMES.includes(outcome)) throw new GameError(`unknown outcome "${outcome}"`);
    const allowed = outcome === 'draw' ? DRAW_REASONS : WIN_REASONS;
    if (!allowed.has(reason) || RULE_REASONS.has(reason)) {
      throw new GameError(`"${reason}" cannot be declared; it is decided by the board`);
    }
    this.result = { outcome, reason, ...extra };
    return this.result;
  }

  /** The move code of a history entry as a given view sees it (spec 5, section 4). */
  codeFor(entry, view) {
    return viewCode(entry, view, this.rules);
  }

  /** The rules that can end the game after a move, in the order of rule 8.9. */
  _checkEnd() {
    this._forbidden = null;
    const pos = this.position;
    if (!hasLegalMove(pos)) {
      const reason = generalInDanger(pos.board, pos.turn, pos.confined) ? 'kill' : 'trap';
      this.result = { outcome: winFor(-pos.turn), reason };
      return;
    }
    // Rule 9.7: a repetition without an offender is a draw, even if every move after it would be
    // forbidden. With an offender, the game goes on.
    const span = this._repetition(this._keys.length - 1);
    if (span !== null) {
      const moves = this._stretchMoves();
      const verdict = spanVerdict(this._stretch.slice(span), moves.slice(span));
      if (!verdict.offender) {
        this.result = { outcome: 'draw', reason: 'repetition', span: { from: moves[span].index, to: this.history.length - 1, kinds: verdict.kinds } };
        return;
      }
    }
    // Rule 9.9: a side that cannot change its move loses.
    const forbidden = this.forbidden();
    if (forbidden.size > 0 && !legalMoves(pos).some((m) => !forbidden.has(m))) {
      const jiang = [...forbidden.values()].includes('perpetual-jiang');
      this.result = { outcome: winFor(-pos.turn), reason: jiang ? 'perpetual-jiang' : 'perpetual-chase' };
      return;
    }
    if (pos.limitCount >= MOVE_LIMIT) {
      this.result = { outcome: 'draw', reason: 'move-limit' };
      return;
    }
    if (onlyGenerals(pos.board)) this.result = { outcome: 'draw', reason: 'bare-generals' };
  }

  /** The history entries of the moves within the reversible stretch, oldest first. */
  _stretchMoves() {
    return this.history.slice(this.history.length - (this._stretch.length - 1));
  }

  /**
   * If the position at index `i` of the stretch repeats (rule 9.3), the index where its span
   * starts: the occurrence two before it. Otherwise null.
   */
  _repetition(i, keys = this._keys) {
    const seen = [];
    for (let j = 0; j <= i; j++) if (keys[j] === keys[i]) seen.push(j);
    return seen.length >= 3 ? seen[seen.length - 3] : null;
  }

  /** Rule 9.8: the moves that would repeat a position with their own side as the offender. */
  _findForbidden() {
    const forbidden = new Map();
    // Two full cycles take at least eight moves.
    if (this._keys.length < 8) return forbidden;
    const pos = this.position;
    const side = pos.turn;
    const counts = new Map();
    for (const k of this._keys) counts.set(k, (counts.get(k) ?? 0) + 1);
    const stretchMoves = this._stretchMoves();
    for (const m of legalMoves(pos)) {
      // Captures and moves of dark pieces end the reversible stretch, so they never repeat.
      if (pos.board[m >> 7] !== 0 || pos.board[m & 127] === side * DARK) continue;
      const undo = pos.makeMove(m, 0, 0);
      const key = pos.key();
      const after = (counts.get(key) ?? 0) >= 2 ? pos.clone() : null;
      pos.unmakeMove(undo);
      if (!after) continue;
      const keys = [...this._keys, key];
      const start = this._repetition(keys.length - 1, keys);
      const positions = [...this._stretch.slice(start), after];
      const moves = [...stretchMoves.slice(start), { side, jiang: generalInDanger(after.board, -side, after.confined) }];
      const verdict = spanVerdict(positions, moves);
      if (verdict.offender === side) forbidden.set(m, verdict.offence);
    }
    return forbidden;
  }
}

/**
 * The verdict on a repetition span (rules 9.4, 9.6, 9.7): `positions` from the start of the span
 * to the repeated position, `moves` the { side, jiang } of each move between them, or
 * { side, kind } when the kind is already known. Returns { offender: RED | BLACK | 0, offence, kinds }.
 */
export function spanVerdict(positions, moves) {
  // 2 = perpetual jiang so far, 1 = perpetual chase so far, 0 = no offence.
  const level = { [RED]: 2, [BLACK]: 2 };
  const kinds = moves.map((move, i) => {
    const kind = move.kind ?? (move.jiang ? 'jiang' : isChase(positions[i], positions[i + 1], move.side) ? 'chase' : 'idle');
    if (kind === 'idle') level[move.side] = 0;
    if (kind === 'chase') level[move.side] = Math.min(level[move.side], 1);
    return kind;
  });
  if (level[RED] === level[BLACK]) return { offender: 0, offence: null, kinds };
  const offender = level[RED] > level[BLACK] ? RED : BLACK;
  return { offender, offence: level[offender] === 2 ? 'perpetual-jiang' : 'perpetual-chase', kinds };
}

function onlyGenerals(board) {
  for (let p = 0; p < 90; p++) {
    const v = board[p];
    if (v !== 0 && Math.abs(v) !== GENERAL) return false;
  }
  return true;
}

/**
 * The attacks of `side` in `pos` (rule 9.5): captures it could legally make if it were its turn,
 * by pieces other than the General and Soldiers, as target point -> attacking points. When
 * `ignoreSafety`, the safety of its General is not considered.
 */
function attacks(pos, side, ignoreSafety = false) {
  const board = pos.board;
  const map = new Map();
  for (const m of pseudoMoves(board, side, true, [], !!pos.confined)) {
    const f = m & 127;
    const t = m >> 7;
    const k = kindAt(board, f);
    if (k === GENERAL || k === SOLDIER || (!ignoreSafety && !isSafe(board, side, m, !!pos.confined))) continue;
    if (!map.has(t)) map.set(t, []);
    map.get(t).push(f);
  }
  return map;
}

/** Rule 9.5: an attacker of type `a` is worth less than a target of type `t`. */
const worthLess = (a, t) => (t === CHARIOT && (a === HORSE || a === CANNON || a === ADVISOR || a === ELEPHANT))
  || ((t === HORSE || t === CANNON) && (a === ADVISOR || a === ELEPHANT));

/** Can `side` legally capture from `from` on `to`? */
function canCapture(board, side, from, to, confined) {
  const m = from | (to << 7);
  const out = [];
  pieceMoves(board, from, out, true, confined);
  return out.includes(m) && isSafe(board, side, m, confined);
}

/** Rule 9.5: does the attack by the piece on f threaten the piece on t? */
function threatens(board, side, f, t, confined) {
  const a = kindAt(board, f);
  const target = Math.abs(board[t]);
  // An offer to exchange.
  if (a === target && canCapture(board, -side, t, f, confined)) return false;
  if (worthLess(a, target)) return true;
  // Unprotected: after the capture, the target's side has no legal move onto t.
  const b = Int8Array.from(board);
  b[t] = b[f];
  b[f] = 0;
  return !pseudoMoves(b, -side, true, [], confined).some((m) => m >> 7 === t && isSafe(b, -side, m, confined));
}

/** Rule 9.5: is the move from P0 to P1, made by `side`, a chase? */
export function isChase(p0, p1, side) {
  const after = attacks(p1, side);
  if (after.size === 0) return false;
  const before = attacks(p0, side, generalInDanger(p0.board, side, !!p0.confined));
  for (const [t, attackers] of after) {
    if (before.has(t)) continue;
    const tt = Math.abs(p1.board[t]);
    if (tt === DARK || tt === GENERAL) continue;
    if (tt === SOLDIER && onOwnSide(-side, t)) continue;
    if (attackers.some((f) => threatens(p1.board, side, f, t, !!p1.confined))) return true;
  }
  return false;
}

/** Mask capture disclosures that `view` is not entitled to (rule 5.3). */
export function viewCode(entry, view, rules = parseRuleset()) {
  let captured = entry.captured;
  if (captured > 0 && !rules.modifiers.has('open-capture')) {
    const knows = view === 'arbiter' || (view === 'red' && entry.side === RED) || (view === 'black' && entry.side === BLACK);
    if (!knows) captured = UNKNOWN;
  }
  return formatMoveCode({ from: entry.from, to: entry.to, reveal: entry.reveal, captured });
}
