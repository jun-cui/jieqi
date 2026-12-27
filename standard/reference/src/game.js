// Games: applying move outcomes, ending the game, and repetition (spec 1, rules 8-11).

import {
  RED, BLACK, DARK, GENERAL, ADVISOR, ELEPHANT, HORSE, CHARIOT, CANNON, SOLDIER, TYPE_LETTERS,
  onOwnSide, sideName,
} from './board.js';
import { Position, MOVE_LIMIT } from './position.js';
import {
  legalMoves, hasLegalMove, generalInDanger, pseudoMoves, isSafe, kindAt, isLegalMove,
  encodeMove, moveFrom, moveTo,
} from './movegen.js';
import { parseMoveCode, formatMoveCode, decisionCode, UNKNOWN } from './moves.js';

export const BASE_RULESET = 'jieqi';
export const KNOWN_MODIFIERS = new Set(['open-capture']);

export class GameError extends Error {
  /** `forbidden` is set to the offense ('perpetual-jiang' or 'perpetual-chase') for a move rule 9.8 forbids. */
  constructor(message, { forbidden = null } = {}) {
    super(message);
    this.name = 'GameError';
    this.forbidden = forbidden;
  }
}

/** Parse a ruleset ID such as "jieqi" or "jieqi+open-capture" (rule 11). */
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
/** The reasons the board decides; the others are declared. */
export const RULE_REASONS = new Set([
  'kill', 'trap', 'perpetual-jiang', 'perpetual-chase', 'repetition', 'move-limit', 'bare-generals',
]);
const WIN_REASONS = new Set([
  'kill', 'trap', 'perpetual-jiang', 'perpetual-chase', 'resignation', 'time', 'forfeit', 'adjudication',
]);
const DRAW_REASONS = new Set(['repetition', 'move-limit', 'bare-generals', 'agreement', 'adjudication']);

/** The reasons a game can have for ending in `outcome` (spec 5, section 7). */
export const reasonsFor = (outcome) => (outcome === 'draw' ? DRAW_REASONS : WIN_REASONS);

/** The outcome in which `side` wins. */
export const winFor = (side) => (side === RED ? 'red-win' : 'black-win');

export class Game {
  /**
   * @param {Position} start  Starting position. If it carries a layout, the game
   *                          is an arbiter game and reveals are filled in from it.
   */
  constructor(start = Position.start(), { rules = BASE_RULESET } = {}) {
    this.rules = parseRuleset(rules);
    this.start = start.clone();
    this.position = start.clone();
    this.history = [];
    this.result = null;
    /** Positions since the last irreversible move (rule 9.2), oldest first, and their keys. */
    this.stretch = [];
    this._keys = [];
    this._forbidden = null;
    this._arrive();
  }

  static fromMoves(start, codes, options) {
    const game = new Game(start, options);
    for (const code of codes) game.play(code);
    return game;
  }

  /** A copy that can be played on without touching this game. */
  clone() {
    const copy = Object.assign(Object.create(Game.prototype), this);
    copy.position = this.position.clone();
    copy.history = [...this.history];
    copy.stretch = [...this.stretch];
    copy._keys = [...this._keys];
    return copy;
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
   * the offense it would commit: Map(move -> 'perpetual-jiang' | 'perpetual-chase'). They do
   * not depend on whether the game is over; after a loss by rule 9.9 they are why.
   */
  forbidden() {
    this._forbidden ??= this._findForbidden();
    return this._forbidden;
  }

  /**
   * What playing `input` (see `play`) would need: the move with its side, { moverDark } if it
   * reveals a dark piece and { targetDark } if it captures one. Throws if the move is illegal.
   */
  inspect(input) {
    const m = input?.from === undefined ? parseMoveCode(input) : input;
    const pos = this.position;
    const move = encodeMove(m.from, m.to);
    if (!isLegalMove(pos, move)) throw new GameError(`illegal move ${decisionCode(move)}`);
    const offense = this.forbidden().get(move);
    if (offense) {
      const what = offense === 'perpetual-jiang' ? 'perpetual jiang (长将)' : 'perpetual chase (长捉)';
      throw new GameError(`forbidden move ${decisionCode(move)}: it repeats the position a third time, `
        + `and ${sideName(pos.turn)} would be the offender by ${what}; another move must be played (rule 9.8)`,
      { forbidden: offense });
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
    const { reveal, captured } = this._outcome(m);
    const pos = this.position;
    const capture = pos.board[m.to] !== 0;
    pos.makeMove(m.move, reveal, captured);
    const entry = {
      index: this.history.length,
      side: m.side,
      from: m.from,
      to: m.to,
      move: m.move,
      reveal,
      captured,
      capture,
      code: formatMoveCode({ from: m.from, to: m.to, reveal, captured }),
      jiang: generalInDanger(pos.board, -m.side),
    };
    this.history.push(entry);
    if (m.moverDark || capture) {
      this.stretch = [];
      this._keys = [];
    }
    this._arrive();
    return entry;
  }

  /** End the game for a reason outside the board: resignation, agreement, time, forfeit, adjudication. */
  end(outcome, reason, extra = {}) {
    if (this.result) throw new GameError('the game is already over');
    if (!OUTCOMES.includes(outcome)) throw new GameError(`unknown outcome "${outcome}"`);
    if (RULE_REASONS.has(reason)) throw new GameError(`"${reason}" cannot be declared; it is decided by the board`);
    if (!reasonsFor(outcome).has(reason)) throw new GameError(`"${reason}" is not a reason for ${outcome}`);
    this.result = { outcome, reason, ...extra };
    return this.result;
  }

  /** The outcome of an inspected move: as given, or as the layout says, and possible. */
  _outcome({ from, to, side, moverDark, targetDark, reveal = 0, captured = 0 }) {
    const pos = this.position;
    if (pos.layout && moverDark) {
      const truth = pos.layout[from];
      if (reveal && reveal !== truth) throw new GameError(`reveal ${TYPE_LETTERS[reveal]} contradicts the layout`);
      reveal = truth;
    }
    if (pos.layout && targetDark) {
      const truth = pos.layout[to];
      if (captured > 0 && captured !== truth) {
        throw new GameError(`capture disclosure ${TYPE_LETTERS[captured]} contradicts the layout`);
      }
      captured = truth;
    }
    if (moverDark && !reveal) throw new GameError('a dark piece moved, so the outcome must give its reveal (=X)');
    if (!moverDark && reveal) throw new GameError('the moving piece is revealed already, so there is no reveal');
    if (targetDark && !captured) {
      throw new GameError('a dark piece was captured, so the outcome must give its identity or "?" (:X or :?)');
    }
    if (!targetDark && captured) {
      throw new GameError('no dark piece was captured, so there is no capture disclosure');
    }
    if (captured === UNKNOWN && this.rules.modifiers.has('open-capture')) {
      throw new GameError('under open-capture every capture disclosure is public; "?" is not allowed');
    }
    if (moverDark && pos.pool(side)[reveal] <= 0) {
      throw new GameError(`reveal ${TYPE_LETTERS[reveal]} is impossible: that identity is not in the pool`);
    }
    if (captured > 0 && pos.pool(-side)[captured] <= 0) {
      throw new GameError(`capture disclosure ${TYPE_LETTERS[captured]} is impossible: that identity is not in the pool`);
    }
    return { reveal, captured };
  }

  /** Take in a new current position: add it to the stretch, and see whether it ends the game. */
  _arrive() {
    this.stretch.push(this.position.clone());
    this._keys.push(this.position.key());
    this._forbidden = null;
    this.result = this._ruleResult();
  }

  /** The result the rules give the current position, in the order of rule 8.9, or null. */
  _ruleResult() {
    const pos = this.position;
    if (!hasLegalMove(pos)) {
      return { outcome: winFor(-pos.turn), reason: generalInDanger(pos.board, pos.turn) ? 'kill' : 'trap' };
    }
    // Rule 9.7: a repetition without an offender is a draw, even if every move after it would be
    // forbidden. With an offender, the game goes on.
    const start = spanStart(this._keys);
    if (start !== null) {
      const moves = this._stretchMoves().slice(start);
      const { offender, kinds } = spanVerdict(this.stretch.slice(start), moves);
      if (!offender) {
        const span = { from: moves[0].index, to: this.history.length - 1, kinds };
        return { outcome: 'draw', reason: 'repetition', span };
      }
    }
    // Rule 9.9: a side that cannot change its move loses.
    const forbidden = this.forbidden();
    if (forbidden.size > 0 && legalMoves(pos).every((m) => forbidden.has(m))) {
      const jiang = [...forbidden.values()].includes('perpetual-jiang');
      return { outcome: winFor(-pos.turn), reason: jiang ? 'perpetual-jiang' : 'perpetual-chase' };
    }
    if (pos.limitCount >= MOVE_LIMIT) return { outcome: 'draw', reason: 'move-limit' };
    if (pos.board.every((v) => v === 0 || Math.abs(v) === GENERAL)) {
      return { outcome: 'draw', reason: 'bare-generals' };
    }
    return null;
  }

  /** The history entries of the moves between the positions of the stretch, oldest first. */
  _stretchMoves() {
    return this.history.slice(this.history.length - (this.stretch.length - 1));
  }

  /** Rule 9.8: the moves that would repeat a position with their own side as the offender. */
  _findForbidden() {
    const forbidden = new Map();
    // Only a position that has occurred twice can come up a third time.
    const once = new Set();
    const twice = new Set();
    for (const key of this._keys) (once.has(key) ? twice : once).add(key);
    if (twice.size === 0) return forbidden;
    const pos = this.position;
    const side = pos.turn;
    for (const m of legalMoves(pos)) {
      // Captures and moves of dark pieces end the reversible stretch, so they never repeat.
      if (pos.board[moveTo(m)] !== 0 || pos.board[moveFrom(m)] === side * DARK) continue;
      const after = pos.clone();
      after.makeMove(m);
      const key = after.key();
      if (!twice.has(key)) continue;
      const start = spanStart([...this._keys, key]);
      const positions = [...this.stretch.slice(start), after];
      const moves = [...this._stretchMoves().slice(start), { side, jiang: generalInDanger(after.board, -side) }];
      const verdict = spanVerdict(positions, moves);
      if (verdict.offender === side) forbidden.set(m, verdict.offense);
    }
    return forbidden;
  }
}

/**
 * If the last of `keys`, the positions of a reversible stretch, repeats (rule 9.3), the index
 * where its span starts: the occurrence two before it. Otherwise null.
 */
function spanStart(keys) {
  const last = keys[keys.length - 1];
  let occurrences = 0;
  for (let i = keys.length - 1; i >= 0; i--) {
    if (keys[i] === last && ++occurrences === 3) return i;
  }
  return null;
}

/**
 * The verdict on a repetition span (rules 9.4, 9.6, 9.7): `positions` from the start of the span
 * to the repeated position, `moves` the { side, jiang } of each move between them, or
 * { side, kind } when the kind is already known. Returns { offender: RED | BLACK | 0, offense, kinds }.
 */
export function spanVerdict(positions, moves) {
  // 2 = perpetual jiang so far, 1 = perpetual chase so far, 0 = no offense.
  const level = { [RED]: 2, [BLACK]: 2 };
  const kinds = moves.map((move, i) => {
    const kind = move.kind ?? (move.jiang ? 'jiang' : isChase(positions[i], positions[i + 1], move.side) ? 'chase' : 'idle');
    if (kind === 'idle') level[move.side] = 0;
    if (kind === 'chase') level[move.side] = Math.min(level[move.side], 1);
    return kind;
  });
  if (level[RED] === level[BLACK]) return { offender: 0, offense: null, kinds };
  const offender = level[RED] > level[BLACK] ? RED : BLACK;
  return { offender, offense: level[offender] === 2 ? 'perpetual-jiang' : 'perpetual-chase', kinds };
}

/**
 * The attacks of `side` in `pos` (rule 9.5): captures it could legally make if it were its turn,
 * by pieces other than the General and Soldiers, as target point -> attacking points. When
 * `ignoreSafety`, the safety of its General is not considered.
 */
function attacks(pos, side, ignoreSafety = false) {
  const { board } = pos;
  const map = new Map();
  for (const m of pseudoMoves(board, side, true)) {
    const kind = kindAt(board, moveFrom(m));
    if (kind === GENERAL || kind === SOLDIER || (!ignoreSafety && !isSafe(board, side, m))) continue;
    const to = moveTo(m);
    if (!map.has(to)) map.set(to, []);
    map.get(to).push(moveFrom(m));
  }
  return map;
}

/** Rule 9.5: an attacker of type `a` is worth less than a target of type `t`. */
const worthLess = (a, t) => (t === CHARIOT && (a === HORSE || a === CANNON || a === ADVISOR || a === ELEPHANT))
  || ((t === HORSE || t === CANNON) && (a === ADVISOR || a === ELEPHANT));

/** Rule 9.5: does the attack by side's piece on `from` threaten the piece on `to`? */
function threatens(board, side, from, to) {
  const attacker = kindAt(board, from);
  const target = Math.abs(board[to]);
  // An offer to exchange.
  if (attacker === target && isLegalMove({ board, turn: -side }, encodeMove(to, from))) return false;
  if (worthLess(attacker, target)) return true;
  // Unprotected: after the capture, the target's side has no legal move onto its point.
  const after = Int8Array.from(board);
  after[to] = after[from];
  after[from] = 0;
  return !pseudoMoves(after, -side, true).some((m) => moveTo(m) === to && isSafe(after, -side, m));
}

/** Rule 9.5: is the move from `before` to `after`, two positions, made by `side`, a chase? */
export function isChase(before, after, side) {
  const { board } = after;
  const now = attacks(after, side);
  if (now.size === 0) return false;
  const earlier = attacks(before, side, generalInDanger(before.board, side));
  for (const [to, attackers] of now) {
    if (earlier.has(to)) continue;
    const target = Math.abs(board[to]);
    if (target === DARK || target === GENERAL) continue;
    if (target === SOLDIER && onOwnSide(-side, to)) continue;
    if (attackers.some((from) => threatens(board, side, from, to))) return true;
  }
  return false;
}

/** True if a party with view `view` knows what a capture by `capturer` disclosed (rule 5.3). */
export function viewKnowsCapture(view, capturer, rules) {
  return view === 'arbiter' || view === sideName(capturer) || rules.modifiers.has('open-capture');
}

/** The move code of a history entry as `view` sees it: a disclosure it is not entitled to is "?". */
export function viewCode(entry, view, rules = parseRuleset()) {
  const hidden = entry.captured > 0 && !viewKnowsCapture(view, entry.side, rules);
  return formatMoveCode(hidden ? { ...entry, captured: UNKNOWN } : entry);
}
