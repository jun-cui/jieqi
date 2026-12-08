// Helpers on top of jieqi-standard for the GUI: copies of games, the Xiangqi
// setup, captured pieces, and moves written for people.

import {
  Game, RED, BLACK, DARK, POOL_TYPES, TYPE_LETTERS, sideIndex, displayMove, parseMoveCode,
} from 'jieqi-standard';

export const VIEW_LABELS = { side: 'To move', red: 'Red', black: 'Black', public: 'Spectator', arbiter: 'Arbiter' };

/** The Xiangqi setup, every piece revealed: under `jieqi+confined` (rule 11) the game is Xiangqi. */
export const XIANGQI_JPS = 'rheagaehr/9/1c5c1/s1s1s1s1s/9/9/S1S1S1S1S/1C5C1/9/RHEAGAEHR r - - 0 1';
export const XIANGQI_RULES = 'jieqi+confined';

/** Which views may see what a view sees (spec 5, section 4.2). */
export const NARROWER = {
  arbiter: ['arbiter', 'red', 'black', 'public'],
  red: ['red', 'public'],
  black: ['black', 'public'],
  public: ['public'],
};

/** The type an identity's letter (A E H R C S) stands for, or 0. */
export const typeOf = (letter) => POOL_TYPES.find((t) => TYPE_LETTERS[t] === letter) ?? 0;

/** "Red" or "Black". */
export const sideLabel = (side) => (side === RED ? 'Red' : 'Black');

/** A copy of a Game that can be played on without touching the original. */
export function forkGame(game) {
  const g = Object.create(Game.prototype);
  g.rules = game.rules;
  g.start = game.start;
  g.position = game.position.clone();
  g.history = game.history.slice();
  g.result = game.result ? { ...game.result } : null;
  g._stretch = game._stretch.slice();
  g._keys = game._keys.slice();
  return g;
}

/** Pool of `side` in `pos`: [{ type, letter, count }], with the total and the unknown captures. */
export function poolOf(pos, side) {
  const pool = pos.pools[sideIndex(side)];
  const items = POOL_TYPES.filter((t) => pool[t] > 0).map((t) => ({ type: t, letter: TYPE_LETTERS[t], count: pool[t] }));
  const total = items.reduce((n, x) => n + x.count, 0);
  const dark = pos.darkCount(side);
  return { items, total, dark, unknown: total - dark };
}

/** Captured pieces as the holder of a game knows them: by owner, [{ type (0 if unknown), dark }]. */
export function capturedPieces(game) {
  const out = { [RED]: [], [BLACK]: [] };
  const replay = game.start.clone();
  for (const e of game.history) {
    const target = replay.board[e.to];
    if (target !== 0) {
      const owner = target > 0 ? RED : BLACK;
      const dark = Math.abs(target) === DARK;
      out[owner].push({ type: dark ? (e.captured > 0 ? e.captured : 0) : Math.abs(target), dark, by: e.side, ply: e.index + 1 });
    }
    replay.makeMove(e.move, e.reveal, e.captured);
  }
  return out;
}

/**
 * A move for people. `mode`: 'zh' (炮二平五), 'en' (C2.5) or 'code' (h2e2=C).
 * Returns { text, reveal } where reveal is the "(X)" part, kept apart so it can be shown lighter.
 */
export function notate(pos, code, mode = 'zh') {
  if (mode === 'code') return { text: code, reveal: '' };
  try {
    const full = displayMove(pos, code, { lang: mode === 'zh' ? 'zh' : 'en' });
    const m = /^(.*?)(\([^)]*\))$/.exec(full);
    return m ? { text: m[1], reveal: m[2] } : { text: full, reveal: '' };
  } catch {
    return { text: code, reveal: '' };
  }
}

/**
 * An engine line in notation: [{ code, text, full }]. Short, as engine lines are usually shown:
 * a dark piece goes by its role (兵九进一, not 暗兵九进一(兵)); `full` has the marker and the
 * reveal the line assumes. Only for showing it, so the moves are made on a copy of the position
 * without the rules' checks, which keeps it cheap enough to run for every line an engine reports.
 */
export function notateLine(start, codes, mode = 'zh', max = 14) {
  const pos = start.clone();
  pos.layout = null;
  const out = [];
  for (const code of (codes ?? []).slice(0, max)) {
    let m;
    try {
      m = parseMoveCode(code);
    } catch {
      break;
    }
    const piece = pos.board[m.from];
    if (!piece || Math.sign(piece) !== pos.turn) break;
    const { text, reveal } = notate(pos, code, mode);
    const dark = Math.abs(piece) === DARK && mode !== 'code';
    out.push({ code, text: dark ? text.slice(1) : text, full: text + reveal });
    pos.makeMove(m.move, m.reveal, m.captured);
  }
  return out;
}
