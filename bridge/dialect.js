// The Pikafish Jieqi dialect of UCI, and how it maps onto the standard's formats.
//
// Every UCI Jieqi engine there is (Pikafish's jieqi branches, PikaJieQi, AB-JChess, jqe) writes
// positions and moves the way Pikafish's Jieqi branch does:
//
//   FEN    xxxxkxxxx/9/1x5x1/x1x1x1x1x/9/9/X1X1X1X1X/1X5X1/9/XXXXKXXXX w R2A2C2P5N2B2r2a2c2p5n2b2 0 1
//          board (K A B N R C P, X for a dark piece), side (w is Red), one field of pools (Red's in
//          upper case, then Black's, in the order R A C P N B; "-" when both are empty), the
//          no-capture count and the move number
//   move   h2e2      a move of a revealed piece
//          h2e2C     a dark piece moved and turned out to be a Cannon (in the mover's case)
//          b7b0cN    ... and the capturer was told that the dark piece it took was a Horse
//                    (in the victim's case); whoever was not told writes nothing: b7b0c
//          a5a6p     a revealed piece took a dark piece and its side was told it was a Soldier
//
// The pools mean what a JPS's pools mean: the identities the holder cannot yet account for, its
// own dark pieces captured unseen included. The translation is therefore exact both ways.

import {
  RED, BLACK, ADVISOR, ELEPHANT, HORSE, CHARIOT, CANNON, SOLDIER, DARK, POOL_TYPES, UNKNOWN, TYPE_LETTERS,
  pointOf, pointName, parsePoint, formatMoveCode, isLegalMove, sideIndex,
} from 'jieqi-standard';

/** The dialect's letter of each type code. */
const LETTERS = ' KABNRCPX';
/** The standard's letters, for the same type codes. */
const JPS_LETTERS = TYPE_LETTERS;
/** The order the dialect writes pools in. */
const POOL_ORDER = [CHARIOT, ADVISOR, CANNON, SOLDIER, HORSE, ELEPHANT];

export const START_FEN = 'xxxxkxxxx/9/1x5x1/x1x1x1x1x/9/9/X1X1X1X1X/1X5X1/9/XXXXKXXXX w R2A2C2P5N2B2r2a2c2p5n2b2 0 1';

/** The dialect's letter for a type code and side: upper case for Red. */
export function uciLetter(type, side) {
  const letter = LETTERS[type];
  return side === RED ? letter : letter.toLowerCase();
}

/** { type, side } for a dialect letter, or null. */
export function parseUciLetter(ch) {
  const type = LETTERS.indexOf(ch.toUpperCase());
  if (type <= 0 || ch === ' ') return null;
  return { type, side: ch === ch.toUpperCase() ? RED : BLACK };
}

/** A position (the standard's Position) as the dialect's FEN. */
export function toFen(pos) {
  const rows = [];
  for (let r = 9; r >= 0; r--) {
    let row = '';
    let empty = 0;
    for (let c = 0; c < 9; c++) {
      const v = pos.board[pointOf(c, r)];
      if (!v) {
        empty++;
        continue;
      }
      if (empty) row += empty;
      empty = 0;
      row += uciLetter(Math.abs(v), v > 0 ? RED : BLACK);
    }
    if (empty) row += empty;
    rows.push(row);
  }
  let pools = '';
  for (const side of [RED, BLACK]) {
    for (const t of POOL_ORDER) {
      const n = pos.pools[sideIndex(side)][t];
      if (n > 0) pools += uciLetter(t, side) + n;
    }
  }
  return `${rows.join('/')} ${pos.turn === RED ? 'w' : 'b'} ${pools || '-'} ${pos.limitCount} ${pos.round}`;
}

/**
 * A dialect FEN as a JPS. Lenient where engines differ (`r` for Red, pools in any order, missing
 * counters) but every piece and count must make sense; the result is then checked as any JPS is.
 */
export function fenToJps(fen) {
  // Pikafish writes empty pools as an empty field ("b  0 83"), not as "-".
  const fields = String(fen).trim().replace(/^(\S+ [wrb]) {2}/, '$1 - ').split(/\s+/);
  if (fields.length < 2) throw new Error(`"${fen}" is not a FEN`);
  const board = fields[0].replace(/[A-Za-z]/g, (ch) => {
    const p = parseUciLetter(ch);
    if (!p) throw new Error(`"${ch}" is not a piece letter of the dialect`);
    return p.side === RED ? JPS_LETTERS[p.type] : JPS_LETTERS[p.type].toLowerCase();
  });
  const turn = { w: 'r', r: 'r', b: 'b' }[fields[1]];
  if (!turn) throw new Error(`"${fields[1]}" is not a side to move`);
  const counts = [new Array(9).fill(0), new Array(9).fill(0)];
  const pools = fields[2] ?? '-';
  if (pools !== '-') {
    const re = /([A-Za-z])(\d+)/g;
    let m;
    let used = 0;
    while ((m = re.exec(pools))) {
      const p = parseUciLetter(m[1]);
      if (!p || !POOL_TYPES.includes(p.type)) throw new Error(`"${m[1]}" cannot be in a pool`);
      counts[sideIndex(p.side)][p.type] += Number(m[2]);
      used += m[0].length;
    }
    if (used !== pools.length) throw new Error(`"${pools}" is not a pool field`);
  }
  const pool = (side) => {
    let s = '';
    for (const t of POOL_TYPES) {
      const n = counts[sideIndex(side)][t];
      if (n > 0) s += (side === RED ? JPS_LETTERS[t] : JPS_LETTERS[t].toLowerCase()) + n;
    }
    return s || '-';
  };
  const limit = /^\d+$/.test(fields[3] ?? '') ? String(Number(fields[3])) : '0';
  const round = /^[1-9]\d*$/.test(fields[4] ?? '') ? fields[4] : '1';
  return `${board} ${turn} ${pool(RED)} ${pool(BLACK)} ${limit} ${round}`;
}

/**
 * The dialect's token for a move as one side saw it: a history entry of the standard's Game
 * ({ side, from, to, reveal, captured }, captured being UNKNOWN when this view was not told).
 *
 * `padReveals`: Pikafish's jieqi_old parser keeps the captured identity of the previous move when a
 * token has a reveal and nothing after it, so a lone reveal is written with an "x" after it
 * (h2e2Cx), as its own GUIs do. Strict parsers (AB-JChess) refuse the "x"; jqe ignores it.
 */
export function toToken(entry, { padReveals = false } = {}) {
  let t = pointName(entry.from) + pointName(entry.to);
  if (entry.reveal) t += uciLetter(entry.reveal, entry.side);
  if (entry.captured > 0) t += uciLetter(entry.captured, -entry.side);
  else if (padReveals && entry.reveal) t += 'x';
  return t;
}

/**
 * The outcome code (spec 4) of a dialect token played in `pos`, the position before it as its
 * holder sees it. A capture of a dark piece that the token says nothing about is written ":?".
 */
export function tokenToCode(token, pos) {
  const m = /^([a-i][0-9])([a-i][0-9])([A-Za-z]?)([A-Za-z]?)$/.exec(String(token));
  if (!m) throw new Error(`"${token}" is not a move of the dialect`);
  const from = parsePoint(m[1]);
  const to = parsePoint(m[2]);
  const side = pos.turn;
  const moverDark = pos.board[from] === side * DARK;
  const targetDark = pos.board[to] === -side * DARK;
  const suffix = [m[3], m[4]].filter((ch) => ch && ch !== 'x' && ch !== 'X');
  let reveal = 0;
  let captured = 0;
  if (moverDark) {
    const r = suffix.length ? parseUciLetter(suffix.shift()) : null;
    if (!r || r.side !== side || !POOL_TYPES.includes(r.type)) throw new Error(`${token}: a dark piece moved, so its identity must follow, in its side's case`);
    reveal = r.type;
  }
  if (suffix.length) {
    const c = parseUciLetter(suffix.shift());
    if (!targetDark) throw new Error(`${token}: no dark piece was captured, so no identity can follow`);
    if (!c || c.side !== -side || !POOL_TYPES.includes(c.type)) throw new Error(`${token}: the captured identity must be in the victim's case`);
    captured = c.type;
  } else if (targetDark) {
    captured = UNKNOWN;
  }
  if (suffix.length) throw new Error(`"${token}" has too many letters`);
  return formatMoveCode({ from, to, reveal, captured });
}

/** The four-character decision in an engine's move, or null if it is not one ("(none)", "0000"). */
export function decisionOf(token) {
  const m = /^([a-i][0-9])([a-i][0-9])/.exec(String(token ?? ''));
  return m && m[1] !== m[2] ? m[1] + m[2] : null;
}

const INFO_WORDS = new Set([
  'depth', 'seldepth', 'time', 'nodes', 'pv', 'multipv', 'score', 'currmove', 'currmovenumber',
  'hashfull', 'nps', 'tbhits', 'sbhits', 'cpuload', 'string', 'refutation', 'currline', 'wdl',
]);

/**
 * A UCI info line as an object: depth, seldepth, multipv, nodes, nps, time, hashfull,
 * score ({ cp } or { mate }, with bound 'lower' or 'upper' if it is one), wdl, pv, string.
 */
export function parseInfo(line) {
  const words = String(line).trim().split(/\s+/);
  const out = {};
  let i = words[0] === 'info' ? 1 : 0;
  const num = (w) => (Number.isFinite(Number(w)) ? Number(w) : undefined);
  while (i < words.length) {
    const w = words[i++];
    switch (w) {
      case 'string':
        out.string = words.slice(i).join(' ');
        return out;
      case 'pv':
        out.pv = [];
        while (i < words.length && !INFO_WORDS.has(words[i])) out.pv.push(words[i++]);
        break;
      case 'score': {
        const kind = words[i++];
        const value = num(words[i++]);
        if ((kind === 'cp' || kind === 'mate') && value !== undefined) out.score = { [kind]: value };
        while (words[i] === 'lowerbound' || words[i] === 'upperbound') {
          if (out.score) out.score.bound = words[i] === 'lowerbound' ? 'lower' : 'upper';
          i++;
        }
        break;
      }
      case 'wdl':
        out.wdl = [num(words[i]), num(words[i + 1]), num(words[i + 2])];
        i += 3;
        break;
      case 'currmove':
      case 'refutation':
      case 'currline':
        out[w] = words[i++];
        break;
      default:
        if (INFO_WORDS.has(w)) {
          const v = num(words[i]);
          if (v !== undefined) {
            out[w] = v;
            i++;
          }
        }
    }
  }
  return out;
}

/**
 * The expected score (spec 7, section 6) of a UCI score, for the side to move: a logistic of the
 * engine's `cp`, `scale` of them to the unit, and 1 or 0 for a `mate` score. jqe and AB-JChess
 * average their chance nodes in exactly this space, with a scale of 430.
 */
export function evFromScore(score, scale) {
  if (!score) return null;
  if (Number.isFinite(score.mate)) return score.mate > 0 ? 1 : 0;
  if (!Number.isFinite(score.cp)) return null;
  const ev = 1 / (1 + Math.exp(-score.cp / scale));
  return Math.round(ev * 10000) / 10000;
}

/** The most likely identity of a dark piece drawn from `pool`, the first of the most numerous. */
function likeliest(pool) {
  let best = 0;
  for (const t of POOL_TYPES) if (pool[t] > (pool[best] ?? 0)) best = t;
  return best;
}

/**
 * An engine's main line (UCI's `pv`) as outcome codes (spec 7, section 8), from `start`. A dark
 * piece is assumed to be its likeliest identity, unless the engine wrote one; a dark piece captured
 * is written ":?". The line ends at the first move that is not legal here.
 */
export function lineFromUci(pv, start) {
  const pos = start.clone();
  const out = [];
  for (const token of pv ?? []) {
    const decision = decisionOf(token);
    if (!decision) break;
    const from = parsePoint(decision.slice(0, 2));
    const to = parsePoint(decision.slice(2));
    const move = from | (to << 7);
    if (!isLegalMove(pos, move)) break;
    const side = pos.turn;
    let reveal = 0;
    if (pos.board[from] === side * DARK) {
      const said = token.length > 4 ? parseUciLetter(token[4]) : null;
      const pool = pos.pools[sideIndex(side)];
      reveal = said && said.side === side && pool[said.type] > 0 ? said.type : likeliest(pool);
      if (!reveal) break;
    }
    const captured = pos.board[to] === -side * DARK ? UNKNOWN : 0;
    out.push(formatMoveCode({ from, to, reveal, captured }));
    pos.makeMove(move, reveal, captured);
  }
  return out;
}

/**
 * A UCI option line: { name, type, default, min, max, vars }. Names and string values may hold
 * spaces; a word is a keyword only where UCI puts one.
 */
export function parseOption(line) {
  const words = String(line).trim().split(/\s+/);
  if (words[0] !== 'option' || words[1] !== 'name') return null;
  const typeAt = words.indexOf('type', 2);
  if (typeAt < 0) return null;
  const opt = { name: words.slice(2, typeAt).join(' '), type: words[typeAt + 1], vars: [] };
  let i = typeAt + 2;
  // "default" is a keyword once: AB-JChess's ChaseRule offers a choice named "default".
  const keyword = (w) => w === 'min' || w === 'max' || w === 'var' || (w === 'default' && !('default' in opt));
  const value = () => {
    const v = [];
    while (i < words.length && !keyword(words[i])) v.push(words[i++]);
    return v.join(' ');
  };
  while (i < words.length) {
    const w = words[i++];
    if (w === 'default' && !('default' in opt)) {
      opt.default = '';
      opt.default = value();
    } else if (w === 'min' || w === 'max') {
      opt[w] = Number(words[i++]);
    } else if (w === 'var') {
      opt.vars.push(value());
    }
  }
  if (opt.default === '<empty>') opt.default = '';
  return opt;
}

/** The JEP name (lower_snake_case) of a UCI option; Threads and Hash take their reserved names. */
export function jepOptionName(uciName) {
  if (uciName === 'Threads') return 'threads';
  if (uciName === 'Hash') return 'hash_mb';
  const snake = uciName
    .replace(/([a-z0-9])([A-Z])/g, '$1_$2')
    .replace(/([A-Z]+)([A-Z][a-z])/g, '$1_$2')
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '_')
    .replace(/^_+|_+$/g, '');
  return /^[a-z]/.test(snake) ? snake : `x_${snake}`;
}

/** UCI options the bridge sets itself, or that mean nothing to a JEP host. */
export const HIDDEN_OPTIONS = new Set(['MultiPV', 'Ponder', 'UCI_AnalyseMode', 'UCI_ShowWDL', 'UCI_Chess960']);

/** The JEP option_spec (spec 7, section 5.3) of a UCI option, or null for a type JEP lacks. */
export function jepOptionSpec(opt, name = jepOptionName(opt.name)) {
  const label = opt.name;
  switch (opt.type) {
    case 'spin': {
      const spec = { name, kind: 'integer', default: Number(opt.default ?? 0), label };
      if (Number.isFinite(opt.min)) spec.min = opt.min;
      if (Number.isFinite(opt.max)) spec.max = opt.max;
      return spec;
    }
    case 'check':
      return { name, kind: 'boolean', default: opt.default === 'true', label };
    case 'combo':
      return { name, kind: 'choice', default: opt.default ?? opt.vars[0] ?? '', choices: opt.vars, label };
    case 'string':
      return { name, kind: 'string', default: opt.default ?? '', label };
    case 'button':
      return { name, kind: 'action', label };
    default:
      return null;
  }
}

/**
 * The setoption command for a JEP value of a UCI option, or an Error saying why the value cannot
 * be given to it.
 */
export function setOptionCommand(opt, value) {
  switch (opt.type) {
    case 'spin': {
      const n = typeof value === 'string' && value.trim() !== '' ? Number(value) : value;
      if (!Number.isInteger(n)) return new Error(`${opt.name} needs a whole number`);
      if ((Number.isFinite(opt.min) && n < opt.min) || (Number.isFinite(opt.max) && n > opt.max)) {
        return new Error(`${opt.name} must be from ${opt.min} to ${opt.max}`);
      }
      return `setoption name ${opt.name} value ${n}`;
    }
    case 'check': {
      const b = value === true || value === 'true' ? true : value === false || value === 'false' ? false : null;
      if (b === null) return new Error(`${opt.name} needs true or false`);
      return `setoption name ${opt.name} value ${b}`;
    }
    case 'combo':
      if (!opt.vars.includes(String(value))) return new Error(`${opt.name} must be one of ${opt.vars.join(', ')}`);
      return `setoption name ${opt.name} value ${value}`;
    case 'string':
      if (/[\r\n]/.test(String(value ?? ''))) return new Error(`${opt.name} cannot hold a line break`);
      return `setoption name ${opt.name} value ${String(value ?? '') || '<empty>'}`;
    case 'button':
      return `setoption name ${opt.name}`;
    default:
      return new Error(`${opt.name} has a type the bridge does not know`);
  }
}

/**
 * The UCI go command for a JEP go (spec 7, section 9). `overheadMs` is kept back from every time
 * limit, for the pipes and the bridge; `searchmoves`, if given, restricts the engine to them.
 */
export function goCommand(go, { turn, overheadMs = 0, searchmoves = null } = {}) {
  const words = ['go'];
  const less = (ms) => Math.max(1, Math.round(ms - overheadMs));
  if (go.infinite === true) {
    words.push('infinite');
  } else {
    const l = go.limits ?? {};
    const c = go.clock;
    if (Number.isInteger(l.time_ms)) words.push('movetime', String(less(l.time_ms)));
    else if (c) {
      const left = (ms, side) => (side === turn ? less(ms ?? 0) : Math.max(0, Math.round(ms ?? 0)));
      words.push('wtime', String(left(c.red_ms, RED)), 'btime', String(left(c.black_ms, BLACK)));
      words.push('winc', String(Math.max(0, c.red_inc_ms ?? 0)), 'binc', String(Math.max(0, c.black_inc_ms ?? 0)));
      if (Number.isInteger(c.moves_to_go)) words.push('movestogo', String(c.moves_to_go));
    }
    if (Number.isInteger(l.depth)) words.push('depth', String(l.depth));
    if (Number.isInteger(l.nodes)) words.push('nodes', String(l.nodes));
    // No limit at all: a second, as the engine kit does.
    if (words.length === 1) words.push('movetime', String(less(1000)));
  }
  if (searchmoves?.length) words.push('searchmoves', ...searchmoves);
  return words.join(' ');
}

/** Whether an engine's UCI name is one of the Pikafish jieqi_old family, whose parser needs padded reveals. */
export const isPikafishFamily = (name) => /pika/i.test(String(name ?? ''));
