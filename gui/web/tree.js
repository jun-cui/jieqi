// The analysis tree: a starting position and a tree of moves with variations.
//
// Every node holds the game as the analyst knows it ("full" knowledge): each
// reveal (=X) is always known, and a capture of a dark piece is known (:X) or
// left unknown (:?). The views of spec 5 section 4 are derived from it by
// redaction, exactly as records are, so the engine is always given a proper
// view: red, black, public, or arbiter.
//
// With a known layout (an arbiter game, or one dealt in the editor) the layout
// supplies every outcome. Choosing a different outcome re-deals: the identity
// is swapped with another dark piece of the same side that is still on its
// starting point, so the layout stays consistent with every move played.

import {
  Position, Game, RED, BLACK, DARK, POOL_TYPES, TYPE_LETTERS, BOARD_ORDER, sideIndex,
  formatMoveCode, parseMoveCode, viewCode, parseRuleset, pieceLetter, createRecord, validateRecord,
  UNKNOWN, SecureStream, uniformInt,
} from 'jieqi-standard';
import { forkGame, NARROWER, sideLabel } from './jieqi.js';
import { timeResult } from './clock.js';

let nextId = 1;

export class TreeError extends Error {}

export class AnalysisTree {
  /**
   * @param {object} o
   * @param {Position} o.start   the starting position (a layout on it, if any, becomes the known layout)
   * @param {string} [o.rules]   ruleset, such as "jieqi" or "jieqi+open-capture"
   */
  constructor({ start, rules = 'jieqi', meta = {} }) {
    this.rules = parseRuleset(rules);
    const pos = start.clone();
    const layout = pos.layout ? Int8Array.from(pos.layout) : null;
    pos.layout = null;
    this.start = pos;
    this.startJPS = pos.toJPS();
    this.meta = { tags: {}, ...meta };
    this.root = this._node(null, null, new Game(pos.clone(), { rules }), layout);
    this.current = this.root;
  }

  static fromJPS(text, rules = 'jieqi') {
    return new AnalysisTree({ start: Position.parse(text.trim()), rules });
  }

  /** Load a JGR record after checking it completely (spec 5, section 5). */
  static fromRecord(record) {
    const { ok, errors } = validateRecord(record);
    if (!ok) {
      const err = new TreeError(`this record is not valid: ${errors[0]}`);
      err.problems = errors;
      throw err;
    }
    const start = Position.parse(record.start);
    if (record.view === 'arbiter') start.setLayout(record.shuffle.layout);
    const tree = new AnalysisTree({
      start,
      rules: record.rules,
      meta: { tags: { ...(record.tags ?? {}) }, view: record.view, result: record.result ?? null, shuffle: record.shuffle ?? null, source: 'record' },
    });
    let node = tree.root;
    const byAfter = new Map();
    for (const a of record.annotations ?? []) {
      if (!byAfter.has(a.after)) byAfter.set(a.after, []);
      byAfter.get(a.after).push(a);
    }
    const attach = (n, k) => {
      for (const a of byAfter.get(k) ?? []) {
        if (a.comment) n.comment = n.comment ? `${n.comment}\n${a.comment}` : a.comment;
        if (a.time_ms !== undefined || a.clock) n.timing = { time_ms: a.time_ms, clock: a.clock, control: record.tags?.time_control };
        // An annotation's score is for the side to move before the annotated move, so it belongs to the parent.
        if (a.score && n.parent) {
          n.parent.evals[a.visibility || record.view] = { score: a.score, depth: a.depth ?? null, line: a.line ?? [], source: 'record' };
        }
      }
    };
    attach(node, 0);
    record.moves.forEach((code, i) => {
      node = tree.playCode(node, code);
      attach(node, i + 1);
    });
    tree.recordCodes = record.moves.slice();
    tree.current = node;
    return tree;
  }

  _node(parent, entry, game, layout) {
    return {
      id: nextId++,
      parent,
      children: [],
      entry,
      game,
      layout,
      ply: parent ? parent.ply + 1 : 0,
      comment: '',
      evals: {},
      views: {},
    };
  }

  get hasLayout() {
    return !!this.root.layout;
  }

  get openCapture() {
    return this.rules.modifiers.has('open-capture');
  }

  // -------------------------------------------------------------------
  // Paths

  pathTo(node) {
    const out = [];
    for (let n = node; n && n.parent; n = n.parent) out.push(n);
    return out.reverse();
  }

  mainline(from = this.root) {
    const out = [];
    for (let n = from.children[0]; n; n = n.children[0]) out.push(n);
    return out;
  }

  isOnMainline(node) {
    for (let n = node; n.parent; n = n.parent) if (n.parent.children[0] !== n) return false;
    return true;
  }

  // -------------------------------------------------------------------
  // Playing moves

  /** What a move needs from the analyst: the reveal, the capture disclosure, or nothing. */
  outcomeInfo(node, from, to) {
    const pos = node.game.position;
    const side = pos.turn;
    const moverDark = pos.board[from] === side * DARK;
    const targetDark = pos.board[to] === -side * DARK;
    const info = { side, moverDark, targetDark, layoutMode: !!node.layout, reveal: null, capture: null };
    const poolInfo = (s) => {
      const pool = pos.pools[sideIndex(s)];
      const options = POOL_TYPES.filter((t) => pool[t] > 0).map((t) => ({ type: t, letter: TYPE_LETTERS[t], count: pool[t] }));
      return { side: s, options, total: options.reduce((a, o) => a + o.count, 0) };
    };
    if (moverDark) info.reveal = { ...poolInfo(side), default: node.layout ? node.layout[from] : 0 };
    if (targetDark) {
      info.capture = {
        ...poolInfo(-side),
        default: node.layout ? node.layout[to] : 0,
        allowUnknown: !node.layout && !this.openCapture,
      };
    }
    return info;
  }

  /** Draw the outcomes of a move at random with the exact pool odds (spec 8, Theorem 2). */
  randomOutcome(node, from, to) {
    const info = this.outcomeInfo(node, from, to);
    return {
      reveal: info.reveal ? (node.layout ? node.layout[from] : drawIdentity(info.reveal)) : 0,
      captured: info.capture ? (node.layout ? node.layout[to] : drawIdentity(info.capture)) : 0,
    };
  }

  /**
   * Play a move from `node`. `reveal` and `captured` are type codes; `captured`
   * may be UNKNOWN. With a known layout both may be left out. Returns the child.
   */
  play(node, { from, to, reveal = 0, captured = 0 }) {
    const g = node.game;
    if (g.result) throw new TreeError(`the game is over here (${g.result.reason})`);
    let m;
    try {
      m = g.inspect({ from, to });
    } catch (err) {
      throw new TreeError(err.message);
    }
    const pos = g.position;
    let layout = node.layout ? Int8Array.from(node.layout) : null;
    if (layout) {
      if (m.moverDark) {
        const want = reveal || layout[from];
        if (want !== layout[from]) swapIdentity(layout, pos, m.side, from, want);
        reveal = want;
      } else reveal = 0;
      if (m.targetDark) {
        if (captured === UNKNOWN) throw new TreeError('with a known layout every capture is known');
        const want = captured || layout[to];
        if (want !== layout[to]) swapIdentity(layout, pos, -m.side, to, want);
        captured = want;
      } else captured = 0;
      layout[from] = 0;
      layout[to] = 0;
    } else {
      if (!m.moverDark) reveal = 0;
      if (!m.targetDark) captured = 0;
      if (m.moverDark && !reveal) throw new TreeError('a dark piece moved: choose what it is revealed as');
      if (m.targetDark && !captured) throw new TreeError('a dark piece was captured: choose what it was, or leave it unknown');
    }
    const code = formatMoveCode({ from, to, reveal, captured });
    const existing = node.children.find((c) => c.entry.code === code);
    if (existing) return existing;
    const game = forkGame(g);
    let entry;
    try {
      entry = game.play(code);
    } catch (err) {
      throw new TreeError(err.message);
    }
    const child = this._node(node, entry, game, layout);
    node.children.push(child);
    return child;
  }

  playCode(node, code) {
    const m = parseMoveCode(code);
    return this.play(node, { from: m.from, to: m.to, reveal: m.reveal, captured: m.captured });
  }

  goTo(node) {
    this.current = node;
  }

  remove(node) {
    if (!node.parent) return;
    const p = node.parent;
    p.children.splice(p.children.indexOf(node), 1);
    for (let n = this.current; n; n = n.parent) {
      if (n === node) {
        this.current = p;
        break;
      }
    }
  }

  /** Make the line through `node` the main line from its branch point. */
  promote(node) {
    for (let n = node; n.parent; n = n.parent) {
      const sib = n.parent.children;
      const i = sib.indexOf(n);
      if (i > 0) {
        sib.splice(i, 1);
        sib.unshift(n);
        return;
      }
    }
  }

  // -------------------------------------------------------------------
  // Views

  /** Move codes from the start to `node`, as `view` writes them. */
  codes(node, view = 'arbiter') {
    return this.pathTo(node).map((n) => viewCode(n.entry, view, this.rules));
  }

  /** The game as `view` knows it. "full" (or arbiter) is the analyst's own knowledge. */
  viewGame(node, view) {
    if (view === 'full' || view === 'arbiter') return node.game;
    if (node.views[view]) return node.views[view];
    let g;
    if (!node.parent) g = new Game(this.start.clone(), { rules: this.rules.id });
    else {
      g = forkGame(this.viewGame(node.parent, view));
      g.play(viewCode(node.entry, view, this.rules));
    }
    node.views[view] = g;
    return g;
  }

  /**
   * The layout of the starting position that the line to `node` implies:
   * identities from its reveals and disclosures, and the current layout for
   * pieces still dark. Null without a known layout.
   */
  effectiveStartLayout(node) {
    if (!this.root.layout || !node.layout) return null;
    const ident = new Int8Array(90);
    for (const n of this.pathTo(node)) {
      const e = n.entry;
      if (e.reveal) ident[e.from] = e.reveal;
      if (e.captured > 0) ident[e.to] = e.captured;
    }
    let s = '';
    for (const p of BOARD_ORDER) {
      const v = this.start.board[p];
      if (Math.abs(v) !== DARK) continue;
      const t = ident[p] || node.layout[p];
      if (!t) return null;
      s += pieceLetter(Math.sign(v) * t);
    }
    return s;
  }

  /** The `position` message for an engine analyzing `node` from `view` (spec 7, section 4). */
  enginePosition(node, view) {
    if (view === 'arbiter') {
      const layout = this.effectiveStartLayout(node);
      if (layout === null) throw new TreeError('the arbiter view needs a known layout');
      return { type: 'position', view, start: layout ? `${this.startJPS} ${layout}` : this.startJPS, moves: this.codes(node, 'arbiter') };
    }
    return { type: 'position', view, start: this.startJPS, moves: this.codes(node, view) };
  }

  // -------------------------------------------------------------------
  // Records

  /** Problems that would make a record of the main line in `view` invalid. */
  recordProblems(view) {
    const out = [];
    if (view === 'arbiter' && !this.hasLayout) out.push('an arbiter record needs the layout; deal or load one first');
    const line = this.mainline();
    line.forEach((n, i) => {
      const e = n.entry;
      if (e.captured === UNKNOWN) {
        const knows = this.openCapture || view === 'arbiter' || (view === 'red' && e.side === RED) || (view === 'black' && e.side === BLACK);
        if (knows) out.push(`move ${i + 1} captured a dark piece whose identity was left unknown, but the ${view} view must know it`);
      }
    });
    return out;
  }

  /** Write the main line as a JGR record from `view` (spec 5). */
  toRecord(view, { tags = {}, includeEvals = true, includeComments = true } = {}) {
    const problems = this.recordProblems(view);
    if (problems.length) {
      const err = new TreeError(problems[0]);
      err.problems = problems;
      throw err;
    }
    const line = this.mainline();
    const start = this.start.clone();
    const game = new Game(start, { rules: this.rules.id });
    for (const n of line) game.play(n.entry.code);
    const lost = game.result ? null : timeResult(line.at(-1) ?? this.root);
    if (lost) game.end(lost.outcome, lost.reason);
    else if (!game.result && this.meta.result && this.sameAsLoaded()) {
      const { outcome, reason, by, note } = this.meta.result;
      game.result = { outcome, reason, ...(by ? { by } : {}), ...(note ? { note } : {}) };
    }
    let shuffle = null;
    if (view === 'arbiter') {
      const last = line.length ? line[line.length - 1] : this.root;
      const layout = this.effectiveStartLayout(last);
      const loaded = this.meta.shuffle;
      // What the record said about its shuffle holds for as long as no piece is dealt again.
      shuffle = loaded?.layout === layout ? { ...loaded } : { layout };
    } else if (this.meta.shuffle?.commitment) shuffle = { commitment: this.meta.shuffle.commitment };
    const annotations = [];
    const nodes = [this.root, ...line];
    nodes.forEach((n, k) => {
      if (includeComments && n.comment) annotations.push({ after: k, visibility: view, comment: n.comment });
      if (k && n.timing) {
        const { time_ms, clock } = n.timing;
        annotations.push({ after: k, visibility: view, ...(time_ms === undefined ? {} : { time_ms }), ...(clock ? { clock } : {}) });
      }
      if (includeEvals && k < line.length) {
        // The evaluation of the position after k moves annotates move k + 1 (spec 5, section 3.6).
        for (const [v, ev] of Object.entries(n.evals)) {
          if (!NARROWER[view].includes(v) || !ev?.score) continue;
          const a = { after: k + 1, visibility: v, score: ev.score };
          if (Number.isInteger(ev.depth)) a.depth = ev.depth;
          if (ev.line?.length) a.line = ev.line;
          annotations.push(a);
          break;
        }
      }
    });
    const control = nodes.map((n) => n.used?.control ?? n.timing?.control).findLast(Boolean);
    // createRecord keeps the annotations whose visibility the view may see.
    const record = createRecord(game, {
      view, tags: { ...this.meta.tags, ...(control ? { time_control: control } : {}), ...tags }, shuffle, annotations,
    });
    const check = validateRecord(record);
    if (!check.ok) {
      const err = new TreeError(check.errors[0]);
      err.problems = check.errors;
      throw err;
    }
    return record;
  }

  /** Whether the main line is still the game of the record the tree was loaded from. */
  sameAsLoaded() {
    if (this.meta.source !== 'record') return false;
    const codes = this.codes(this.mainline().at(-1) ?? this.root, this.meta.view);
    return codes.length === this.recordCodes.length && codes.every((code, i) => code === this.recordCodes[i]);
  }
}

/**
 * One identity of `opt` ({ options: [{ type, count }], total }, as outcomeInfo gives them) drawn
 * with the pool's odds (spec 8, theorem 2), from a secure stream of random numbers.
 */
export function drawIdentity(opt, stream = new SecureStream()) {
  let k = uniformInt(stream, opt.total);
  for (const o of opt.options) {
    if (k < o.count) return o.type;
    k -= o.count;
  }
  return opt.options[0].type;
}

function swapIdentity(layout, pos, side, p, want) {
  for (const q of BOARD_ORDER) {
    if (q !== p && pos.board[q] === side * DARK && layout[q] === want) {
      layout[q] = layout[p];
      layout[p] = want;
      return;
    }
  }
  throw new TreeError(`no other dark piece of ${sideLabel(side)} is a ${TYPE_LETTERS[want]} in this layout`);
}
