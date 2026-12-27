// The game: a starting position, and a tree of the moves played from it, with their variations.
//
// Every node holds the game as far as it is known here: each reveal (=X) is known, and what a
// captured dark piece was is known (:X) or left open (:?). What a view of spec 5, section 4 knows
// is derived from that by redaction, as for a record, so an engine is always given a proper view.
//
// With a known layout, that of an arbiter's record or of a deal, the outcomes come from the layout.
// Choosing another outcome deals again: the identity is swapped with that of another dark piece of
// the same side, so the layout agrees with every move played.

import {
  Position, Game, DARK, UNKNOWN, TYPE_LETTERS, BOARD_ORDER, NARROWER, SecureStream, uniformInt, parseRuleset, parseMoveCode,
  formatMoveCode, viewCode, viewKnowsCapture, recordStart, createRecord, validateRecord,
} from 'jieqi-standard';
import { cleanLine, cleanScore } from 'jieqi-shared/web/score.js';
import { poolOf, sideLabel } from './jieqi.js';
import { timeResult } from './clock.js';

export class GameTree {
  /**
   * @param {Position} start  where the game starts; if it has a layout, that is the known one
   * @param {string} rules    the ruleset, such as "jieqi" or "jieqi+open-capture"
   * @param {object} tags     the tags of its record (spec 5, section 3.2)
   */
  constructor(start = Position.start(), { rules = 'jieqi', tags = {} } = {}) {
    this.rules = parseRuleset(rules);
    this.tags = tags;
    /** The record it was loaded from, if any: { view, moves, result, shuffle }. */
    this.loaded = null;
    this.start = start.clone();
    this.start.layout = null;
    this.root = newNode(null, null, new Game(this.start, { rules }), start.layout);
    /** The node on the board. */
    this.current = this.root;
  }

  /** The game of a record, once that has been checked completely (spec 5, section 5). */
  static fromRecord(record) {
    const { ok, errors } = validateRecord(record);
    if (!ok) throw new Error(`this record is not valid: ${errors[0]}`);
    const { rules, view, moves, result, shuffle, tags = {}, annotations = [] } = record;
    const tree = new GameTree(recordStart(record), { rules, tags });
    tree.loaded = { view, moves, result, shuffle };
    for (const code of moves) tree.current = tree.playCode(tree.current, code);
    const nodes = [tree.root, ...tree.mainline()];
    for (const { after, visibility = view, comment, time_ms, clock, score, depth, line } of annotations) {
      const node = nodes[after];
      if (comment) node.comment = node.comment ? `${node.comment}\n${comment}` : comment;
      if (time_ms !== undefined || clock) node.timing = { time_ms, clock, control: tags.time_control };
      // A score is that of the position before the move, for the side that made it.
      const known = after > 0 && cleanScore(score);
      if (known) node.parent.evals[visibility] = { score: known, depth, line: cleanLine(line) };
    }
    return tree;
  }

  /** Whether the identity of every dark piece is known. */
  get hasLayout() {
    return !!this.root.layout;
  }

  // ---------------------------------------------------------------- The tree

  /** The moves that lead to `node`, first to last. */
  pathTo(node) {
    const path = [];
    for (let n = node; n.parent; n = n.parent) path.push(n);
    return path.reverse();
  }

  /** The moves of the main line. */
  mainline() {
    return this.pathTo(this.lineEnd(this.root));
  }

  isOnMainline(node) {
    return this.pathTo(node).every((n) => n.parent.children[0] === n);
  }

  /** The last position of the line that goes on from `node`. */
  lineEnd(node) {
    let end = node;
    while (end.children.length) [end] = end.children;
    return end;
  }

  /** Makes the line to `node` the main line. */
  promote(node) {
    for (const n of this.pathTo(node)) {
      const { children } = n.parent;
      children.splice(children.indexOf(n), 1);
      children.unshift(n);
    }
  }

  /** Takes out `node` and all that follows it. If the board was there, it goes to the position before. */
  remove(node) {
    const { parent } = node;
    if (this.pathTo(this.current).includes(node)) this.current = parent;
    parent.children.splice(parent.children.indexOf(node), 1);
  }

  // ---------------------------------------------------------------- Moves

  /**
   * What a move turns up: `reveal` for a dark piece that moves and `capture` for one that is
   * captured, or null. Each is what poolOf gives for its side, with the `side`; `dealt`, its type
   * by the layout, if that is known; and `optional`, whether it may be left unknown.
   */
  outcomesOf(node, from, to) {
    const { position } = node.game;
    const side = position.turn;
    const hidden = (owner, p, optional) => (position.board[p] === owner * DARK
      ? { side: owner, ...poolOf(position, owner), dealt: node.layout?.[p] ?? 0, optional }
      : null);
    return {
      reveal: hidden(side, from, false),
      capture: hidden(-side, to, !node.layout && !this.rules.modifiers.has('open-capture')),
    };
  }

  /** The outcome of a move by chance: as dealt, or drawn with the exact odds (spec 8, theorem 2). */
  drawOutcome(node, from, to) {
    const { reveal, capture } = this.outcomesOf(node, from, to);
    const draw = (hidden) => (hidden ? hidden.dealt || drawIdentity(hidden) : 0);
    return { reveal: draw(reveal), captured: draw(capture) };
  }

  /**
   * Plays a move from `node` and returns the node it leads to, which may have been there already.
   * `reveal` and `captured` are types, and `captured` may be UNKNOWN. With a known layout both may
   * be left out, and others than those of the layout deal again.
   */
  play(node, { from, to, reveal = 0, captured = 0 }) {
    const { side, moverDark, targetDark } = node.game.inspect({ from, to });
    const layout = node.layout && Int8Array.from(node.layout);
    const outcome = { reveal, captured };
    if (layout) {
      if (captured === UNKNOWN) throw new Error('with a known layout every capture is known');
      const turnUp = (p, owner, wanted) => {
        if (wanted && wanted !== layout[p]) swapIdentity(layout, node.game.position.board, owner, p, wanted);
        const type = layout[p];
        layout[p] = 0;
        return type;
      };
      outcome.reveal = moverDark ? turnUp(from, side, reveal) : 0;
      outcome.captured = targetDark ? turnUp(to, -side, captured) : 0;
    }
    const code = formatMoveCode({ from, to, ...outcome });
    const played = node.children.find((child) => child.entry.code === code);
    if (played) return played;
    const game = node.game.clone();
    const child = newNode(node, game.play(code), game, layout);
    node.children.push(child);
    return child;
  }

  playCode(node, code) {
    return this.play(node, parseMoveCode(code));
  }

  // ---------------------------------------------------------------- Views

  /** The codes of the moves that lead to `node`, as `view` writes them. */
  codes(node, view = 'arbiter') {
    return this.pathTo(node).map((n) => viewCode(n.entry, view, this.rules));
  }

  /** The game to `node` as `view` knows it; for the arbiter, and for 'full', all that is known here. */
  viewGame(node, view) {
    if (view === 'full' || view === 'arbiter' || !node.parent) return node.game;
    node.views[view] ??= this._redacted(node, view);
    return node.views[view];
  }

  _redacted(node, view) {
    const before = this.viewGame(node.parent, view);
    const code = viewCode(node.entry, view, this.rules);
    // For as long as nothing has been kept from this view, it is the same game.
    if (before === node.parent.game && code === node.entry.code) return node.game;
    const game = before.clone();
    game.play(code);
    return game;
  }

  /** The start with the layout that led to `node`: the identities that came up since, and those still hidden. */
  _dealtStart(node) {
    const start = this.start.clone();
    start.layout = Int8Array.from(node.layout);
    for (const { entry } of this.pathTo(node)) {
      if (entry.reveal) start.layout[entry.from] = entry.reveal;
      if (entry.captured) start.layout[entry.to] = entry.captured;
    }
    return start;
  }

  /** The `position` message for an engine that is to see `node` from `view` (spec 7, section 4). */
  enginePosition(node, view) {
    if (view === 'arbiter' && !node.layout) throw new Error('the arbiter view needs a known layout');
    const start = view === 'arbiter' ? this._dealtStart(node) : this.start;
    return { type: 'position', view, start: start.toJPS({ layout: true }), moves: this.codes(node, view) };
  }

  // ---------------------------------------------------------------- Results and records

  /** How the main line ended: by the rules, on time, or as the record it was loaded from says; or null. */
  result() {
    const end = this.lineEnd(this.root);
    return end.game.result ?? timeResult(end) ?? (this.isAsLoaded() ? this.loaded.result ?? null : null);
  }

  /** Whether the main line is still the game of the record it was loaded from. */
  isAsLoaded() {
    if (!this.loaded) return false;
    const { view, moves } = this.loaded;
    return this.codes(this.lineEnd(this.root), view).join(' ') === moves.join(' ');
  }

  /** Why the main line cannot be written as a record of `view`, or null if it can. */
  recordProblem(view) {
    if (view === 'arbiter' && !this.hasLayout) return 'an arbiter record needs the layout; deal or load one first';
    const untold = this.mainline().find(({ entry }) => entry.captured === UNKNOWN && viewKnowsCapture(view, entry.side, this.rules));
    return untold ? `move ${untold.number} captured a dark piece whose identity was left unknown, but the ${view} view must know it` : null;
  }

  /** The main line as a record of `view` (spec 5), with `tags` over those it has. Empty tags are left out. */
  toRecord(view, tags = {}) {
    const problem = this.recordProblem(view);
    if (problem) throw new Error(problem);
    const nodes = [this.root, ...this.mainline()];
    const end = nodes.at(-1);
    const game = end.game.clone();
    game.result = this.result();
    const control = nodes.map((n) => n.used?.control ?? n.timing?.control).findLast(Boolean);
    const written = Object.entries({ ...this.tags, ...(control && { time_control: control }), ...tags }).filter(([, value]) => value);
    const record = createRecord(game, {
      view, tags: Object.fromEntries(written), shuffle: this._shuffle(end), annotations: annotationsOf(nodes, view),
    });
    const { ok, errors } = validateRecord(record);
    if (!ok) throw new Error(errors[0]);
    return record;
  }

  /** The shuffle for a record. What the loaded record said of it holds for as long as no piece is dealt again. */
  _shuffle(end) {
    const loaded = this.loaded?.shuffle;
    if (!end.layout) return loaded;
    const layout = this._dealtStart(end).layoutString();
    return loaded?.layout === layout ? loaded : { layout };
  }
}

function newNode(parent, entry, game, layout) {
  return {
    parent,
    children: [],
    /** The move that led here (a history entry), the game with it, and the identities that are still hidden. */
    entry,
    game,
    layout,
    /** How many moves lead here. */
    number: parent ? parent.number + 1 : 0,
    comment: '',
    /** What engines, or the record, said of the position, by view: { score, depth, line }. */
    evals: {},
    /** The game as each view knows it (viewGame). */
    views: {},
    /** The time the move took and left, and the time used here since (clock.js). */
    timing: null,
    used: null,
  };
}

/** The annotations of the positions `nodes`, the start and its moves, in a record of `view`. */
function annotationsOf(nodes, view) {
  const annotations = [];
  nodes.forEach((n, after) => {
    if (n.comment) annotations.push({ after, visibility: view, comment: n.comment });
    if (after && n.timing) {
      const { time_ms, clock } = n.timing;
      annotations.push({ after, visibility: view, ...(time_ms !== undefined && { time_ms }), ...(clock && { clock }) });
    }
    // A score belongs to the move that is made from the position (spec 5, section 3.6).
    const [visibility, said] = Object.entries(n.evals).find(([v]) => NARROWER[view].includes(v)) ?? [];
    if (said && after + 1 < nodes.length) {
      const { score, depth, line } = said;
      annotations.push({ after: after + 1, visibility, score, ...(Number.isInteger(depth) && { depth }), ...(line.length && { line }) });
    }
  });
  return annotations;
}

/** One of the identities a hidden piece can have ({ items, total }), drawn with its odds from a stream of random numbers. */
export function drawIdentity({ items, total }, stream = new SecureStream()) {
  let k = uniformInt(stream, total);
  return items.find(({ count }) => (k -= count) < 0).type;
}

/** Makes the dark piece on `p` a `wanted`, and another dark piece of `side` that is one what it was. */
function swapIdentity(layout, board, side, p, wanted) {
  const other = BOARD_ORDER.find((q) => q !== p && board[q] === side * DARK && layout[q] === wanted);
  if (other === undefined) throw new Error(`no other dark piece of ${sideLabel(side)} is a ${TYPE_LETTERS[wanted]} in this layout`);
  layout[other] = layout[p];
  layout[p] = wanted;
}
