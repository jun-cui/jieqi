// What an engine has said of one position: its lines, one for each depth it completed, and its best moves.

import { parseMoveCode, poolTypeOf } from 'jieqi-standard';
import { cleanLine, cleanScore } from 'jieqi-shared/web/score.js';

/** How many depths are kept. */
const DEPTHS = 24;

/** A candidate as it is shown: { move, score, line, reveals: [{ type, p, score }] by type }; null if it is none. */
function cleanCandidate(candidate) {
  const [move] = cleanLine([candidate?.move]);
  const score = cleanScore(candidate);
  if (!move || !score) return null;
  const line = cleanLine(candidate.line);
  const reveals = (Array.isArray(candidate.reveals) ? candidate.reveals : [])
    .map((r) => ({ type: poolTypeOf(r?.as), p: r?.p, score: cleanScore(r) }))
    .filter(({ type, score: worth }) => type && worth)
    .sort((a, b) => a.type - b.type);
  return { move, score, line: line.length ? line : [move], reveals };
}

export class SearchOutput {
  /** @param request  the search: the `node` it is of, the `view` it is made from, and its `mode` (slot.js) */
  constructor({ node, view, mode }, position) {
    this.node = node;
    this.view = view;
    this.mode = mode;
    /** The position as the view knows it. */
    this.position = position;
    /** One entry per depth, the newest first: { depth, score, line, time_ms, nps }. Scores are the side to move's. */
    this.iterations = [];
    this.candidates = [];
    this.nps = null;
    this.reached = 0;
  }

  /** Whether it is the output of `search` ({ node, view, mode }). */
  isOf({ node, view, mode }) {
    return this.node === node && this.view === view && this.mode === mode;
  }

  /**
   * The same search again, after a pause: the engine starts over, faster than the first time, and
   * what it had found stays until it is as deep again.
   */
  resume() {
    this.reached = this.iterations[0]?.depth ?? 0;
  }

  /** Takes in an `info` (spec 7, section 5.2). Gives its entry if it completed a depth, or null. */
  add({ depth, score, line, time_ms, nps, candidates }) {
    this.nps = nps ?? this.nps;
    if (depth < this.reached) return null;
    if (Array.isArray(candidates) && candidates.length) this.candidates = candidates.map(cleanCandidate).filter(Boolean);
    const said = cleanScore(score);
    if (!said || !Number.isInteger(depth)) return null;
    const entry = { depth, score: said, line: cleanLine(line), time_ms, nps };
    if (this.iterations[0]?.depth === depth) this.iterations.shift();
    this.iterations = [entry, ...this.iterations].slice(0, DEPTHS);
    return entry;
  }

  /** The best move so far, as { from, to }, or null. */
  get best() {
    const code = this.candidates[0]?.move ?? this.iterations[0]?.line[0];
    if (!code) return null;
    const { from, to } = parseMoveCode(code);
    return { from, to };
  }
}
