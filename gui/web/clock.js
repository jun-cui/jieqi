// The time an engine may think: a limit for each move, or the game clock (rule 8.7), a total time
// for each side and an increment for every move it makes.
//
// Time belongs to the moves, so it is kept in the game tree: a node has what both sides had left
// after its move (`timing`), and what its side to move has used there so far (`used`). Going back
// in a game goes back to the time of that moment, and a new variation goes on from there.
//
// A time control is written as in a record's tags (spec 5, section 3.2): "600+5" is 600 seconds
// for the game and 5 a move. Times count only under the control they were measured under, so under
// another one both sides start with its full time.

import { sideName, winFor } from 'jieqi-standard';
import { clockLabel, formatMs, formatNodes } from 'jieqi-shared/web/text.js';

/** The time for the game and the increment of a time control, in ms; null if it is not one. */
export function parseControl(text) {
  const m = /^(\d+(?:\.\d+)?)\+(\d+(?:\.\d+)?)$/.exec(String(text ?? ''));
  return m ? { baseMs: Math.round(m[1] * 1000), incMs: Math.round(m[2] * 1000) } : null;
}

export const formatControl = (baseMs, incMs) => `${baseMs / 1000}+${incMs / 1000}`;

/** The limits of each move by the settings `play` and `clock`; null on the clock, when the engine divides its time up itself. */
export function limitsOf({ play: { kind, value }, clock }) {
  if (clock.on) return null;
  return { [{ time: 'time_ms', depth: 'depth', nodes: 'nodes' }[kind]]: value };
}

/** The time an engine plays with, by the same settings: "5.0s a move", or the game clock, "10 min + 5 s". */
export function timeLabel({ play: { kind, value }, clock }) {
  if (clock.on) {
    const { baseMs, incMs } = parseControl(clock.control);
    return clockLabel(baseMs, incMs);
  }
  return { time: `${formatMs(value)} a move`, depth: `depth ${value}`, nodes: `${formatNodes(value)} nodes a move` }[kind];
}

const moverKey = (node) => `${sideName(node.game.position.turn)}_ms`;
const usedAt = (node, control) => (node.used && node.used.control === control ? node.used.ms : 0);

/** What both sides had left when the side to move at `node` began to think. */
function leftBefore(node, control) {
  for (let n = node; n; n = n.parent) {
    if (n.timing?.clock && n.timing.control === control) return { ...n.timing.clock };
  }
  const { baseMs } = parseControl(control);
  return { red_ms: baseMs, black_ms: baseMs };
}

/** What both sides have left at `node` by the times in the tree, or null if it has none. */
export function timesAt(node) {
  let n = node;
  while (n && !n.timing?.clock) n = n.parent;
  if (!n) return null;
  const left = { ...n.timing.clock };
  left[moverKey(node)] = Math.max(0, left[moverKey(node)] - usedAt(node, n.timing.control));
  return left;
}

/** The result at `node` if its side to move ran out of time there under `control`, or null. */
export function timeResult(node, control = node.used?.control) {
  const used = usedAt(node, control);
  if (!used || leftBefore(node, control)[moverKey(node)] > used) return null;
  return { outcome: winFor(-node.game.position.turn), reason: 'time' };
}

export class GameClock {
  /** @param {string} control  the time control, such as "600+5" */
  constructor(control, now = () => performance.now()) {
    this.control = control;
    this.now = now;
    this.running = null; // { node, before, since }
  }

  setControl(control) {
    this.stop();
    this.control = control;
  }

  /** The time the side to move at `node` has used there. */
  used(node) {
    const r = this.running;
    return r?.node === node ? r.before + this.now() - r.since : usedAt(node, this.control);
  }

  /** What both sides have left at `node`: { red_ms, black_ms }. */
  left(node) {
    const left = leftBefore(node, this.control);
    const key = moverKey(node);
    left[key] = Math.max(0, left[key] - this.used(node));
    return left;
  }

  /** The side to move at `node` thinks, from now or on from where it was. */
  start(node) {
    if (this.running?.node === node) return;
    this.stop();
    this.running = { node, before: this.used(node), since: this.now() };
  }

  stop() {
    if (!this.running) return;
    const { node } = this.running;
    const ms = this.used(node);
    this.running = null;
    node.used = { control: this.control, ms };
  }

  /** Whether the time of the side that is thinking has run out. */
  get expired() {
    const node = this.running?.node;
    return !!node && this.left(node)[moverKey(node)] <= 0;
  }

  /** The result at `node` if its side to move ran out of time there, or null. */
  result(node) {
    return this.running?.node === node ? null : timeResult(node, this.control);
  }

  /** The move from `node` to `child` is made: the time it took comes off, and the increment is added. */
  press(node, child) {
    if (this.running?.node === node) this.stop();
    // A move that was made before keeps the times it had.
    if (child.timing?.control === this.control) return;
    const left = this.left(node);
    left[moverKey(node)] += parseControl(this.control).incMs;
    child.timing = {
      time_ms: Math.round(this.used(node)),
      clock: { red_ms: Math.round(left.red_ms), black_ms: Math.round(left.black_ms) },
      control: this.control,
    };
  }

  /** Give both sides the full time again at `node`. */
  reset(node) {
    if (this.running?.node === node) this.running = null;
    node.used = null;
    const { baseMs } = parseControl(this.control);
    node.timing = { ...node.timing, clock: { red_ms: baseMs, black_ms: baseMs }, control: this.control };
  }

  /** The `clock` of a `go` for the side to move at `node` (spec 7, section 9). */
  message(node) {
    const { red_ms, black_ms } = this.left(node);
    const { incMs } = parseControl(this.control);
    return { red_ms: Math.floor(red_ms), black_ms: Math.floor(black_ms), red_inc_ms: incMs, black_inc_ms: incMs };
  }
}
