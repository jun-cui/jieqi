// Who plays each side, you or an engine: the engines' turns, and the game clock that runs with them.

import { parseMoveCode } from 'jieqi-standard';
import { toast, toastError } from 'jieqi-shared/web/popups.js';
import { GameClock, limitsOf } from './clock.js';
import { CalledOff } from './session.js';
import { SIDES, turnAt } from './jieqi.js';
import { sound } from './sound.js';

const TICK_MS = 100;
/** How long a search for your own move takes, when no engine has found one yet. */
const HINT_MS = 300;

export class Players {
  constructor(app) {
    this.app = app;
    /** Whether an engine plays the side; Engines.slotFor says which. */
    this.byEngine = { red: false, black: false };
    /** An engine's turn: { node, side, slot, started }, where `started` says that its search is on its way. */
    this.thinking = null;
    this.clock = new GameClock(app.settings.clock.control);
    this.ticking = 0;
  }

  /** Whether the game is played on the clock: it is on, and an engine has a side. */
  get onClock() {
    return this.app.settings.clock.on && (this.byEngine.red || this.byEngine.black);
  }

  /** How the game ended at `node`: by the rules or, played on the clock, on time; or null. */
  resultAt(node) {
    return node.game.result ?? (this.onClock ? this.clock.result(node) : null);
  }

  /** The names for a record of the game, if an engine plays in it. */
  names() {
    const { red, black } = this.byEngine;
    const name = (side) => (this.byEngine[side] ? this.app.engines.slotFor(side).name : 'Human');
    return red || black ? { red: name('red'), black: name('black') } : {};
  }

  // ---------------------------------------------------------------- Who plays

  /** `side` is played by its engine from now on, or by you. */
  set(side, byEngine) {
    if (this.app.editor) return;
    this._callOff(side);
    this.byEngine[side] = byEngine;
    this.app.render();
    this.app.engines.run();
  }

  toggle(side) {
    this.set(side, !this.byEngine[side]);
  }

  /** The engine of `slot` plays `side` from now on, instead of you or another engine; if it does already, you do. */
  take(slot, side) {
    const { engines } = this.app;
    const plays = this.byEngine[side] && engines.slotFor(side) === slot;
    if (!plays) {
      for (const other of engines.slots) other.sides = other.sides.filter((s) => s !== side);
      slot.sides.push(side);
      engines.save();
    }
    this.set(side, !plays);
  }

  /** `side` is yours again. */
  release(side) {
    this._callOff(side);
    this.byEngine[side] = false;
  }

  /** Both sides are yours, for a game that comes from elsewhere. */
  releaseAll() {
    for (const side of Object.keys(SIDES)) this.release(side);
  }

  /** Whoever had `side` is not to move any more: its search ends, or its move that waits for an outcome is dropped. */
  _callOff(side) {
    if (this.thinking?.side === side) this.cancel();
    if (turnAt(this.app.tree.current) === side) this.app.moves.dropQuestion();
  }

  // ---------------------------------------------------------------- The engines' turns

  /** The engine on the move, if one is, thinks about its move and plays it. */
  turn() {
    const { app } = this;
    const node = app.tree.current;
    const side = turnAt(node);
    if (!this.byEngine[side] || this.thinking || app.moves.asking || app.editor || app.engines.review || this.resultAt(node)) return;
    const slot = app.engines.slotFor(side);
    if (slot.ready) this._think(node, side, slot, limitsOf(app.settings));
  }

  async _think(node, side, slot, limits) {
    const { app } = this;
    const thinking = { node, side, slot, started: false };
    this.thinking = thinking;
    const clock = this.onClock && (() => {
      thinking.started = true;
      this.syncClock();
      return this.clock.message(node);
    });
    app.engines.analyze(); // the others stop
    app.render();
    let answer = null;
    try {
      answer = await slot.search(node, side, 'play', { limits, clock });
    } catch (err) {
      if (!(err instanceof CalledOff)) toastError(err);
    }
    // Called off: what a stopped search still answers is not played, even if this side is on the move again.
    if (this.thinking !== thinking) return;
    this.thinking = null;
    if (answer && await this._play(node, slot.name, answer)) return;
    app.render();
    app.engines.analyze();
  }

  /** Plays what an engine answered, and says whether that was a move that could be played. */
  _play(node, name, { type, move }) {
    if (type === 'resign') {
      toast(`${name} resigns`);
      return false;
    }
    let decision;
    try {
      decision = parseMoveCode(move);
    } catch {
      toast(`${name} sent "${move}", which is not a move`, { error: true });
      return false;
    }
    return this.app.moves.decide(node, decision, { who: name });
  }

  /** The engine that thinks need not any more. */
  cancel() {
    const slot = this.thinking?.slot;
    this.thinking = null;
    slot?.stop();
  }

  /**
   * Move now: the engine on the move plays the best move it has found so far, or answers at once
   * if it has not said any. On your move the best move of the side's engine is played, or that of
   * any other that has one; with none, a short search decides.
   */
  moveNow() {
    const { app, thinking } = this;
    if (app.editor || app.engines.review || app.moves.asking) return;
    const node = app.tree.current;
    if (this.resultAt(node)) return;
    const side = turnAt(node);
    const slot = app.engines.slotFor(side);
    if (!slot.ready) {
      toast(slot.entry ? `${slot.name} is not running` : `Choose an engine for ${SIDES[side]} first`, { error: true });
      return;
    }
    const found = (thinking ? [thinking.slot] : [slot, ...app.engines.slots]).find((s) => s.bestAt(node));
    if (found) {
      this.cancel();
      app.moves.decide(node, found.bestAt(node), { who: found.name });
    } else if (thinking) thinking.slot.session.moveNow();
    else this._think(node, side, slot, { time_ms: HINT_MS });
  }

  // ---------------------------------------------------------------- The clock

  /**
   * Starts the clock or stops it. It runs at the end of the line, for the side to move: for an
   * engine while it thinks, for you from the game's first move on. Going back in the game stops it,
   * and so does all that is not playing: choosing what a move revealed, editing, going through the game.
   */
  syncClock() {
    const { app, clock, thinking } = this;
    const node = app.tree.current;
    const thinks = this.byEngine[turnAt(node)] ? thinking?.node === node && thinking.started : node.parent;
    const runs = thinks && this.onClock && !node.children.length && !this.resultAt(node)
      && !app.moves.asking && !app.editor && !app.engines.review && !app.inactive;
    clearInterval(this.ticking);
    if (runs) {
      clock.start(node);
      this.ticking = setInterval(() => this._tick(), TICK_MS);
    } else clock.stop();
    app.stage.renderClocks();
  }

  _tick() {
    if (this.clock.expired) this.outOfTime();
    else this.app.stage.renderClocks();
  }

  /** The side to move has run out of time and loses (rule 8.7). */
  outOfTime() {
    this.clock.stop();
    this.cancel();
    this.app.render();
    sound.play('end');
    this.app.engines.analyze();
  }

  /** The move from `node` to `child` has been made. */
  press(node, child) {
    if (this.onClock) this.clock.press(node, child);
  }

  /** Changes the game clock: { on, control }. A new time control gives both sides its full time, from the position on the board. */
  setClock(changes) {
    const { app } = this;
    const clock = { ...app.settings.clock, ...changes };
    if (clock.control !== this.clock.control) this.clock.setControl(clock.control);
    app.settings.save({ clock });
    app.render();
    this.turn();
  }

  /** Gives both sides the full time again, from the position on the board. */
  restartClock() {
    this.clock.reset(this.app.tree.current);
    this.app.render();
    this.turn();
  }
}
