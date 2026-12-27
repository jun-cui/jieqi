// Making moves, by hand, by an engine or along an engine's line, and going through the game.

import { parseMoveCode } from 'jieqi-standard';
import { closePopover, toastError } from 'jieqi-shared/web/popups.js';
import { pickOutcome } from './picker.js';
import { sound } from './sound.js';

/** How long each position is shown when the game is played through. */
const STEP_MS = 900;

export class Moves {
  constructor(app) {
    this.app = app;
    /** Whose move waits for its outcome to be chosen: 'You', or the engine's name. */
    this.asking = null;
    this.stepping = 0;
  }

  // ---------------------------------------------------------------- Making moves

  /** A move made on the board. A piece that was `dropped` on its point is there already. */
  byHand({ from, to, dropped }) {
    this.decide(this.app.tree.current, { from, to }, { slide: !dropped });
  }

  /**
   * Makes the move { from, to } at `node`, the position on the board. If it turns a dark piece over
   * or captures one, how it turned out is chosen in the picker, for an engine's moves as for yours,
   * or comes by chance if the settings say so. Resolves with whether the move was made.
   */
  async decide(node, { from, to }, { who = 'You', slide = true } = {}) {
    const { app } = this;
    const { tree, players } = app;
    // The time a move takes ends here, however long choosing its outcome takes.
    players.clock.stop();
    if (players.resultAt(node)) {
      players.outOfTime();
      return false;
    }
    const outcome = app.settings.reveals === 'random' ? tree.drawOutcome(node, from, to) : await this._ask(node, { from, to }, who);
    if (outcome && app.tree === tree && tree.current === node) {
      try {
        const child = tree.play(node, { from, to, ...outcome });
        players.press(node, child);
        this._arrive(child, { slide });
        return true;
      } catch (err) {
        toastError(err);
      }
    }
    app.stage.render();
    players.syncClock();
    return false;
  }

  /** Has the outcome of a move chosen; null if it is not. */
  async _ask(node, { from, to }, who) {
    const { app } = this;
    const hidden = app.tree.outcomesOf(node, from, to);
    if (!hidden.reveal && !hidden.capture) return {};
    this.asking = who;
    app.stage.preview = { from, to };
    app.stage.renderArrows();
    app.toolbar.renderStatus();
    const outcome = await pickOutcome(app, hidden, { to, who });
    this.asking = null;
    app.stage.preview = null;
    app.toolbar.renderStatus();
    return outcome;
  }

  /** The move that waits for its outcome is not made. */
  dropQuestion() {
    if (!this.asking) return;
    this.asking = null;
    closePopover();
  }

  /** Plays an engine's line from the position it was found in, up to its move number `last` (from 0). */
  playLine({ node: start }, line, last) {
    const { app } = this;
    const { tree, players } = app;
    if (players.thinking || app.engines.review || app.editor || start !== tree.current) return;
    let node = start;
    for (const code of line.slice(0, last + 1)) {
      const { from, to, reveal, captured } = parseMoveCode(code);
      let child;
      try {
        // With a known layout the pieces turn out as they were dealt.
        child = tree.play(node, node.layout ? { from, to } : { from, to, reveal, captured });
      } catch {
        break; // an outcome the line leaves open and the rules do not
      }
      players.press(node, child);
      node = child;
      // That may be otherwise than the line assumed, which then ends here.
      if (node.entry.code !== code) break;
    }
    if (node !== start) this._arrive(node, { slide: node.parent === start });
  }

  /** The game has gone on to `node`. */
  _arrive(node, { slide }) {
    const { app } = this;
    app.tree.current = node;
    this._sound(node);
    if (node.game.result) setTimeout(() => sound.play('end'), 220);
    app.arrive({ slide });
    app.engines.run();
  }

  _sound({ entry }) {
    sound.play(entry.capture ? 'capture' : 'move');
  }

  // ---------------------------------------------------------------- Going through the game

  /** Shows another position of the game. Engines may analyze it, but do not play there until you do. */
  goTo(node) {
    const { app } = this;
    const { tree } = app;
    if (!node || node === tree.current || app.editor) return;
    app.players.cancel();
    const slide = node.parent === tree.current;
    tree.current = node;
    if (slide) this._sound(node);
    app.arrive({ slide });
    app.engines.analyze();
  }

  toStart() {
    this.goTo(this.app.tree.root);
  }

  back() {
    this.goTo(this.app.tree.current.parent);
  }

  forward() {
    this.goTo(this.app.tree.current.children[0]);
  }

  toEnd() {
    this.goTo(this.app.tree.lineEnd(this.app.tree.current));
  }

  /** To the variation `step` places down the list, or up. */
  toVariation(step) {
    const { current } = this.app.tree;
    const variations = current.parent?.children ?? [];
    this.goTo(variations[variations.indexOf(current) + step]);
  }

  /** Takes a move out of the game, with all that follows it. */
  remove(node) {
    const { app } = this;
    if (!node.parent || app.editor) return;
    app.players.cancel();
    app.tree.remove(node);
    app.arrive();
    app.engines.analyze();
  }

  // ---------------------------------------------------------------- Playing it through

  get playingThrough() {
    return this.stepping !== 0;
  }

  /** Shows the moves that follow one after another, or stops that. From the end it begins at the start. */
  togglePlayThrough() {
    if (this.playingThrough) {
      this.stopPlayThrough();
      return;
    }
    const { tree } = this.app;
    if (!tree.current.children.length) this.toStart();
    this.stepping = setInterval(() => {
      if (this.app.tree.current.children.length) this.forward();
      else this.stopPlayThrough();
    }, STEP_MS);
    this.app.stage.renderNav();
  }

  stopPlayThrough() {
    clearInterval(this.stepping);
    this.stepping = 0;
    this.app.stage.renderNav();
  }
}
