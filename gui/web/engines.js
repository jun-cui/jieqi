// The engines: the list of those there are, the panels that run them, analyzing with them, and
// starting them again when they or their networks change.

import { api } from 'jieqi-shared/web/server.js';
import { toast, toastError } from 'jieqi-shared/web/popups.js';
import { CalledOff } from './session.js';
import { EngineSlot } from './slot.js';
import { SIDES } from './jieqi.js';

export const MAX_SLOTS = 4;

export class Engines {
  constructor(app) {
    this.app = app;
    /** The engines there are (GET /api/engines). */
    this.list = [];
    /** The panels; there is always one. */
    this.slots = [];
    this.analyzing = false;
    /** Going through the game with the first engine: { done, total } positions. */
    this.review = null;
    this.cores = navigator.hardwareConcurrency;
    this.looking = false;
  }

  async load() {
    [this.list, { cores: this.cores }] = await Promise.all([api('/api/engines'), api('/api/system')]);
  }

  find(id) {
    return this.list.find((e) => e.id === id) ?? null;
  }

  /** The list has changed. A panel whose engine is gone has none. */
  setList(list) {
    this.list = list;
    for (const slot of this.slots) if (slot.engineId && !slot.entry) slot.setEngine(null);
    this.app.tabs.render();
  }

  // ---------------------------------------------------------------- The panels

  /** The panel whose engine has `side`, whether it plays now or you do: the one that was given it, else the first. */
  slotFor(side) {
    return this.slots.find((slot) => slot.sides.includes(side)) ?? this.slots[0];
  }

  /** The panel whose score stands beside the board: that of the engine on the move, else the first. */
  get main() {
    return this.app.players.thinking?.slot ?? this.slots[0];
  }

  /** The panel whose engine has the processor to itself: it thinks about its move, or goes through the game. */
  get _busy() {
    return this.app.players.thinking?.slot ?? (this.review && this.slots[0]);
  }

  /** The cores for each engine. */
  get coresEach() {
    return Math.floor(this.cores / Math.max(1, this.slots.filter((slot) => slot.engineId).length));
  }

  /** Opens the panels as they were left (`saved`, the setting), or a first one. */
  open(saved) {
    const usual = this._usual()?.id ?? null;
    const configs = saved?.length ? saved : [{ engine: usual }];
    this.slots = configs.slice(0, MAX_SLOTS).map((config) => new EngineSlot(this.app, config));
    // An engine may be gone since then; the first panel gets the usual one instead.
    this.slots.forEach((slot, i) => {
      if (slot.engineId && !slot.entry) slot.engineId = i ? null : usual;
    });
    this.startAll();
  }

  /** The engine to begin with: the newest of engines/, one that speaks JEP before those the bridge runs. */
  _usual() {
    const [found] = this.list.filter((e) => e.source === 'found')
      .sort((a, b) => ((a.protocol === 'uci') - (b.protocol === 'uci')) || (b.modified ?? 0) - (a.modified ?? 0));
    return found ?? this.find('baseline');
  }

  /** Starts every engine that does not run. */
  startAll() {
    for (const slot of this.slots) if (slot.entry && !slot.session) slot.start();
  }

  closeAll() {
    this.analyzing = false;
    for (const slot of this.slots) slot.close();
  }

  /** Another panel, with an engine that none has yet if there is one. */
  add() {
    const free = this.list.filter((e) => !this.slots.some((slot) => slot.engineId === e.id));
    const engine = free.find((e) => e.source === 'found') ?? free[0] ?? this.list[0];
    const slot = new EngineSlot(this.app, { engine: engine?.id });
    this.slots.push(slot);
    slot.start();
    this._changed();
  }

  remove(slot) {
    // The sides its engine was playing are yours again.
    for (const side of Object.keys(SIDES)) if (this.slotFor(side) === slot) this.app.players.release(side);
    slot.close();
    this.slots.splice(this.slots.indexOf(slot), 1);
    this._changed();
  }

  /** There are more panels, or fewer: the cores are shared out anew. */
  _changed() {
    this.save();
    for (const slot of this.slots) slot.applyThreads();
    this.app.render();
    this.analyze({ again: true });
  }

  choose(slot, id) {
    slot.setEngine(id);
    this.save();
  }

  save() {
    this.app.settings.save({ slots: this.slots.map((slot) => slot.config()) });
  }

  /** Keeps an option that was set by hand, which the engine is sent each time it starts; undefined forgets it. */
  rememberOption(id, name, value) {
    const { settings } = this.app;
    const { [name]: _, ...others } = settings.engineOptions[id] ?? {};
    settings.save({ engineOptions: { ...settings.engineOptions, [id]: value === undefined ? others : { ...others, [name]: value } } });
  }

  // ---------------------------------------------------------------- What they do

  /** Does what there is to do on the board: the engine on the move thinks about it, or else all analyze if that is on. */
  run() {
    this.app.players.turn();
    this.analyze();
  }

  toggleAnalysis() {
    if (this.app.editor) return;
    this.analyzing = !this.analyzing;
    this.analyze();
    this.app.render();
  }

  /**
   * Has the engines analyze the position on the board, if that is on and none is busy with
   * something else, or stop. `again` drops what they have found.
   */
  analyze({ again = false } = {}) {
    const { app, _busy: busy } = this;
    const node = app.tree.current;
    const on = this.analyzing && !busy && !app.editor && !node.game.result;
    for (const slot of this.slots) {
      if (slot === busy) continue;
      if (on && again) slot.out = null;
      if (on) slot.analyze(node, app.viewFor(node));
      else slot.stop();
    }
    app.stage.renderArrows();
    app.stage.renderScore();
  }

  /** What they have found by analyzing is of another game, or another view. */
  forget() {
    for (const slot of this.slots) if (slot !== this._busy) slot.out = null;
  }

  /** Goes through the main line with the first engine, for the score of every position. */
  async startReview() {
    const { app } = this;
    const { tree } = app;
    const [slot] = this.slots;
    if (app.editor) return;
    if (!slot.ready) {
      toast('Choose an engine in the first engine panel first', { error: true });
      return;
    }
    app.players.cancel();
    const nodes = [tree.root, ...tree.mainline()].filter((n) => !n.game.result);
    const review = { done: 0, total: nodes.length };
    this.review = review;
    this.analyze();
    app.render();
    for (const node of nodes) {
      review.done++;
      app.toolbar.renderStatus();
      try {
        await slot.search(node, app.viewFor(node), 'review', { limits: { time_ms: app.settings.batchMs } });
      } catch (err) {
        if (!(err instanceof CalledOff)) toastError(err);
        break;
      }
      if (this.review !== review) return;
      app.tabs.follow();
    }
    if (this.review === review) this.endReview();
  }

  /** Drops the review, for something else. */
  stopReview() {
    if (!this.review) return;
    this.review = null;
    this.slots[0].stop();
  }

  /** The review is over, or enough: back to the position on the board. */
  endReview() {
    if (!this.review) return;
    this.stopReview();
    this.app.render();
    this.analyze();
  }

  // ---------------------------------------------------------------- What the panels tell

  /** An engine is ready, or has stopped. */
  onChange() {
    this.app.toolbar.render();
    this.app.stage.renderEnds();
    this.run();
  }

  /** The engine of `slot` has said more. */
  onReport(slot) {
    const { stage, tabs } = this.app;
    stage.renderArrows();
    if (slot !== this.main) return;
    stage.renderScore();
    tabs.follow();
  }

  // ---------------------------------------------------------------- New builds and networks

  /**
   * Looks at the program and the network of every panel. When training installs a new build, cargo
   * makes one, or a run has a new generation, the engine starts again with it. A file has to hold
   * still for two looks first, so that one being written is not taken half done; and an engine that
   * is busy finishes first.
   */
  async watch() {
    if (this.looking || document.hidden) return;
    this.looking = true;
    try {
      for (const slot of [...this.slots]) await this._look(slot);
    } catch {
      // The server is away; there is a next time.
    } finally {
      this.looking = false;
    }
  }

  async _look(slot) {
    const { entry, session } = slot;
    if (!slot.ready || !entry) return;
    const now = await api('/api/engine-files', { id: entry.id, network: this.app.networks.choiceFor(entry) });
    if (slot.session !== session) return;
    const { program, network } = session.files;
    const newBuild = now.program.modified !== program.modified;
    const newNetwork = now.network && !now.network.missing && now.network.id !== network?.id;
    const seen = newBuild || newNetwork ? JSON.stringify(now) : null;
    if (seen && seen === slot.seen && slot !== this._busy) {
      slot.seen = null;
      const built = new Date(now.program.modified).toLocaleTimeString();
      await slot.restart(newBuild ? `new build (${built})` : `now ${now.network.description}`);
    } else slot.seen = seen;
  }
}
