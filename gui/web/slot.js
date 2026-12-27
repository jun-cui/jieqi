// An engine panel: one engine process, which analyzes the position on the board, and plays the
// sides it is given.

import { toast } from 'jieqi-shared/web/popups.js';
import { CalledOff, EngineSession } from './session.js';
import { SearchOutput } from './output.js';
import { SlotView } from './slot-view.js';
import { networkOf } from './networks.js';
import { SIDES } from './jieqi.js';

/** What the host did wrong, if it did: worth a line, while the engine goes on as before. */
const NOTED = new Set(['bad-option', 'busy', 'unknown-type']);

export class EngineSlot {
  /** @param config  as config() gives it, from the settings */
  constructor(app, { engine = null, lines = 1, breakdown = false, sides = [] }) {
    this.app = app;
    this.engineId = engine;
    /** How many best moves an analysis shows. */
    this.lines = lines;
    /** Whether it shows what the best move is worth for each identity its dark piece could have (slower). */
    this.breakdown = breakdown;
    /** The sides that are this engine's when an engine plays them: 'red', 'black' (Engines.slotFor). */
    this.sides = Object.keys(SIDES).filter((side) => sides.includes(side));
    this.session = null;
    this.error = null;
    /** What it said of the last position it searched. */
    this.out = null;
    /** The new files of the engine that were seen last (Engines.watch). */
    this.seen = null;
    this.frame = 0;
    this.view = new SlotView(this);
  }

  config() {
    return { engine: this.engineId, lines: this.lines, breakdown: this.breakdown, sides: this.sides };
  }

  /** The engine's place among the panels, and with it its color. */
  get index() {
    return this.app.engines.slots.indexOf(this);
  }

  /** The engine in the engine list, or null. */
  get entry() {
    return this.app.engines.find(this.engineId);
  }

  get name() {
    return this.entry?.name ?? 'The engine';
  }

  /** Whether the engine runs and has said hello. */
  get ready() {
    return !!this.session?.hello;
  }

  get searching() {
    return !!this.session?.searching;
  }

  /** The network it runs (networkOf), for one of this repository's engines that is ready. */
  get network() {
    return this.ready && this.entry?.ours ? networkOf(this.session) : null;
  }

  // ---------------------------------------------------------------- Its process

  /** Runs another engine here, or none (null). */
  setEngine(id) {
    this.engineId = id;
    return this.start();
  }

  /** Starts the engine, in place of the process it had. */
  async start() {
    const { app, entry } = this;
    this.close();
    this.error = null;
    this.out = null;
    if (entry) {
      this.session = new EngineSession(app.link, {
        id: entry.id, name: entry.name, network: app.networks.choiceFor(entry), options: app.settings.engineOptions[entry.id] ?? {},
      }, this);
    }
    this.view.render();
    if (!entry) return;
    const { session } = this;
    let failed = null;
    try {
      await session.start();
    } catch (err) {
      failed = err.message;
    }
    if (this.session !== session) return; // another has been started since
    if (failed) this.onExit(failed);
    else {
      this.applyThreads();
      this.view.render();
      app.engines.onChange();
    }
  }

  /** Starts it again, for a new build or network, and says why. What was going on goes on. */
  async restart(reason) {
    await this.start();
    if (!this.ready) return;
    const problem = this.network?.problem;
    toast(`${this.name}: ${problem ?? reason}`, { error: !!problem });
  }

  close() {
    this.session?.close();
    this.session = null;
  }

  /** Whether its threads were set by hand. */
  get manualThreads() {
    return this.app.settings.engineOptions[this.engineId]?.threads !== undefined;
  }

  /**
   * Threads, unless they were set by hand: an equal share of the cores for each engine panel, so
   * that their searches do not fight over the processor. New ones clear what the engine remembers,
   * so they are only sent when the share changes.
   */
  applyThreads() {
    const option = this.session?.options.find((o) => o.name === 'threads');
    if (!option || this.manualThreads) return;
    const share = Math.max(option.min ?? 1, this.app.engines.coresEach);
    if (share !== this.valueOf(option)) this.session.setOption('threads', share);
  }

  /** The value an option of the engine has now. */
  valueOf({ name, default: usual }) {
    return this.session.values[name] ?? usual;
  }

  // ---------------------------------------------------------------- Searching

  /**
   * Has the engine search `node` as `view` knows it: to 'analyze' it, to 'play' its own move there,
   * or to 'review' it on the way through a game. `options` are those of EngineSession.search.
   * Resolves with the engine's answer.
   */
  async search(node, view, mode, options) {
    const { tree } = this.app;
    if (!this.ready) throw new Error(`${this.name} is not running`);
    const { rules = [], views = [] } = this.session.hello;
    if (!rules.includes(tree.rules.id) || !views.includes(view)) {
      this.stop();
      throw new Error(`${this.name} cannot ${mode === 'play' ? 'play' : 'analyze'} ${tree.rules.id} from the ${view} view`);
    }
    return this.session.search({
      rules: tree.rules.id, position: tree.enginePosition(node, view), game: tree, node, view, mode, ...options,
    });
  }

  /** Analyzes `node` until something else is wanted. Nothing happens if it does that already. */
  analyze(node, view) {
    const search = { node, view, mode: 'analyze' };
    if (!this.ready || (this.searching && this.out?.isOf(search))) return;
    this.error = null;
    const wanted = this.lines > 1 ? this.lines : Number(this.breakdown);
    const candidates = this.session.hello.features?.includes('candidates') ? wanted : 0;
    this.search(node, view, 'analyze', { infinite: true, candidates }).catch((err) => {
      if (err instanceof CalledOff) return;
      this.error = err.message;
      this._changed();
    });
  }

  stop() {
    this.session?.stop();
  }

  /** The best move it has found at `node`, analyzing or playing, or null. */
  bestAt(node) {
    return this.out?.node === node && this.out.mode !== 'review' ? this.out.best : null;
  }

  // ---------------------------------------------------------------- What its session tells

  onSearch(request) {
    if (this.out?.isOf(request)) this.out.resume();
    else this.out = new SearchOutput(request, this.app.tree.viewGame(request.node, request.view).position);
    this._changed();
  }

  onInfo(info, request) {
    // Of a search that is being stopped, because something else is wanted, nothing is kept.
    if (!this.out?.isOf(request)) return;
    const { node, view, mode } = request;
    const said = this.out.add(info);
    // The game keeps what the first engine says, and what each engine says about its own moves.
    if (said && (this.index === 0 || mode === 'play')) node.evals[view] = said;
    this._changed();
  }

  onDone() {
    this._changed();
  }

  onError({ code, message }) {
    if (NOTED.has(code)) toast(`${this.name}: ${message}`, { error: true });
    else this.error = `${code}: ${message}`;
    this._changed();
  }

  onExit(why) {
    this.session = null;
    this.error = why;
    this.view.render();
    this.app.engines.onChange();
  }

  /** Draws it all again, once a frame at most: an engine may report many times in one. */
  _changed() {
    this.frame ||= requestAnimationFrame(() => {
      this.frame = 0;
      this.view.render();
      this.app.engines.onReport(this);
    });
  }
}
