#!/usr/bin/env node
// The bridge: a JEP engine (spec 7) in front of a UCI Jieqi engine that speaks the Pikafish
// dialect (dialect.js), so that the GUI, the arena and anything else that speaks JEP can run it.
//
//   node bridge/uci.js --config engines/abjchess/engine.json
//   node bridge/uci.js --program C:\engines\jqe.exe --set EvalFile=C:\nets\it014.jqn [--pad-reveals]
//                      [--no-pad-reveals] [--ev-scale 430] [--name Name] [--cwd Folder] [--log File] [-- args]
//
// The host's messages are handled one at a time, in order. While the engine searches only stop,
// ping and quit are; anything else is answered with busy, as the engine kit does. The game is kept
// in the standard's reference implementation, the rules code the arena's arbiter uses, so every
// position and move is checked as it comes, and before each search the moves that rule 9.8 forbids
// are left out with searchmoves: the engine's own repetition rules are not these.

import { appendFileSync } from 'node:fs';
import { createInterface } from 'node:readline';
import { setTimeout as delay } from 'node:timers/promises';
import { Position, Game } from 'jieqi-standard';
import { FEN_VIEWS, decisionOf, evFromScore, goCommand, lineFromUci, parseInfo, positionCommand } from './dialect.js';
import { readConfig, UciEngine } from './engine.js';
import { jepOptionSpec, namedOptions, setOptionCommand } from './options.js';

// Kept back from every time limit: the engine kit's default, so that under the same limit an engine
// behind the bridge has the same budget as this repository's engines. (The bridge itself takes a
// few milliseconds of it: 2 to 6 measured for a whole round trip.)
const OVERHEAD = {
  name: 'move_overhead_ms', kind: 'integer', default: 30, min: 0, max: 10000, label: 'Time kept back for communication (ms)',
};
/** How long a search that still runs at the end of the input has to answer. */
const LAST_ANSWER_MS = 3000;

class Bridge {
  constructor(config) {
    this.config = config;
    this.log = config.log && ((text) => appendFileSync(config.log, `${new Date().toISOString()} ${text}\n`));
    this.engine = null;
    /** The engine's options by their JEP names, and how many main lines it can give. */
    this.options = new Map();
    this.maxMultiPv = 1;
    this.multiPv = 1;
    this.overheadMs = OVERHEAD.default;
    /** What went wrong before the hello: the host is told right after it. Then null. */
    this.problems = [];
    this.rules = 'jieqi';
    this.game = null;
    /** The engine's last expected score in this game. */
    this.lastEv = 0.5;
    this.search = null;
    this.over = false;
    /** The work so far: the engine's start, then the host's messages one after the other. */
    this.queue = this._start();
  }

  async _start() {
    try {
      this.engine = new UciEngine(this.config, {
        onLine: (line) => this._hear(line),
        onExit: (why) => this._fail(why),
        log: this.log,
      });
      this.problems.push(...await this.engine.start());
    } catch (err) {
      this._fail(err.message);
      return;
    }
    this.options = namedOptions(this.engine.options, OVERHEAD.name);
    this.maxMultiPv = this.engine.options.find((option) => option.name === 'MultiPV')?.max ?? 1;
  }

  /** Sends a message; members without a value are left out. */
  send(msg) {
    const line = JSON.stringify(msg);
    this.log?.(`<<jep ${line}`);
    process.stdout.write(`${line}\n`);
  }

  error(code, message, extra = {}) {
    this.send({ type: 'error', code, message, ...extra });
  }

  /** The engine is gone, or never came: so is the bridge. */
  _fail(why) {
    if (this.over) return;
    note(why);
    this.error('internal', why);
    this._exit(1);
  }

  _exit(code) {
    this.over = true;
    process.stdout.write('', () => process.exit(code));
  }

  // ---------------------------------------------------------------- From the host

  /** One line of the host. */
  receive(line) {
    if (!line.trim()) return;
    this.log?.(`>>jep ${line}`);
    this._enqueue(() => this._handle(line));
  }

  /** The end of the host's input counts as stop and quit (spec 7, section 2): a search is answered first. */
  end() {
    this._enqueue(async () => {
      this.stop();
      await Promise.race([this.search?.answered, delay(LAST_ANSWER_MS, null, { ref: false })]);
      await this.quit();
    });
  }

  _enqueue(work) {
    this.queue = this.queue.then(() => (this.over ? null : work())).catch((err) => {
      if (!this.over) this.error('internal', err.message);
    });
  }

  _handle(line) {
    let msg = null;
    try {
      msg = JSON.parse(line);
    } catch {
      // not a message
    }
    if (typeof msg?.type !== 'string') return this.error('bad-message', 'each line must be one JSON object with a string member "type"');
    switch (msg.type) {
      case 'stop':
      case 'ping':
      case 'quit':
        return this[msg.type](msg);
      case 'hello':
      case 'option':
      case 'newgame':
      case 'position':
      case 'play':
      case 'go':
      case 'offer':
      case 'result':
        if (this.search) return this.error('busy', `"${msg.type}" has to wait until the search ends`);
        return this[msg.type](msg);
      default:
        return this.error('unknown-type', `unknown message type "${msg.type}"`);
    }
  }

  hello() {
    const { config, engine } = this;
    this.send({
      type: 'hello',
      protocol: 'jep',
      engine: {
        name: config.name ?? (engine.name || engine.label),
        author: engine.author,
        x_protocol: 'uci',
        x_uci_name: engine.name,
      },
      rules: config.rules,
      views: FEN_VIEWS,
      features: this.maxMultiPv > 1 ? ['line', 'candidates'] : ['line'],
      options: [...[...this.options].map(([name, option]) => jepOptionSpec(name, option)), OVERHEAD],
    });
    for (const problem of this.problems ?? []) this.error('internal', problem);
    this.problems = null;
  }

  option({ name, value }) {
    if (name === OVERHEAD.name) {
      if (!Number.isInteger(value) || value < OVERHEAD.min || value > OVERHEAD.max) {
        return this.error('bad-option', `${name} must be an integer from ${OVERHEAD.min} to ${OVERHEAD.max}`);
      }
      this.overheadMs = value;
      return;
    }
    const option = this.options.get(name);
    if (!option) return this.error('bad-option', `unknown option "${name}"`);
    try {
      this.engine.send(setOptionCommand(option, value));
    } catch (err) {
      this.error('bad-option', err.message);
    }
  }

  async newgame({ rules = 'jieqi' }) {
    if (!this.config.rules.includes(rules)) return this.error('unsupported-rules', `cannot play ${rules}`);
    Object.assign(this, { rules, game: null, lastEv: 0.5 });
    this.engine.send('ucinewgame');
    await this.engine.ready();
  }

  position({ view, start, moves = [] }) {
    this.game = null;
    if (!FEN_VIEWS.includes(view)) {
      return this.error('unsupported-view', `cannot search from the ${view} view: a FEN cannot hold the layout`);
    }
    let at = `the start ${start}`;
    try {
      const position = Position.parse(start);
      if (position.layout) throw new Error('only an arbiter position may hold a layout');
      const game = new Game(position, { rules: this.rules });
      for (const [i, move] of moves.entries()) {
        at = `move ${i + 1} (${move})`;
        game.play(String(move));
      }
      this.game = game;
    } catch (err) {
      this.error('bad-position', `${at}: ${err.message}`);
    }
  }

  play({ move }) {
    if (!this.game) return this.error('bad-position', 'no position has been set');
    try {
      this.game.play(String(move));
    } catch (err) {
      this.error('illegal-move', `${move}: ${err.message}`, { move });
    }
  }

  go(msg) {
    const { game, engine } = this;
    if (!game) return this.error('bad-position', 'no position has been set');
    if (game.result) return this.error('bad-position', `the game is over (${game.result.outcome}, ${game.result.reason})`);
    const multiPv = Math.max(1, Math.min(msg.candidates ?? 0, this.maxMultiPv));
    if (multiPv !== this.multiPv) engine.send(`setoption name MultiPV value ${multiPv}`);
    this.multiPv = multiPv;
    // Rule 9.8: a move that would make this side the offender of a repetition may not be played.
    // The engine's own repetition rules differ, so it is told which moves it may choose from.
    const allowed = game.legalDecisions();
    const forbidden = game.forbidden().size;
    if (forbidden) note(`rule 9.8 forbids ${forbidden} move(s) here; searching the other ${allowed.length}`);
    const { promise: answered, resolve: answer } = Promise.withResolvers();
    this.search = {
      id: msg.id, position: game.position.clone(), allowed, score: undefined, candidates: [], stopped: false, answered, answer,
    };
    engine.send(positionCommand(game, engine));
    engine.send(goCommand(msg, { turn: game.turn, overheadMs: this.overheadMs, searchmoves: forbidden ? allowed : [] }));
  }

  stop() {
    if (!this.search || this.search.stopped) return;
    this.search.stopped = true;
    this.engine.send('stop');
  }

  /** Answers once every earlier message is handled, by the engine too; a search does not delay it. */
  async ping({ id }) {
    if (!this.search) await this.engine.ready();
    this.send({ type: 'pong', id });
  }

  offer({ kind }) {
    if (kind !== 'draw') return this.error('bad-message', `cannot answer an offer of "${kind}"`);
    this.send({ type: 'reply', kind, accept: this.lastEv <= 0.4 });
  }

  /** How the game ended is for information only. */
  result() {}

  async quit() {
    await this.engine.quit();
    this._exit(0);
  }

  // ---------------------------------------------------------------- From the engine

  /** One line of the engine. */
  _hear(line) {
    if (line.startsWith('info ')) this._info(parseInfo(line));
    else if (line.startsWith('bestmove')) this._bestmove(line);
    else process.stderr.write(`${line}\n`);
  }

  _info({ string, depth, nodes, time, nps, multipv = 1, score, pv = [] }) {
    const { search } = this;
    if (string !== undefined) {
      if (search) return this.send({ type: 'info', id: search.id, text: string });
      process.stderr.write(`${string}\n`);
      if (!/\berror\b/i.test(string)) return;
      if (this.problems) this.problems.push(string);
      else this.error('internal', string);
      return;
    }
    if (!search || (depth === undefined && nodes === undefined)) return;
    const info = { type: 'info', id: search.id, depth, nodes, time_ms: time, nps };
    const ev = evFromScore(score, this.config.evScale);
    if (multipv === 1) {
      if (ev !== null) {
        search.score = { ev };
        Object.assign(info, { score: search.score, x_cp: score.cp, x_mate: score.mate });
      }
      const line = lineFromUci(pv, search.position);
      if (line.length) info.line = line;
    }
    if (this.multiPv > 1 && ev !== null && pv.length) {
      search.candidates[multipv - 1] = { move: decisionOf(pv[0]), ev };
      info.candidates = search.candidates.filter(Boolean);
    }
    this.send(info);
  }

  _bestmove(line) {
    const { search } = this;
    if (!search) return;
    this.search = null;
    const { id, score } = search;
    const move = decisionOf(line.split(/\s+/)[1]);
    if (move) {
      if (!search.allowed.includes(move)) note(`the engine chose ${move}, which is not a legal move here`);
      this.lastEv = score?.ev ?? this.lastEv;
      this.send({ type: 'move', id, move, score });
    } else {
      note(`the engine found no move (${line}); resigning`);
      this.send({ type: 'resign', id });
    }
    search.answer();
  }
}

/** Tells whoever watches the bridge, not the host. */
function note(text) {
  process.stderr.write(`bridge: ${text}\n`);
}

let config;
try {
  config = readConfig(process.argv.slice(2));
} catch (err) {
  note(err.message);
  process.exit(2);
}
const bridge = new Bridge(config);
createInterface({ input: process.stdin })
  .on('line', (line) => bridge.receive(line))
  .on('close', () => bridge.end());
