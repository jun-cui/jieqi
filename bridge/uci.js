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

import { spawn } from 'node:child_process';
import { createInterface } from 'node:readline';
import { readFileSync, existsSync, appendFileSync } from 'node:fs';
import { dirname, resolve, isAbsolute, basename } from 'node:path';
import { pathToFileURL } from 'node:url';
import { Position, Game, parseRuleset } from 'jieqi-standard';
import {
  toFen, toToken, parseInfo, parseOption, jepOptionName, jepOptionSpec, setOptionCommand, goCommand,
  evFromScore, lineFromUci, decisionOf, isPikafishFamily, HIDDEN_OPTIONS,
} from './dialect.js';

const VIEWS = ['red', 'black', 'public'];
const WHILE_SEARCHING = new Set(['stop', 'ping', 'quit']);
const DEFAULT_EV_SCALE = 430;
// Kept back from every time limit: the engine kit's default, so that under the same limit an engine
// behind the bridge has the same budget as this repository's engines. (The bridge itself takes a
// few milliseconds of it: 2 to 6 measured for a whole round trip.)
const DEFAULT_OVERHEAD_MS = 30;
const OVERHEAD = { name: 'move_overhead_ms', kind: 'integer', min: 0, max: 10000, label: 'Time kept back for communication (ms)' };

/** What runs the engine, from the command line and the engine.json it names. */
export function readConfig(argv) {
  const cfg = { program: null, args: [], cwd: null, padReveals: null, evScale: DEFAULT_EV_SCALE, set: {}, rules: null, name: null, log: null };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    const next = () => {
      if (i + 1 >= argv.length) throw new Error(`${a} needs a value`);
      return argv[++i];
    };
    if (a === '--config') applyManifest(cfg, resolve(next()));
    else if (a === '--program') cfg.program = resolve(next());
    else if (a === '--cwd') cfg.cwd = resolve(next());
    else if (a === '--pad-reveals') cfg.padReveals = true;
    else if (a === '--no-pad-reveals') cfg.padReveals = false;
    else if (a === '--ev-scale') cfg.evScale = positive(next(), a);
    else if (a === '--name') cfg.name = next();
    else if (a === '--log') cfg.log = resolve(next());
    else if (a === '--set') {
      const kv = next();
      const at = kv.indexOf('=');
      if (at <= 0) throw new Error(`--set takes Name=Value, not "${kv}"`);
      cfg.set[kv.slice(0, at)] = kv.slice(at + 1);
    } else if (a === '--') {
      cfg.args.push(...argv.slice(i + 1));
      break;
    } else throw new Error(`unknown argument "${a}"`);
  }
  if (!cfg.program) throw new Error('no engine to run: give --config engine.json or --program');
  return cfg;
}

function positive(v, what) {
  const n = Number(v);
  if (!(n > 0)) throw new Error(`${what} must be a positive number`);
  return n;
}

/**
 * engine.json, beside the engine: { "protocol": "uci", "program", "args", "name", "options",
 * "pad_reveals", "ev_scale", "rules" }. Option values naming a file in the folder are made absolute.
 */
export function applyManifest(cfg, file) {
  const m = JSON.parse(readFileSync(file, 'utf8'));
  if (m.protocol !== 'uci') throw new Error(`${file}: "protocol" must be "uci"`);
  if (typeof m.program !== 'string' || !m.program) throw new Error(`${file}: "program" names the engine`);
  const folder = dirname(file);
  cfg.program = resolve(folder, m.program);
  cfg.cwd = folder;
  if (Array.isArray(m.args)) cfg.args = m.args.map(String);
  if (typeof m.name === 'string' && m.name) cfg.name = m.name;
  if (typeof m.pad_reveals === 'boolean') cfg.padReveals = m.pad_reveals;
  if (m.ev_scale !== undefined) cfg.evScale = positive(m.ev_scale, `${file}: "ev_scale"`);
  if (Array.isArray(m.rules)) cfg.rules = m.rules.map(String);
  for (const [k, v] of Object.entries(m.options ?? {})) {
    cfg.set[k] = typeof v === 'string' && v && !isAbsolute(v) && existsSync(resolve(folder, v)) ? resolve(folder, v) : v;
  }
  return cfg;
}

/** Whether two ruleset IDs name the same rules (modifiers in any order). */
function sameRules(a, b) {
  try {
    const x = parseRuleset(a);
    const y = parseRuleset(b);
    return x.base === y.base && x.modifiers.size === y.modifiers.size && [...x.modifiers].every((m) => y.modifiers.has(m));
  } catch {
    return false;
  }
}

/** The UCI engine: one process, its output line by line, `uciok` and `readyok` waited for in order. */
export class UciEngine {
  constructor(cfg, onLine, onExit, log) {
    this.log = log;
    this.waiters = [];
    this.exited = false;
    this.done = new Promise((r) => {
      this._done = r;
    });
    this.child = spawn(cfg.program, cfg.args, {
      cwd: cfg.cwd ?? dirname(cfg.program),
      stdio: ['pipe', 'pipe', 'pipe'],
      windowsHide: true,
    });
    this.child.on('error', (err) => this._exit(null, err));
    this.child.on('exit', (code, signal) => this._exit(code ?? signal, null));
    this.child.stdin.on('error', () => {});
    this.child.stderr.on('data', (d) => process.stderr.write(d));
    createInterface({ input: this.child.stdout }).on('line', (raw) => {
      const line = raw.trim();
      if (!line) return;
      this.log?.(`<<uci ${line}`);
      const w = this.waiters.findIndex((x) => x.word === line.split(/\s+/)[0]);
      if (w >= 0) this.waiters.splice(w, 1)[0].resolve(line);
      else onLine(line);
    });
    this.onExit = onExit;
  }

  send(line) {
    this.log?.(`>>uci ${line}`);
    if (!this.exited && this.child.stdin.writable) this.child.stdin.write(line + '\n');
  }

  /** The next line starting with `word` (uciok, readyok). */
  expect(word, ms) {
    if (this.exited) return Promise.reject(new Error('the engine is not running'));
    return new Promise((resolve, reject) => {
      const w = { word, resolve: null, reject: null };
      const timer = setTimeout(() => {
        this.waiters.splice(this.waiters.indexOf(w), 1);
        reject(new Error(`the engine did not answer ${word === 'uciok' ? 'uci' : 'isready'} within ${ms} ms`));
      }, ms);
      w.resolve = (line) => {
        clearTimeout(timer);
        resolve(line);
      };
      w.reject = (err) => {
        clearTimeout(timer);
        reject(err);
      };
      this.waiters.push(w);
    });
  }

  _exit(code, err) {
    if (this.exited) return;
    this.exited = true;
    for (const w of this.waiters.splice(0)) w.reject(new Error(err ? `the engine could not start (${err.message})` : `the engine exited (${code})`));
    this._done();
    this.onExit(code, err);
  }

  kill() {
    if (!this.exited) {
      try {
        this.child.kill();
      } catch {
        // gone
      }
    }
  }
}

export class Bridge {
  /** `write` takes each JEP message as a line of JSON; `exit` ends the program. */
  constructor(cfg, { write = (line) => process.stdout.write(line + '\n'), exit = (code) => process.exit(code) } = {}) {
    this.cfg = cfg;
    this.write = write;
    this.exit = exit;
    this.log = cfg.log ? (text) => appendFileSync(cfg.log, `${new Date().toISOString()} ${text}\n`) : null;
    this.queue = Promise.resolve();
    this.engine = null;
    this.idName = '';
    this.idAuthor = '';
    /** UCI options in the order the engine listed them, and by JEP name. */
    this.uciOptions = [];
    this.byJep = new Map();
    this.problems = [];
    this.rules = parseRuleset('jieqi');
    this.game = null;
    this.search = null;
    this.multiPv = 1;
    this.overheadMs = DEFAULT_OVERHEAD_MS;
    this.lastEv = 0.5;
    this.quitting = false;
  }

  send(msg) {
    const line = JSON.stringify(msg);
    this.log?.(`<<jep ${line}`);
    this.write(line);
  }

  error(code, message, extra = {}) {
    this.send({ type: 'error', code, message, ...extra });
  }

  /** One line from the host. */
  receive(line) {
    if (!line.trim()) return;
    this.log?.(`>>jep ${line}`);
    let msg;
    try {
      msg = JSON.parse(line);
    } catch {
      msg = null;
    }
    if (!msg || typeof msg !== 'object' || Array.isArray(msg)) return this.error('bad-message', 'each line must be one JSON object');
    if (typeof msg.type !== 'string') return this.error('bad-message', 'the message has no string member "type"');
    this.queue = this.queue.then(() => this.handle(msg)).catch((err) => this.error('internal', err.message));
  }

  /** The end of the host's input: stop, answer a running search, then quit (spec 7, section 2). */
  end() {
    this.queue = this.queue.then(async () => {
      if (this.search) {
        this.engine.send('stop');
        await Promise.race([this.search.answered, delay(3000)]);
      }
      await this.quit();
    });
  }

  async handle(msg) {
    const kind = msg.type;
    if (this.search && !WHILE_SEARCHING.has(kind)) {
      if (['hello', 'option', 'newgame', 'position', 'play', 'go', 'offer', 'result'].includes(kind)) {
        return this.error('busy', `"${kind}" has to wait until the search ends`);
      }
    }
    switch (kind) {
      case 'hello': return this.hello();
      case 'option': return this.option(msg);
      case 'newgame': return this.newgame(msg);
      case 'position': return this.position(msg);
      case 'play': return this.play(msg);
      case 'go': return this.go(msg);
      case 'stop':
        if (this.search && !this.search.stopped) {
          this.search.stopped = true;
          this.engine.send('stop');
        }
        return;
      case 'ping':
        // Once every earlier message is handled, by the engine too; a search does not delay it.
        if (!this.search && this.engine && !this.engine.exited) await this.ready(30000);
        return this.send({ type: 'pong', id: msg.id ?? null });
      case 'offer': return this.offer(msg);
      case 'result': return;
      case 'quit': return this.quit();
      default: return this.error('unknown-type', `unknown message type "${kind}"`);
    }
  }

  /** Starts the engine and learns what it is, once. */
  async start() {
    if (this.engine) return;
    this.engine = new UciEngine(this.cfg, (line) => this.fromEngine(line), (code, err) => this.engineExited(code, err), this.log);
    this.engine.send('uci');
    await this.engine.expect('uciok', 30000);
    this.padReveals = this.cfg.padReveals ?? isPikafishFamily(this.idName);
    const used = new Set([OVERHEAD.name]);
    for (const opt of this.uciOptions) {
      if (HIDDEN_OPTIONS.has(opt.name)) continue;
      let name = jepOptionName(opt.name);
      for (let n = 2; used.has(name); n++) name = `${jepOptionName(opt.name)}_${n}`;
      if (!jepOptionSpec(opt, name)) continue;
      used.add(name);
      this.byJep.set(name, opt);
    }
    this.maxMultiPv = this.uciOptions.find((o) => o.name === 'MultiPV')?.max ?? 0;
    for (const [name, value] of Object.entries(this.cfg.set)) {
      const opt = this.uciOptions.find((o) => o.name.toLowerCase() === name.toLowerCase());
      if (!opt) {
        this.problems.push(`the engine has no option "${name}"`);
        continue;
      }
      const cmd = setOptionCommand(opt, value);
      if (cmd instanceof Error) this.problems.push(cmd.message);
      else {
        this.engine.send(cmd);
        opt.value = value;
      }
    }
    this.starting = true;
    await this.ready(60000);
    this.starting = false;
  }

  async ready(ms) {
    this.engine.send('isready');
    await this.engine.expect('readyok', ms);
  }

  async hello() {
    await this.start();
    const options = [];
    for (const [name, opt] of this.byJep) {
      const spec = jepOptionSpec(opt, name);
      if (opt.value !== undefined && spec.kind !== 'action') {
        spec.default = spec.kind === 'integer' ? Number(opt.value) : spec.kind === 'boolean' ? opt.value === true || opt.value === 'true' : String(opt.value);
      }
      options.push(spec);
    }
    options.push({ ...OVERHEAD, default: DEFAULT_OVERHEAD_MS });
    const engine = { name: this.cfg.name || this.idName || basename(this.cfg.program), author: this.idAuthor, x_protocol: 'uci' };
    if (this.idName) engine.x_uci_name = this.idName;
    this.send({
      type: 'hello',
      protocol: 'jep',
      engine,
      rules: this.cfg.rules ?? ['jieqi', 'jieqi+open-capture'],
      views: VIEWS,
      features: this.maxMultiPv > 1 ? ['line', 'candidates'] : ['line'],
      options,
    });
    for (const p of this.problems.splice(0)) this.error('internal', p);
  }

  option(msg) {
    if (typeof msg.name !== 'string') return this.error('bad-message', 'an option needs a name');
    if (msg.name === OVERHEAD.name) {
      if (!Number.isInteger(msg.value) || msg.value < OVERHEAD.min || msg.value > OVERHEAD.max) {
        return this.error('bad-option', `${OVERHEAD.name} must be an integer from ${OVERHEAD.min} to ${OVERHEAD.max}`);
      }
      this.overheadMs = msg.value;
      return;
    }
    const opt = this.byJep.get(msg.name);
    if (!opt) return this.error('bad-option', `unknown option "${msg.name}"`);
    const cmd = setOptionCommand(opt, msg.value);
    if (cmd instanceof Error) return this.error('bad-option', cmd.message);
    this.engine.send(cmd);
  }

  async newgame(msg) {
    const id = typeof msg.rules === 'string' ? msg.rules : 'jieqi';
    const supported = this.cfg.rules ?? ['jieqi', 'jieqi+open-capture'];
    if (!supported.some((r) => sameRules(r, id))) return this.error('unsupported-rules', `cannot play ${id}`);
    this.rules = parseRuleset(id);
    this.game = null;
    await this.start();
    this.engine.send('ucinewgame');
    await this.ready(30000);
  }

  position(msg) {
    this.game = null;
    const view = msg.view ?? 'public';
    if (!VIEWS.includes(view)) return this.error('unsupported-view', `cannot search from the ${view} view: a FEN cannot hold the layout`);
    if (typeof msg.start !== 'string') return this.error('bad-position', 'the position needs a start');
    let start;
    try {
      start = Position.parse(msg.start);
    } catch (err) {
      return this.error('bad-position', `${msg.start}: ${err.message}`);
    }
    if (start.layout) return this.error('bad-position', 'only an arbiter position may hold a layout');
    const game = new Game(start, { rules: this.rules.id });
    const moves = Array.isArray(msg.moves) ? msg.moves : [];
    for (let i = 0; i < moves.length; i++) {
      try {
        game.play(String(moves[i]));
      } catch (err) {
        return this.error('bad-position', `move ${i + 1} (${moves[i]}): ${err.message}`);
      }
    }
    this.game = game;
  }

  play(msg) {
    if (!this.game) return this.error('bad-position', 'no position has been set');
    try {
      this.game.play(String(msg.move));
    } catch (err) {
      this.error('illegal-move', `${msg.move}: ${err.message}`, { move: msg.move });
    }
  }

  offer(msg) {
    if ((msg.kind ?? 'draw') !== 'draw') return this.error('bad-message', `cannot answer an offer of "${msg.kind}"`);
    this.send({ type: 'reply', kind: 'draw', accept: this.lastEv <= 0.4 });
  }

  async go(msg) {
    if (!this.game) return this.error('bad-position', 'go arrived without a position');
    const r = this.game.result;
    if (r) return this.error('bad-position', `the game is over (${r.outcome}, ${r.reason})`);
    await this.start();
    // Rule 9.8: a move that would make this side the offender of a repetition may not be played.
    // The engine's own repetition rules differ, so it is told which moves it may choose from.
    const forbidden = this.game.forbidden();
    const allowed = this.game.legalDecisions();
    const searchmoves = forbidden.size ? allowed : null;
    if (searchmoves) process.stderr.write(`bridge: rule 9.8 forbids ${[...forbidden.keys()].length} move(s) here; searching the other ${allowed.length}\n`);
    if (this.maxMultiPv > 1) {
      const want = Number.isInteger(msg.candidates) && msg.candidates > 1 ? Math.min(msg.candidates, this.maxMultiPv) : 1;
      if (want !== this.multiPv) {
        this.engine.send(`setoption name MultiPV value ${want}`);
        this.multiPv = want;
      }
    }
    const tokens = this.game.history.map((e) => toToken(e, { padReveals: this.padReveals }));
    this.engine.send(`position fen ${toFen(this.game.start)}${tokens.length ? ` moves ${tokens.join(' ')}` : ''}`);
    let resolve;
    const answered = new Promise((r) => {
      resolve = r;
    });
    this.search = {
      id: msg.id,
      position: this.game.position.clone(),
      allowed: new Set(allowed),
      score: null,
      candidates: new Map(),
      stopped: false,
      answered,
      resolve,
    };
    this.engine.send(goCommand(msg, { turn: this.game.turn, overheadMs: this.overheadMs, searchmoves }));
  }

  /** A line from the engine that nobody waits for. */
  fromEngine(line) {
    const word = line.split(/\s+/)[0];
    if (word === 'id') {
      const m = /^id\s+(name|author)\s+(.*)$/.exec(line);
      if (m?.[1] === 'name') this.idName = m[2].trim();
      else if (m) this.idAuthor = m[2].trim();
    } else if (word === 'option') {
      const opt = parseOption(line);
      if (opt) this.uciOptions.push(opt);
    } else if (word === 'info') this.info(line);
    else if (word === 'bestmove') this.bestmove(line);
    else process.stderr.write(`${line}\n`);
  }

  info(line) {
    const info = parseInfo(line);
    const s = this.search;
    if (info.string !== undefined) {
      if (s) this.send({ type: 'info', ...(s.id !== undefined ? { id: s.id } : {}), text: info.string });
      else {
        process.stderr.write(`${line}\n`);
        if (/\berror\b/i.test(info.string)) {
          if (this.starting) this.problems.push(info.string);
          else this.error('internal', info.string);
        }
      }
      return;
    }
    if (!s || (info.depth === undefined && info.nodes === undefined)) return;
    const out = { type: 'info' };
    if (s.id !== undefined) out.id = s.id;
    if (Number.isInteger(info.depth)) out.depth = info.depth;
    if (Number.isInteger(info.nodes)) out.nodes = info.nodes;
    if (Number.isInteger(info.time)) out.time_ms = info.time;
    if (Number.isFinite(info.nps)) out.nps = info.nps;
    const ev = info.score && !info.score.bound ? evFromScore(info.score, this.cfg.evScale) : null;
    const k = info.multipv ?? 1;
    if (k === 1) {
      if (ev !== null) {
        out.score = { ev };
        s.score = { ev };
        if (Number.isFinite(info.score.cp)) out.x_cp = info.score.cp;
        else out.x_mate = info.score.mate;
      }
      if (info.pv?.length) {
        const pvLine = lineFromUci(info.pv, s.position);
        if (pvLine.length) out.line = pvLine;
      }
    }
    if (this.multiPv > 1 && ev !== null && info.pv?.length) {
      const move = decisionOf(info.pv[0]);
      if (move) s.candidates.set(k, { move, ev });
      out.candidates = [...s.candidates.entries()].sort((a, b) => a[0] - b[0]).map(([, c]) => c);
    }
    this.send(out);
  }

  bestmove(line) {
    const s = this.search;
    if (!s) return;
    this.search = null;
    const move = decisionOf(line.split(/\s+/)[1]);
    const reply = move ? { type: 'move', move } : { type: 'resign' };
    if (s.id !== undefined) reply.id = s.id;
    if (move && s.score) {
      reply.score = s.score;
      this.lastEv = s.score.ev;
    }
    if (move && !s.allowed.has(move)) process.stderr.write(`bridge: the engine chose ${move}, which is not a legal move here\n`);
    if (!move) process.stderr.write(`bridge: the engine found no move (${line}); resigning\n`);
    this.send(reply);
    s.resolve();
  }

  engineExited(code, err) {
    if (this.quitting) return;
    this.error('internal', err ? `${basename(this.cfg.program)} could not start: ${err.message}` : `${basename(this.cfg.program)} exited (${code})`);
    this.quitting = true;
    this.exit(1);
  }

  async quit() {
    if (this.quitting) return;
    this.quitting = true;
    if (this.engine && !this.engine.exited) {
      this.engine.send('quit');
      await Promise.race([this.engine.done, delay(1500)]);
      this.engine.kill();
    }
    this.exit(0);
  }
}

const delay = (ms) => new Promise((r) => {
  setTimeout(r, ms).unref?.();
});

/** Runs the bridge on standard input and output. */
export function main(argv = process.argv.slice(2)) {
  let cfg;
  try {
    cfg = readConfig(argv);
  } catch (err) {
    process.stderr.write(`bridge: ${err.message}\n`);
    process.exit(2);
  }
  const bridge = new Bridge(cfg, {
    exit: (code) => process.stdout.write('', () => process.exit(code)),
  });
  const input = createInterface({ input: process.stdin });
  input.on('line', (line) => bridge.receive(line));
  input.on('close', () => bridge.end());
}

if (import.meta.url === pathToFileURL(process.argv[1] ?? '').href) main();
