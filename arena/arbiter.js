// The arena's arbiter: a JEP host that is also the arbiter (spec 1 rule 2.4,
// spec 6, spec 7 section 4). For every game it draws and seals a layout, sends
// each engine only its own view, applies the rules and the limits, and opens
// and checks the shuffle when the game is over.
//
// A match is a folder: match.json (the settings and every result so far) and
// games.jgrl (the arbiter's record of each game). A match that stopped can be
// continued from its folder; nothing here depends on the page.

import { EventEmitter } from 'node:events';
import { randomBytes } from 'node:crypto';
import { appendFileSync, mkdirSync } from 'node:fs';
import { join } from 'node:path';
import {
  Position, Game, RED, BLACK, START_JPS, sideName, seededLayout, randomLayout, makeSalt, commitment,
  verifyCommitment, createRecord, redactRecord, validateRecord, verifyOpenedShuffle, viewCode, parseRuleset,
} from 'jieqi-standard';
import { EngineProcess } from '../shared/server/engine-process.js';
import { writeJSONFile } from '../shared/server/files.js';
import { sprt, pairSummary, scoreSummary, isBusy } from './web/stats.js';

const DECISION = /^[a-i][0-9][a-i][0-9]$/;
const MOVE_CODE = /^[a-i][0-9][a-i][0-9](=[AEHRCS])?(:[AEHRCS?])?$/;
const ADJUDICATOR = 'Jieqi Arena';
const HOST = { name: 'Jieqi Arena' };

const int = (v, d, lo, hi) => {
  const x = Number(v);
  return Number.isFinite(x) ? Math.min(hi, Math.max(lo, Math.round(x))) : d;
};

/** Settings with every value in range. */
export function normalizeConfig(c = {}) {
  const lim = (src = {}, base) => ({
    kind: ['nodes', 'depth', 'time', 'clock'].includes(src.kind) ? src.kind : base.kind,
    nodes: int(src.nodes, base.nodes, 1, 1e12),
    depth: int(src.depth, base.depth, 1, 128),
    timeMs: int(src.timeMs, base.timeMs, 1, 3600000),
    baseMs: int(src.baseMs, base.baseMs, 100, 36000000),
    incMs: int(src.incMs, base.incMs, 0, 3600000),
  });
  const shared = lim(c.limits, { kind: 'nodes', nodes: 10000, depth: 8, timeMs: 200, baseMs: 60000, incMs: 600 });
  const engines = (c.engines ?? []).slice(0, 2).map((e, i) => ({
    key: i === 0 ? 'A' : 'B',
    id: String(e.id ?? ''),
    name: String(e.name ?? e.id ?? (i === 0 ? 'A' : 'B')),
    options: e.options && typeof e.options === 'object' ? e.options : {},
    spec: e.spec,
  }));
  return {
    engines,
    games: int(c.games, 100, 1, 1000000),
    concurrency: int(c.concurrency, 2, 1, 64),
    openings: c.openings === 'random' ? 'random' : 'paired',
    seed: String(c.seed ?? '').trim(),
    rules: parseRuleset(String(c.rules || 'jieqi')).id,
    // B's own limit is of the same kind as A's.
    limits: { ...shared, B: c.limitsB ? { ...lim(c.limitsB, shared), kind: shared.kind } : null },
    maxMoves: int(c.maxMoves, 400, 2, 100000),
    sprt: c.sprt && Number.isFinite(Number(c.sprt.elo0)) && Number.isFinite(Number(c.sprt.elo1)) && Number(c.sprt.elo1) > Number(c.sprt.elo0)
      ? { elo0: Number(c.sprt.elo0), elo1: Number(c.sprt.elo1), alpha: 0.05, beta: 0.05 }
      : null,
    graceMs: int(c.graceMs, 1000, 0, 600000),
    idleTimeoutMs: int(c.idleTimeoutMs, 120000, 1000, 86400000),
  };
}

export class ArenaError extends Error {}

/** A new match's name: when it was started, as 2026-12-05-09-30-00. */
export const newMatchId = () => new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-');

export class Match extends EventEmitter {
  /**
   * @param {object} config        see normalizeConfig; engines carry `spec` ({command, args, cwd, env})
   * @param {object} o
   * @param {string} [o.dir]       the match's folder; nothing is written without one
   * @param {string} [o.id]
   * @param {Array}  [o.done]      results of games already played (when continuing)
   * @param {string} [o.prefix]    the secret seed prefix of paired layouts (when continuing)
   */
  constructor(config, { dir = null, id = null, done = [], prefix = null, created = null, transcripts = false } = {}) {
    super();
    /** Every message to and from the engines, per game, when asked for (tests). */
    this.transcripts = transcripts ? {} : null;
    this.config = normalizeConfig(config);
    if (this.config.engines.length !== 2) throw new ArenaError('a match needs two engines');
    this.specs = Object.fromEntries(this.config.engines.map((e) => [e.key, e.spec]));
    this.dir = dir;
    this.id = id ?? newMatchId();
    this.created = created ?? new Date().toISOString();
    this.prefix = prefix ?? (this.config.seed || `arena-${randomBytes(8).toString('hex')}`);
    this.results = done.slice().sort((a, b) => a.index - b.index);
    const played = new Set(this.results.map((r) => r.index));
    this.queue = [];
    for (let i = 0; i < this.config.games; i++) if (!played.has(i)) this.queue.push(i);
    this.running = new Map();
    this.state = this.queue.length ? 'ready' : 'finished';
    this.verdict = null;
    this.error = null;
    this.startedAt = null;
    this.elapsedBefore = 0;
    if (dir) mkdirSync(dir, { recursive: true });
  }

  /** Everything the page shows, the layouts of games in progress excepted. */
  snapshot() {
    const c = this.config;
    return {
      id: this.id,
      created: this.created,
      state: this.state,
      verdict: this.verdict,
      error: this.error,
      config: { ...c, engines: c.engines.map(({ spec, ...e }) => e) },
      results: this.results,
      running: [...this.running.values()].map((g) => g.publicState()),
      elapsedMs: this.elapsedBefore + (this.startedAt ? Date.now() - this.startedAt : 0),
    };
  }

  async start() {
    if (this.state !== 'ready' && this.state !== 'paused') return;
    this.state = 'running';
    this.startedAt = Date.now();
    this._changed();
    const slots = Math.min(this.config.concurrency, this.queue.length);
    await Promise.all(Array.from({ length: slots }, () => this._worker()));
    this.elapsedBefore += Date.now() - this.startedAt;
    this.startedAt = null;
    if (this.verdict) {
      // The test has decided: games still in progress then do not count.
      this.queue.length = 0;
      this.state = 'finished';
    } else if (this.state === 'stopping') this.state = 'stopped';
    else if (this.state === 'pausing') this.state = 'paused';
    else if (!this.queue.length) this.state = 'finished';
    else this.state = this.error ? 'stopped' : 'paused';
    this._save();
    this._changed();
  }

  pause() {
    if (this.state !== 'running') return;
    this.state = 'pausing';
    this._changed();
  }

  resume() {
    if (this.state === 'pausing') {
      this.state = 'running';
      this._changed();
    } else if (this.state === 'paused' || this.state === 'stopped') {
      this.state = 'paused';
      this.start();
    }
  }

  /** Stop now: games in progress are abandoned and played again if the match is continued. */
  stop() {
    if (!['running', 'pausing', 'paused', 'ready'].includes(this.state)) return;
    if (this.state === 'paused' || this.state === 'ready') {
      this.state = 'stopped';
      this._save();
      this._changed();
      return;
    }
    this.state = 'stopping';
    this._changed();
    for (const g of this.running.values()) g.abort();
  }

  kill() {
    this.stop();
    for (const g of this.running.values()) for (const p of g.procs) p.kill();
  }

  _changed() {
    this.emit('state', this.snapshot());
  }

  async _worker() {
    while (this.queue.length && this.state === 'running') {
      const index = this.queue.shift();
      const game = new GameRunner(this, index);
      this.running.set(index, game);
      let out;
      try {
        out = await game.run();
      } catch (err) {
        this.running.delete(index);
        this.queue.unshift(index);
        for (const p of game.procs) p.kill();
        if (err instanceof ArenaError) {
          // An engine that will not start or cannot play this match: stop it all.
          this.error = err.message;
          this.stop();
          continue;
        }
        this.error = `game ${index + 1}: ${err.message}`;
        this.stop();
        continue;
      }
      this.running.delete(index);
      if (out.aborted) {
        this.queue.unshift(index);
        continue;
      }
      this.results.push(out.result);
      this.results.sort((a, b) => a.index - b.index);
      if (this.dir && out.record) appendFileSync(join(this.dir, 'games.jgrl'), JSON.stringify(out.record) + '\n');
      this._judge();
      this._save();
      this.emit('game-end', out.result);
      this._changed();
    }
  }

  /** The sequential test, if the match has one: stop once it has decided. */
  _judge() {
    const t = this.config.sprt;
    if (!t || this.verdict) return;
    const s = this.config.openings === 'paired' ? pairSummary(this.results) : scoreSummary(this.results.map((r) => r.scoreA));
    const test = sprt(s, t);
    if (test?.decision) {
      this.verdict = test.decision;
      this.queue.length = 0;
      if (this.state === 'running' || this.state === 'pausing') {
        this.state = 'stopping';
        for (const g of this.running.values()) g.abort();
      }
    }
  }

  _save() {
    if (!this.dir) return;
    writeJSONFile(join(this.dir, 'match.json'), {
      format: 'jieqi-arena-match',
      version: 1,
      id: this.id,
      created: this.created,
      // A match that was running when the server stopped can only be continued.
      state: isBusy(this.state) ? 'stopped' : this.state,
      verdict: this.verdict,
      error: this.error,
      prefix: this.prefix,
      config: { ...this.config, engines: this.config.engines.map(({ spec, ...e }) => e) },
      results: this.results,
      elapsedMs: this.elapsedBefore + (this.startedAt ? Date.now() - this.startedAt : 0),
    }, { indent: 0 });
  }
}

const winFor = (side) => (side === RED ? 'red-win' : 'black-win');

/** Keep only the parts of an engine's score that the JGR schema allows (spec 7, section 6). */
function cleanScore(s) {
  if (!s || typeof s.ev !== 'number' || !(s.ev >= 0 && s.ev <= 1)) return null;
  const out = { ev: s.ev };
  if (Array.isArray(s.wdl) && s.wdl.length === 3 && s.wdl.every((x) => typeof x === 'number' && x >= 0 && x <= 1)) out.wdl = s.wdl;
  if (Number.isInteger(s.kill) && s.kill !== 0) out.kill = s.kill;
  return out;
}

const cleanLine = (line) => (Array.isArray(line) ? line.filter((m) => typeof m === 'string' && MOVE_CODE.test(m)).slice(0, 16) : null);

class GameRunner {
  constructor(match, index) {
    this.match = match;
    this.config = match.config;
    this.index = index;
    this.aborted = false;
    this.procs = [];
    const paired = this.config.openings === 'paired';
    this.pair = paired ? Math.floor(index / 2) : index;
    // Colors alternate, so with paired openings each layout is played once each way round.
    this.redKey = index % 2 === 0 ? 'A' : 'B';
    this.blackKey = this.redKey === 'A' ? 'B' : 'A';
    this.names = Object.fromEntries(this.config.engines.map((e) => [e.key, e.name]));
    this.moves = [];
    this.clock = null;
    this.clocks = null; // after each move, from the start: [red_ms, black_ms]
    this.thinking = null; // when the search under way began
    this.transcript = match.transcripts ? (match.transcripts[index] = []) : null;
  }

  abort() {
    this.aborted = true;
    for (const p of this.procs) if (!p.exited) p.send({ type: 'stop' });
  }

  /** What a spectator may see while the game goes on: no layout (rule 2.4). */
  publicState() {
    return {
      index: this.index,
      red: this.redKey,
      black: this.blackKey,
      commitment: this.shuffle?.commitment ?? null,
      rules: this.config.rules,
      moves: this.moves.map((m) => m.pub),
      evals: this.moves.map((m) => m.ev),
      clocks: this.clocks,
      thinkingMs: this.thinking === null ? 0 : Math.round(performance.now() - this.thinking),
    };
  }

  drawShuffle(start) {
    let seed;
    let layout;
    if (this.config.openings === 'random') layout = randomLayout(start);
    else {
      seed = `${this.match.prefix}-${String(this.pair + 1).padStart(5, '0')}`;
      layout = seededLayout(start, seed);
    }
    const salt = makeSalt();
    return { layout, salt, commitment: commitment(start.boardField(), layout, salt), ...(seed ? { seed } : {}) };
  }

  async engine(key, side) {
    const cfg = this.config.engines.find((e) => e.key === key);
    const proc = new EngineProcess(this.match.specs[key], { label: sideName(side), transcript: this.transcript });
    this.procs.push(proc);
    proc.send({ type: 'hello', protocol: 'jep', host: HOST });
    let hello;
    try {
      hello = await proc.expect((m) => m.type === 'hello', 20000);
    } catch (err) {
      throw new ArenaError(`${cfg.name} did not start: ${err.message}${proc.stderr ? ` (${proc.stderr.trim().split('\n').pop()})` : ''}`);
    }
    if (hello.protocol !== 'jep') throw new ArenaError(`${cfg.name} speaks "${hello.protocol}", not jep`);
    if (!hello.rules?.includes(this.config.rules)) throw new ArenaError(`${cfg.name} does not play ${this.config.rules}`);
    if (!hello.views?.includes(sideName(side))) throw new ArenaError(`${cfg.name} cannot play from the ${sideName(side)} view`);
    const known = new Set((hello.options ?? []).map((o) => o.name));
    for (const [name, value] of Object.entries(cfg.options ?? {})) {
      if (known.has(name) && value !== '' && value !== null && value !== undefined) proc.send({ type: 'option', name, value });
    }
    proc.send({ type: 'ping', id: 'options' });
    await proc.expect((m) => m.type === 'pong' && m.id === 'options', 20000);
    const bad = proc.drain((m) => m.type === 'error');
    if (bad.length) throw new ArenaError(`${cfg.name} refused an option: ${bad.map((b) => b.message).join('; ')}`);
    return proc;
  }

  async run() {
    const c = this.config;
    const start = Position.parse(START_JPS);
    this.shuffle = this.drawShuffle(start);
    const game = new Game(Position.parse(START_JPS).setLayout(this.shuffle.layout), { rules: c.rules });
    this.game = game;
    const began = Date.now();
    const keyOf = { [RED]: this.redKey, [BLACK]: this.blackKey };
    const engines = { [RED]: await this.engine(this.redKey, RED), [BLACK]: await this.engine(this.blackKey, BLACK) };
    for (const side of [RED, BLACK]) {
      engines[side].send({ type: 'newgame', rules: c.rules, side: sideName(side) });
      engines[side].send({ type: 'position', view: sideName(side), start: START_JPS, moves: [] });
    }
    this.match.emit('game-start', this.publicState());

    const lim = { A: c.limits, B: c.limits.B ?? c.limits };
    const kind = c.limits.kind;
    const mine = { [RED]: lim[this.redKey], [BLACK]: lim[this.blackKey] };
    this.clock = kind === 'clock' ? { [RED]: mine[RED].baseMs, [BLACK]: mine[BLACK].baseMs } : null;
    this.clocks = this.clock ? [[this.clock[RED], this.clock[BLACK]]] : null;
    const annotations = [{ after: 0, visibility: 'public', comment: `Sealed shuffle ${this.shuffle.commitment}` }];
    const errors = [];
    const end = (outcome, reason, extra = {}) => {
      if (!game.result) game.end(outcome, reason, extra);
    };

    while (!game.result && !this.aborted) {
      if (game.history.length >= c.maxMoves) {
        end('draw', 'adjudication', { by: ADJUDICATOR, note: `move cap of ${c.maxMoves} reached` });
        break;
      }
      const side = game.turn;
      const e = engines[side];
      const name = this.names[keyOf[side]];
      if (e.exited) {
        end(winFor(-side), 'forfeit', { by: ADJUDICATOR, note: `${name} is not running (exit ${e.exitCode})` });
        break;
      }
      const ply = game.history.length + 1;
      const id = `g${this.index + 1}.${ply}`;
      const go = { type: 'go', id };
      const my = mine[side];
      let softMs = c.idleTimeoutMs;
      if (kind === 'nodes') go.limits = { nodes: my.nodes };
      else if (kind === 'depth') go.limits = { depth: my.depth };
      else if (kind === 'time') {
        go.limits = { time_ms: my.timeMs };
        softMs = my.timeMs;
      } else {
        go.clock = {
          red_ms: this.clock[RED], black_ms: this.clock[BLACK],
          red_inc_ms: mine[RED].incMs, black_inc_ms: mine[BLACK].incMs,
        };
        softMs = this.clock[side];
      }
      e.drain(() => true);
      const t0 = performance.now();
      this.thinking = t0;
      e.send(go);
      let reply;
      try {
        reply = await answer(e, id, softMs, c.graceMs);
      } catch (err) {
        if (this.aborted) break;
        const timed = kind === 'time' || kind === 'clock';
        end(winFor(-side), err.timeout && timed ? 'time' : 'forfeit', { by: ADJUDICATOR, note: `${name}: ${err.timeout ? 'no move in time' : err.message}` });
        break;
      }
      const spent = Math.round(performance.now() - t0);
      this.thinking = null;
      if (this.aborted) break;
      const infos = e.drain((m) => m.type === 'info' && m.id === id);
      for (const er of e.drain((m) => m.type === 'error')) errors.push(`${name}: ${er.code} ${er.message}`);
      if (this.clock) {
        this.clock[side] -= spent;
        if (this.clock[side] < 0) {
          end(winFor(-side), 'time', { note: `${name} ran out of time` });
          break;
        }
        this.clock[side] += my.incMs;
      } else if (kind === 'time' && reply.late) {
        end(winFor(-side), 'time', { note: `${name} answered after ${spent} ms (limit ${my.timeMs} ms)` });
        break;
      }
      if (reply.type === 'resign') {
        end(winFor(-side), 'resignation');
        break;
      }
      if (typeof reply.move !== 'string' || !DECISION.test(reply.move)) {
        end(winFor(-side), 'forfeit', { by: ADJUDICATOR, note: `${name} sent "${reply.move}", which is not a move` });
        break;
      }
      let entry;
      try {
        entry = game.play(reply.move);
      } catch (err) {
        end(winFor(-side), 'forfeit', { by: ADJUDICATOR, note: `${name} played ${reply.move}: ${err.message}` });
        break;
      }
      // Each engine hears every move in its own view, its own moves included; Red always first (rule 7.5).
      engines[RED].send({ type: 'play', move: viewCode(entry, 'red', game.rules) });
      engines[BLACK].send({ type: 'play', move: viewCode(entry, 'black', game.rules) });

      const scored = [...infos].reverse().find((i) => cleanScore(i.score));
      const score = cleanScore(reply.score) ?? cleanScore(scored?.score);
      const last = (k) => [...infos].reverse().find((i) => Number.isFinite(i[k]))?.[k] ?? null;
      const line = cleanLine([...infos].reverse().find((i) => cleanLine(i.line)?.length)?.line);
      const move = {
        ply,
        side: sideName(side),
        engine: keyOf[side],
        pub: viewCode(entry, 'public', game.rules),
        ev: score ? Math.round((side === RED ? score.ev : 1 - score.ev) * 10000) / 10000 : null,
        kill: score?.kill ?? null,
        depth: last('depth'),
        nodes: last('nodes'),
        timeMs: spent,
      };
      this.moves.push(move);
      const note = { after: game.history.length, visibility: sideName(side), time_ms: spent };
      if (score) note.score = score;
      if (Number.isInteger(move.depth)) note.depth = move.depth;
      if (line?.length) note.line = line;
      if (this.clock) {
        note.clock = { red_ms: this.clock[RED], black_ms: this.clock[BLACK] };
        this.clocks.push([this.clock[RED], this.clock[BLACK]]);
      }
      annotations.push(note);
      this.match.emit('move', { index: this.index, move });

      if (!game.result && reply.offer_draw === true) {
        const other = engines[-side];
        other.send({ type: 'offer', kind: 'draw' });
        const said = await other.expect((m) => m.type === 'reply' && m.kind === 'draw', 3000).catch(() => null);
        if (said?.accept === true) end('draw', 'agreement', { note: `${name} offered a draw, ${this.names[keyOf[-side]]} accepted` });
      }
    }

    if (this.aborted && !game.result) {
      await Promise.all(this.procs.map((p) => p.quit(500)));
      return { aborted: true };
    }
    for (const side of [RED, BLACK]) engines[side].send({ type: 'result', outcome: game.result.outcome, reason: game.result.reason });
    await Promise.all(this.procs.map((p) => p.quit(1500)));

    const kindTag = { nodes: ['node_limit', 'nodes'], depth: ['depth_limit', 'depth'], time: ['move_time_ms', 'timeMs'] }[kind];
    const tags = {
      event: 'Arena match',
      site: 'local',
      date: new Date(began).toISOString().slice(0, 10),
      round: String(this.index + 1),
      red: this.names[this.redKey],
      black: this.names[this.blackKey],
      time_control: kind === 'clock' ? `${mine[RED].baseMs / 1000}+${mine[RED].incMs / 1000}` : 'none',
    };
    if (kindTag) {
      const r = mine[RED][kindTag[1]];
      const b = mine[BLACK][kindTag[1]];
      tags[kindTag[0]] = r === b ? String(r) : `red ${r}, black ${b}`;
    }
    const record = createRecord(game, { view: 'arbiter', tags, shuffle: this.shuffle, annotations });
    // Open the shuffle and check the game, as anyone holding the records could (spec 6, section 5).
    const check = validateRecord(record);
    if (!check.ok) errors.push(...check.errors.map((x) => `record: ${x}`));
    const opened = verifyOpenedShuffle(redactRecord(record, 'public'), this.shuffle.layout, this.shuffle.salt);
    if (!opened.ok) errors.push(...opened.problems.map((x) => `shuffle: ${x}`));
    const verified = check.ok && opened.ok && verifyCommitment(this.shuffle.commitment, start.boardField(), this.shuffle.layout, this.shuffle.salt);

    const r = game.result;
    const winner = r.outcome === 'draw' ? null : r.outcome === 'red-win' ? this.redKey : this.blackKey;
    return {
      record,
      result: {
        index: this.index,
        pair: this.pair,
        red: this.redKey,
        black: this.blackKey,
        outcome: r.outcome,
        reason: r.reason,
        note: r.note ?? null,
        winner,
        scoreA: winner === null ? 0.5 : winner === 'A' ? 1 : 0,
        plies: game.history.length,
        ms: Date.now() - began,
        verified,
        errors,
        search: searchTotals(this.moves),
      },
    };
  }
}

/** Per engine: moves, and the sums of depth, nodes and time, for the averages the page shows. */
function searchTotals(moves) {
  const out = {};
  for (const m of moves) {
    const t = (out[m.engine] ??= { moves: 0, depth: 0, depthN: 0, nodes: 0, nodesN: 0, ms: 0 });
    t.moves++;
    t.ms += m.timeMs;
    if (Number.isFinite(m.depth)) {
      t.depth += m.depth;
      t.depthN++;
    }
    if (Number.isFinite(m.nodes)) {
      t.nodes += m.nodes;
      t.nodesN++;
    }
  }
  return out;
}

/** The move or resignation for search `id`. After the soft limit and the grace, stop it and wait a little more. */
async function answer(e, id, softMs, graceMs) {
  const is = (m) => (m.type === 'move' || m.type === 'resign') && m.id === id;
  try {
    return await e.expect(is, softMs + graceMs);
  } catch (err) {
    if (!err.timeout) throw err;
    e.send({ type: 'stop' });
    const m = await e.expect(is, Math.max(graceMs, 250));
    return { ...m, late: true };
  }
}
