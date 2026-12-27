// A match: its games, so many of them at a time, and its folder, which holds match.json (the
// settings and every result so far) and games.jgrl (the arbiter's record of each game). That is all
// it takes to go on with a match later, whatever ended it.

import { EventEmitter, once } from 'node:events';
import { randomBytes } from 'node:crypto';
import { appendFileSync } from 'node:fs';
import { join } from 'node:path';
import { writeJSONFile } from '../shared/server/files.js';
import { ArbitratedGame } from './arbiter.js';
import { normalizeConfig } from './web/config.js';
import { summarize } from './web/stats.js';

/** The states with games in progress. A match comes to rest from them as 'paused', 'stopped' or 'finished'. */
const BUSY = ['running', 'pausing', 'stopping'];

/** A new match's name: when it was made, as 2026-12-05-09-30-00. */
export const newMatchId = () => new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-');

/**
 * Emits 'change' when the match's `status` is another, 'result' with the result of every game, and
 * 'live' when there is something new to see of the games in progress.
 */
export class Match extends EventEmitter {
  /**
   * A new match or, with what its match.json holds, one to go on with.
   * @param {object} config        its settings (web/config.js)
   * @param {object} o
   * @param {{A, B}} o.specs       how to start each engine: { command, args, cwd, env }
   * @param {string} [o.dir]       its folder; nothing is kept without one
   * @param {string} [o.id]
   * @param {string} [o.created]
   * @param {string} [o.prefix]    what the seeds of its layouts begin with; nobody may know it while the match goes on
   * @param {object[]} [o.results]  of the games already played
   * @param {string} [o.verdict]   of the sequential test, once it has decided: 'H0' or 'H1'
   * @param {number} [o.elapsedMs]  how long it has been played
   * @param {object} [o.transcripts]  gets every message to and from the engines, by game
   */
  constructor(config, {
    specs, dir = null, id = newMatchId(), created = new Date().toISOString(), prefix, results = [], verdict = null, elapsedMs = 0,
    transcripts = null,
  }) {
    super();
    this.config = normalizeConfig(config);
    this.specs = specs;
    this.dir = dir;
    this.id = id;
    this.created = created;
    this.prefix = prefix || this.config.seed || `arena-${randomBytes(8).toString('hex')}`;
    this.results = [...results];
    this.verdict = verdict;
    this.error = null;
    this.transcripts = transcripts;
    this.restedMs = elapsedMs;
    this.since = null;
    const played = new Set(results.map(({ index }) => index));
    /** The games still to play, and those in progress, by their index. */
    this.queue = Array.from({ length: this.config.games }, (_, index) => index).filter((index) => !played.has(index));
    this.running = new Map();
    this.state = this.over ? 'finished' : 'stopped';
  }

  get busy() {
    return BUSY.includes(this.state);
  }

  /** Whether nothing is left to play: every game has been, or the sequential test has decided. */
  get over() {
    return this.verdict !== null || (!this.queue.length && !this.running.size);
  }

  /** How long the match has been played, its rests left out. */
  get elapsedMs() {
    return this.restedMs + (this.since === null ? 0 : Date.now() - this.since);
  }

  get status() {
    const { state, busy, verdict, error, elapsedMs } = this;
    return { state, busy, verdict, error, elapsedMs };
  }

  /** The games in progress, as spectators may see them. */
  get live() {
    return [...this.running.values()].map((game) => game.shown);
  }

  /** All that the page shows. */
  snapshot() {
    const { id, created, config, results, live } = this;
    return { id, created, config, results, live, ...this.status };
  }

  // ---------------------------------------------------------------- Playing

  /** Plays the match, or goes on with it. Resolves when it comes to rest. */
  async start() {
    if (this.state === 'finished' || this.state === 'stopping') return;
    const rest = once(this, 'rest');
    this.error = null;
    this.since ??= Date.now();
    this._enter('running');
    this._next();
    await rest;
  }

  /** Starts no more games. Those in progress are played to their end. */
  pause() {
    if (this.state === 'running') this._enter('pausing');
  }

  /** Stops now: the games in progress are called off, and played again if the match goes on. */
  stop() {
    if (this.state !== 'running' && this.state !== 'pausing') return;
    this._enter('stopping');
    for (const game of this.running.values()) game.callOff();
  }

  /** Ends the engines at once, for a server that is about to exit. */
  kill() {
    for (const game of this.running.values()) game.kill();
  }

  _enter(state) {
    this.state = state;
    this._save();
    this.emit('change');
  }

  /** Something went wrong: the match stops, and says what it was. */
  _fail(message) {
    this.error ??= message;
    this.stop();
  }

  /** Starts games, up to as many as may be in progress. Without any the match comes to rest. */
  _next() {
    while (this.state === 'running' && this.queue.length && this.running.size < this.config.concurrency) this._play(this.queue.shift());
    if (this.running.size) return;
    this.restedMs = this.elapsedMs;
    this.since = null;
    this._enter(this.over ? 'finished' : this.state === 'pausing' ? 'paused' : 'stopped');
    this.emit('rest');
  }

  async _play(index) {
    const { config, specs, prefix, transcripts } = this;
    if (transcripts) transcripts[index] = [];
    const game = new ArbitratedGame(config, index, {
      specs, seedPrefix: prefix, transcript: transcripts?.[index], onChange: () => this.emit('live'),
    });
    this.running.set(index, game);
    let played = null;
    try {
      played = await game.play();
    } catch (err) {
      this._fail(`game ${index + 1}: ${err.message}`);
    }
    this.running.delete(index);
    // Once the sequential test has decided, what was still being played does not count.
    if (played && this.verdict === null) this._keep(played);
    else this.queue = [index, ...this.queue].sort((a, b) => a - b);
    this.emit('live');
    this._next();
  }

  /** Keeps a game that was played, and lets the sequential test judge. */
  _keep({ result, record }) {
    this.results.push(result);
    this.results.sort((a, b) => a.index - b.index);
    this.verdict = summarize(this.results, this.config).sprt?.decision ?? null;
    this._save(record);
    this.emit('result', result);
    if (this.verdict !== null) this.stop();
  }

  /** Writes match.json, after adding the `record` of a game to games.jgrl. A match that cannot be kept is not played on. */
  _save(record) {
    if (!this.dir) return;
    const { id, created, state, busy, verdict, error, prefix, config, results, elapsedMs } = this;
    try {
      writeJSONFile(join(this.dir, 'match.json'), {
        format: 'jieqi-arena-match',
        version: 1,
        id,
        created,
        state: busy ? 'stopped' : state, // should the server end before the match does
        verdict,
        error,
        prefix,
        config,
        results,
        elapsedMs,
      }, { indent: 0 });
      if (record) appendFileSync(join(this.dir, 'games.jgrl'), `${JSON.stringify(record)}\n`);
    } catch (err) {
      this._fail(`the match could not be saved: ${err.message}`);
    }
  }
}
