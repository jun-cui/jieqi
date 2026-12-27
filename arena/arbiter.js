// The arbiter of a game (rule 2.4): it draws a layout and seals it (spec 6), tells each engine only
// what its own view shows (spec 7, section 4), applies the rules and the limits, and opens and
// checks the shuffle when the game is over.

import {
  RED, BLACK, START_JPS, Game, Position, createRecord, redactRecord, sealShuffle, sideName, validateRecord, verifyOpenedShuffle,
  viewCode, winFor,
} from 'jieqi-standard';
import { EngineProcess } from '../shared/server/engine-process.js';
import { cleanLine, cleanScore, redScore } from '../shared/web/score.js';

const ARBITER = 'Jieqi Arena';
/** How long an engine may take to start, to answer once it was told to stop, and to answer a draw offer. */
const START_MS = 20000;
const STOP_MS = 250;
const DRAW_MS = 3000;
/** How long it may take to quit, after a game and after one that was called off, before it is ended. */
const QUIT_MS = 1500;
const CALLED_OFF_MS = 500;
/** How much of an engine's line the record keeps. */
const LINE_MOVES = 16;

const SIDES = [RED, BLACK];

/** What an engine answers with is a decision (spec 4, section 2): from where to where, and nothing of the outcome. */
const DECISION = /^[a-i][0-9][a-i][0-9]$/;

/** The tag of the record that tells a limit of each kind, and what it says. */
const LIMIT_TAGS = {
  nodes: ['node_limit', ({ nodes }) => nodes],
  depth: ['depth_limit', ({ depth }) => depth],
  time: ['move_time_ms', ({ timeMs }) => timeMs],
  clock: ['time_control', ({ baseMs, incMs }) => `${baseMs / 1000}+${incMs / 1000}`],
};

/** Why the side to move loses where the board does not say so: a reason (spec 5, section 7), and what happened. */
class Loss extends Error {
  constructor(reason, what = '') {
    super(what);
    this.reason = reason;
  }
}

/** One game of a match, from drawing its layout to its record. */
export class ArbitratedGame {
  /**
   * @param {object} config            the settings of the match (web/config.js)
   * @param {number} index             which game of the match it is, from 0
   * @param {object} o
   * @param {{A, B}} o.specs           how to start each engine: { command, args, cwd, env }
   * @param {string} o.seedPrefix      what the seeds of paired layouts begin with
   * @param {string[]} [o.transcript]  gets every message to and from the engines
   * @param {() => void} [o.onChange]  told when there is more for spectators to see (`shown`)
   */
  constructor(config, index, { specs, seedPrefix, transcript = null, onChange = () => {} }) {
    const paired = config.openings === 'paired';
    this.config = config;
    this.index = index;
    this.pair = paired ? Math.floor(index / 2) : index;
    this.transcript = transcript;
    this.onChange = onChange;
    this.calledOff = false;

    // The colors change from game to game, so that each engine plays both sides of a paired layout.
    const [red, black] = index % 2 === 0 ? config.engines : config.engines.toReversed();
    const player = ({ key, name, options }) => ({
      key, name, options, spec: specs[key], limit: (key === 'B' && config.limits.B) || config.limits, proc: null,
    });
    this.players = { [RED]: player(red), [BLACK]: player(black) };

    const start = Position.start();
    this.shuffle = sealShuffle(start, { seed: paired ? `${seedPrefix}-${String(this.pair + 1).padStart(5, '0')}` : undefined });
    this.game = new Game(start.setLayout(this.shuffle.layout), { rules: config.rules });

    /** When the search under way began, or null. */
    this.since = null;
    /** What each side has left on the game clock, and what both had after every move, from the start; null without a clock. */
    const full = (side) => this.players[side].limit.baseMs;
    this.clock = config.limits.kind === 'clock' ? { [RED]: full(RED), [BLACK]: full(BLACK) } : null;
    this.clocks = this.clock && [[this.clock[RED], this.clock[BLACK]]];
    /** The moves as spectators are told them, and for each Red's expected score by the engine that made it, or null. */
    this.moves = [];
    this.evals = [];
    this.annotations = [{ after: 0, visibility: 'public', comment: `Sealed shuffle ${this.shuffle.commitment}` }];
    /** For each engine its moves, and the sums of the depths, nodes and times it told, for the averages the page shows. */
    this.search = Object.fromEntries(['A', 'B'].map((key) => [key, { moves: 0, depth: 0, depthN: 0, nodes: 0, nodesN: 0, ms: 0 }]));
  }

  /** What spectators may see while the game goes on: no layout (rule 2.4). */
  get shown() {
    return {
      index: this.index,
      red: this.players[RED].key,
      black: this.players[BLACK].key,
      moves: this.moves,
      evals: this.evals,
      clocks: this.clocks,
      thinkingMs: this.since === null ? 0 : Math.round(performance.now() - this.since),
    };
  }

  /**
   * Plays the game. Resolves with its { result, record }, or with null if it was called off. An
   * engine that does not start or cannot play this game has not lost it: that is an error.
   */
  async play() {
    const began = new Date();
    try {
      await Promise.all(SIDES.map((side) => this._start(side)));
      this.onChange();
      while (!this.game.result && !this.calledOff) await this._move();
      if (!this.game.result) return null;
      const { outcome, reason } = this.game.result;
      this._tell(() => ({ type: 'result', outcome, reason }));
      return this._report(began, Date.now() - began);
    } catch (err) {
      if (this.calledOff) return null; // an engine that was ended while it started
      throw err;
    } finally {
      await this._quit(this.calledOff ? CALLED_OFF_MS : QUIT_MS);
    }
  }

  /** Ends the game without a result. */
  callOff() {
    this.calledOff = true;
    this._quit(CALLED_OFF_MS);
  }

  /** Ends the engines at once. */
  kill() {
    this.calledOff = true;
    for (const { proc } of Object.values(this.players)) proc?.kill();
  }

  _quit(graceMs) {
    return Promise.all(Object.values(this.players).map(({ proc }) => proc?.quit(graceMs)));
  }

  /** Sends each engine what is meant for its view, Red always first: the order of messages must tell nothing (rule 7.5). */
  _tell(messageFor) {
    for (const side of SIDES) this.players[side].proc.send(messageFor(sideName(side)));
  }

  /** Starts the engine of `side`, sets its options, and shows it the starting position. */
  async _start(side) {
    const { rules } = this.config;
    const view = sideName(side);
    const player = this.players[side];
    const { name, options, spec } = player;
    const proc = new EngineProcess(spec, { label: name, transcript: this.transcript });
    player.proc = proc;
    const hello = await proc.hello({ name: ARBITER }, START_MS);
    if (!hello.rules?.includes(rules)) throw new Error(`${name} does not play ${rules}`);
    if (!hello.views?.includes(view)) throw new Error(`${name} cannot play from the ${view} view`);

    for (const { name: option } of hello.options ?? []) {
      const value = options[option];
      if (value !== undefined && value !== null && value !== '') proc.send({ type: 'option', name: option, value });
    }
    proc.send({ type: 'ping', id: 'options' });
    await proc.expect((m) => m.type === 'pong' && m.id === 'options', START_MS);
    const refusals = proc.drain((m) => m.type === 'error');
    if (refusals.length) throw new Error(`${name} refused an option: ${refusals.map((m) => m.message).join('; ')}`);
    proc.send({ type: 'newgame', rules, side: view });
    proc.send({ type: 'position', view, start: START_JPS, moves: [] });
  }

  // ---------------------------------------------------------------- The moves

  /** The engine on the move makes its move, or the game ends. */
  async _move() {
    const { game, config } = this;
    if (game.history.length >= config.maxMoves) {
      this._end('draw', 'adjudication', `move cap of ${config.maxMoves} reached`);
      return;
    }
    const side = game.turn;
    try {
      const { reply, ms } = await this._ask(side);
      const entry = this._play(side, reply);
      // Each engine hears every move in its own view, its own moves too.
      this._tell((view) => ({ type: 'play', move: viewCode(entry, view, game.rules) }));
      this._note(side, entry, reply, ms);
      if (!game.result && reply.offer_draw === true) await this._offerDraw(side);
    } catch (err) {
      if (this.calledOff) return;
      if (!(err instanceof Loss)) throw err;
      this._end(winFor(-side), err.reason, err.message);
    }
  }

  /**
   * The limit of the side to move: the part of `go` that states it, how many ms its engine may take
   * before it is told to stop, and whether that is the time it has, so that a late answer loses.
   */
  _limit(side) {
    const { clock, config, players } = this;
    const { kind, nodes, depth, timeMs } = players[side].limit;
    if (kind === 'nodes') return { go: { limits: { nodes } }, limitMs: config.idleTimeoutMs, timed: false };
    if (kind === 'depth') return { go: { limits: { depth } }, limitMs: config.idleTimeoutMs, timed: false };
    if (kind === 'time') return { go: { limits: { time_ms: timeMs } }, limitMs: timeMs, timed: true };
    const left = {
      red_ms: clock[RED],
      black_ms: clock[BLACK],
      red_inc_ms: players[RED].limit.incMs,
      black_inc_ms: players[BLACK].limit.incMs,
    };
    return { go: { clock: left }, limitMs: clock[side], timed: true };
  }

  /**
   * Asks the engine of `side` for its move. Resolves with its `reply`, a move or a resignation, and
   * the `ms` it took. With its limit and the grace over it is told to stop, and has a moment more.
   */
  async _ask(side) {
    const { clock, config: { graceMs } } = this;
    const { name, proc, limit } = this.players[side];
    const { go, limitMs, timed } = this._limit(side);
    const id = `g${this.index + 1}.${this.game.history.length + 1}`;
    const isReply = (m) => (m.type === 'move' || m.type === 'resign') && m.id === id;
    proc.drain((m) => m.type !== 'error'); // what it still said after its last move
    let late = false;
    let reply;
    this.since = performance.now();
    proc.send({ type: 'go', id, ...go });
    try {
      reply = await proc.expect(isReply, limitMs + graceMs).catch((err) => {
        if (!err.timeout) throw err;
        late = true;
        proc.send({ type: 'stop' });
        return proc.expect(isReply, Math.max(graceMs, STOP_MS));
      });
    } catch (err) {
      if (!err.timeout) throw new Loss('forfeit', err.message);
      throw new Loss(timed ? 'time' : 'forfeit', `${name} did not answer`);
    }
    const ms = Math.round(performance.now() - this.since);
    this.since = null;
    if (clock) {
      clock[side] -= ms;
      if (clock[side] < 0) throw new Loss('time', `${name} ran out of time`);
      clock[side] += limit.incMs;
    } else if (timed && late) throw new Loss('time', `${name} answered after ${ms} ms (limit ${limitMs} ms)`);
    return { reply, ms };
  }

  /** Plays what the engine of `side` answered, and gives the move's entry in the game. */
  _play(side, { type, move }) {
    const { name } = this.players[side];
    if (type === 'resign') throw new Loss('resignation');
    if (!DECISION.test(move)) throw new Loss('forfeit', `${name} sent "${move}", which is not a move`);
    try {
      return this.game.play(move);
    } catch (err) {
      throw new Loss('forfeit', `${name} played ${move}: ${err.message}`);
    }
  }

  /** Keeps the move that was just played, for spectators, and what its engine said of it, for the record. */
  _note(side, entry, reply, ms) {
    const { clock, game } = this;
    const { key, proc } = this.players[side];
    const infos = proc.drain((m) => m.type === 'info' && m.id === reply.id);
    const last = (field) => infos.findLast((info) => Number.isFinite(info[field]))?.[field];
    const [depth, nodes] = [last('depth'), last('nodes')];
    const score = cleanScore(reply.score) ?? cleanScore(infos.findLast((info) => cleanScore(info.score))?.score);
    const line = cleanLine(infos.findLast((info) => cleanLine(info.line).length)?.line).slice(0, LINE_MOVES);

    this.moves.push(viewCode(entry, 'public', game.rules));
    this.evals.push(score && Number(redScore(score, side).ev.toFixed(4)));
    this.clocks?.push([clock[RED], clock[BLACK]]);
    this.annotations.push({
      after: game.history.length,
      visibility: sideName(side),
      time_ms: ms,
      ...(score && { score }),
      ...(Number.isInteger(depth) && { depth }),
      ...(line.length && { line }),
      ...(clock && { clock: { red_ms: clock[RED], black_ms: clock[BLACK] } }),
    });

    const sums = this.search[key];
    sums.moves++;
    sums.ms += ms;
    for (const [field, value] of Object.entries({ depth, nodes })) {
      if (value === undefined) continue;
      sums[field] += value;
      sums[`${field}N`]++;
    }
    this.onChange();
  }

  /** Passes on the draw offer that came with a move of `side`. */
  async _offerDraw(side) {
    const { [side]: offering, [-side]: other } = this.players;
    other.proc.send({ type: 'offer', kind: 'draw' });
    const answer = await other.proc.expect((m) => m.type === 'reply' && m.kind === 'draw', DRAW_MS).catch(() => null);
    if (answer?.accept === true) this._end('draw', 'agreement', `${offering.name} offered a draw, ${other.name} accepted`);
  }

  // ---------------------------------------------------------------- The end

  /** Ends the game by what the board does not show. The record says who decided where the arbiter did (spec 5, section 7). */
  _end(outcome, reason, note) {
    const decided = reason === 'forfeit' || reason === 'adjudication';
    this.game.end(outcome, reason, { ...(decided && { by: ARBITER }), ...(note && { note }) });
  }

  /** The result and the record of the game, with its shuffle opened and checked. */
  _report(began, ms) {
    const { game, players, shuffle } = this;
    const { outcome, reason, note = null } = game.result;
    const record = createRecord(game, { view: 'arbiter', tags: this._tags(began), shuffle, annotations: this.annotations });
    // What anyone can check who holds a record of the game, once the shuffle is opened (spec 6, section 5).
    const check = validateRecord(record);
    const opened = verifyOpenedShuffle(redactRecord(record, 'public'), shuffle.layout, shuffle.salt);
    const said = SIDES.flatMap((side) => {
      const { name, proc } = players[side];
      return proc.drain((m) => m.type === 'error').map((m) => `${name}: ${m.code} ${m.message}`);
    });
    const winner = outcome === 'draw' ? null : players[outcome === 'red-win' ? RED : BLACK].key;
    return {
      record,
      result: {
        index: this.index,
        pair: this.pair,
        red: players[RED].key,
        black: players[BLACK].key,
        outcome,
        reason,
        note,
        winner,
        scoreA: winner === null ? 0.5 : Number(winner === 'A'),
        plies: game.history.length,
        ms,
        verified: check.ok && opened.ok,
        errors: [...said, ...check.errors.map((e) => `record: ${e}`), ...opened.problems.map((e) => `shuffle: ${e}`)],
        search: this.search,
      },
    };
  }

  _tags(began) {
    const { kind } = this.config.limits;
    const [tag, write] = LIMIT_TAGS[kind];
    const [red, black] = SIDES.map((side) => String(write(this.players[side].limit)));
    return {
      event: 'Arena match',
      site: 'local',
      date: began.toISOString().slice(0, 10),
      round: String(this.index + 1),
      red: this.players[RED].name,
      black: this.players[BLACK].name,
      ...(kind !== 'clock' && { time_control: 'none' }),
      ...(red === black ? { [tag]: red } : { [`red_${tag}`]: red, [`black_${tag}`]: black }),
    };
  }
}
