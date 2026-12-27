// A JEP host that is also the arbiter (spec 7, spec 1 rule 2.4).
//
// It seals the shuffle, drives two engines, sends each engine exactly its own
// view of every move, enforces the rules and the clock, and produces the
// arbiter's game record, from which every other view can be derived.

import {
  Position, Game, RED, BLACK, sealShuffle, createRecord, viewCode, sideName, winFor,
} from '../src/index.js';
import { EngineProcess } from './engine.js';

/** How long an engine may take over a move that has no limit of its own. */
const PATIENCE_MS = 600000;

/**
 * Play one game between two engine commands.
 * Options: seed (research shuffle), rules, depth (one for both, or { red, black }), moveTimeMs,
 * timeControl { baseMs, incMs }, maxMoves (adjudicated draw), tags, transcript array,
 * onMove(entry, game) callback, recordTimes.
 */
export async function runMatch({
  red, black, seed, salt, rules = 'jieqi', depth, moveTimeMs, timeControl, maxMoves = 1000,
  tags = {}, transcript = null, onMove = () => {}, recordTimes = true,
}) {
  // Reproducible demonstrations only. A real game needs a fresh secret salt (spec 6, section 4).
  if (salt !== undefined && seed === undefined) {
    throw new Error('a fixed salt is allowed only for seeded (research) games');
  }
  const start = Position.start();
  const shuffle = sealShuffle(start, { seed, salt });
  const game = new Game(Position.start().setLayout(shuffle.layout), { rules });
  const engines = {
    [RED]: new EngineProcess(red, { label: 'red', transcript }),
    [BLACK]: new EngineProcess(black, { label: 'black', transcript }),
  };
  const names = {};
  const annotations = [{ after: 0, visibility: 'public', comment: `Sealed shuffle ${shuffle.commitment}` }];
  try {
    for (const side of [RED, BLACK]) {
      const name = sideName(side);
      names[name] = await welcome(engines[side], name, {
        rules, start: start.toJPS(), depth: typeof depth === 'object' ? depth[name] : depth,
      });
    }
    const clock = timeControl && { [RED]: timeControl.baseMs, [BLACK]: timeControl.baseMs };
    while (!game.result) {
      if (game.history.length >= maxMoves) {
        game.end('draw', 'adjudication', { by: 'match host', note: `move cap of ${maxMoves} reached` });
        break;
      }
      const side = game.turn;
      const engine = engines[side];
      const { entry, reply, spent } = await playTurn(game, engine, { clock, timeControl, moveTimeMs });
      if (!entry) break;
      for (const s of [RED, BLACK]) engines[s].send({ type: 'play', move: viewCode(entry, sideName(s), game.rules) });
      const last = engine.drain('info').filter((m) => m.id === reply.id && m.score).pop();
      const score = reply.score ?? last?.score;
      annotations.push({
        after: game.history.length,
        visibility: sideName(side),
        ...(recordTimes && { time_ms: spent }),
        ...(score && { score }),
        ...(last?.depth && { depth: last.depth }),
        ...(last?.line && { line: last.line }),
      });
      onMove(entry, game);
    }
    const { outcome, reason } = game.result;
    for (const side of [RED, BLACK]) engines[side].send({ type: 'result', outcome, reason });
  } finally {
    await Promise.all([engines[RED].quit(), engines[BLACK].quit()]);
  }
  const record = createRecord(game, { view: 'arbiter', tags: { ...names, ...tags }, shuffle, annotations });
  return { game, record };
}

/** Set an engine up for a game as `side`, and resolve with its name. */
async function welcome(engine, side, { rules, start, depth }) {
  const hello = await engine.hello('jieqi-standard match host');
  if (!hello.rules?.includes(rules)) throw new Error(`${engine.label} does not support ${rules}`);
  if (!hello.views?.includes(side)) throw new Error(`${engine.label} cannot play from the ${side} view`);
  if (depth !== undefined) engine.send({ type: 'option', name: 'depth', value: depth });
  engine.send({ type: 'newgame', rules, side });
  engine.send({ type: 'position', view: side, start, moves: [] });
  return hello.engine?.name ?? 'engine';
}

/**
 * One move of the side to move, by its engine. Resolves with { entry, reply, spent }: the move in
 * the game's history, the engine's answer and its time in ms. If the engine resigned, ran out of
 * time or sent no legal move, the game is over and there is no entry.
 */
async function playTurn(game, engine, { clock, timeControl, moveTimeMs }) {
  const side = game.turn;
  const go = { id: `m${game.history.length + 1}` };
  if (moveTimeMs) go.limits = { time_ms: moveTimeMs };
  if (clock) {
    const left = (s) => Math.max(0, Math.round(clock[s]));
    go.clock = {
      red_ms: left(RED), black_ms: left(BLACK), red_inc_ms: timeControl.incMs, black_inc_ms: timeControl.incMs,
    };
  }
  const patience = clock ? clock[side] + 5000 : moveTimeMs ? moveTimeMs * 4 + 10000 : PATIENCE_MS;
  const began = Date.now();
  const lose = (reason, extra) => {
    game.end(winFor(-side), reason, extra);
    return {};
  };
  let reply;
  try {
    reply = await engine.go(go, patience);
  } catch (err) {
    return lose(clock && !engine.exited ? 'time' : 'forfeit', { note: `${engine.label}: ${err.message}` });
  }
  const spent = Date.now() - began;
  if (clock) {
    clock[side] -= spent;
    if (clock[side] < 0) return lose('time');
    clock[side] += timeControl.incMs;
  }
  if (reply.type === 'resign') return lose('resignation');
  try {
    return { entry: game.play(reply.move), reply, spent };
  } catch (err) {
    return lose('forfeit', { note: `${engine.label} sent ${reply.move}: ${err.message}` });
  }
}
