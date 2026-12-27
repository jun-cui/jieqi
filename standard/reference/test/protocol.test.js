import { test } from 'node:test';
import assert from 'node:assert/strict';
import { EngineProcess, analyze, BASELINE } from '../host/engine.js';
import { runMatch } from '../host/match.js';
import { START_JPS, Game, validateRecord, redactRecord } from '../src/index.js';

/** Run `session` with a baseline engine that has been greeted, and quit it afterwards. */
async function withEngine(session) {
  const e = new EngineProcess(BASELINE);
  try {
    await session(e, await e.hello('test'));
  } finally {
    await e.quit();
  }
}

test('a JEP session: hello, position, go, move, play, ping, stop, errors', async () => {
  await withEngine(async (e, hello) => {
    assert.equal(hello.protocol, 'jep');
    assert.ok(hello.views.includes('red'));
    e.send({ type: 'newgame', rules: 'jieqi', side: 'red' });
    e.send({ type: 'position', view: 'red', start: START_JPS, moves: [] });
    const move = await e.go({ id: 'g1', limits: { depth: 2 }, candidates: 2 });
    assert.match(move.move, /^[a-i][0-9][a-i][0-9]$/);
    assert.ok(move.score.ev >= 0 && move.score.ev <= 1);
    const infos = e.drain('info');
    const last = infos.filter((i) => i.candidates).pop();
    assert.equal(last.candidates.length, 2);
    const rev = last.candidates[0].reveals;
    const total = rev.reduce((s, r) => s + r.p, 0);
    assert.ok(Math.abs(total - 1) < 0.001, 'reveal probabilities sum to 1');
    const mixed = rev.reduce((s, r) => s + r.p * r.ev, 0);
    assert.ok(Math.abs(mixed - last.candidates[0].ev) < 0.001, 'the breakdown averages to the move value');
    // The host reports the outcome right away; the engine must not be "busy" any more.
    const need = new Game().inspect(move.move);
    e.send({ type: 'play', move: `${move.move}${need.moverDark ? '=S' : ''}${need.targetDark ? ':H' : ''}` });
    e.send({ type: 'ping', id: 'p1' });
    assert.deepEqual(await e.expect((m) => m.type === 'pong' || m.type === 'error'), { type: 'pong', id: 'p1' });
    e.send({ type: 'play', move: 'e9e7' });
    assert.equal((await e.expect((m) => m.type === 'error')).code, 'illegal-move');
    e.send({ type: 'go', id: 'g2', infinite: true });
    e.send({ type: 'position', view: 'red', start: START_JPS, moves: [] });
    assert.equal((await e.expect((m) => m.type === 'error')).code, 'busy');
    e.send({ type: 'stop' });
    const stopped = await e.expect((m) => m.type === 'move' && m.id === 'g2', 5000);
    assert.match(stopped.move, /^[a-i][0-9][a-i][0-9]$/);
    for (const [message, code] of [
      [{ type: 'frobnicate' }, 'unknown-type'], [{ type: 'constructor' }, 'unknown-type'],
      [{}, 'bad-message'], [null, 'bad-message'], [5, 'bad-message'],
    ]) {
      e.send(message);
      assert.equal((await e.expect((m) => m.type === 'error')).code, code, JSON.stringify(message));
    }
    e.send({ type: 'newgame', rules: 'jieqi+unknown-modifier' });
    assert.equal((await e.expect((m) => m.type === 'error')).code, 'unsupported-rules');
    e.send({ type: 'position', view: 'white', start: START_JPS, moves: [] });
    assert.equal((await e.expect((m) => m.type === 'error')).code, 'unsupported-view');
  });
});

test('a draw offer is judged by this game, not by the last one', async () => {
  await withEngine(async (e) => {
    const accepts = async () => {
      e.send({ type: 'offer', kind: 'draw' });
      return (await e.expect((m) => m.type === 'reply')).accept;
    };
    assert.equal(await accepts(), false);
    // Two Chariots down.
    e.send({ type: 'position', view: 'red', start: '3g5/9/9/r8/8r/9/9/9/9/4G4 r - - 0 1', moves: [] });
    const { score } = await e.go({ id: 'g1', limits: { depth: 1 } });
    assert.ok(score.ev < 0.35);
    assert.equal(await accepts(), true);
    e.send({ type: 'newgame' });
    assert.equal(await accepts(), false);
  });
});

test('an engine that has exited fails every wait, before and after', async () => {
  const e = new EngineProcess(BASELINE, { label: 'the engine' });
  await e.hello('test');
  const waiting = assert.rejects(e.expect((m) => m.type === 'pong', Infinity), /the engine exited/);
  await e.quit();
  await waiting;
  await assert.rejects(e.expect((m) => m.type === 'pong', Infinity), /the engine exited/);
  e.send({ type: 'ping' });
  await e.quit();
});

test('a clock lasts, and a move is played however little time there is', { timeout: 60000 }, async () => {
  await withEngine(async (e) => {
    // The answer to "go" here, and how long it took.
    const go = async (start, message) => {
      e.send({ type: 'position', view: 'public', start, moves: [] });
      const began = performance.now();
      const answer = await e.go(message);
      return { type: answer.type, ms: performance.now() - began };
    };
    // Out of time before the first iteration is done.
    const attacked = 'xxxxgxxxx/9/1x7/x1x1x1x2/9/S8/2X1X1XrX/1X5XE/9/XXXXGX2X r A2E1H2R2C1S4 a2e2h2r1c1s5 1 4';
    for (const limits of [{ time_ms: 1 }, { nodes: 1 }]) assert.equal((await go(attacked, { limits })).type, 'move');
    let left = 3000;
    for (let made = 0; made < 40; made++) {
      const { type, ms } = await go(START_JPS, { clock: { red_ms: Math.round(left), black_ms: 1 } });
      assert.equal(type, 'move');
      left -= ms;
      assert.ok(left > 0, `out of time after ${made} moves`);
    }
  });
});

test('an arbiter position needs the layout field while there are dark pieces', async () => {
  await withEngine(async (e) => {
    e.send({ type: 'position', view: 'arbiter', start: START_JPS, moves: [] });
    assert.equal((await e.expect((m) => m.type === 'error')).code, 'bad-position');
  });
  const { move, info } = await analyze(BASELINE, {
    view: 'arbiter', start: '3g5/9/9/9/9/9/S8/9/9/4G4 r - - 0 1', depth: 1, candidates: 3,
  });
  assert.equal(move.type, 'move');
  assert.equal(info.candidates.length, 3);
});

test('a hosted match: records validate, and each engine gets its own full history', { timeout: 60000 }, async () => {
  const transcript = [];
  const { game, record } = await runMatch({
    red: BASELINE, black: BASELINE, seed: 'protocol-test', depth: 1, maxMoves: 12, transcript,
  });
  assert.ok(game.result);
  assert.deepEqual(validateRecord(record).errors, []);
  for (const view of ['red', 'black', 'public']) assert.deepEqual(validateRecord(redactRecord(record, view)).errors, []);
  // Information discipline: no engine is ever sent a disclosure it may not know.
  for (const line of transcript.filter((l) => l.startsWith('>>') && l.includes('"play"'))) {
    const [, who, json] = line.match(/^>> (\w+) (.*)$/);
    const { move } = JSON.parse(json);
    if (/:[AEHRCS]$/.test(move)) {
      const index = record.moves.findIndex((m) => m === move);
      const capturer = index % 2 === 0 ? 'red' : 'black';
      assert.equal(who, capturer, `${who} was told ${move}`);
    }
  }
  // Full history (spec 7, section 4): the game's starting position, then every
  // move in order, written for the engine's own view.
  for (const side of ['red', 'black']) {
    const prefix = `>> ${side} `;
    const sent = transcript.filter((l) => l.startsWith(prefix)).map((l) => JSON.parse(l.slice(prefix.length)));
    const positions = sent.filter((m) => m.type === 'position');
    assert.equal(positions.length, 1);
    assert.equal(positions[0].start, record.start);
    assert.equal(positions[0].view, side);
    const later = sent.slice(sent.indexOf(positions[0]) + 1).filter((m) => m.type === 'play').map((m) => m.move);
    assert.deepEqual([...positions[0].moves, ...later], redactRecord(record, side).moves);
  }
});
