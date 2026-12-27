// The arbiter: what the engines are told, what ends a game, and its record.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { redactRecord, validateRecord, verifyOpenedShuffle } from 'jieqi-standard';
import { ArbitratedGame } from '../arbiter.js';
import { normalizeConfig } from '../web/config.js';
import { baseline, quick, scripted } from './engines.js';

/** Plays one game, A against B, and gives its result, its record and the messages of each engine. */
async function play(config, { index = 0, A = baseline, B = baseline } = {}) {
  const transcript = [];
  const game = new ArbitratedGame(normalizeConfig(quick(config)), index, { specs: { A, B }, seedPrefix: 'test', transcript });
  const { result, record } = await game.play();
  const sent = (name) => transcript.filter((line) => line.startsWith(`>> ${name} `)).map((line) => JSON.parse(line.slice(5)));
  return { game, result, record, sent };
}

test('each engine is told only its own view, and the record holds the whole game', { timeout: 60000 }, async () => {
  const [first, second] = await Promise.all([0, 1].map((index) => play({ maxMoves: 60 }, { index })));
  // The games of a pair share their layout, with the colors swapped, and each has its own salt.
  assert.equal(first.record.shuffle.layout, second.record.shuffle.layout);
  assert.equal(first.record.shuffle.seed, 'test-00001');
  assert.notEqual(first.record.shuffle.commitment, second.record.shuffle.commitment);
  assert.deepEqual([first.result.red, second.result.red], ['A', 'B']);

  for (const { result, record, sent } of [first, second]) {
    assert.deepEqual([result.verified, result.errors], [true, []]);
    for (const view of ['arbiter', 'red', 'black', 'public']) assert.deepEqual(validateRecord(redactRecord(record, view)).errors, []);
    assert.ok(verifyOpenedShuffle(redactRecord(record, 'public'), record.shuffle.layout, record.shuffle.salt).ok);
    // Host checks of spec 9, section 3: each engine got exactly its own record, nothing more.
    for (const side of ['red', 'black']) {
      const messages = sent(result[side]);
      const position = messages.find(({ type }) => type === 'position');
      assert.deepEqual([position.view, position.start], [side, record.start]);
      const played = messages.filter(({ type }) => type === 'play').map(({ move }) => move);
      assert.deepEqual([...position.moves, ...played], redactRecord(record, side).moves);
      assert.equal(messages.find(({ type }) => type === 'result').reason, result.reason);
    }
  }
});

test('a clock with increments, a limit of its own for B, and the move cap', { timeout: 60000 }, async () => {
  const limits = { kind: 'clock', baseMs: 9000, incMs: 200, B: { baseMs: 6000, incMs: 100 } };
  const { game, result, record, sent } = await play({ limits, maxMoves: 8 });
  const [red, black] = ['A', 'B'].map((name) => sent(name).find(({ type }) => type === 'go').clock);
  assert.deepEqual(red, { red_ms: 9000, black_ms: 6000, red_inc_ms: 200, black_inc_ms: 100 });
  assert.equal(black.black_ms, 6000);
  assert.deepEqual([result.outcome, result.reason, result.plies], ['draw', 'adjudication', 8]);
  assert.equal(record.result.by, 'Jieqi Arena');
  // Without one control for both, there is no `time_control`.
  assert.deepEqual([record.tags.red_time_control, record.tags.black_time_control, record.tags.time_control], ['9+0.2', '6+0.1', undefined]);
  const { clocks } = game.shown;
  assert.equal(clocks.length, 9);
  assert.deepEqual(clocks[0], [9000, 6000]);
  assert.equal(clocks[1][1], 6000, 'only the side that moved used time');
  assert.deepEqual(record.annotations.at(-1).clock, { red_ms: clocks[8][0], black_ms: clocks[8][1] });
});

test('what loses a game apart from the board', { timeout: 60000 }, async () => {
  const time = { kind: 'time', timeMs: 200 };
  const clock = { kind: 'clock', baseMs: 300, incMs: 0 };
  const cases = [
    ['a resignation', {}, "send({ type: 'resign', id: m.id })", 'resignation', null],
    ['something that is not a move', {}, "send({ type: 'move', id: m.id, move: 'a3a4=R' })", 'forfeit', 'A sent "a3a4=R", which is not a move'],
    ['a move that is not legal', {}, "send({ type: 'move', id: m.id, move: 'a3a5' })", 'forfeit', /^A played a3a5: /],
    ['the end of the engine', {}, "console.error('out of ideas'); process.exit(3)", 'forfeit', 'A exited (3): out of ideas'],
    ['no answer under a limit of time', { limits: time }, '', 'time', 'A did not answer'],
    ['no answer under another limit', { limits: { kind: 'nodes' }, idleTimeoutMs: 1000 }, '', 'forfeit', 'A did not answer'],
    ['a flag that falls', { limits: clock }, "setTimeout(() => send({ type: 'move', id: m.id, move: 'a3a4' }), 350)", 'time', 'A ran out of time'],
  ];
  await Promise.all(cases.map(async ([what, config, onGo, reason, note]) => {
    const { result, record } = await play({ graceMs: 100, ...config }, { A: scripted(onGo) });
    assert.deepEqual([result.outcome, result.winner, result.scoreA, result.reason], ['black-win', 'B', 0, reason], what);
    if (note instanceof RegExp) assert.match(result.note, note, what);
    else assert.equal(result.note, note, what);
    assert.equal(record.result.by, reason === 'forfeit' ? 'Jieqi Arena' : undefined, what);
    assert.ok(result.verified, what);
  }));
});

test('a move after the engine had to be told to stop loses on time', { timeout: 30000 }, async () => {
  const stoppable = scripted('id = m.id', { onOther: "if (m.type === 'stop') send({ type: 'move', id, move: 'a3a4' })" });
  const { result } = await play({ limits: { kind: 'time', timeMs: 200 }, graceMs: 100 }, { A: stoppable });
  assert.equal(result.reason, 'time');
  assert.match(result.note, /^A answered after \d+ ms \(limit 200 ms\)$/);
});

test('a draw offer is passed on, and ends the game if it is accepted', { timeout: 30000 }, async () => {
  const offering = scripted("send({ type: 'move', id: m.id, move: 'a3a4', offer_draw: true })");
  const answering = (accept) => scripted("send({ type: 'resign', id: m.id })", {
    onOther: `if (m.type === 'offer') send({ type: 'reply', kind: m.kind, accept: ${accept} })`,
  });
  const [accepted, declined] = await Promise.all([true, false].map((accept) => play({}, { A: offering, B: answering(accept) })));
  assert.deepEqual([accepted.result.outcome, accepted.result.reason], ['draw', 'agreement']);
  assert.deepEqual([declined.result.outcome, declined.result.reason], ['red-win', 'resignation']);
});

test('an engine that cannot play the game has not lost it', { timeout: 30000 }, async () => {
  const cases = [
    [{ command: 'no-such-engine-xyz' }, {}, /^A could not start/],
    [{ command: process.execPath, args: ['-e', 'console.error("no license"); process.exit(1)'] }, {}, /^A exited \(1\): no license$/],
    [scripted('', { rules: ['chess'] }), {}, /^A does not play jieqi$/],
    [baseline, { options: { depth: 'deep' } }, /^[AB] refused an option: /],
  ];
  await Promise.all(cases.map(([A, config, message]) => assert.rejects(play(config, { A }), { message })));
});

test('a game that is called off has no result, whenever that is', { timeout: 30000 }, async () => {
  const config = normalizeConfig(quick({ maxMoves: 400 }));
  const specs = { A: baseline, B: baseline };
  const starting = new ArbitratedGame(config, 0, { specs, seedPrefix: 'test' });
  const over = starting.play();
  starting.callOff();
  assert.equal(await over, null);
  const playing = new ArbitratedGame(config, 0, {
    specs, seedPrefix: 'test', onChange: () => playing.moves.length === 3 && playing.callOff(),
  });
  assert.equal(await playing.play(), null);
});
