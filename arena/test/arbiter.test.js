// The arbiter, driven headless with the standard's baseline engine.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { validateRecord, redactRecord, verifyOpenedShuffle } from 'jieqi-standard';
import { Match } from '../arbiter.js';
import { BASELINE } from '../../shared/server/engines.js';

const spec = { command: process.execPath, args: [BASELINE] };
const pair = (a = {}, b = {}) => [
  { id: 'a', name: 'A', spec, options: { depth: 1, ...a } },
  { id: 'b', name: 'B', spec, options: { depth: 1, ...b } },
];

async function play(config, options) {
  const m = new Match(config, options);
  const ends = [];
  m.on('game-end', (r) => ends.push(r));
  await m.start();
  return { m, ends };
}

test('paired games: sealed shuffles, valid records, and each engine is told only its own view', { timeout: 120000 }, async () => {
  const dir = mkdtempSync(join(tmpdir(), 'jieqi-arena-'));
  try {
    const { m } = await play({
      engines: pair(), games: 4, concurrency: 2, openings: 'paired', seed: 'arena-test',
      limits: { kind: 'depth', depth: 1 }, maxMoves: 60,
    }, { dir, transcripts: true });
    assert.equal(m.state, 'finished');
    assert.equal(m.results.length, 4);
    const records = readFileSync(join(dir, 'games.jgrl'), 'utf8').trim().split('\n').map((l) => JSON.parse(l));
    assert.equal(records.length, 4);
    const byRound = Object.fromEntries(records.map((r) => [Number(r.tags.round), r]));
    // A pair shares its layout, with the colors reversed, and every game has its own salt.
    assert.equal(byRound[1].shuffle.layout, byRound[2].shuffle.layout);
    assert.equal(byRound[1].shuffle.seed, 'arena-test-00001');
    assert.notEqual(byRound[1].shuffle.commitment, byRound[2].shuffle.commitment);
    assert.equal(m.results[0].red, 'A');
    assert.equal(m.results[1].red, 'B');

    for (const r of m.results) {
      const record = byRound[r.index + 1];
      assert.ok(r.verified, `game ${r.index + 1}: the opened shuffle verifies`);
      assert.deepEqual(validateRecord(record).errors, []);
      for (const view of ['red', 'black', 'public']) assert.deepEqual(validateRecord(redactRecord(record, view)).errors, []);
      assert.ok(verifyOpenedShuffle(redactRecord(record, 'public'), record.shuffle.layout, record.shuffle.salt).ok);
      // Host checks of spec 9, section 3: each engine got exactly its own record, nothing more.
      const transcript = m.transcripts[r.index];
      for (const side of ['red', 'black']) {
        const prefix = `>> ${side} `;
        const sent = transcript.filter((l) => l.startsWith(prefix)).map((l) => JSON.parse(l.slice(prefix.length)));
        const position = sent.find((x) => x.type === 'position');
        assert.equal(position.view, side);
        assert.equal(position.start, record.start);
        const plays = sent.filter((x) => x.type === 'play').map((x) => x.move);
        assert.deepEqual([...position.moves, ...plays], redactRecord(record, side).moves);
      }
    }
    const saved = JSON.parse(readFileSync(join(dir, 'match.json'), 'utf8'));
    assert.equal(saved.results.length, 4);
    assert.equal(saved.state, 'finished');
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('a stopped match continues where it stopped, with the same layouts', { timeout: 120000 }, async () => {
  const config = { engines: pair(), games: 4, concurrency: 1, openings: 'paired', limits: { kind: 'depth', depth: 1 }, maxMoves: 40 };
  const first = new Match(config);
  first.on('game-end', () => {
    if (first.results.length === 2) first.stop();
  });
  await first.start();
  assert.equal(first.state, 'stopped');
  assert.equal(first.results.length, 2);
  const { m } = await play(config, { done: first.results, prefix: first.prefix });
  assert.equal(m.state, 'finished');
  assert.deepEqual(m.results.map((r) => r.index), [0, 1, 2, 3]);
});

test('an engine that does not start stops the match instead of losing games', { timeout: 30000 }, async () => {
  const { m } = await play({
    engines: [pair()[0], { id: 'x', name: 'missing', spec: { command: 'no-such-engine-xyz', args: [] }, options: {} }],
    games: 2, concurrency: 1, openings: 'random', limits: { kind: 'depth', depth: 1 },
  });
  assert.equal(m.state, 'stopped');
  assert.equal(m.results.length, 0);
  assert.match(m.error, /missing/);
});

test('a clock with increments, a limit of its own for B, and the move cap', { timeout: 90000 }, async () => {
  const { m } = await play({
    engines: pair({ depth: 2 }, { depth: 2 }), games: 2, concurrency: 2, openings: 'paired',
    limits: { kind: 'clock', baseMs: 4000, incMs: 200 }, limitsB: { kind: 'clock', baseMs: 2000, incMs: 100 }, maxMoves: 8,
  }, { transcripts: true });
  assert.equal(m.results.length, 2);
  for (const r of m.results) {
    const go = m.transcripts[r.index].find((l) => l.includes('"type":"go"'));
    const msg = JSON.parse(go.slice(go.indexOf('{')));
    const redIsA = r.red === 'A';
    assert.equal(msg.clock.red_ms, redIsA ? 4000 : 2000);
    assert.equal(msg.clock.black_inc_ms, redIsA ? 100 : 200);
    assert.ok(r.verified);
    if (r.plies === 8) assert.equal(r.reason, 'adjudication');
  }
});

test('SPRT ends the match once it has decided', { timeout: 120000 }, async () => {
  // Two equal engines, tested against "A is far stronger": the test turns that down within a few games.
  const { m } = await play({
    engines: pair(), games: 100, concurrency: 4, openings: 'paired',
    limits: { kind: 'depth', depth: 1 }, maxMoves: 40, sprt: { elo0: 0, elo1: 1200 },
  });
  assert.equal(m.state, 'finished');
  assert.equal(m.verdict, 'H0');
  assert.ok(m.results.length < 100, `decided after ${m.results.length} games`);
});
