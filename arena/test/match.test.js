// A match: which games are played and when, what is kept, and going on with it.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { Match } from '../match.js';
import { baseline, quick } from './engines.js';

const specs = { A: baseline, B: baseline };
const indexes = (match) => match.results.map(({ index }) => index);

/** A folder for the test `t`, which is gone after it. */
function folder(t) {
  const dir = mkdtempSync(join(tmpdir(), 'jieqi-arena-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  return dir;
}
const saved = (dir) => JSON.parse(readFileSync(join(dir, 'match.json'), 'utf8'));

test('a match is kept in its folder, from the moment it starts', { timeout: 60000 }, async (t) => {
  const dir = folder(t);
  const match = new Match(quick({ games: 4, seed: ' mine ' }), { specs, dir });
  const done = match.start();
  assert.deepEqual([match.state, match.running.size], ['running', 2]);
  assert.deepEqual([saved(dir).state, saved(dir).results], ['stopped', []], 'if the server ends now, it can be continued');
  await done;
  assert.equal(match.state, 'finished');
  assert.deepEqual(indexes(match), [0, 1, 2, 3]);
  assert.deepEqual(saved(dir).results, match.results);
  const records = readFileSync(join(dir, 'games.jgrl'), 'utf8').trim().split('\n').map((line) => JSON.parse(line));
  assert.deepEqual(records.map(({ tags }) => Number(tags.round)).sort(), [1, 2, 3, 4]);
  assert.deepEqual(new Set(records.map(({ shuffle }) => shuffle.seed)), new Set(['mine-00001', 'mine-00002']));
});

test('a match goes on from its folder with its games, its layouts and its limits', { timeout: 60000 }, async (t) => {
  const dir = folder(t);
  const config = quick({ games: 4, concurrency: 1, limits: { kind: 'nodes', nodes: 900, B: { nodes: 50 } } });
  const first = new Match(config, { specs, dir });
  first.on('result', () => first.results.length === 2 && first.stop());
  await first.start();
  assert.deepEqual([first.state, indexes(first)], ['stopped', [0, 1]]);

  const { config: kept, ...data } = saved(dir);
  const transcripts = {};
  const second = new Match(kept, { ...data, specs, dir, transcripts });
  assert.deepEqual([second.id, second.prefix, second.state], [first.id, first.prefix, 'stopped']);
  assert.deepEqual(second.config, first.config);
  await second.start();
  assert.deepEqual([second.state, indexes(second)], ['finished', [0, 1, 2, 3]]);
  assert.ok(second.elapsedMs > first.elapsedMs);
  const limitOf = (name) => JSON.parse(transcripts[2].find((line) => line.startsWith(`>> ${name} {"type":"go"`)).slice(5)).limits.nodes;
  assert.deepEqual([limitOf('A'), limitOf('B')], [900, 50]);
  assert.equal(new Match(kept, { ...saved(dir), specs }).state, 'finished');
});

test('a pause lets the games in progress end, and going on plays as many at a time as before', { timeout: 60000 }, async () => {
  const match = new Match(quick({ games: 6, concurrency: 2 }), { specs });
  match.once('result', () => match.pause());
  await match.start();
  assert.deepEqual([match.state, match.results.length], ['paused', 2]);
  const done = match.start();
  match.once('result', () => {
    match.pause();
    // The other game is still in progress, and one more is due.
    setImmediate(() => {
      assert.deepEqual([match.state, match.running.size], ['pausing', 1]);
      match.start();
      assert.deepEqual([match.state, match.running.size], ['running', 2]);
    });
  });
  await done;
  assert.deepEqual([match.state, indexes(match)], ['finished', [0, 1, 2, 3, 4, 5]]);
});

test('a pause while the last games are played ends the match as finished', { timeout: 60000 }, async () => {
  const match = new Match(quick({ games: 2 }), { specs });
  match.once('live', () => match.pause());
  await match.start();
  assert.equal(match.state, 'finished');
});

test('an engine that does not start stops the match, which says so until it goes on', { timeout: 30000 }, async () => {
  const match = new Match(quick({ games: 2, concurrency: 1 }), { specs: { A: baseline, B: { command: 'no-such-engine-xyz' } } });
  await match.start();
  assert.deepEqual([match.state, match.results, match.queue], ['stopped', [], [0, 1]]);
  assert.match(match.error, /^game 1: B could not start/);
  match.specs = specs;
  const done = match.start();
  assert.equal(match.error, null);
  await done;
  assert.equal(match.state, 'finished');
});

test('a match that cannot be saved is not played', { timeout: 30000 }, async (t) => {
  const file = join(folder(t), 'file');
  writeFileSync(file, '');
  const match = new Match(quick(), { specs, dir: file });
  await match.start();
  assert.deepEqual([match.state, match.results], ['stopped', []]);
  assert.match(match.error, /^the match could not be saved: /);
});

test('the sequential test ends the match once it has decided', { timeout: 60000 }, async () => {
  // Two equal engines, tested against "A is far stronger": the test turns that down within a few games.
  const match = new Match(quick({ games: 100, concurrency: 4, sprt: { elo0: 0, elo1: 1200 } }), { specs });
  await match.start();
  assert.deepEqual([match.state, match.verdict], ['finished', 'H0']);
  assert.ok(match.results.length < 100, `decided after ${match.results.length} games`);
});
