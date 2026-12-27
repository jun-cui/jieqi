import { test } from 'node:test';
import assert from 'node:assert/strict';
import { normalizeConfig } from '../web/config.js';

test('settings that are missing are as usual', () => {
  const config = normalizeConfig();
  assert.deepEqual(config.engines, [
    { key: 'A', id: '', name: 'A', options: { threads: 1, hash_mb: 64 } },
    { key: 'B', id: '', name: 'B', options: { threads: 1, hash_mb: 64 } },
  ]);
  assert.deepEqual(config.limits, { kind: 'nodes', nodes: 10000, depth: 8, timeMs: 200, baseMs: 60000, incMs: 600, B: null });
  assert.deepEqual([config.openings, config.rules, config.sprt], ['paired', 'jieqi', null]);
});

test('values are put in range, and normalizing twice changes nothing', () => {
  const config = normalizeConfig({
    engines: [{ id: 'x', options: { threads: 4 } }, { id: 'y', name: 'Y' }],
    games: '12.4',
    concurrency: 1000,
    maxMoves: 0,
    graceMs: 0,
    idleTimeoutMs: null,
    seed: ' s ',
    rules: 'jieqi+open-capture',
    openings: 'random',
    limits: { kind: 'clock', baseMs: 1, incMs: 'none' },
    sprt: { elo0: '0', elo1: 5 },
  });
  const { games, concurrency, maxMoves, graceMs, idleTimeoutMs, seed } = config;
  assert.deepEqual([games, concurrency, maxMoves, graceMs, idleTimeoutMs, seed], [12, 64, 2, 0, 120000, 's']);
  assert.deepEqual([config.limits.baseMs, config.limits.incMs, config.sprt], [100, 600, { elo0: 0, elo1: 5 }]);
  assert.deepEqual(config.engines[0], { key: 'A', id: 'x', name: 'x', options: { threads: 4, hash_mb: 64 } });
  assert.deepEqual(normalizeConfig(config), config);
  assert.throws(() => normalizeConfig({ rules: 'chess' }), /unknown ruleset/);
});

test('B plays under a limit of the same kind as A, whatever kind its own names', () => {
  const B = { kind: 'depth', depth: 3, baseMs: 30000 };
  const { limits } = normalizeConfig({ limits: { kind: 'clock', baseMs: 60000, incMs: 600, B } });
  assert.deepEqual([limits.B.kind, limits.B.baseMs, limits.B.incMs], ['clock', 30000, 600]);
});

test('a sequential test needs its second Elo above the first', () => {
  for (const sprt of [{ elo0: 5, elo1: 0 }, { elo0: 5, elo1: 5 }, { elo0: 0 }, {}, null]) {
    assert.equal(normalizeConfig({ sprt }).sprt, null);
  }
});
