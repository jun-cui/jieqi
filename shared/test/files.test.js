// The servers' files: JSON written whole, the arena's match records, and the command-line flags.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { isMatchId, readJSONFile, readJSONObject, readMatchGame, writeJSONFile } from '../server/files.js';
import { parseFlags } from '../server/launch.js';

test('JSON files are written whole and read back, with fallbacks for what is missing or broken', () => {
  const dir = mkdtempSync(join(tmpdir(), 'jieqi-files-'));
  try {
    const file = join(dir, 'deeper', 'settings.json');
    writeJSONFile(file, { theme: 'dark', slots: [1, 2] });
    assert.deepEqual(readJSONObject(file), { theme: 'dark', slots: [1, 2] });
    assert.equal(readFileSync(file, 'utf8'), '{\n  "theme": "dark",\n  "slots": [\n    1,\n    2\n  ]\n}\n');
    writeJSONFile(file, { a: 1 }, { indent: 0 });
    assert.equal(readFileSync(file, 'utf8'), '{"a":1}\n');
    assert.deepEqual(readdirSync(join(dir, 'deeper')), ['settings.json'], 'no temporary file is left');
    writeFileSync(file, '\uFEFF{ "theme": "light" }');
    assert.deepEqual(readJSONObject(file), { theme: 'light' }, 'a byte order mark is skipped');
    writeFileSync(file, '[1, 2]');
    assert.deepEqual(readJSONObject(file), {}, 'an array is not settings');
    writeFileSync(file, '{ broken');
    assert.equal(readJSONFile(file, 'fallback'), 'fallback');
    assert.deepEqual(readJSONObject(join(dir, 'missing.json')), {});
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('a match game is found by its round, and match names cannot be paths', () => {
  const dir = mkdtempSync(join(tmpdir(), 'jieqi-matches-'));
  try {
    mkdirSync(join(dir, 'm1'));
    const records = [{ tags: { round: '2' }, moves: ['b'] }, { tags: { round: '1' }, moves: ['a'] }];
    writeFileSync(join(dir, 'm1', 'games.jgrl'), records.map((r) => JSON.stringify(r)).join('\n') + '\n');
    assert.deepEqual(readMatchGame('m1', 1, dir).moves, ['a']);
    assert.deepEqual(readMatchGame('m1', '2', dir).moves, ['b']);
    assert.equal(readMatchGame('m1', 3, dir), null);
    assert.equal(readMatchGame('m2', 1, dir), null);
    assert.equal(readMatchGame('../m1', 1, dir), null);
    assert.ok(isMatchId('2026-12-05-09-30-00') && !isMatchId('a/b') && !isMatchId('..\\x') && !isMatchId(7));
    for (const id of ['.', '..', '.hidden', '', 'a b']) assert.ok(!isMatchId(id), id);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('flags: the shared ones, and any --name=value', () => {
  const flags = parseFlags(['--port=7710', '--no-open', '--settings=C:\\tmp\\s.json', '--path=/x?y=1'], { port: 7700 });
  assert.deepEqual(flags, {
    port: 7710, open: false, lan: false, stay: false, values: { settings: 'C:\\tmp\\s.json', path: '/x?y=1' },
  });
  assert.equal(parseFlags(['--port', '7711'], { port: 7700 }).port, 7711);
  assert.deepEqual(parseFlags(['--lan', '--settings', '--port'], { port: 7700 }), {
    port: 7700, open: true, lan: true, stay: true, values: {},
  }, '--lan keeps the server running, and a flag without its value is not there');
});
