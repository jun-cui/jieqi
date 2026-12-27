// Numbers, times and scores as the apps write and keep them.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { BLACK, RED } from 'jieqi-standard';
import { cleanLine, cleanScore, redScore } from '../web/score.js';
import { clockLabel, counted, formatClock, formatMs, formatNodes, lastWords } from '../web/text.js';

/** Checks what `format` makes of each value: [value, text] pairs. */
const writes = (format, pairs) => assert.deepEqual(pairs.map(([value]) => format(value)), pairs.map(([, text]) => text));

test('counts and times get the unit that suits them, also where they are rounded up to the next', () => {
  writes((n) => counted(n, 'game'), [[0, '0 games'], [1, '1 game'], [2, '2 games']]);
  writes(formatNodes, [
    [0, '0'], [999, '999'], [1000, '1.0K'], [9949, '9.9K'], [9950, '10K'], [999499, '999K'],
    [999500, '1.0M'], [41.6e6, '42M'], [999.5e6, '1.0G'], [undefined, ''],
  ]);
  writes(formatMs, [
    [0, '0ms'], [999, '999ms'], [999.6, '1.0s'], [9949, '9.9s'], [9950, '10s'], [59499, '59s'],
    [59500, '1:00'], [3599499, '59:59'], [3599500, '1h00'], [7620000, '2h07'], [undefined, ''],
  ]);
});

test('a clock shows whole seconds, and tenths in the last ten', () => {
  writes(formatClock, [
    [3723000, '1:02:03'], [598999, '9:58'], [10000, '0:10'], [9999, '0:09.9'], [50, '0:00.0'], [0, '0:00.0'], [-20, '0:00.0'],
  ]);
  assert.equal(clockLabel(600000, 5000), '10 min + 5 s');
  assert.equal(clockLabel(90000, 0), '1.5 min');
  assert.equal(clockLabel(100000, 300), '100 s + 0.3 s');
});

test('the last words of a program are the last three lines it wrote, as one', () => {
  writes(lastWords, [
    ['', ''],
    [' \r\n', ''],
    ['no license\r\n', 'no license'],
    ['network loaded\n\nthread 1 panicked at src/main.rs:7:5:\n  no room\nnote: no backtrace\n',
      'thread 1 panicked at src/main.rs:7:5: no room note: no backtrace'],
    ['x'.repeat(400), 'x'.repeat(300)],
  ]);
});

test('a score of either side is Red\'s the other way round', () => {
  assert.deepEqual(redScore({ ev: 0.25, kill: 3 }, RED), { ev: 0.25, kill: 3 });
  assert.deepEqual(redScore({ ev: 0.25, kill: 3 }, BLACK), { ev: 0.75, kill: -3 });
  assert.deepEqual(redScore({ ev: 0.25 }, BLACK), { ev: 0.75, kill: undefined });
});

test('of what an engine reports, only what a record may hold is kept', () => {
  assert.deepEqual(cleanScore({ ev: 0.5, kill: 2, wdl: [0.25, 0.5, 0.25], cp: 12 }), { ev: 0.5, wdl: [0.25, 0.5, 0.25], kill: 2 });
  assert.deepEqual(cleanScore({ ev: 1, kill: 0, wdl: [2, 0, 0] }), { ev: 1 });
  for (const score of [undefined, null, {}, { ev: 1.2 }, { ev: '0.5' }, { ev: NaN }]) assert.equal(cleanScore(score), null);
  assert.deepEqual(cleanLine(['a3a4=S', 'i9h9', 'nonsense', 'b0c2']), ['a3a4=S', 'i9h9']);
  assert.deepEqual(cleanLine(['a3a4']), ['a3a4']);
  assert.deepEqual(cleanLine(['a3a4', 7]), ['a3a4']);
  assert.deepEqual(cleanLine('a3a4'), []);
});
