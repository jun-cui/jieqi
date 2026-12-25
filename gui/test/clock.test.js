import { test } from 'node:test';
import assert from 'node:assert/strict';
import { START_JPS, parsePoint, TYPE_LETTERS, validateRecord } from 'jieqi-standard';
import { AnalysisTree } from '../web/tree.js';
import { GameClock, formatControl, parseControl, timeResult, timesAt } from '../web/clock.js';

const S = TYPE_LETTERS.indexOf('S');
const move = (tree, node, from, to) => tree.play(node, { from: parsePoint(from), to: parsePoint(to), reveal: S });

/** A clock whose time is set by hand: `at.ms`. */
function handClock(control) {
  const at = { ms: 0 };
  return { at, clock: new GameClock(control, () => at.ms) };
}

test('a time control is written as in the tags of a record', () => {
  assert.deepEqual(parseControl('600+5'), { baseMs: 600000, incMs: 5000 });
  assert.deepEqual(parseControl('10+0.1'), { baseMs: 10000, incMs: 100 });
  assert.equal(formatControl(60000, 600), '60+0.6');
  for (const bad of ['none', '600', '', undefined, '1+-1', '5 + 3']) assert.equal(parseControl(bad), null);
});

test('time comes off, the increment is added, and going back goes back to the time of that move', () => {
  const tree = AnalysisTree.fromJPS(START_JPS);
  const { at, clock } = handClock('60+2');
  assert.deepEqual(clock.left(tree.root), { red_ms: 60000, black_ms: 60000 });

  clock.start(tree.root);
  at.ms = 4000;
  assert.deepEqual(clock.left(tree.root), { red_ms: 56000, black_ms: 60000 });
  const a = move(tree, tree.root, 'a3', 'a4');
  clock.press(tree.root, a);
  assert.deepEqual(a.timing, { time_ms: 4000, clock: { red_ms: 58000, black_ms: 60000 }, control: '60+2' });

  // Black thinks, stops (the engine is turned off, say), and goes on from there.
  clock.start(a);
  at.ms = 9000;
  clock.stop();
  at.ms = 100000;
  assert.equal(clock.left(a).black_ms, 55000);
  assert.deepEqual(timesAt(a), { red_ms: 58000, black_ms: 55000 }, 'the tree says the same without the clock');
  clock.start(a);
  at.ms = 101000;
  assert.deepEqual(clock.message(a), { red_ms: 58000, black_ms: 54000, red_inc_ms: 2000, black_inc_ms: 2000 });
  const b = move(tree, a, 'a6', 'a5');
  clock.press(a, b);
  assert.deepEqual(b.timing.clock, { red_ms: 58000, black_ms: 56000 });

  // Another first move starts from the full time, and the same move again keeps its times.
  const other = move(tree, tree.root, 'c3', 'c4');
  clock.press(tree.root, other);
  assert.equal(other.timing.clock.black_ms, 60000);
  const before = structuredClone(a.timing);
  clock.press(tree.root, a);
  assert.deepEqual(a.timing, before);
});

test('out of time: the side to move loses, until the clocks are restarted or changed', () => {
  const tree = AnalysisTree.fromJPS(START_JPS);
  const { at, clock } = handClock('5+0');
  const a = move(tree, tree.root, 'a3', 'a4');
  clock.press(tree.root, a);
  clock.start(a);
  at.ms = 4999;
  assert.equal(clock.expired, false);
  at.ms = 5000;
  assert.equal(clock.expired, true);
  assert.equal(clock.result(a), null, 'not while it runs');
  clock.stop();
  assert.deepEqual(clock.result(a), { outcome: 'red-win', reason: 'time' });
  assert.deepEqual(timeResult(a), clock.result(a));
  assert.equal(clock.left(a).black_ms, 0);

  // Another time control starts with its full time, and the first one is as it was.
  clock.setControl('60+0');
  assert.equal(clock.result(a), null);
  assert.equal(clock.left(a).black_ms, 60000);
  clock.setControl('5+0');
  assert.ok(clock.result(a));
  clock.reset(a);
  assert.equal(clock.result(a), null);
  assert.deepEqual(clock.left(a), { red_ms: 5000, black_ms: 5000 });
});

test('a game on the clock is saved with its times and its result, and loads with them', () => {
  const tree = AnalysisTree.fromJPS(START_JPS);
  const { at, clock } = handClock('30+1');
  clock.start(tree.root);
  at.ms = 1500;
  const a = move(tree, tree.root, 'a3', 'a4');
  clock.press(tree.root, a);
  clock.start(a);
  at.ms = 40000;
  clock.stop();
  const record = tree.toRecord('red');
  assert.deepEqual(validateRecord(record).errors, []);
  assert.equal(record.tags.time_control, '30+1');
  assert.deepEqual(record.annotations, [{ after: 1, visibility: 'red', time_ms: 1500, clock: { red_ms: 29500, black_ms: 30000 } }]);
  assert.deepEqual(record.result, { outcome: 'red-win', reason: 'time' });
  const back = AnalysisTree.fromRecord(record);
  assert.deepEqual(timesAt(back.current), { red_ms: 29500, black_ms: 30000 });
  assert.deepEqual(back.toRecord('red'), record);
});
