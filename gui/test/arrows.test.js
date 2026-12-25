import { test } from 'node:test';
import assert from 'node:assert/strict';
import { parsePoint } from 'jieqi-standard';
import { bestMove, engineArrows } from '../web/arrows.js';

const move = (code) => ({ from: parsePoint(code.slice(0, 2)), to: parsePoint(code.slice(2)) });
const out = (...lines) => ({ candidates: [], iterations: lines.map((line) => ({ line })) });

test('the best move is the first candidate, or else begins the newest line', () => {
  assert.deepEqual(bestMove(out(['i3i4=S', 'a6a5=S'], ['h2e2=C'])), move('i3i4'));
  assert.deepEqual(bestMove({ candidates: [{ move: 'h2e2' }, { move: 'b0c2' }], iterations: [{ line: ['b0c2=S'] }] }), move('h2e2'));
  for (const nothing of [null, out(), out([]), out(['nonsense'])]) assert.equal(bestMove(nothing), null);
});

test('engines that agree share an arrow', () => {
  const arrows = engineArrows([
    { color: 0, best: move('i3i4') },
    { color: 1, best: move('h2e2') },
    { color: 2, best: move('i3i4') },
    { color: 3, best: null },
  ]);
  assert.deepEqual(arrows, [{ ...move('h2e2'), colors: ['c1'] }, { ...move('i3i4'), colors: ['c0', 'c2'] }]);
});

test('of two moves along the same line the shorter lies on top', () => {
  const arrows = engineArrows([{ color: 0, best: move('a0a1') }, { color: 1, best: move('a0a4') }]);
  assert.deepEqual(arrows.map((a) => a.colors), [['c1'], ['c0']]);
});
