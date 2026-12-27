import { test } from 'node:test';
import assert from 'node:assert/strict';
import { parsePoint } from 'jieqi-standard';
import { engineArrows } from '../web/arrows.js';

const move = (code) => ({ from: parsePoint(code.slice(0, 2)), to: parsePoint(code.slice(2)) });

test('engines that agree share an arrow', () => {
  const arrows = engineArrows([
    { color: 0, best: move('i3i4') },
    { color: 1, best: move('h2e2') },
    { color: 2, best: move('i3i4') },
  ]);
  assert.deepEqual(arrows, [{ ...move('h2e2'), colors: ['c1'] }, { ...move('i3i4'), colors: ['c0', 'c2'] }]);
});

test('of two moves along the same line the shorter lies on top', () => {
  const arrows = engineArrows([{ color: 0, best: move('a0a1') }, { color: 1, best: move('a0a4') }]);
  assert.deepEqual(arrows.map((a) => a.colors), [['c1'], ['c0']]);
});
