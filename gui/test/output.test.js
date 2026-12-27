import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Position, parsePoint } from 'jieqi-standard';
import { SearchOutput } from '../web/output.js';

const search = { node: {}, view: 'red', mode: 'analysis' };
const output = () => new SearchOutput(search, Position.start());
const move = (code) => ({ from: parsePoint(code.slice(0, 2)), to: parsePoint(code.slice(2)) });

test('one entry per completed depth, the newest first', () => {
  const out = output();
  assert.equal(out.best, null);
  out.add({ nps: 5000 });
  assert.equal(out.nps, 5000);
  const first = out.add({ depth: 1, score: { ev: 0.5 }, line: ['i3i4=S', 'a6a5=S'], time_ms: 3 });
  assert.deepEqual(first, { depth: 1, score: { ev: 0.5 }, line: ['i3i4=S', 'a6a5=S'], time_ms: 3, nps: undefined });
  out.add({ depth: 2, score: { ev: 0.6 }, line: ['h2e2=C'] });
  out.add({ depth: 2, score: { ev: 0.7, kill: 2 }, line: ['h2h9=S:?', 'not a move', 'a0a1'] });
  assert.deepEqual(out.iterations.map((x) => [x.depth, x.score.ev, x.line.length]), [[2, 0.7, 1], [1, 0.5, 2]]);
  assert.deepEqual(out.best, move('h2h9'));
  assert.equal(out.add({ depth: 3, score: { ev: 7 } }), null, 'that is no score');
  assert.ok(out.isOf(search) && !out.isOf({ ...search, mode: 'play' }));
});

test('candidates come sorted by reveal, without what cannot be shown, and the first is the best move', () => {
  const out = output();
  out.add({
    depth: 1, score: { ev: 0.5 }, line: ['b0c2=S'],
    candidates: [
      { move: 'h2e2', ev: 0.51, reveals: [{ as: 'S', p: 0.3, ev: 0.6 }, { as: 'A', p: 0.1, ev: 0.4 }, { as: '?', p: 1, ev: 0.4 }, null] },
      { move: 'nonsense', ev: 0.4 },
      { move: 'b0c2', ev: 0.4, line: ['b0c2=S', 'a6a5=S'] },
      null,
    ],
  });
  assert.deepEqual(out.best, move('h2e2'));
  assert.deepEqual(out.candidates.map((c) => c.line), [['h2e2'], ['b0c2=S', 'a6a5=S']]);
  assert.deepEqual(out.candidates[0].reveals.map((r) => [r.type, r.score.ev]), [[2, 0.4], [7, 0.6]]);
});

test('after a pause the shallower depths come again and are no news', () => {
  const out = output();
  for (const depth of [1, 2, 3]) out.add({ depth, score: { ev: 0.5 }, line: [] });
  out.resume();
  assert.equal(out.add({ depth: 2, score: { ev: 0.1 }, line: [] }), null);
  assert.ok(out.add({ depth: 3, score: { ev: 0.2 }, line: [] }));
  assert.deepEqual(out.iterations.map((x) => x.score.ev), [0.2, 0.5, 0.5]);
});
