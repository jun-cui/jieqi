import { test } from 'node:test';
import assert from 'node:assert/strict';
import { scoreSummary, pairSummary, eloFromScore, scoreFromElo, sprt, summarize } from '../web/stats.js';

test('score, Elo and the likelihood of superiority', () => {
  const s = scoreSummary([1, 1, 1, 0.5, 0]);
  assert.deepEqual([s.W, s.D, s.L], [3, 1, 1]);
  assert.equal(s.score, 0.7);
  assert.ok(Math.abs(eloFromScore(0.75) - 190.85) < 0.1);
  assert.ok(Math.abs(scoreFromElo(eloFromScore(0.62)) - 0.62) < 1e-9);
  assert.ok(s.lo < s.elo && s.elo < s.hi);
  assert.ok(s.los > 0.8 && s.los < 1);
  assert.equal(scoreSummary([0.5, 0.5]).los, 0.5);
});

test('a sweep still has an interval', () => {
  const sweep = scoreSummary(Array(12).fill(1));
  assert.ok(sweep.lo > 150 && sweep.lo < 250, `lower bound ${sweep.lo}`);
  const draws = scoreSummary(Array(12).fill(0.5));
  assert.ok(draws.lo < -100 && draws.hi > 100);
});

test('pairs: the pentanomial counts, incomplete pairs left out', () => {
  const p = pairSummary([
    { pair: 0, scoreA: 1 }, { pair: 0, scoreA: 0 },
    { pair: 1, scoreA: 1 }, { pair: 1, scoreA: 0.5 },
    { pair: 2, scoreA: 1 },
  ]);
  assert.equal(p.n, 2);
  assert.deepEqual(p.counts, [0, 0, 1, 1, 0]);
  assert.equal(p.score, 0.625);
});

test('SPRT: undecided early, then decides either way', () => {
  const bounds = { elo0: 0, elo1: 10 };
  const few = sprt(scoreSummary([1, 1, 1]), bounds);
  assert.equal(few.decision, null, 'three wins decide nothing');
  assert.ok(Math.abs(few.bound - Math.log(19)) < 1e-9);
  // 60% over 1000 games: about +70 Elo, far above 10.
  const strong = sprt(scoreSummary([...Array(500).fill(1), ...Array(200).fill(0.5), ...Array(300).fill(0)]), bounds);
  assert.equal(strong.decision, 'H1');
  // 45% over 1000 games: below 0.
  const weak = sprt(scoreSummary([...Array(350).fill(1), ...Array(200).fill(0.5), ...Array(450).fill(0)]), bounds);
  assert.equal(weak.decision, 'H0');
});

test('the match summary', () => {
  const A = { moves: 40, depth: 400, depthN: 40, nodes: 4e5, nodesN: 40, ms: 200 };
  const results = [
    { pair: 0, scoreA: 1, outcome: 'red-win', reason: 'kill', plies: 80, search: { A } },
    { pair: 0, scoreA: 0.5, outcome: 'draw', reason: 'repetition', plies: 120, search: {} },
  ];
  const s = summarize(results, { openings: 'paired', sprt: { elo0: 0, elo1: 5 } });
  assert.equal(s.games.n, 2);
  assert.equal(s.pairs.n, 1);
  assert.equal(s.elo, s.pairs);
  assert.deepEqual(s.reasons, { kill: 1, repetition: 1 });
  assert.equal(s.search.A.depth, 10);
  assert.equal(s.search.A.nodes, 1e4);
  assert.equal(s.colors.red, 1);
  assert.equal(s.sprt.decision, null);
  // Without a whole pair the Elo difference comes from the games, but the test waits for one.
  const early = summarize(results.slice(0, 1), { openings: 'paired', sprt: { elo0: 0, elo1: 5 } });
  assert.equal(early.elo, early.games);
  assert.equal(early.sprt.llr, 0);
});
