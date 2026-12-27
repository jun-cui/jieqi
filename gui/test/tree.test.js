import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import {
  Position, Game, START_JPS, RED, SeedStream, seededLayout, parsePoint, parseMoveCode, TYPE_LETTERS, UNKNOWN, validateRecord, redactRecord,
} from 'jieqi-standard';
import { GameTree, drawIdentity } from '../web/tree.js';
import { capturedPieces, scoreAt } from '../web/jieqi.js';

const P = parsePoint;
const T = (letter) => TYPE_LETTERS.indexOf(letter);
const readRecord = (name) => (
  JSON.parse(readFileSync(new URL(`../../standard/conformance/records/${name}`, import.meta.url), 'utf8')));

test('free analysis: chosen outcomes, and the views derived from them', () => {
  const tree = new GameTree();
  assert.equal(tree.hasLayout, false);
  const first = tree.outcomesOf(tree.root, P('h2'), P('e2'));
  assert.equal(first.capture, null);
  assert.equal(first.reveal.total, 15);
  assert.equal(first.reveal.dealt, 0);
  assert.throws(() => tree.play(tree.root, { from: P('h2'), to: P('e2') }), /reveal/);
  const a = tree.play(tree.root, { from: P('h2'), to: P('e2'), reveal: T('C') });
  assert.equal(a.entry.code, 'h2e2=C');
  assert.ok(tree.outcomesOf(a, P('b7'), P('b0')).capture.optional);
  const b = tree.play(a, { from: P('b7'), to: P('b0'), reveal: T('C'), captured: T('H') });
  assert.equal(b.entry.code, 'b7b0=C:H');
  assert.deepEqual(tree.codes(b, 'red'), ['h2e2=C', 'b7b0=C:?']);
  assert.deepEqual(tree.codes(b, 'black'), ['h2e2=C', 'b7b0=C:H']);
  assert.deepEqual(tree.codes(b, 'public'), ['h2e2=C', 'b7b0=C:?']);
  // The pools of each view match the conformance positions (spec 3, section 3.3).
  const board = 'xxxxgxxxx/9/7x1/x1x1x1x1x/9/9/X1X1X1X1X/1X2C4/9/XcXXGXXXX r';
  assert.equal(tree.viewGame(b, 'public').position.toJPS(), `${board} A2E2H2R2C1S5 a2e2h2r2c1s5 0 2`);
  assert.equal(tree.viewGame(b, 'black').position.toJPS(), `${board} A2E2H1R2C1S5 a2e2h2r2c1s5 0 2`);
  assert.equal(b.game.position.toJPS(), `${board} A2E2H1R2C1S5 a2e2h2r2c1s5 0 2`);
  assert.deepEqual(capturedPieces(tree.viewGame(b, 'red'))[RED], [{ type: 0, dark: true, round: 1 }], 'Red does not know what it lost');
  assert.equal(tree.viewGame(a, 'red'), a.game, 'nothing was kept from Red until then');
  // The engine is given the start and the moves in its own view.
  const msg = tree.enginePosition(b, 'red');
  assert.deepEqual(msg, { type: 'position', view: 'red', start: START_JPS, moves: ['h2e2=C', 'b7b0=C:?'] });
  assert.throws(() => tree.enginePosition(b, 'arbiter'), /layout/);
  // Leaving a capture unknown.
  const c = tree.play(a, { from: P('b7'), to: P('b0'), reveal: T('S'), captured: UNKNOWN });
  assert.equal(c.entry.code, 'b7b0=S:?');
  assert.equal(a.children.length, 2);
});

test('the score of a position is that of the view in use, or else of another', () => {
  const { root } = new GameTree();
  assert.equal(scoreAt(root, 'red'), null);
  root.evals.black = { score: { ev: 0.17 }, depth: 27, line: [] };
  assert.equal(scoreAt(root, 'red').ev, 0.17);
  root.evals.red = { score: { ev: 0.03 }, depth: 28, line: [] };
  assert.equal(scoreAt(root, 'red').ev, 0.03, 'not the one that came first');
  assert.equal(scoreAt(root, 'black').ev, 0.17);
});

test('known layout: outcomes come from it, and overrides re-deal consistently', () => {
  const start = Position.start();
  const tree = new GameTree(start.setLayout(seededLayout(start, 'demo')));
  assert.ok(tree.hasLayout);
  const a = tree.play(tree.root, { from: P('h2'), to: P('h9') });
  assert.equal(a.entry.code, 'h2h9=S:A', 'the demonstration game starts like this');
  // Override: suppose the Cannon-role piece had been a Chariot.
  const alt = tree.play(tree.root, { from: P('h2'), to: P('h9'), reveal: T('R') });
  assert.equal(alt.entry.code, 'h2h9=R:A');
  const b = tree.play(alt, { from: P('b7'), to: P('b0'), captured: T('C') });
  assert.match(b.entry.code, /^b7b0=[AEHRCS]:C$/);
  for (const node of [a, alt, b]) {
    const msg = tree.enginePosition(node, 'arbiter');
    assert.equal(msg.start.split(' ').length, 7);
    // The implied layout is consistent with every move: it replays as an arbiter game.
    const g = Game.fromMoves(Position.parse(msg.start), msg.moves);
    assert.equal(g.position.toJPS(), node.game.position.toJPS());
  }
  assert.throws(() => tree.play(b, { from: P('h9'), to: P('i9'), captured: UNKNOWN }), /every capture is known/);
  // The last dark piece can only be what it is.
  const last = new GameTree(Position.parse('3g5/9/9/9/9/9/X8/9/9/4G4 r S1 - 0 1 S'));
  assert.throws(() => last.playCode(last.root, 'a3a4=R'), /no other dark piece of Red is a R/);
  assert.equal(last.play(last.root, { from: P('a3'), to: P('a4') }).entry.code, 'a3a4=S');
});

test('records: an arbiter record loads with its layout and writes back unchanged', () => {
  const arbiter = readRecord('valid-arbiter.jgr');
  const tree = GameTree.fromRecord(arbiter);
  assert.ok(tree.hasLayout);
  assert.equal(tree.current.number, arbiter.moves.length);
  const back = tree.toRecord('arbiter');
  assert.deepEqual(back.moves, arbiter.moves);
  assert.equal(back.shuffle.layout, arbiter.shuffle.layout);
  assert.equal(back.shuffle.commitment, arbiter.shuffle.commitment, 'the opened shuffle is kept when it still verifies');
  assert.deepEqual(back.result, arbiter.result);
  for (const view of ['red', 'black', 'public']) {
    const r = tree.toRecord(view);
    assert.ok(validateRecord(r).ok, view);
    assert.deepEqual(r.moves, redactRecord(arbiter, view).moves);
  }
});

test('records: the shuffle is kept as loaded until a piece is dealt again', () => {
  for (const file of ['valid-arbiter.jgr', 'valid-without-salt.jgr', 'valid-without-commitment.jgr']) {
    const record = readRecord(file);
    const tree = GameTree.fromRecord(record);
    assert.deepEqual(tree.toRecord('arbiter').shuffle, record.shuffle, file);
    // Another identity for the first piece to move changes the layout.
    const first = tree.root.children[0];
    const other = TYPE_LETTERS[first.entry.reveal] === 'R' ? 'C' : 'R';
    const alt = tree.play(tree.root, { from: first.entry.from, to: first.entry.to, reveal: T(other) });
    tree.promote(alt);
    const { layout, ...rest } = tree.toRecord('arbiter').shuffle;
    assert.notEqual(layout, record.shuffle.layout, file);
    assert.deepEqual(rest, {}, file);
    assert.equal(tree.toRecord('public').shuffle, undefined, 'the commitment was to another layout');
  }
});

test('records: a public record loads in free mode and cannot be written as a player view it does not know', () => {
  const pub = readRecord('valid-public.jgr');
  const tree = GameTree.fromRecord(pub);
  assert.equal(tree.hasLayout, false);
  assert.ok(tree.toRecord('public'));
  assert.throws(() => tree.toRecord('red'), /unknown/);
  assert.throws(() => GameTree.fromRecord(readRecord('invalid-leaked-disclosure.jgr')), /not valid/);
});

test('records: a result the moves do not decide stays with the moves it was loaded with', () => {
  const record = { ...readRecord('valid-unfinished.jgr'), result: { outcome: 'black-win', reason: 'resignation' } };
  const tree = GameTree.fromRecord(record);
  assert.ok(tree.isAsLoaded());
  assert.deepEqual(tree.toRecord('public').result, record.result);
  // As many moves, but another last one: the resignation was in a game that is not this one.
  const last = tree.mainline().at(-1);
  const before = last.parent;
  tree.remove(last);
  const other = before.game.legalDecisions().map(parseMoveCode).find(({ from, to, move }) => {
    const { reveal, capture } = tree.outcomesOf(before, from, to);
    return !reveal && !capture && move !== last.entry.move;
  });
  tree.play(before, other);
  assert.equal(tree.mainline().length, record.moves.length);
  assert.equal(tree.isAsLoaded(), false);
  assert.equal(tree.result(), null);
  assert.equal(tree.toRecord('public').result, undefined);
  // Played again, the record's last move makes it the loaded game once more.
  tree.promote(tree.play(before, { from: last.entry.from, to: last.entry.to }));
  assert.ok(tree.isAsLoaded());
  assert.deepEqual(tree.toRecord('public').result, record.result);
});

test('records: comments, scores and tags are written and read again; empty tags are left out', () => {
  const tree = new GameTree();
  const a = tree.playCode(tree.root, 'h2e2=C');
  const b = tree.playCode(a, 'b7b0=C:?');
  a.comment = 'A quiet start.';
  tree.root.evals.red = { score: { ev: 0.52 }, depth: 7, line: ['h2e2=C'] };
  a.evals.black = { score: { ev: 0.4, kill: -3 }, depth: undefined, line: [] };
  b.evals.red = { score: { ev: 0.5 }, depth: 1, line: [] };
  const record = tree.toRecord('red', { red: 'Jun', black: '' });
  assert.deepEqual(record.tags, { red: 'Jun' });
  assert.deepEqual(record.annotations, [
    { after: 1, visibility: 'red', score: { ev: 0.52 }, depth: 7, line: ['h2e2=C'] },
    { after: 1, visibility: 'red', comment: 'A quiet start.' },
  ], 'not what Black knew, nor a score without a move');
  assert.deepEqual(GameTree.fromRecord(record).toRecord('red'), record);
});

test('variations: promote and remove', () => {
  const tree = new GameTree();
  const a = tree.playCode(tree.root, 'e0e1');
  const b = tree.playCode(tree.root, 'h2e2=S');
  const c = tree.playCode(b, 'e9e8');
  const d = tree.playCode(b, 'b7e7=S');
  assert.equal(tree.playCode(tree.root, 'e0e1'), a, 'the same move again is the same node');
  assert.deepEqual(tree.mainline(), [a]);
  // A variation of a variation becomes the main line at once.
  tree.promote(d);
  assert.deepEqual(tree.mainline(), [b, d]);
  assert.ok(tree.isOnMainline(d) && !tree.isOnMainline(c) && !tree.isOnMainline(a));
  tree.current = c;
  tree.remove(b);
  assert.equal(tree.current, tree.root);
  assert.deepEqual(tree.root.children, [a]);
});

test('chance outcomes are drawn with the odds of the pool', () => {
  const pool = new GameTree().outcomesOf(new GameTree().root, P('h2'), P('e2')).reveal;
  const stream = new SeedStream('odds');
  const drawn = new Map(pool.items.map(({ type }) => [type, 0]));
  const n = 15000;
  for (let i = 0; i < n; i++) {
    const type = drawIdentity(pool, stream);
    drawn.set(type, drawn.get(type) + 1);
  }
  for (const { type, count } of pool.items) {
    assert.ok(Math.abs(drawn.get(type) / n - count / pool.total) < 0.015, `${TYPE_LETTERS[type]}: ${drawn.get(type)} of ${n}`);
  }
});
