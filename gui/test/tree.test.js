import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import {
  Position, Game, START_JPS, seededLayout, parsePoint, parseMoveCode, TYPE_LETTERS, UNKNOWN, validateRecord, redactRecord,
} from 'jieqi-standard';
import { AnalysisTree } from '../web/tree.js';
import { capturedPieces } from '../web/jieqi.js';

const P = parsePoint;
const T = (l) => TYPE_LETTERS.indexOf(l);
const parseMoveCodeFrom = (code) => {
  const { from, to } = parseMoveCode(code);
  return { from, to };
};
const readRecord = (f) => JSON.parse(readFileSync(fileURLToPath(new URL(`../../standard/conformance/records/${f}`, import.meta.url)), 'utf8'));

test('free analysis: chosen outcomes, and the views derived from them', () => {
  const tree = AnalysisTree.fromJPS(START_JPS);
  assert.equal(tree.hasLayout, false);
  const info = tree.outcomeInfo(tree.root, P('h2'), P('e2'));
  assert.ok(info.moverDark && !info.targetDark);
  assert.equal(info.reveal.total, 15);
  assert.throws(() => tree.play(tree.root, { from: P('h2'), to: P('e2') }), /reveal/);
  const a = tree.play(tree.root, { from: P('h2'), to: P('e2'), reveal: T('C') });
  assert.equal(a.entry.code, 'h2e2=C');
  const capInfo = tree.outcomeInfo(a, P('b7'), P('b0'));
  assert.ok(capInfo.capture.allowUnknown);
  const b = tree.play(a, { from: P('b7'), to: P('b0'), reveal: T('C'), captured: T('H') });
  assert.equal(b.entry.code, 'b7b0=C:H');
  assert.deepEqual(tree.codes(b, 'red'), ['h2e2=C', 'b7b0=C:?']);
  assert.deepEqual(tree.codes(b, 'black'), ['h2e2=C', 'b7b0=C:H']);
  assert.deepEqual(tree.codes(b, 'public'), ['h2e2=C', 'b7b0=C:?']);
  // The pools of each view match the conformance positions (spec 3, section 3.3).
  assert.equal(tree.viewGame(b, 'public').position.toJPS(), 'xxxxgxxxx/9/7x1/x1x1x1x1x/9/9/X1X1X1X1X/1X2C4/9/XcXXGXXXX r A2E2H2R2C1S5 a2e2h2r2c1s5 0 2');
  assert.equal(tree.viewGame(b, 'black').position.toJPS(), 'xxxxgxxxx/9/7x1/x1x1x1x1x/9/9/X1X1X1X1X/1X2C4/9/XcXXGXXXX r A2E2H1R2C1S5 a2e2h2r2c1s5 0 2');
  assert.equal(b.game.position.toJPS(), 'xxxxgxxxx/9/7x1/x1x1x1x1x/9/9/X1X1X1X1X/1X2C4/9/XcXXGXXXX r A2E2H1R2C1S5 a2e2h2r2c1s5 0 2');
  const caps = capturedPieces(tree.viewGame(b, 'red'));
  assert.equal(caps[1].length, 1);
  assert.equal(caps[1][0].type, 0, 'Red does not know what it lost');
  // The engine is given the start and the moves in its own view.
  const msg = tree.enginePosition(b, 'red');
  assert.deepEqual(msg, { type: 'position', view: 'red', start: START_JPS, moves: ['h2e2=C', 'b7b0=C:?'] });
  assert.throws(() => tree.enginePosition(b, 'arbiter'), /layout/);
  // Leaving a capture unknown.
  const c = tree.play(a, { from: P('b7'), to: P('b0'), reveal: T('S'), captured: UNKNOWN });
  assert.equal(c.entry.code, 'b7b0=S:?');
  assert.equal(a.children.length, 2);
});

test('known layout: outcomes come from it, and overrides re-deal consistently', () => {
  const start = Position.parse(START_JPS);
  start.setLayout(seededLayout(Position.parse(START_JPS), 'demo'));
  const tree = new AnalysisTree({ start });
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
  assert.throws(() => tree.play(b, { from: P('h9'), to: P('i9'), captured: UNKNOWN }), /./);
});

test('records: an arbiter record loads with its layout and writes back unchanged', () => {
  const arbiter = readRecord('valid-arbiter.jgr');
  const tree = AnalysisTree.fromRecord(arbiter);
  assert.ok(tree.hasLayout);
  assert.equal(tree.current.ply, arbiter.moves.length);
  const back = tree.toRecord('arbiter', { includeEvals: false, includeComments: false });
  assert.deepEqual(back.moves, arbiter.moves);
  assert.equal(back.shuffle.layout, arbiter.shuffle.layout);
  assert.equal(back.shuffle.commitment, arbiter.shuffle.commitment, 'the opened shuffle is kept when it still verifies');
  assert.deepEqual(back.result, arbiter.result);
  for (const view of ['red', 'black', 'public']) {
    const r = tree.toRecord(view, { includeEvals: false, includeComments: false });
    assert.ok(validateRecord(r).ok, view);
    assert.deepEqual(r.moves, redactRecord(arbiter, view).moves);
  }
});

test('records: the shuffle is kept as loaded until a piece is dealt again', () => {
  for (const file of ['valid-arbiter.jgr', 'valid-without-salt.jgr', 'valid-without-commitment.jgr']) {
    const record = readRecord(file);
    const tree = AnalysisTree.fromRecord(record);
    assert.deepEqual(tree.toRecord('arbiter').shuffle, record.shuffle, file);
    // Another identity for the first piece to move changes the layout.
    const first = tree.root.children[0];
    const other = TYPE_LETTERS[first.entry.reveal] === 'R' ? 'C' : 'R';
    const alt = tree.play(tree.root, { from: first.entry.from, to: first.entry.to, reveal: T(other) });
    tree.promote(alt);
    const { layout, ...rest } = tree.toRecord('arbiter').shuffle;
    assert.notEqual(layout, record.shuffle.layout, file);
    assert.deepEqual(rest, {}, file);
  }
});

test('records: a public record loads in free mode and cannot be written as a player view it does not know', () => {
  const pub = readRecord('valid-public.jgr');
  const tree = AnalysisTree.fromRecord(pub);
  assert.equal(tree.hasLayout, false);
  assert.ok(tree.toRecord('public'));
  assert.throws(() => tree.toRecord('red'), /unknown/);
  assert.throws(() => AnalysisTree.fromRecord(readRecord('invalid-leaked-disclosure.jgr')), /not valid/);
});

test('records: a result the moves do not decide stays with the moves it was loaded with', () => {
  const record = { ...readRecord('valid-unfinished.jgr'), result: { outcome: 'black-win', reason: 'resignation' } };
  const tree = AnalysisTree.fromRecord(record);
  assert.ok(tree.sameAsLoaded());
  assert.deepEqual(tree.toRecord('public').result, record.result);
  // As many moves, but another last one: the resignation was in a game that is not this one.
  const last = tree.mainline().at(-1);
  const before = last.parent;
  tree.remove(last);
  const other = before.game.legalDecisions().map(parseMoveCodeFrom).find(({ from, to }) => {
    const info = tree.outcomeInfo(before, from, to);
    return !info.reveal && !info.capture && !(from === last.entry.from && to === last.entry.to);
  });
  tree.play(before, other);
  assert.equal(tree.mainline().length, record.moves.length);
  assert.equal(tree.sameAsLoaded(), false);
  assert.equal(tree.toRecord('public').result, undefined);
  // Played again, the record's last move makes it the loaded game once more.
  tree.promote(tree.play(before, { from: last.entry.from, to: last.entry.to }));
  assert.ok(tree.sameAsLoaded());
  assert.deepEqual(tree.toRecord('public').result, record.result);
});

test('variations: promote and remove', () => {
  const tree = AnalysisTree.fromJPS(START_JPS);
  const a = tree.play(tree.root, { from: P('e0'), to: P('e1') });
  const b = tree.play(tree.root, { from: P('h2'), to: P('e2'), reveal: T('S') });
  assert.equal(tree.root.children[0], a);
  tree.promote(b);
  assert.equal(tree.root.children[0], b);
  tree.goTo(a);
  tree.remove(a);
  assert.equal(tree.current, tree.root);
  assert.deepEqual(tree.root.children, [b]);
});
