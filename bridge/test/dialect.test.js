import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  Position, Game, START_JPS, RED, BLACK, CANNON, HORSE, SOLDIER, CHARIOT, UNKNOWN, SeedStream, uniformInt,
  parsePoint, seededLayout, viewCode, parseRuleset,
} from 'jieqi-standard';
import {
  FEN_VIEWS, toFen, fenToJps, toToken, positionCommand, decisionOf, parseInfo, goCommand, evFromScore, lineFromUci, isPikafishFamily,
} from '../dialect.js';
import { parseOption, jepOptionName, jepOptionSpec, namedOptions, setOptionCommand } from '../options.js';
import { tokenToCode } from './tokens.js';

const P = parsePoint;
const START_FEN = 'xxxxkxxxx/9/1x5x1/x1x1x1x1x/9/9/X1X1X1X1X/1X5X1/9/XXXXKXXXX w R2A2C2P5N2B2r2a2c2p5n2b2 0 1';

test('positions: the start, and a position after a hidden capture, as the dialect writes them', () => {
  assert.equal(toFen(Position.start()), START_FEN);
  // Spec 3, section 7: after h2e2=C b7b0=C:? as a spectator sees it.
  const pos = Position.parse('xxxxgxxxx/9/7x1/x1x1x1x1x/9/9/X1X1X1X1X/1X2C4/9/XcXXGXXXX r A2E2H2R2C1S5 a2e2h2r2c1s5 0 2');
  assert.equal(toFen(pos), 'xxxxkxxxx/9/7x1/x1x1x1x1x/9/9/X1X1X1X1X/1X2C4/9/XcXXKXXXX w R2A2C1P5N2B2r2a2c1p5n2b2 0 2');
  const bare = Position.parse('R3g4/R8/9/9/9/9/9/9/9/3G5 b - - 0 1');
  assert.equal(toFen(bare), 'R3k4/R8/9/9/9/9/9/9/9/3K5 b - 0 1');
  for (const p of [Position.start(), pos, bare]) assert.equal(fenToJps(toFen(p)), p.toJPS());
});

test('positions: what engines print back is read leniently', () => {
  // AB-JChess and jqe print "r" or pools in their own order; a missing count is no count.
  assert.equal(fenToJps('xxxxkxxxx/9/1x5x1/x1x1x1x1x/9/9/X1X1X1X1X/1X5X1/9/XXXXKXXXX w r2a2c2p5n2b2R2A2C2P5N2B2 0 1'), START_JPS);
  assert.equal(fenToJps('R3k4/R8/9/9/9/9/9/9/9/3K5 b - 7 12'), 'R3g4/R8/9/9/9/9/9/9/9/3G5 b - - 7 12');
  assert.equal(fenToJps('R3k4/R8/9/9/9/9/9/9/9/3K5 b  0 83'), 'R3g4/R8/9/9/9/9/9/9/9/3G5 b - - 0 83', "Pikafish's empty pool field");
  assert.throws(() => fenToJps('xxxxkxxxx/9 w Q2 0 1'), /piece letter|cannot be in a pool/);
  assert.throws(() => fenToJps('R3k4/R8/9/9/9/9/9/9/9/3K5 x - 0 1'), /side to move/);
  assert.throws(() => fenToJps('R3k4/R8/9/9/9/9/9/9/9/3K5 w K1 0 1'), /cannot be in a pool/);
  assert.throws(() => fenToJps('R3k4/R8/9/9/9/9/9/9/9/3K5 w R2? 0 1'), /not a pool field/);
  assert.throws(() => fenToJps('nothing'), /side to move/);
});

test('moves: every kind of token, with and without the padding of lone reveals', () => {
  const cases = [
    [{ side: RED, from: P('h2'), to: P('e2'), reveal: CANNON, captured: 0 }, 'h2e2C', 'h2e2Cx'],
    [{ side: BLACK, from: P('h7'), to: P('e7'), reveal: HORSE, captured: 0 }, 'h7e7n', 'h7e7nx'],
    [{ side: BLACK, from: P('b7'), to: P('b0'), reveal: CANNON, captured: HORSE }, 'b7b0cN', 'b7b0cN'],
    [{ side: BLACK, from: P('b7'), to: P('b0'), reveal: CANNON, captured: UNKNOWN }, 'b7b0c', 'b7b0cx'],
    [{ side: RED, from: P('a5'), to: P('a6'), reveal: 0, captured: SOLDIER }, 'a5a6p', 'a5a6p'],
    [{ side: RED, from: P('a5'), to: P('a6'), reveal: 0, captured: UNKNOWN }, 'a5a6', 'a5a6'],
    [{ side: RED, from: P('e0'), to: P('e1'), reveal: 0, captured: 0 }, 'e0e1', 'e0e1'],
    [{ side: RED, from: P('b2'), to: P('b9'), reveal: CHARIOT, captured: CHARIOT }, 'b2b9Rr', 'b2b9Rr'],
  ];
  for (const [entry, plain, padded] of cases) {
    assert.equal(toToken(entry), plain);
    assert.equal(toToken(entry, { padReveals: true }), padded);
  }
  assert.equal(decisionOf('h2e2Cx'), 'h2e2');
  assert.equal(decisionOf('(none)'), null);
  assert.equal(decisionOf('0000'), null);
  assert.equal(decisionOf('a0a0'), null);
});

test('moves: random games read back exactly, in every view, padded or not', () => {
  for (const rules of ['jieqi', 'jieqi+open-capture']) {
    for (let g = 0; g < 12; g++) {
      const random = new SeedStream(`bridge-${g}`);
      const start = Position.start();
      const arbiter = new Game(Position.start().setLayout(seededLayout(start, `bridge-${g}`)), { rules });
      const views = Object.fromEntries(FEN_VIEWS.map((v) => [v, new Game(Position.start(), { rules })]));
      for (let n = 0; n < 160 && !arbiter.result; n++) {
        const moves = arbiter.legalDecisions();
        const entry = arbiter.play(moves[uniformInt(random, moves.length)]);
        for (const [view, game] of Object.entries(views)) {
          const code = viewCode(entry, view, parseRuleset(rules));
          const before = game.position.clone();
          const seen = game.play(code);
          for (const padReveals of [false, true]) {
            assert.equal(tokenToCode(toToken(seen, { padReveals }), before), code, `${rules} game ${g} move ${n + 1} ${view}`);
          }
          assert.equal(fenToJps(toFen(game.position)), game.position.toJPS());
        }
      }
    }
  }
});

test('positions: a game is sent from its start, with every move', () => {
  const game = new Game(Position.start());
  assert.equal(positionCommand(game, { padReveals: false }), `position fen ${START_FEN}`);
  for (const code of ['h2e2=C', 'b7b0=C:?', 'h0g2=R', 'b0b1']) game.play(code);
  assert.equal(positionCommand(game, { padReveals: false }), `position fen ${START_FEN} moves h2e2C b7b0c h0g2R b0b1`);
  assert.equal(positionCommand(game, { padReveals: true }), `position fen ${START_FEN} moves h2e2Cx b7b0cx h0g2Rx b0b1`);
});

test('moves: tokens that do not fit the position are refused', () => {
  const pos = Position.start();
  assert.throws(() => tokenToCode('h2e2', pos), /identity must follow/);
  assert.throws(() => tokenToCode('h2e2c', pos), /identity must follow/);
  assert.throws(() => tokenToCode('h2e2CN', pos), /no dark piece was captured/);
  assert.throws(() => tokenToCode('h2', pos), /not a move/);
  // A dark piece taken without a word about it: the holder was not told.
  assert.equal(tokenToCode('b2b9C', pos), 'b2b9=C:?');
  assert.equal(tokenToCode('b2b9Cx', pos), 'b2b9=C:?');
  assert.equal(tokenToCode('b2b9Cr', pos), 'b2b9=C:R');
});

test('info lines, as Pikafish, AB-JChess and jqe write them', () => {
  const pikafish = 'info depth 8 seldepth 5 multipv 1 score cp 226 nodes 3633691 nps 3285434 hashfull 897 tbhits 0 time 1106 pv c0e2 e6e5';
  assert.deepEqual(parseInfo(pikafish), {
    depth: 8, multipv: 1, score: { cp: 226 }, nodes: 3633691, nps: 3285434, time: 1106, pv: ['c0e2', 'e6e5'],
  });
  const bound = 'info depth 13 seldepth 17 multipv 1 score cp -79 upperbound nodes 1626137 nps 1622891 hashfull 216 time 1002 pv i3i4';
  assert.deepEqual(parseInfo(bound), {
    depth: 13, multipv: 1, nodes: 1626137, nps: 1622891, time: 1002, pv: ['i3i4'],
  }, 'a bound is not a score');
  assert.deepEqual(parseInfo('info depth 30 score mate -3 nodes 5 time 1 pv a0a1').score, { mate: -3 });
  assert.deepEqual(parseInfo('info string ISA tier x86-64-avx512icl'), { string: 'ISA tier x86-64-avx512icl' });
  assert.deepEqual(parseInfo('info depth 9 currmove h2e2 currmovenumber 3'), { depth: 9 });
  assert.deepEqual(parseInfo('info depth 2 multipv 1 score cp 120 lowerbound nodes 30 time 2 pv').pv, []);
});

test('options: UCI lines, JEP names and specs, and the commands that set them', () => {
  const opts = [
    'option name Debug Log File type string default ',
    'option name Hash type spin default 16 min 1 max 33554432',
    'option name Clear Hash type button',
    'option name EvalFile type string default <empty>',
    'option name ChaseRule type combo default default var none var default var skyrule',
    'option name NNUEQuant type check default true',
    'option name Move Overhead type spin default 10 min 0 max 5000',
  ].map(parseOption);
  assert.deepEqual(opts[0], { name: 'Debug Log File', type: 'string', vars: [], default: '' });
  assert.deepEqual(opts[1], { name: 'Hash', type: 'spin', vars: [], default: '16', min: 1, max: 33554432 });
  assert.deepEqual(opts[2], { name: 'Clear Hash', type: 'button', vars: [] });
  assert.equal(opts[3].default, '');
  assert.deepEqual(opts[4], { name: 'ChaseRule', type: 'combo', vars: ['none', 'default', 'skyrule'], default: 'default' });
  assert.deepEqual(opts.map((o) => jepOptionName(o.name)),
    ['debug_log_file', 'hash_mb', 'clear_hash', 'eval_file', 'chase_rule', 'nnue_quant', 'move_overhead']);
  assert.equal(jepOptionName('Threads'), 'threads');
  assert.equal(jepOptionName('UCI_ShowWDL'), 'uci_show_wdl');
  assert.equal(jepOptionName('3Fold'), 'x_3_fold');
  assert.deepEqual(jepOptionSpec('hash_mb', opts[1]),
    { name: 'hash_mb', kind: 'integer', default: 16, label: 'Hash', min: 1, max: 33554432 });
  assert.deepEqual(jepOptionSpec('chase_rule', opts[4]),
    { name: 'chase_rule', kind: 'choice', default: 'default', choices: ['none', 'default', 'skyrule'], label: 'ChaseRule' });
  assert.deepEqual(jepOptionSpec('nnue_quant', opts[5]),
    { name: 'nnue_quant', kind: 'boolean', default: true, label: 'NNUEQuant' });
  assert.deepEqual(jepOptionSpec('clear_hash', opts[2]), { name: 'clear_hash', kind: 'action', label: 'Clear Hash' });
  assert.equal(parseOption('option Hash'), null);

  // Names stay apart, from each other and from the bridge's own; what a host has no use for is left out.
  const named = namedOptions([...opts, ...['Clear-Hash', 'MultiPV', 'move_overhead_ms'].map((name) => ({ name, type: 'button' })),
    { name: 'Odd', type: 'color' }], 'move_overhead_ms');
  assert.deepEqual([...named.keys()], ['debug_log_file', 'hash_mb', 'clear_hash', 'eval_file', 'chase_rule', 'nnue_quant', 'move_overhead',
    'clear_hash_2', 'move_overhead_ms_2']);

  assert.equal(setOptionCommand(opts[1], 64), 'setoption name Hash value 64');
  assert.equal(setOptionCommand(opts[1], '128'), 'setoption name Hash value 128');
  assert.throws(() => setOptionCommand(opts[1], 0), /from 1 to/);
  assert.throws(() => setOptionCommand(opts[1], 1.5), /whole number/);
  assert.equal(setOptionCommand(opts[2], null), 'setoption name Clear Hash');
  assert.equal(setOptionCommand(opts[3], 'C:\\nets\\it014.jqn'), 'setoption name EvalFile value C:\\nets\\it014.jqn');
  assert.equal(setOptionCommand(opts[3], ''), 'setoption name EvalFile value <empty>');
  assert.throws(() => setOptionCommand(opts[3], 'a\nb'), /line break/);
  assert.equal(setOptionCommand(opts[4], 'skyrule'), 'setoption name ChaseRule value skyrule');
  assert.throws(() => setOptionCommand(opts[4], 'tiantian'), /one of/);
  assert.equal(setOptionCommand(opts[5], false), 'setoption name NNUEQuant value false');
  assert.throws(() => setOptionCommand(opts[5], 'yes'), /true or false/);
  assert.throws(() => setOptionCommand({ name: 'Odd', type: 'color' }, 'red'), /does not know/);
});

test('go: limits, clocks less the overhead of the side to move, searchmoves', () => {
  assert.equal(goCommand({ limits: { time_ms: 1000 } }, { turn: RED, overheadMs: 30 }), 'go movetime 970');
  assert.equal(goCommand({ limits: { depth: 12, nodes: 50000 } }, { turn: RED }), 'go depth 12 nodes 50000');
  const clock = { red_ms: 60000, black_ms: 59000, red_inc_ms: 600, black_inc_ms: 600 };
  assert.equal(goCommand({ clock }, { turn: BLACK, overheadMs: 30 }),
    'go wtime 60000 btime 58970 winc 600 binc 600');
  assert.equal(goCommand({ clock: { red_ms: 10, black_ms: 5000 } }, { turn: RED, overheadMs: 30 }),
    'go wtime 1 btime 5000 winc 0 binc 0');
  assert.equal(goCommand({ infinite: true, limits: { depth: 3 } }, { turn: RED }), 'go infinite');
  assert.equal(goCommand({}, { turn: RED, overheadMs: 30 }), 'go movetime 970');
  assert.equal(goCommand({ limits: { time_ms: 500 } }, { turn: RED, searchmoves: ['a0a1', 'e0e1'] }),
    'go movetime 500 searchmoves a0a1 e0e1');
});

test('scores: expected scores from cp and mate scores', () => {
  assert.equal(evFromScore({ cp: 0 }, 430), 0.5);
  assert.equal(evFromScore({ cp: 430 }, 430), 0.7311);
  assert.equal(evFromScore({ cp: -430 }, 430), 0.2689);
  assert.equal(evFromScore({ mate: 3 }, 430), 1);
  assert.equal(evFromScore({ mate: -2 }, 430), 0);
  assert.equal(evFromScore(undefined, 430), null);
});

test('main lines: outcome codes with the likeliest reveals, up to the first illegal move', () => {
  const start = Position.start();
  assert.deepEqual(lineFromUci(['h2e2', 'h7e7', 'b2b9'], start), ['h2e2=S', 'h7e7=S', 'b2b9=S:?']);
  assert.deepEqual(lineFromUci(['h2e2R', 'h7e7'], start), ['h2e2=R', 'h7e7=S'], 'an identity the engine names is kept');
  assert.deepEqual(lineFromUci(['h2e2x', 'h7e7Q'], start), ['h2e2=S', 'h7e7=S'], 'a letter that is none of its identities is not');
  assert.deepEqual(lineFromUci(['h2e2', 'e2e9'], start), ['h2e2=S'], 'a line stops at a move that is not legal');
  assert.deepEqual(lineFromUci([], start), []);
});

test('the Pikafish family is told apart by name', () => {
  assert.ok(isPikafishFamily('Pikafish 2026-12-17'));
  assert.ok(isPikafishFamily('PikaJieQi'));
  assert.ok(!isPikafishFamily('AB JChess 2.1'));
  assert.ok(!isPikafishFamily('jqe 0.1'));
});
