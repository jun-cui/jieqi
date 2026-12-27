import { test } from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, writeFileSync, existsSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { Position, Game, START_JPS } from 'jieqi-standard';
import { EngineProcess } from '../../shared/server/engine-process.js';
import { toFen } from '../dialect.js';
import { readConfig } from '../engine.js';

const HERE = dirname(fileURLToPath(import.meta.url));
const BRIDGE = join(HERE, '..', 'uci.js');
const FAKE = join(HERE, 'fake-uci.js');
const START_FEN = toFen(Position.start());

/** The bridge in front of the fake engine; `sent()` is every line the fake engine was sent. */
function start(t, extra = []) {
  const dir = mkdtempSync(join(tmpdir(), 'jieqi-bridge-'));
  const log = join(dir, 'uci.log');
  const proc = new EngineProcess({
    command: process.execPath,
    args: [BRIDGE, '--program', process.execPath, ...extra, '--', FAKE],
    env: { ...process.env, FAKE_UCI_LOG: log },
  }, { label: 'bridge' });
  t.after(async () => {
    await proc.quit(1000);
    rmSync(dir, { recursive: true, force: true });
  });
  const sent = () => (existsSync(log) ? readFileSync(log, 'utf8').trim().split('\n') : []);
  return { proc, sent };
}

async function hello(proc) {
  proc.send({ type: 'hello', protocol: 'jep', host: { name: 'bridge tests' } });
  return proc.expect((m) => m.type === 'hello', 10000);
}

const isMove = (id) => (m) => (m.type === 'move' || m.type === 'resign') && m.id === id;

test('hello: who the engine is, the views and rules it can play, and its options in JEP names', async (t) => {
  const { proc } = start(t);
  const h = await hello(proc);
  assert.equal(h.protocol, 'jep');
  assert.equal(h.engine.name, 'Fake 1.0');
  assert.equal(h.engine.author, 'the bridge tests');
  assert.equal(h.engine.x_protocol, 'uci');
  assert.deepEqual(h.views, ['red', 'black', 'public']);
  assert.deepEqual(h.rules, ['jieqi', 'jieqi+open-capture']);
  assert.deepEqual(h.features, ['line', 'candidates']);
  const names = h.options.map((o) => o.name);
  assert.deepEqual(names, ['threads', 'hash_mb', 'clear_hash', 'eval_file', 'mode', 'move_overhead_ms']);
  assert.deepEqual(h.options.find((o) => o.name === 'mode'), {
    name: 'mode', kind: 'choice', default: 'normal', choices: ['normal', 'none', 'crash', 'losing', 'forgetful'], label: 'Mode',
  });
});

test('options reach the engine by their UCI names; values it cannot take are refused', async (t) => {
  const { proc, sent } = start(t);
  await hello(proc);
  proc.send({ type: 'option', name: 'threads', value: 4 });
  proc.send({ type: 'option', name: 'clear_hash', value: null });
  proc.send({ type: 'option', name: 'hash_mb', value: 0 });
  proc.send({ type: 'option', name: 'multi_pv', value: 2 });
  proc.send({ type: 'option', name: 'move_overhead_ms', value: 50 });
  proc.send({ type: 'ping', id: 'p' });
  await proc.expect((m) => m.type === 'pong' && m.id === 'p');
  const errors = proc.drain((m) => m.type === 'error');
  assert.deepEqual(errors.map((e) => e.code), ['bad-option', 'bad-option']);
  assert.match(errors[0].message, /Hash must be from 1/);
  assert.match(errors[1].message, /unknown option "multi_pv"/);
  const lines = sent();
  assert.ok(lines.includes('setoption name Threads value 4'));
  assert.ok(lines.includes('setoption name Clear Hash'));
  assert.ok(!lines.some((l) => l.startsWith('setoption name Hash')));
});

test('a search: the whole game in the engine\'s view, the limits, and the answer in JEP', async (t) => {
  const { proc, sent } = start(t);
  await hello(proc);
  proc.send({ type: 'newgame', rules: 'jieqi', side: 'black' });
  proc.send({ type: 'position', view: 'black', start: START_JPS, moves: ['h2e2=C'] });
  proc.send({ type: 'play', move: 'b7b0=C:H' });
  proc.send({ type: 'play', move: 'h0g2=R' });
  proc.send({ type: 'go', id: 'g1', limits: { time_ms: 100 } });
  const move = await proc.expect(isMove('g1'));
  const infos = proc.drain((m) => m.type === 'info' && m.id === 'g1');
  const lines = sent();
  assert.ok(lines.includes(`position fen ${START_FEN} moves h2e2C b7b0cN h0g2R`), lines.join('\n'));
  assert.ok(lines.includes('go movetime 70'));
  const scored = infos.find((i) => i.score);
  assert.equal(scored.depth, 1);
  assert.equal(scored.score.ev, Math.round(10000 / (1 + Math.exp(-90 / 430))) / 10000);
  assert.equal(scored.x_cp, 90);
  assert.equal(scored.line.length, 1);
  assert.ok(!infos.some((i) => i.score?.ev === undefined && i.score), 'bounds give no score');
  assert.ok(infos.some((i) => i.text === 'thinking'));
  assert.equal(move.type, 'move');
  assert.match(move.move, /^[a-i][0-9][a-i][0-9]$/);
  assert.deepEqual(move.score, scored.score);
  // Red's view of the same capture says nothing about what was taken.
  proc.send({ type: 'position', view: 'red', start: START_JPS, moves: ['h2e2=C', 'b7b0=C:?', 'h0g2=R'] });
  proc.send({ type: 'go', id: 'g2', limits: { depth: 3 } });
  await proc.expect(isMove('g2'));
  assert.ok(sent().includes(`position fen ${START_FEN} moves h2e2C b7b0c h0g2R`));
});

test('the Pikafish family gets its lone reveals padded', async (t) => {
  const { proc, sent } = start(t, ['--pad-reveals']);
  await hello(proc);
  proc.send({ type: 'position', view: 'red', start: START_JPS, moves: ['h2e2=C', 'b7b0=C:?', 'h0g2=R', 'b0b1'] });
  proc.send({ type: 'go', id: 'g', limits: { depth: 2 } });
  await proc.expect(isMove('g'));
  assert.deepEqual(proc.drain((m) => m.type === 'error'), []);
  assert.ok(sent().includes(`position fen ${START_FEN} moves h2e2Cx b7b0cx h0g2Rx b0b1`));
});

test('moves that rule 9.8 forbids are left out with searchmoves', async (t) => {
  const { proc, sent } = start(t);
  await hello(proc);
  // Red gives jiang with the Chariot on rows 9 and 8 while Black's General steps back and forth.
  const startJps = '4g4/R8/9/9/9/9/9/9/9/3G5 r - - 0 1';
  const moves = ['a8a9', 'e9e8', 'a9a8', 'e8e9', 'a8a9', 'e9e8', 'a9a8', 'e8e9'];
  const game = Game.fromMoves(Position.parse(startJps), moves);
  assert.deepEqual([...game.forbidden().values()], ['perpetual-jiang'], 'the reference forbids a8a9 here');
  proc.send({ type: 'position', view: 'public', start: startJps, moves });
  proc.send({ type: 'go', id: 'r', limits: { nodes: 1000 } });
  const move = await proc.expect(isMove('r'));
  const go = sent().find((l) => l.startsWith('go '));
  assert.match(go, /^go nodes 1000 searchmoves /);
  const allowed = go.split(' ').slice(4);
  assert.ok(!allowed.includes('a8a9'));
  assert.deepEqual(allowed.sort(), game.legalDecisions().sort());
  assert.notEqual(move.move, 'a8a9');
});

test('while it searches: busy, ping at once, stop for the move; candidates through MultiPV', async (t) => {
  const { proc, sent } = start(t);
  await hello(proc);
  proc.send({ type: 'position', view: 'red', start: START_JPS, moves: [] });
  proc.send({ type: 'go', id: 'inf', infinite: true, candidates: 3 });
  const info = await proc.expect((m) => m.type === 'info' && m.id === 'inf' && m.candidates?.length === 3);
  assert.deepEqual(info.candidates.map((c) => c.ev), [90, 80, 70].map((cp) => Math.round(10000 / (1 + Math.exp(-cp / 430))) / 10000));
  proc.send({ type: 'position', view: 'red', start: START_JPS, moves: [] });
  assert.equal((await proc.expect((m) => m.type === 'error')).code, 'busy');
  proc.send({ type: 'ping', id: 'during' });
  await proc.expect((m) => m.type === 'pong' && m.id === 'during');
  proc.send({ type: 'stop' });
  const move = await proc.expect(isMove('inf'));
  assert.equal(move.type, 'move');
  assert.ok(sent().includes('setoption name MultiPV value 3'));
  assert.ok(sent().includes('go infinite'));
  // The next search without candidates sets MultiPV back.
  proc.send({ type: 'go', id: 'one', limits: { depth: 1 } });
  await proc.expect(isMove('one'));
  assert.ok(sent().includes('setoption name MultiPV value 1'));
});

test('what the bridge refuses: views, rules, positions, moves, finished games', async (t) => {
  const { proc } = start(t);
  await hello(proc);
  const err = async () => proc.expect((m) => m.type === 'error');
  proc.send({ type: 'position', view: 'arbiter', start: START_JPS, moves: [] });
  assert.equal((await err()).code, 'unsupported-view');
  proc.send({ type: 'newgame', rules: 'jieqi+blitz' });
  assert.equal((await err()).code, 'unsupported-rules');
  proc.send({ type: 'position', view: 'red', start: 'not a position', moves: [] });
  assert.equal((await err()).code, 'bad-position');
  proc.send({ type: 'position', view: 'red', start: START_JPS, moves: ['h2e2'] });
  assert.match((await err()).message, /move 1 \(h2e2\)/);
  proc.send({ type: 'go', id: 'x' });
  assert.equal((await err()).code, 'bad-position', 'no position after a bad one');
  proc.send({ type: 'position', view: 'red', start: START_JPS, moves: [] });
  proc.send({ type: 'play', move: 'e0e5' });
  const illegal = await err();
  assert.equal(illegal.code, 'illegal-move');
  assert.equal(illegal.move, 'e0e5');
  proc.send({ type: 'position', view: 'public', start: 'R3g4/R8/9/9/9/9/9/9/9/3G5 b - - 0 1', moves: [] });
  proc.send({ type: 'go', id: 'over' });
  assert.match((await err()).message, /the game is over/);
  proc.send({ type: 'frobnicate' });
  assert.equal((await err()).code, 'unknown-type');
  for (const line of ['no message', '5', 'null', '[]', '{"no":"type"}']) {
    proc.send(line);
    assert.equal((await err()).code, 'bad-message', line);
  }
});

test('a draw is accepted by the last score of the game, which a new game forgets', async (t) => {
  const { proc } = start(t);
  await hello(proc);
  const accepts = async () => {
    proc.send({ type: 'offer', kind: 'draw' });
    return (await proc.expect((m) => m.type === 'reply')).accept;
  };
  assert.equal(await accepts(), false);
  proc.send({ type: 'option', name: 'mode', value: 'losing' });
  proc.send({ type: 'position', view: 'red', start: START_JPS, moves: [] });
  proc.send({ type: 'go', id: 'l', limits: { depth: 1 } });
  assert.ok((await proc.expect(isMove('l'))).score.ev < 0.4);
  assert.equal(await accepts(), true);
  proc.send({ type: 'newgame', rules: 'jieqi' });
  assert.equal(await accepts(), false);
});

test('an engine with no move resigns; one that dies takes the bridge with it', async (t) => {
  const { proc } = start(t);
  await hello(proc);
  proc.send({ type: 'option', name: 'mode', value: 'none' });
  proc.send({ type: 'position', view: 'red', start: START_JPS, moves: [] });
  proc.send({ type: 'go', id: 'n', limits: { depth: 1 } });
  assert.equal((await proc.expect(isMove('n'))).type, 'resign');
  proc.send({ type: 'option', name: 'mode', value: 'crash' });
  proc.send({ type: 'go', id: 'c', limits: { depth: 1 } });
  const exited = new Promise((r) => proc.once('exit', r));
  const e = await proc.expect((m) => m.type === 'error' && m.code === 'internal');
  assert.match(e.message, /exited \(3\)/);
  assert.equal((await exited).code, 1);
  assert.match(proc.stderr, /bridge: .+ exited \(3\)/);
});

test('what is wrong with the engine is said once it has been greeted', async (t) => {
  const { proc } = start(t, ['--set', 'Hash=0', '--set', 'Nonsense=1', '--set', 'EvalFile=missing.nnue']);
  const h = await hello(proc);
  assert.equal(h.options.find((o) => o.name === 'hash_mb').default, 16);
  assert.equal(h.options.find((o) => o.name === 'eval_file').default, 'missing.nnue');
  proc.send({ type: 'ping', id: 'p' });
  await proc.expect((m) => m.type === 'pong');
  const problems = proc.drain((m) => m.type === 'error').map((m) => `${m.code} ${m.message}`);
  assert.equal(problems.length, 3);
  assert.equal(problems[0], 'internal ERROR: missing.nnue was not loaded');
  assert.equal(problems[1], 'internal Hash must be from 1 to 1024');
  assert.match(problems[2], /^internal .+ has no option "Nonsense"$/);
});

test('an engine that cannot be started is an error, and says why', async () => {
  const args = [BRIDGE, '--program', join(HERE, 'no-such-engine.exe')];
  const proc = new EngineProcess({ command: process.execPath, args }, { label: 'Nobody' });
  await assert.rejects(proc.hello({ name: 'bridge tests' }),
    /^Error: Nobody exited \(1\): bridge: no-such-engine\.exe could not start: .*ENOENT/);
});

test('the end of input stops the search, answers it, and quits', async (t) => {
  const { proc } = start(t);
  await hello(proc);
  proc.send({ type: 'position', view: 'red', start: START_JPS, moves: [] });
  proc.send({ type: 'go', id: 'eof', infinite: true });
  await proc.expect((m) => m.type === 'info' && m.id === 'eof');
  const exited = new Promise((r) => proc.once('exit', r));
  proc.child.stdin.end();
  assert.equal((await proc.expect(isMove('eof'))).type, 'move');
  assert.equal((await exited).code, 0);
});

test('check: finds nothing wrong with an engine that reads the dialect, and what one that does not gets wrong', () => {
  const check = (...args) => spawnSync(process.execPath, [
    join(HERE, '..', 'check.js'), '--program', process.execPath, '--games', '2', '--moves', '60', ...args, '--', FAKE,
  ], { encoding: 'utf8' });
  const good = check();
  assert.equal(good.status, 0, good.stdout + good.stderr);
  assert.match(good.stdout, /Fake 1\.0: 2 games of up to 60 moves, jieqi, reveals not padded\n/);
  assert.match(good.stdout, /\n\d+ positions and \d+ searches checked: all as intended\n$/);
  const forgetful = check('--set', 'Mode=forgetful', '--pad-reveals');
  assert.equal(forgetful.status, 1, forgetful.stdout + forgetful.stderr);
  assert.match(forgetful.stdout, /reveals padded\n\d+ positions and \d+ searches checked: \d+ failed\n\{"game":0,/);
  assert.equal(check('--games', 'many').status, 2);
});

test('engine.json: the program, its options and files beside it, and the bridge settings', () => {
  const dir = mkdtempSync(join(tmpdir(), 'jieqi-bridge-'));
  try {
    writeFileSync(join(dir, 'net.bin'), 'x');
    writeFileSync(join(dir, 'engine.json'), JSON.stringify({
      protocol: 'uci', program: 'engine.exe', name: 'Some Engine', args: ['--uci'],
      options: { EvalFile: 'net.bin', Threads: 2, Other: 'not-a-file' }, pad_reveals: true, ev_scale: 600, rules: ['jieqi'],
    }));
    const cfg = readConfig(['--config', join(dir, 'engine.json'), '--set', 'Hash=128']);
    assert.equal(cfg.program, join(dir, 'engine.exe'));
    assert.equal(cfg.cwd, dir);
    assert.deepEqual(cfg.args, ['--uci']);
    assert.equal(cfg.name, 'Some Engine');
    assert.deepEqual(cfg.options, { EvalFile: join(dir, 'net.bin'), Threads: 2, Other: 'not-a-file', Hash: '128' });
    assert.equal(cfg.padReveals, true);
    assert.equal(cfg.evScale, 600);
    assert.deepEqual(cfg.rules, ['jieqi']);
    writeFileSync(join(dir, 'engine.json'), JSON.stringify({ protocol: 'jep', program: 'x.exe' }));
    assert.throws(() => readConfig(['--config', join(dir, 'engine.json')]), /"protocol" must be "uci"/);
    assert.throws(() => readConfig([]), /no engine to run/);
    assert.throws(() => readConfig(['--program', 'x', '--set', 'novalue']), /Name=Value/);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
