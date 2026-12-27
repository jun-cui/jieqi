// The engine list: what is found, what is added, what each engine is run with.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, writeFileSync, rmSync, readdirSync, utimesSync, existsSync, readFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, dirname } from 'node:path';
import { EngineRegistry, BRIDGE } from '../server/engines.js';
import { findProgram, readNetwork, cleanCopies } from '../server/engine-files.js';
import { ROOT } from '../server/files.js';

const EXE = process.platform === 'win32' ? '.exe' : '';

/** Does `work` in a folder of its own, which is removed afterwards. */
async function inFolder(work) {
  const root = mkdtempSync(join(tmpdir(), 'jieqi-engines-'));
  try {
    await work(root);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
}

/** A network file as the engines write one: header, description, weights, then the checksum. */
function netFile(path, description, checksum = 0x0123456789abcdefn) {
  const dims = [6942, 112560, 512, 16, 32, 8];
  const desc = Buffer.from(description, 'utf8');
  const head = Buffer.alloc(8 + 4 * dims.length + 4);
  head.write('JQNN', 0, 'latin1');
  head.writeUInt32LE(4, 4);
  dims.forEach((d, i) => head.writeUInt32LE(d, 8 + 4 * i));
  head.writeUInt32LE(desc.length, 8 + 4 * dims.length);
  const tail = Buffer.alloc(8);
  tail.writeBigUInt64LE(checksum);
  mkdirSync(dirname(path), { recursive: true });
  writeFileSync(path, Buffer.concat([head, desc, Buffer.alloc(64, 7), tail]));
}

/** A run in training: its engine, and its networks by generation. */
function runFiles(root, run, engine, generations) {
  mkdirSync(join(root, 'runs', run), { recursive: true });
  writeFileSync(join(root, 'runs', run, 'config.json'), JSON.stringify({ engine }));
  for (const n of generations) {
    netFile(join(root, 'runs', run, 'nets', `gen-${String(n).padStart(4, '0')}.jnn`), `${run} gen ${n}`, BigInt(n));
  }
}

/** An empty program at `path`. */
function programFile(path, content = '') {
  mkdirSync(dirname(path), { recursive: true });
  writeFileSync(path, content, { mode: 0o755 });
}

test('a network file says what it is, as the engine reads it', () => inFolder((root) => {
  netFile(join(root, 'a.jnn'), 'taida gen 160');
  const a = readNetwork(join(root, 'a.jnn'));
  assert.equal(a.description, 'taida gen 160');
  // The engine's id: the checksum's two halves, xored.
  assert.equal(a.id, ((0x01234567 ^ 0x89abcdef) >>> 0).toString(16).padStart(8, '0'));
  writeFileSync(join(root, 'b.jnn'), 'not a network at all, but long enough to have a header');
  writeFileSync(join(root, 'c.jnn'), 'JQNN and no more');
  for (const file of ['b.jnn', 'c.jnn', 'missing.jnn']) assert.equal(readNetwork(join(root, file)), null, file);
}));

test('an engine of this repository runs from a copy of its build, told the network chosen for it', () => inFolder((root) => {
  const copies = join(root, 'copies');
  const program = join(root, 'engines', 'run-a', `taida${EXE}`);
  const bundled = join(root, 'engines', 'run-a', 'taida.jnn');
  programFile(program, 'build 1');
  netFile(bundled, 'fish gen 9');
  runFiles(root, 'fish', 'taida', [9, 10]);
  const reg = new EngineRegistry({ root, copies });
  const entry = reg.list().find((e) => e.id === 'engines/run-a');
  assert.equal(entry.ours.program, 'taida');
  assert.equal(entry.bundled.description, 'fish gen 9');

  // The one beside the program by default; a run's newest generation; any file.
  const spec = reg.spec('engines/run-a');
  assert.equal(spec.network, bundled);
  assert.equal(spec.env.JIEQI_NET, bundled);
  const chosen = (network) => reg.spec('engines/run-a', { network }).network;
  assert.equal(chosen({ kind: 'newest', run: 'fish' }), join(root, 'runs', 'fish', 'nets', 'gen-0010.jnn'));
  assert.equal(chosen({ kind: 'file', path: join(root, 'x.jnn') }), join(root, 'x.jnn'));
  assert.equal(reg.files('engines/run-a', { network: { kind: 'file', path: join(root, 'x.jnn') } }).network.missing, true);
  assert.equal(reg.files('engines/run-a').network.description, 'fish gen 9');

  // A run says which engine it trains, so each engine is offered its own runs' networks.
  runFiles(root, 'other', 'another-engine', [1]);
  writeFileSync(join(root, 'runs', 'other', 'nets', 'gen-0002.pt'), 'a checkpoint, not a network');
  assert.deepEqual(reg.networks().map((r) => [r.run, r.engine, r.newest.gen, r.newest.description]).sort(),
    [['fish', 'taida', 10, 'fish gen 10'], ['other', 'another-engine', 1, 'other gen 1']]);

  // The copy: outside the engine's folder, the same build's again, a new one for a new build.
  assert.ok(spec.command.startsWith(copies));
  assert.equal(readFileSync(spec.command, 'utf8'), 'build 1');
  assert.equal(spec.program, program);
  assert.equal(spec.cwd, dirname(program), 'it runs in its own folder');
  assert.equal(reg.spec('engines/run-a').command, spec.command);
  writeFileSync(program, 'build 2');
  const later = new Date(Date.now() + 5000);
  utimesSync(program, later, later);
  const rebuilt = reg.spec('engines/run-a').command;
  assert.notEqual(rebuilt, spec.command);
  assert.equal(readFileSync(rebuilt, 'utf8'), 'build 2');

  // Copies unused for a week go.
  const old = new Date(Date.now() - 8 * 86400000);
  utimesSync(dirname(spec.command), old, old);
  cleanCopies(7, copies);
  assert.equal(existsSync(spec.command), false);
  assert.equal(existsSync(rebuilt), true);
  assert.equal(readdirSync(copies).length, 1);
}));

test('engines are found in engines/<folder>, and engines added by hand are kept', () => inFolder((root) => {
  programFile(join(root, 'engines', 'run-a', `taida${EXE}`));
  programFile(join(root, 'engines', 'run-a', `tool${EXE}`));
  programFile(join(root, 'engines', 'taida', `taida${EXE}`));
  programFile(join(root, 'engines', 'only', `some-engine${EXE}`));
  programFile(join(root, 'engines', 'two', `one${EXE}`));
  programFile(join(root, 'engines', 'two', `other${EXE}`));
  mkdirSync(join(root, 'engines', 'notes'));
  writeFileSync(join(root, 'engines', 'notes', 'README.md'), 'not an engine');
  assert.equal(findProgram(join(root, 'engines', 'notes')), null);
  assert.equal(findProgram(join(root, 'engines', 'two')), null, 'which of the two is the engine?');

  const reg = new EngineRegistry({ root });
  assert.deepEqual(reg.list().map((e) => [e.id, e.name]),
    [['engines/only', 'only'], ['engines/run-a', 'run-a'], ['engines/taida', 'Taida'], ['baseline', 'jieqi-baseline']]);

  const id = reg.add({ command: 'my engine', args: '"some file.txt" --fast' });
  const kept = new EngineRegistry({ root }).get(id);
  assert.deepEqual([kept.name, kept.args, kept.source, kept.protocol], ['my engine', ['some file.txt', '--fast'], 'added', 'jep']);
  assert.deepEqual([reg.spec(id).command, reg.spec(id).args], ['my engine', ['some file.txt', '--fast']]);
  // A script is run by this Node.
  const script = reg.spec(reg.add({ name: 'mine', command: 'engine.js', args: '--fast' }));
  assert.deepEqual([script.command, script.args], [process.execPath, ['engine.js', '--fast']]);
  assert.throws(() => reg.add({ name: 'nothing', command: ' ' }), /needs a program/);
  assert.throws(() => reg.add({ command: 'x', protocol: 'xboard' }), /not a protocol/);
  assert.throws(() => reg.remove('engines/run-a'), /added by hand/);
  reg.remove(id);
  assert.equal(reg.get(id), null);
  assert.throws(() => reg.spec(id), /there is no engine/);
}));

test('a UCI engine, in engines/ with its engine.json or added by hand, runs through the bridge', { timeout: 30000 }, () => inFolder(async (root) => {
  const fake = join(ROOT, 'bridge', 'test', 'fake-uci.js');
  // Found: the folder's engine.json names the program; any other program there is not run.
  const folder = join(root, 'engines', 'fake-uci');
  programFile(join(folder, `other${EXE}`));
  const manifest = join(folder, 'engine.json');
  writeFileSync(manifest, JSON.stringify({ protocol: 'uci', program: process.execPath, args: [fake], name: 'Fake UCI' }));
  // Not a UCI manifest: the folder is looked at as before.
  mkdirSync(join(root, 'engines', 'odd'));
  writeFileSync(join(root, 'engines', 'odd', 'engine.json'), JSON.stringify({ protocol: 'xboard', program: 'x' }));
  const reg = new EngineRegistry({ root });
  assert.deepEqual(reg.list().map((e) => e.id), ['engines/fake-uci', 'baseline']);
  const found = reg.get('engines/fake-uci');
  assert.deepEqual([found.name, found.command, found.protocol, found.manifest], ['Fake UCI', process.execPath, 'uci', manifest]);
  const spec = reg.spec(found);
  assert.deepEqual([spec.command, spec.args], [process.execPath, [BRIDGE, '--config', join(folder, 'engine.json')]]);
  assert.equal(spec.program, process.execPath);
  const info = await reg.hello('engines/fake-uci');
  assert.equal(info.name, 'Fake UCI');
  assert.deepEqual(info.views, ['red', 'black', 'public']);
  assert.ok(info.options.some((o) => o.name === 'hash_mb'));

  // Added by hand, with the protocol chosen.
  const id = reg.add({ name: 'by hand', command: process.execPath, args: `"${fake}"`, protocol: 'uci' });
  assert.deepEqual(reg.spec(id).args, [BRIDGE, '--program', process.execPath, '--', fake]);
  assert.equal((await reg.hello(id)).name, 'Fake 1.0');
}));

test("an engine's hello is asked once per build", { timeout: 20000 }, async () => {
  const reg = new EngineRegistry();
  const info = await reg.hello('baseline');
  assert.equal(info.name, 'jieqi-baseline');
  assert.ok(info.rules.includes('jieqi'));
  assert.ok(info.views.includes('red'));
  assert.equal(await reg.hello('baseline'), info, 'the second answer comes from the cache');
  await assert.rejects(reg.hello('nobody'), /there is no engine "nobody"/);
});
