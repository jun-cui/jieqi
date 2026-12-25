import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, writeFileSync, rmSync, readdirSync, utimesSync, existsSync, readFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, dirname } from 'node:path';
import { EngineRegistry, findProgram, readNetwork, cleanCopies, BRIDGE } from '../server/engines.js';
import { ROOT } from '../server/files.js';

const EXE = process.platform === 'win32' ? '.exe' : '';

/** A network file as the engines write one: header, description, weights, then the checksum. */
function netFile(path, { format = 4, description = 'taida gen 7', checksum = 0x0123456789abcdefn } = {}) {
  const dims = format >= 3 ? [6942, 112560, 512, 16, 32, 8] : [6942, 512, 16, 32, 4];
  const desc = Buffer.from(description, 'utf8');
  const head = Buffer.alloc(8 + 4 * dims.length + 4);
  head.write('JQNN', 0, 'latin1');
  head.writeUInt32LE(format, 4);
  dims.forEach((d, i) => head.writeUInt32LE(d, 8 + 4 * i));
  head.writeUInt32LE(desc.length, 8 + 4 * dims.length);
  const tail = Buffer.alloc(8);
  tail.writeBigUInt64LE(checksum);
  mkdirSync(dirname(path), { recursive: true });
  writeFileSync(path, Buffer.concat([head, desc, Buffer.alloc(64, 7), tail]));
}

test('a network file says what it is, as the engine reads it', () => {
  const root = mkdtempSync(join(tmpdir(), 'jieqi-nets-'));
  try {
    netFile(join(root, 'a.jnn'), { description: 'taida gen 160', checksum: 0x0123456789abcdefn });
    const a = readNetwork(join(root, 'a.jnn'));
    assert.equal(a.format, 4);
    assert.equal(a.description, 'taida gen 160');
    // The engine's id: the checksum's two halves, xored.
    assert.equal(a.id, ((0x01234567 ^ 0x89abcdef) >>> 0).toString(16).padStart(8, '0'));
    netFile(join(root, 'b.jnn'), { format: 2, description: 'old gen 156' });
    assert.equal(readNetwork(join(root, 'b.jnn')).description, 'old gen 156', 'format 2 has one layer size fewer');
    writeFileSync(join(root, 'c.jnn'), 'not a network at all, but long enough to have a header');
    assert.equal(readNetwork(join(root, 'c.jnn')), null);
    assert.equal(readNetwork(join(root, 'missing.jnn')), null);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('an engine of this repository runs from a copy of its build, told the network chosen for it', () => {
  const root = mkdtempSync(join(tmpdir(), 'jieqi-engines-'));
  const copies = join(root, 'copies');
  try {
    const program = join(root, 'engines', 'run-a', `taida${EXE}`);
    mkdirSync(dirname(program), { recursive: true });
    writeFileSync(program, 'build 1', { mode: 0o755 });
    netFile(join(root, 'engines', 'run-a', 'taida.jnn'), { description: 'fish gen 9' });
    netFile(join(root, 'runs', 'fish', 'nets', 'gen-0009.jnn'), { description: 'fish gen 9' });
    netFile(join(root, 'runs', 'fish', 'nets', 'gen-0010.jnn'), { description: 'fish gen 10', checksum: 5n });
    const reg = new EngineRegistry({ root, copies });
    const entry = reg.list().find((e) => e.id === 'engines/run-a');
    assert.equal(entry.ours.program, 'taida');
    assert.equal(entry.bundled.description, 'fish gen 9');

    // The one beside the program by default; a run's newest generation; any file.
    const spec = reg.spec('engines/run-a');
    assert.equal(spec.network, join(root, 'engines', 'run-a', 'taida.jnn'));
    assert.equal(spec.env.JIEQI_NET, spec.network);
    assert.equal(reg.spec('engines/run-a', { network: { kind: 'newest', run: 'fish' } }).network, join(root, 'runs', 'fish', 'nets', 'gen-0010.jnn'));
    assert.equal(reg.spec('engines/run-a', { network: { kind: 'file', path: join(root, 'x.jnn') } }).network, join(root, 'x.jnn'));
    assert.equal(reg.files('engines/run-a', { network: { kind: 'file', path: join(root, 'x.jnn') } }).network.missing, true);
    assert.deepEqual(reg.networks().map((r) => [r.run, r.engine, r.count, r.newest.gen, r.newest.description]), [['fish', 'taida', 2, 10, 'fish gen 10']]);
    // A run says which engine it trains, so each engine is offered its own runs' networks.
    netFile(join(root, 'runs', 'other', 'nets', 'gen-0001.jnn'), { description: 'other gen 1' });
    writeFileSync(join(root, 'runs', 'other', 'config.json'), JSON.stringify({ engine: 'another-engine' }));
    writeFileSync(join(root, 'runs', 'other', 'nets', 'gen-0002.pt'), 'a checkpoint, not a network');
    assert.deepEqual(reg.networks().map((r) => [r.engine, r.count]).sort(), [['another-engine', 1], ['taida', 2]]);

    // The copy: outside the engine's folder, the same build's again, a new one for a new build.
    assert.notEqual(spec.command, program);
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
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('engines are found in engines/<folder>, and engines added by hand are kept', () => {
  const root = mkdtempSync(join(tmpdir(), 'jieqi-engines-'));
  try {
    mkdirSync(join(root, 'engines', 'run-a'), { recursive: true });
    writeFileSync(join(root, 'engines', 'run-a', `taida${EXE}`), '', { mode: 0o755 });
    writeFileSync(join(root, 'engines', 'run-a', `taida.old${EXE}`), '', { mode: 0o755 });
    mkdirSync(join(root, 'engines', 'notes'));
    writeFileSync(join(root, 'engines', 'notes', 'README.md'), 'not an engine');
    assert.equal(findProgram(join(root, 'engines', 'notes')), null);
    mkdirSync(join(root, 'engines', 'taida'));
    writeFileSync(join(root, 'engines', 'taida', `taida${EXE}`), '', { mode: 0o755 });

    const reg = new EngineRegistry({ root });
    const names = reg.list().map((e) => [e.id, e.name]);
    assert.deepEqual(names, [['engines/run-a', 'run-a'], ['engines/taida', 'Taida'], ['baseline', 'jieqi-baseline']]);

    const id = reg.add({ name: 'mine', command: '{node}', args: '"some file.js" --fast' });
    const added = reg.get(id);
    assert.deepEqual(added.args, ['some file.js', '--fast']);
    assert.equal(reg.spec(id).command, process.execPath);
    reg.update(id, { name: 'renamed' });
    assert.equal(new EngineRegistry({ root }).get(id).name, 'renamed', 'kept in engines.json');
    assert.throws(() => reg.remove('engines/run-a'), /added by hand/);
    reg.remove(id);
    assert.equal(reg.get(id), null);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('a UCI engine, in engines/ with its engine.json or added by hand, runs through the bridge', { timeout: 30000 }, async () => {
  const root = mkdtempSync(join(tmpdir(), 'jieqi-uci-'));
  const fake = join(ROOT, 'bridge', 'test', 'fake-uci.js');
  try {
    // Found: the folder's engine.json names the program; any other program there is not run.
    const folder = join(root, 'engines', 'fake-uci');
    mkdirSync(folder, { recursive: true });
    writeFileSync(join(folder, `other${EXE}`), '', { mode: 0o755 });
    writeFileSync(join(folder, 'engine.json'), JSON.stringify({ protocol: 'uci', program: process.execPath, args: [fake], name: 'Fake UCI' }));
    // Not a UCI manifest: the folder is looked at as before.
    mkdirSync(join(root, 'engines', 'odd'));
    writeFileSync(join(root, 'engines', 'odd', 'engine.json'), JSON.stringify({ protocol: 'xboard', program: 'x' }));
    const reg = new EngineRegistry({ root });
    assert.deepEqual(reg.list().map((e) => e.id), ['engines/fake-uci', 'baseline']);
    const found = reg.get('engines/fake-uci');
    assert.equal(found.name, 'Fake UCI');
    assert.equal(found.command, process.execPath);
    assert.equal(found.protocol, 'uci');
    assert.equal(found.manifest, join(folder, 'engine.json'));
    const spec = reg.spec(found);
    assert.equal(spec.command, process.execPath);
    assert.deepEqual(spec.args, [BRIDGE, '--config', join(folder, 'engine.json')]);
    assert.equal(spec.program, process.execPath);
    const info = await reg.hello('engines/fake-uci');
    assert.equal(info.name, 'Fake UCI');
    assert.equal(info.protocol, 'uci');
    assert.deepEqual(info.views, ['red', 'black', 'public']);
    assert.ok(info.options.some((o) => o.name === 'hash_mb'));

    // Added by hand, with the protocol chosen.
    const id = reg.add({ name: 'by hand', command: process.execPath, args: `"${fake}"`, protocol: 'uci' });
    assert.equal(reg.get(id).protocol, 'uci');
    assert.deepEqual(reg.spec(id).args, [BRIDGE, '--program', process.execPath, '--', fake]);
    assert.equal((await reg.hello(id)).name, 'Fake 1.0');
    reg.update(id, { protocol: 'jep' });
    assert.equal(reg.get(id).protocol, undefined);
    assert.throws(() => reg.add({ command: 'x', protocol: 'xboard' }), /not a protocol/);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test("an engine's hello is asked once per build", { timeout: 20000 }, async () => {
  const reg = new EngineRegistry();
  const info = await reg.hello('baseline');
  assert.equal(info.name, 'jieqi-baseline');
  assert.ok(info.rules.includes('jieqi'));
  assert.ok(info.views.includes('red'));
  assert.equal(await reg.hello('baseline'), info, 'the second answer comes from the cache');
});
