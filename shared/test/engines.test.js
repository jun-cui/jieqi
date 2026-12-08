import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, writeFileSync, rmSync, readdirSync, utimesSync, existsSync, readFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, dirname } from 'node:path';
import { EngineRegistry, findProgram, readNetwork, cleanCopies } from '../server/engines.js';

const EXE = process.platform === 'win32' ? '.exe' : '';

/** A network file as the engines write one: header, description, weights, then the checksum. */
function netFile(path, { format = 3, description = 'jieqifish gen 7', checksum = 0x0123456789abcdefn } = {}) {
  const dims = format >= 3 ? [6942, 13596, 512, 16, 32, 4] : [6942, 512, 16, 32, 4];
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
    netFile(join(root, 'a.jnn'), { description: 'jieqifish gen 160', checksum: 0x0123456789abcdefn });
    const a = readNetwork(join(root, 'a.jnn'));
    assert.equal(a.format, 3);
    assert.equal(a.description, 'jieqifish gen 160');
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
    const program = join(root, 'engines', 'run-a', `jieqifish${EXE}`);
    mkdirSync(dirname(program), { recursive: true });
    writeFileSync(program, 'build 1', { mode: 0o755 });
    netFile(join(root, 'engines', 'run-a', 'jieqifish.jnn'), { description: 'fish gen 9' });
    netFile(join(root, 'runs', 'fish', 'nets', 'gen-0009.jnn'), { description: 'fish gen 9' });
    netFile(join(root, 'runs', 'fish', 'nets', 'gen-0010.jnn'), { description: 'fish gen 10', checksum: 5n });
    const reg = new EngineRegistry({ root, copies });
    const entry = reg.list().find((e) => e.id === 'engines/run-a');
    assert.equal(entry.ours.program, 'jieqifish');
    assert.equal(entry.bundled.description, 'fish gen 9');

    // The one beside the program by default; a run's newest generation; any file.
    const spec = reg.spec('engines/run-a');
    assert.equal(spec.network, join(root, 'engines', 'run-a', 'jieqifish.jnn'));
    assert.equal(spec.env.JIEQI_NET, spec.network);
    assert.equal(reg.spec('engines/run-a', { network: { kind: 'newest', run: 'fish' } }).network, join(root, 'runs', 'fish', 'nets', 'gen-0010.jnn'));
    assert.equal(reg.spec('engines/run-a', { network: { kind: 'file', path: join(root, 'x.jnn') } }).network, join(root, 'x.jnn'));
    assert.equal(reg.files('engines/run-a', { network: { kind: 'file', path: join(root, 'x.jnn') } }).network.missing, true);
    assert.deepEqual(reg.networks().map((r) => [r.run, r.engine, r.count, r.newest.gen, r.newest.description]), [['fish', 'jieqifish', 2, 10, 'fish gen 10']]);
    // A run says which engine it trains, so each engine is offered its own runs' networks.
    zeroNetFile(join(root, 'runs', 'zero', 'nets', 'gen-0001.jzn'), { description: 'zero gen 1' });
    writeFileSync(join(root, 'runs', 'zero', 'config.json'), JSON.stringify({ engine: 'jieqizero' }));
    assert.deepEqual(reg.networks().map((r) => r.engine).sort(), ['jieqifish', 'jieqizero']);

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
    writeFileSync(join(root, 'engines', 'run-a', `jieqifish${EXE}`), '', { mode: 0o755 });
    writeFileSync(join(root, 'engines', 'run-a', `jieqifish.old${EXE}`), '', { mode: 0o755 });
    mkdirSync(join(root, 'target', 'release'), { recursive: true });
    writeFileSync(join(root, 'target', 'release', `jieqifish${EXE}`), '', { mode: 0o755 });
    mkdirSync(join(root, 'engines', 'notes'));
    writeFileSync(join(root, 'engines', 'notes', 'README.md'), 'not an engine');
    assert.equal(findProgram(join(root, 'engines', 'notes')), null);

    const reg = new EngineRegistry({ root });
    const ids = reg.list().map((e) => e.id);
    assert.deepEqual(ids, ['engines/run-a', 'target/release/jieqifish', 'baseline']);
    assert.equal(reg.get('engines/run-a').name, 'run-a');
    assert.equal(reg.get('target/release/jieqifish').name, 'jieqifish (target/release)');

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

test("an engine's hello is asked once per build", { timeout: 20000 }, async () => {
  const reg = new EngineRegistry();
  const info = await reg.hello('baseline');
  assert.equal(info.name, 'jieqi-baseline');
  assert.ok(info.rules.includes('jieqi'));
  assert.ok(info.views.includes('red'));
  assert.equal(await reg.hello('baseline'), info, 'the second answer comes from the cache');
});

/** A network file as JieqiZero writes one: header, description, configuration, model, checksum. */
function zeroNetFile(path, { description = 'jieqizero gen 3 T8-256', checksum = 0x0123456789abcdefn } = {}) {
  const desc = Buffer.from(description, 'utf8');
  const config = Buffer.from('{"encoding":1,"history":3}', 'utf8');
  const head = Buffer.alloc(12);
  head.write('JZNN', 0, 'latin1');
  head.writeUInt32LE(1, 4);
  head.writeUInt32LE(desc.length, 8);
  const confLength = Buffer.alloc(4);
  confLength.writeUInt32LE(config.length);
  const model = Buffer.alloc(8);
  model.writeBigUInt64LE(16n);
  const tail = Buffer.alloc(8);
  tail.writeBigUInt64LE(checksum);
  mkdirSync(dirname(path), { recursive: true });
  writeFileSync(path, Buffer.concat([head, desc, confLength, config, model, Buffer.alloc(16, 7), tail]));
}

test('JieqiZero network files are read, and its runs list their own networks', () => {
  const root = mkdtempSync(join(tmpdir(), 'jieqi-zero-nets-'));
  try {
    zeroNetFile(join(root, 'z.jzn'));
    const z = readNetwork(join(root, 'z.jzn'));
    assert.equal(z.description, 'jieqizero gen 3 T8-256');
    assert.equal(z.id, ((0x01234567 ^ 0x89abcdef) >>> 0).toString(16).padStart(8, '0'));
    mkdirSync(join(root, 'runs', 'zero'), { recursive: true });
    writeFileSync(join(root, 'runs', 'zero', 'config.json'), JSON.stringify({ engine: 'jieqizero' }));
    zeroNetFile(join(root, 'runs', 'zero', 'nets', 'gen-0002.jzn'), { description: 'zero gen 2' });
    zeroNetFile(join(root, 'runs', 'zero', 'nets', 'gen-0003.jzn'), { description: 'zero gen 3' });
    writeFileSync(join(root, 'runs', 'zero', 'nets', 'gen-0003.pt'), 'pytorch weights, not a network file');
    mkdirSync(join(root, 'engines'), { recursive: true });
    const reg = new EngineRegistry({ root, copies: join(root, 'copies') });
    const runs = reg.runs();
    assert.deepEqual(runs.map((r) => [r.run, r.engine, r.nets.map((n) => n.gen)]), [['zero', 'jieqizero', [2, 3]]]);
    assert.equal(reg.networks()[0].newest.description, 'zero gen 3');
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});
