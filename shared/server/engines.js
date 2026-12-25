// The engines both apps can use, without any setup:
//
//   engines/<folder>/      one program per folder (one of this repository's
//                          engines, or the only program there), named after
//                          the folder; or a UCI engine described by the
//                          folder's engine.json, run through the bridge
//   jieqi-baseline         the standard's small engine, run by this Node
//
// plus any engine added by hand, kept in engines/engines.json next to the
// engines themselves. An engine that speaks UCI (the Pikafish Jieqi dialect)
// rather than JEP runs behind bridge/uci.js, which speaks JEP for it.
//
// This repository's engines (OURS) never run from where they are: each build
// is copied once to a folder of its own and runs from there, so that training
// can install a new build, and cargo rebuild one, while engines are running.
// The copy is told its network (JIEQI_NET): the one beside the program, a run's
// newest generation, or any file.

import {
  readdirSync, statSync, existsSync, mkdirSync, renameSync, copyFileSync, rmSync, utimesSync,
  openSync, readSync, closeSync, fstatSync,
} from 'node:fs';
import { join, resolve, dirname, extname, basename } from 'node:path';
import { tmpdir } from 'node:os';
import { randomUUID, createHash } from 'node:crypto';
import { EngineProcess, splitArgs } from './engine-process.js';
import { ROOT, readJSONObject, writeJSONFile } from './files.js';

export const BASELINE = join(ROOT, 'standard', 'reference', 'engine', 'baseline.js');
/** The bridge that runs a UCI engine as a JEP engine. */
export const BRIDGE = join(ROOT, 'bridge', 'uci.js');
const WINDOWS = process.platform === 'win32';
const EXE = WINDOWS ? '.exe' : '';
const COPIES = join(tmpdir(), 'jieqi-engines');
const COPY_DAYS = 7;

const isDir = (p) => {
  try {
    return statSync(p).isDirectory();
  } catch {
    return false;
  }
};
const mtime = (p) => {
  try {
    return statSync(p).mtimeMs;
  } catch {
    return 0;
  }
};
const listDir = (p) => {
  try {
    return readdirSync(p).sort((a, b) => a.localeCompare(b, 'en', { numeric: true }));
  } catch {
    return [];
  }
};

/**
 * This repository's engines: `name`, what it is called; `program`, the name of its program;
 * `network`, the file beside it that it plays with unless told otherwise; `engine`, the name
 * runs/<run>/config.json gives it.
 */
export const OURS = [
  { name: 'Taida', program: 'taida', network: 'taida.jnn', engine: 'taida' },
];

/** Which of this repository's engines a program is a build of, or null. */
export const ourEngine = (command) => OURS.find((o) => basename(String(command)).toLowerCase() === o.program + EXE) ?? null;

/** The engine program in a folder: one of this repository's engines, or else the only program there. */
export function findProgram(folder) {
  for (const o of OURS) {
    const named = join(folder, o.program + EXE);
    if (existsSync(named)) return named;
  }
  const programs = listDir(folder).filter((f) => {
    if (/\.old\b/i.test(f)) return false;
    const full = join(folder, f);
    if (isDir(full)) return false;
    if (WINDOWS) return extname(f).toLowerCase() === '.exe';
    try {
      return !extname(f) && (statSync(full).mode & 0o111) !== 0;
    } catch {
      return false;
    }
  });
  return programs.length === 1 ? join(folder, programs[0]) : null;
}

/**
 * The engine.json of a folder that holds a UCI engine (bridge/README.md): { file, program, name },
 * or null if the folder has none.
 */
export function uciManifest(folder) {
  const file = join(folder, 'engine.json');
  if (!existsSync(file)) return null;
  const m = readJSONObject(file);
  if (m.protocol !== 'uci' || typeof m.program !== 'string' || !m.program) return null;
  return { file, program: resolve(folder, m.program), name: typeof m.name === 'string' ? m.name.trim() : '' };
}

/**
 * What a network file says about itself, read from its header and its last 8 bytes (the checksum),
 * as the engines read them: { path, format, description, id, size, modified }, or null if the
 * file is not a network. `id` is the one the engine reports for it ("a9a38c29").
 */
export function readNetwork(path) {
  let fd;
  try {
    fd = openSync(path, 'r');
    const { size, mtimeMs } = fstatSync(fd);
    if (size < 44) return null;
    const head = Buffer.alloc(Math.min(size, 4096));
    readSync(fd, head, 0, head.length, 0);
    if (head.toString('latin1', 0, 4) !== 'JQNN') return null;
    // Format 2 lists five layer sizes, later ones (with threat inputs) six; the description
    // follows.
    const format = head.readUInt32LE(4);
    const at = 8 + 4 * (format >= 3 ? 6 : 5);
    const length = head.readUInt32LE(at);
    if (length > head.length - at - 4) return null;
    const tail = Buffer.alloc(8);
    readSync(fd, tail, 0, 8, size - 8);
    return {
      path: resolve(path),
      format,
      description: head.toString('utf8', at + 4, at + 4 + length),
      id: ((tail.readUInt32LE(4) ^ tail.readUInt32LE(0)) >>> 0).toString(16).padStart(8, '0'),
      size,
      modified: mtimeMs,
    };
  } catch {
    return null;
  } finally {
    if (fd !== undefined) closeSync(fd);
  }
}

/**
 * The copy of `program` to run: one per build (path, size and time), made the first time it is
 * needed. The copy's folder is touched on each use; folders unused for a week are removed.
 */
export function programCopy(program, dir = COPIES) {
  const st = statSync(program);
  const key = createHash('sha1').update(`${resolve(program)}|${st.size}|${st.mtimeMs}`).digest('hex').slice(0, 16);
  const folder = join(dir, key);
  const copy = join(folder, basename(program));
  if (existsSync(copy)) {
    try {
      const now = new Date();
      utimesSync(folder, now, now);
    } catch {
      // only for the cleanup
    }
    return copy;
  }
  mkdirSync(folder, { recursive: true });
  const tmp = `${copy}.${process.pid}.tmp`;
  copyFileSync(program, tmp);
  try {
    renameSync(tmp, copy);
  } catch (err) {
    // Another server made the same copy first, and may be running it.
    rmSync(tmp, { force: true });
    if (!existsSync(copy)) throw err;
  }
  return copy;
}

/** A program and its network file as they are now: { program: { path, modified }, network: readNetwork() or { path, missing } or null }. */
export function filesOf(program, network) {
  return {
    program: { path: program, modified: mtime(program) },
    network: network ? (readNetwork(network) ?? { path: resolve(network), missing: true }) : null,
  };
}

/** Remove copies of builds not used for `days` days; a copy that is running stays. */
export function cleanCopies(days = COPY_DAYS, dir = COPIES) {
  const cutoff = Date.now() - days * 86400000;
  for (const d of listDir(dir)) {
    const folder = join(dir, d);
    if (mtime(folder) < cutoff) {
      try {
        rmSync(folder, { recursive: true, force: true });
      } catch {
        // in use
      }
    }
  }
}

export class EngineRegistry {
  constructor({ root = ROOT, host = { name: 'jieqi' }, copies = COPIES } = {}) {
    this.root = root;
    this.dir = join(root, 'engines');
    this.file = join(this.dir, 'engines.json');
    this.host = host;
    this.copies = copies;
    this.hellos = new Map(); // id -> { stamp, info }
    cleanCopies(COPY_DAYS, copies);
  }

  /** The engines added by hand, as engines/engines.json keeps them. */
  _added() {
    const added = readJSONObject(this.file).added;
    return Array.isArray(added) ? added : [];
  }

  _saveAdded(added) {
    writeJSONFile(this.file, { ...readJSONObject(this.file), added });
  }

  /**
   * Every engine: { id, name, command, args, cwd, source, modified, ours, bundled, hello }, where
   * `ours` is the OURS entry of one of this repository's engines, which take networks, and
   * `bundled` is the network beside it (readNetwork), if it has one. An engine that speaks UCI
   * also has `protocol: 'uci'` and, if it was found in engines/, `manifest`, its engine.json.
   */
  list() {
    return this._entries().map((e) => {
      const ours = ourEngine(e.command);
      return {
        ...e,
        ours,
        bundled: ours ? readNetwork(join(dirname(e.command), ours.network)) : null,
        hello: this.hellos.get(e.id)?.info ?? null,
      };
    });
  }

  _entries() {
    const out = [];
    const found = (id, name, command) => ({ id, name, command, args: [], cwd: dirname(command), source: 'found', modified: mtime(command) });
    for (const d of listDir(this.dir)) {
      const folder = join(this.dir, d);
      if (!isDir(folder)) continue;
      const uci = uciManifest(folder);
      if (uci) {
        out.push({ ...found(`engines/${d}`, uci.name || d, uci.program), cwd: folder, protocol: 'uci', manifest: uci.file });
        continue;
      }
      const exe = findProgram(folder);
      if (!exe) continue;
      // An engine is listed by its folder's name, ours in its own folder by its proper name.
      const ours = ourEngine(exe);
      out.push(found(`engines/${d}`, ours?.engine === d ? ours.name : d, exe));
    }
    out.push({ id: 'baseline', name: 'jieqi-baseline', command: '{node}', args: [BASELINE], cwd: '', source: 'builtin' });
    for (const e of this._added()) {
      if (e && typeof e.id === 'string' && e.command) {
        const command = String(e.command);
        out.push({
          id: e.id, name: String(e.name || basename(command)), command, args: splitArgs(e.args), cwd: String(e.cwd || ''),
          source: 'added', modified: mtime(command), ...(e.protocol === 'uci' ? { protocol: 'uci' } : {}),
        });
      }
    }
    return out;
  }

  get(id) {
    return this._entries().find((e) => e.id === id) ?? null;
  }

  /** The entry `idOrEntry` names, or an error saying there is none. */
  _entry(idOrEntry) {
    const e = typeof idOrEntry === 'string' ? this.get(idOrEntry) : idOrEntry;
    if (!e) throw new Error(`there is no engine "${idOrEntry}"`);
    return e;
  }

  /**
   * The runs that have networks, runs/<run>/nets/gen-N.jnn, with the engine each trains (its
   * config.json says): [{ run, engine, nets: [{ gen, path }] }], oldest generation first.
   */
  runs() {
    const dir = join(this.root, 'runs');
    return listDir(dir).map((run) => {
      const engine = readJSONObject(join(dir, run, 'config.json')).engine ?? OURS[0].engine;
      const nets = listDir(join(dir, run, 'nets'))
        .map((f) => /^gen-(\d+)\.jnn$/.exec(f))
        .filter(Boolean)
        .map((m) => ({ gen: Number(m[1]), path: join(dir, run, 'nets', m[0]) }))
        .sort((a, b) => a.gen - b.gen);
      return nets.length ? { run, engine, nets } : null;
    }).filter(Boolean);
  }

  /** Each run with its newest network, the most recently trained run first. */
  networks() {
    return this.runs()
      .map(({ run, engine, nets }) => ({ run, engine, count: nets.length, newest: { gen: nets.at(-1).gen, ...readNetwork(nets.at(-1).path) } }))
      .filter((r) => r.newest.id)
      .sort((a, b) => b.newest.modified - a.newest.modified);
  }

  /**
   * The network file a choice names, or null for none: { kind: 'bundled' } the one beside the
   * program (the default), { kind: 'newest', run } that run's newest generation, { kind: 'file', path }.
   */
  networkPath(entry, choice) {
    const kind = choice?.kind ?? 'bundled';
    if (kind === 'file') return choice.path ? resolve(this.root, String(choice.path)) : null;
    if (kind === 'newest') return this.runs().find((r) => r.run === choice.run)?.nets.at(-1).path ?? null;
    const ours = ourEngine(entry.command);
    const beside = ours ? join(dirname(entry.command), ours.network) : null;
    return beside && existsSync(beside) ? beside : null;
  }

  /**
   * What child_process.spawn needs to start an engine, plus `program` (the program itself) and
   * `network` (the network file it is told to load, for one of this repository's engines).
   */
  spec(idOrEntry, { network } = {}) {
    const e = this._entry(idOrEntry);
    const env = { ...process.env };
    if (e.protocol === 'uci') {
      // The bridge speaks JEP for it; its engine.json, or the command line, says how to run it.
      const args = e.manifest
        ? [BRIDGE, '--config', e.manifest]
        : [BRIDGE, '--program', e.command, ...(e.cwd ? ['--cwd', e.cwd] : []), '--', ...e.args.map((a) => String(a).replaceAll('{root}', this.root))];
      return { command: process.execPath, args, cwd: undefined, env, program: e.command, network: null };
    }
    let command = e.command === '{node}' ? process.execPath : e.command;
    let net = null;
    if (ourEngine(e.command) && existsSync(e.command)) {
      net = this.networkPath(e, network);
      if (net) env.JIEQI_NET = net;
      try {
        command = programCopy(e.command, this.copies);
      } catch {
        // No room for a copy: run the program itself.
      }
    }
    return { command, args: e.args.map((a) => String(a).replaceAll('{root}', this.root)), cwd: e.cwd || undefined, env, program: e.command, network: net };
  }

  /** The program's and the network's files as they are now, to tell when either has changed. */
  files(idOrEntry, { network } = {}) {
    const e = this._entry(idOrEntry);
    return filesOf(e.command, ourEngine(e.command) ? this.networkPath(e, network) : null);
  }

  /** Adds an engine by hand; `protocol` is 'jep' (the default) or 'uci', for one the bridge runs. */
  add({ name, command, args = '', cwd = '', protocol = 'jep' }) {
    if (!String(command ?? '').trim()) throw new Error('an engine needs a program to run');
    if (protocol !== 'jep' && protocol !== 'uci') throw new Error(`"${protocol}" is not a protocol the apps speak (jep or uci)`);
    const entry = {
      id: `added/${randomUUID().slice(0, 8)}`,
      name: String(name || basename(command)).trim(),
      command: String(command).trim(),
      args: String(args ?? ''),
      cwd: String(cwd ?? '').trim(),
      ...(protocol === 'uci' ? { protocol } : {}),
    };
    this._saveAdded([...this._added(), entry]);
    return entry.id;
  }

  update(id, patch) {
    const added = this._added();
    const e = added.find((x) => x.id === id);
    if (!e) throw new Error('only engines added by hand can be changed');
    for (const k of ['name', 'command', 'args', 'cwd']) if (k in patch) e[k] = String(patch[k] ?? '').trim();
    if ('protocol' in patch) {
      if (patch.protocol === 'uci') e.protocol = 'uci';
      else delete e.protocol;
    }
    this._saveAdded(added);
    this.hellos.delete(id);
  }

  remove(id) {
    const added = this._added();
    if (!added.some((x) => x.id === id)) throw new Error('only engines added by hand can be removed');
    this._saveAdded(added.filter((x) => x.id !== id));
    this.hellos.delete(id);
  }

  /** The engine's hello (name, version, rules, views, features, options), asked once per build of the program. */
  async hello(id, { timeoutMs = 10000 } = {}) {
    const entry = this._entry(id);
    const spec = this.spec(entry);
    const stamp = `${spec.program}|${spec.args.join(' ')}|${mtime(spec.program)}|${mtime(spec.args[0] ?? '')}|${spec.network}|${mtime(spec.network ?? '')}|${mtime(entry.manifest ?? '')}`;
    const cached = this.hellos.get(id);
    if (cached?.stamp === stamp) return cached.info;
    const proc = new EngineProcess(spec, { label: entry.name });
    try {
      proc.send({ type: 'hello', protocol: 'jep', host: this.host });
      const hello = await proc.expect((m) => m.type === 'hello', timeoutMs);
      if (hello.protocol !== 'jep') throw new Error(`it speaks "${hello.protocol}", not jep`);
      const info = {
        name: String(hello.engine?.name ?? entry.name),
        author: String(hello.engine?.author ?? ''),
        version: hello.engine?.version ? String(hello.engine.version) : '',
        net: hello.engine?.x_net ? String(hello.engine.x_net) : '',
        protocol: hello.engine?.x_protocol === 'uci' ? 'uci' : 'jep',
        rules: Array.isArray(hello.rules) ? hello.rules : [],
        views: Array.isArray(hello.views) ? hello.views : [],
        features: Array.isArray(hello.features) ? hello.features : [],
        options: Array.isArray(hello.options) ? hello.options : [],
      };
      this.hellos.set(id, { stamp, info });
      return info;
    } catch (err) {
      const tail = proc.stderr.trim().split('\n').slice(-3).join(' ').slice(0, 300);
      throw new Error(`${entry.name}: ${err.message}${tail ? ` (${tail})` : ''}`);
    } finally {
      await proc.quit(800);
    }
  }
}
