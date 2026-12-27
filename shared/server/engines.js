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
// This repository's engines never run from where they are: each build is
// copied once to a folder of its own and runs from there, so that training can
// install a new build, and cargo rebuild one, while engines are running. The
// copy is told its network (JIEQI_NET): the one beside the program, a run's
// newest generation, or any file.

import { existsSync } from 'node:fs';
import { join, resolve, dirname, basename } from 'node:path';
import { tmpdir } from 'node:os';
import { randomUUID } from 'node:crypto';
import { EngineProcess, splitArgs } from './engine-process.js';
import {
  cleanCopies, filesOf, findProgram, listDir, mtime, ourEngine, programCopy, readNetwork, uciManifest,
} from './engine-files.js';
import { ROOT, readJSONObject, writeJSONFile } from './files.js';

export const BASELINE = join(ROOT, 'standard', 'reference', 'engine', 'baseline.js');
/** The bridge that runs a UCI engine as a JEP engine. */
export const BRIDGE = join(ROOT, 'bridge', 'uci.js');
const COPIES = join(tmpdir(), 'jieqi-engines');
const COPY_DAYS = 7;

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

  /**
   * Every engine: { id, name, command, args, cwd, source, modified, protocol, ours, bundled }, where
   * `source` is 'found', 'builtin' or 'added'; `ours` is the OURS entry of one of this repository's
   * engines, which take networks; and `bundled` is the network beside it (readNetwork), if it has one.
   * An engine that speaks UCI has the `protocol` 'uci' and, if it was found in engines/, `manifest`,
   * its engine.json.
   */
  list() {
    return this._entries().map((e) => {
      const ours = ourEngine(e.command);
      return { ...e, ours, bundled: ours ? readNetwork(join(dirname(e.command), ours.network)) : null };
    });
  }

  get(id) {
    return this._entries().find((e) => e.id === id) ?? null;
  }

  _entries() {
    const builtin = { id: 'baseline', name: 'jieqi-baseline', command: BASELINE, args: [], cwd: '', source: 'builtin', protocol: 'jep' };
    const added = this._added().map((e) => ({ ...e, args: splitArgs(e.args), source: 'added', protocol: e.protocol ?? 'jep' }));
    return [...listDir(this.dir).map((name) => this._found(name)).filter(Boolean), builtin, ...added]
      .map((e) => ({ ...e, modified: mtime(e.command) }));
  }

  /** The engine in engines/<name>, or null if there is none. */
  _found(name) {
    const folder = join(this.dir, name);
    const entry = { id: `engines/${name}`, name, args: [], cwd: folder, source: 'found', protocol: 'jep' };
    const uci = uciManifest(folder);
    if (uci) return { ...entry, name: uci.name || name, command: uci.program, protocol: 'uci', manifest: uci.file };
    const command = findProgram(folder);
    if (!command) return null;
    // An engine is listed by its folder's name, ours in its own folder by its proper name.
    const ours = ourEngine(command);
    return { ...entry, name: ours?.engine === name ? ours.name : name, command };
  }

  /** The entry `idOrEntry` names, or an error saying there is none. */
  _entry(idOrEntry) {
    const e = typeof idOrEntry === 'string' ? this.get(idOrEntry) : idOrEntry;
    if (!e) throw new Error(`there is no engine "${idOrEntry}"`);
    return e;
  }

  // ---------------------------------------------------------------- Added by hand

  /** The engines added by hand, as engines/engines.json keeps them. */
  _added() {
    const { added } = readJSONObject(this.file);
    return Array.isArray(added) ? added.filter((e) => e?.id && e.command) : [];
  }

  _saveAdded(added) {
    writeJSONFile(this.file, { ...readJSONObject(this.file), added });
  }

  /** Adds an engine by hand; `protocol` is 'jep' (the default) or 'uci', for one the bridge runs. */
  add({ name, command, args, cwd, protocol = 'jep' }) {
    const text = (value) => String(value ?? '').trim();
    if (!text(command)) throw new Error('an engine needs a program to run');
    if (protocol !== 'jep' && protocol !== 'uci') throw new Error(`"${protocol}" is not a protocol the apps speak (jep or uci)`);
    const entry = {
      id: `added/${randomUUID().slice(0, 8)}`,
      name: text(name) || basename(text(command)),
      command: text(command),
      args: text(args),
      cwd: text(cwd),
      protocol,
    };
    this._saveAdded([...this._added(), entry]);
    return entry.id;
  }

  remove(id) {
    const added = this._added();
    if (!added.some((e) => e.id === id)) throw new Error('only engines added by hand can be removed');
    this._saveAdded(added.filter((e) => e.id !== id));
    this.hellos.delete(id);
  }

  // ---------------------------------------------------------------- Networks

  /**
   * The runs that have networks, runs/<run>/nets/gen-N.jnn, with the engine each trains (its
   * config.json says): [{ run, engine, newest: { gen, path } }].
   */
  _runs() {
    const dir = join(this.root, 'runs');
    return listDir(dir).flatMap((run) => {
      const { engine } = readJSONObject(join(dir, run, 'config.json'));
      const newest = listDir(join(dir, run, 'nets')).filter((f) => /^gen-\d+\.jnn$/.test(f)).at(-1);
      if (!engine || !newest) return [];
      return [{ run, engine, newest: { gen: parseInt(newest.slice(4), 10), path: join(dir, run, 'nets', newest) } }];
    });
  }

  /** Each run with its newest network, as readNetwork gives it, the most recently trained run first. */
  networks() {
    return this._runs()
      .map((r) => ({ ...r, newest: { ...r.newest, ...readNetwork(r.newest.path) } }))
      .filter((r) => r.newest.id)
      .sort((a, b) => b.newest.modified - a.newest.modified);
  }

  /**
   * The network file a choice names, or null for none: { kind: 'bundled' } the one beside the
   * program (the default), { kind: 'newest', run } that run's newest generation, { kind: 'file', path }.
   * Only this repository's engines take one.
   */
  _networkPath(entry, choice) {
    const ours = ourEngine(entry.command);
    if (!ours) return null;
    if (choice?.kind === 'file') return choice.path ? resolve(this.root, String(choice.path)) : null;
    if (choice?.kind === 'newest') return this._runs().find((r) => r.run === choice.run)?.newest.path ?? null;
    const beside = join(dirname(entry.command), ours.network);
    return existsSync(beside) ? beside : null;
  }

  // ---------------------------------------------------------------- Running one

  /**
   * What child_process.spawn needs to start an engine, plus `program` (the program itself) and
   * `network` (the network file it is told to load, for one of this repository's engines).
   */
  spec(idOrEntry, { network: choice } = {}) {
    const e = this._entry(idOrEntry);
    const program = e.command;
    const cwd = e.cwd || undefined;
    if (e.protocol === 'uci') {
      // The bridge speaks JEP for it; its engine.json, or the command line, says how to run it.
      const how = e.manifest ? ['--config', e.manifest] : ['--program', program, ...(cwd ? ['--cwd', cwd] : []), '--', ...e.args];
      return { command: process.execPath, args: [BRIDGE, ...how], program, network: null };
    }
    // A script, such as the baseline, is run by this Node.
    if (/\.[cm]?js$/.test(program)) return { command: process.execPath, args: [program, ...e.args], cwd, program, network: null };
    const network = this._networkPath(e, choice);
    const env = network ? { ...process.env, JIEQI_NET: network } : process.env;
    return { command: ourEngine(program) ? this._copyOf(program) : program, args: e.args, cwd, env, program, network };
  }

  /** The copy to run of one of this repository's engines, or the program itself where none can be made. */
  _copyOf(program) {
    try {
      return programCopy(program, this.copies);
    } catch {
      return program; // no room for a copy, or no program
    }
  }

  /** The program's and the network's files as they are now, to tell when either has changed. */
  files(id, { network } = {}) {
    const e = this._entry(id);
    return filesOf(e.command, this._networkPath(e, network));
  }

  /** What an engine says about itself, { name, version, net, rules, views, options }, asked once per build. */
  async hello(id) {
    const entry = this._entry(id);
    const spec = this.spec(entry);
    const stamp = JSON.stringify([spec.args, filesOf(spec.program, spec.network), mtime(entry.manifest ?? '')]);
    const known = this.hellos.get(id);
    if (known?.stamp === stamp) return known.info;
    const proc = new EngineProcess(spec, { label: entry.name });
    try {
      const { engine, rules, views, options } = await proc.hello(this.host);
      const info = {
        name: engine?.name ?? entry.name,
        version: engine?.version ?? '',
        net: engine?.x_net ?? '',
        rules: rules ?? [],
        views: views ?? [],
        options: options ?? [],
      };
      this.hellos.set(id, { stamp, info });
      return info;
    } finally {
      await proc.quit(800);
    }
  }
}
