// The files engines are made of: their programs, the network files of this
// repository's engines, and the copies of their builds, which are what runs.

import {
  readdirSync, statSync, existsSync, mkdirSync, renameSync, copyFileSync, rmSync, utimesSync,
  openSync, readSync, closeSync, fstatSync,
} from 'node:fs';
import { join, resolve, extname, basename } from 'node:path';
import { createHash } from 'node:crypto';
import { readJSONObject } from './files.js';

const WINDOWS = process.platform === 'win32';
const EXE = WINDOWS ? '.exe' : '';

/**
 * This repository's engines: `name`, what it is called; `program`, the name of its program;
 * `network`, the file beside it that it plays with unless told otherwise; `engine`, the name
 * runs/<run>/config.json gives it.
 */
const OURS = [
  { name: 'Taida', program: 'taida', network: 'taida.jnn', engine: 'taida' },
];

/** Which of this repository's engines a program is a build of, or null. */
export const ourEngine = (program) => OURS.find((o) => basename(program).toLowerCase() === o.program + EXE) ?? null;

/** What is at a path, or null if there is nothing to see. */
function stat(path) {
  try {
    return statSync(path);
  } catch {
    return null;
  }
}

/** When a file was last changed, in ms; 0 if there is none. */
export const mtime = (path) => stat(path)?.mtimeMs ?? 0;

/** The names in a folder, gen-10 after gen-9; none if there is no such folder. */
export function listDir(path) {
  try {
    return readdirSync(path).sort((a, b) => a.localeCompare(b, 'en', { numeric: true }));
  } catch {
    return [];
  }
}

function isProgram(path) {
  const st = stat(path);
  if (!st?.isFile()) return false;
  return WINDOWS ? extname(path).toLowerCase() === '.exe' : !extname(path) && (st.mode & 0o111) !== 0;
}

/** The engine program in a folder: one of this repository's engines, or else the only program there. */
export function findProgram(folder) {
  const programs = listDir(folder).filter((name) => isProgram(join(folder, name)));
  const name = programs.find(ourEngine) ?? (programs.length === 1 ? programs[0] : null);
  return name && join(folder, name);
}

/**
 * The engine.json of a folder that holds a UCI engine (bridge/README.md): { file, program, name },
 * or null if the folder has none.
 */
export function uciManifest(folder) {
  const file = join(folder, 'engine.json');
  const { protocol, program, name } = readJSONObject(file);
  if (protocol !== 'uci' || typeof program !== 'string' || !program) return null;
  return { file, program: resolve(folder, program), name: typeof name === 'string' ? name.trim() : '' };
}

/**
 * What a network file says about itself, read from its header and its last 8 bytes (the checksum),
 * as the engines read them: { path, description, id, modified }, or null if the file is not a
 * network. `id` is the one the engine reports for it ("a9a38c29").
 */
export function readNetwork(path) {
  let fd;
  try {
    fd = openSync(path, 'r');
    const { size, mtimeMs } = fstatSync(fd);
    // "JQNN", the format, six layer sizes, and the description with its length before it.
    const head = Buffer.alloc(Math.min(size, 4096));
    readSync(fd, head, 0, head.length, 0);
    if (head.toString('latin1', 0, 4) !== 'JQNN') return null;
    const at = 4 + 4 + 6 * 4;
    const length = head.readUInt32LE(at);
    if (at + 4 + length > head.length) return null;
    const tail = Buffer.alloc(8);
    readSync(fd, tail, 0, 8, size - 8);
    return {
      path: resolve(path),
      description: head.toString('utf8', at + 4, at + 4 + length),
      id: ((tail.readUInt32LE(4) ^ tail.readUInt32LE(0)) >>> 0).toString(16).padStart(8, '0'),
      modified: mtimeMs,
    };
  } catch {
    return null;
  } finally {
    if (fd !== undefined) closeSync(fd);
  }
}

/** A program and its network file as they are now: { program: { path, modified }, network: readNetwork() or { path, missing } or null }. */
export function filesOf(program, network) {
  return {
    program: { path: program, modified: mtime(program) },
    network: network ? (readNetwork(network) ?? { path: resolve(network), missing: true }) : null,
  };
}

// ------------------------------------------------------------------ Copies of builds

/**
 * The copy of `program` to run: one per build (path, size and time), made the first time it is
 * needed. The copy's folder is touched on each use; folders unused for a week are removed.
 */
export function programCopy(program, dir) {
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

/** Remove copies of builds not used for `days` days; a copy that is running stays. */
export function cleanCopies(days, dir) {
  const cutoff = Date.now() - days * 86400000;
  for (const name of listDir(dir)) {
    const folder = join(dir, name);
    if (mtime(folder) >= cutoff) continue;
    try {
      rmSync(folder, { recursive: true, force: true });
    } catch {
      // in use
    }
  }
}
