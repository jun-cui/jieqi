// The files the servers read and write: JSON written whole or not at all, and
// the arena's matches, which the GUI can open too.

import { readFileSync, writeFileSync, renameSync, mkdirSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

/** The repository. */
export const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..');

/** Where the arena keeps its matches: a folder each, with match.json and games.jgrl. */
export const MATCHES = join(ROOT, 'arena', 'matches');

/**
 * The JSON value in `file`, or `fallback` if there is none or it is not JSON. A byte order mark,
 * which some Windows editors put first, is skipped: refusing the file would make the next save
 * write the new values alone and lose the rest.
 */
export function readJSONFile(file, fallback = null) {
  try {
    return JSON.parse(readFileSync(file, 'utf8').replace(/^\uFEFF/, ''));
  } catch {
    return fallback;
  }
}

/** The JSON object in `file`; an empty one if there is none. */
export function readJSONObject(file) {
  const value = readJSONFile(file, {});
  return value && typeof value === 'object' && !Array.isArray(value) ? value : {};
}

/**
 * Writes `value` to `file` as JSON (indented by `indent` spaces, 0 for one line), through a
 * file of its own that then takes the old one's place: a reader sees the old file or the new
 * one, never half of either.
 */
export function writeJSONFile(file, value, { indent = 2 } = {}) {
  mkdirSync(dirname(file), { recursive: true });
  const tmp = `${file}.${process.pid}.tmp`;
  writeFileSync(tmp, `${JSON.stringify(value, null, indent || undefined)}\n`);
  renameSync(tmp, file);
}

/**
 * Whether `id` can name a match: letters, digits, `_`, `.` and `-`, the first of them a letter, a
 * digit or `_`, so never a path, and never `.` or `..`, which would name the folder of the matches
 * or the arena's own.
 */
export const isMatchId = (id) => typeof id === 'string' && /^\w[\w.-]*$/.test(id);

/** The arbiter's record of game `round` (from 1) of match `id`, or null if it has not been played. */
export function readMatchGame(id, round, dir = MATCHES) {
  if (!isMatchId(id)) return null;
  let text;
  try {
    text = readFileSync(join(dir, id, 'games.jgrl'), 'utf8');
  } catch {
    return null;
  }
  for (const line of text.split('\n')) {
    if (!line.trim()) continue;
    const record = JSON.parse(line);
    if (Number(record.tags?.round) === Number(round)) return record;
  }
  return null;
}
