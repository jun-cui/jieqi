// The settings of a match. The page's form fills them in, the server plays by them, and match.json
// keeps them.

import { parseRuleset } from 'jieqi-standard';

const HOUR_MS = 3600000;

/** The numbers of a match: what each usually is, and the least and the most it can be. */
export const NUMBERS = {
  games: { usual: 200, min: 1, max: 1000000 },
  concurrency: { usual: 2, min: 1, max: 64 },
  maxMoves: { usual: 400, min: 2, max: 100000 },
  graceMs: { usual: 1000, min: 0, max: 600000 },
  idleTimeoutMs: { usual: 120000, min: 1000, max: 24 * HOUR_MS },
};

/** Those of a limit. It keeps the numbers of every kind, and its `kind` says which count. */
export const LIMIT_NUMBERS = {
  nodes: { usual: 10000, min: 1, max: 1e12 },
  depth: { usual: 8, min: 1, max: 128 },
  timeMs: { usual: 200, min: 1, max: HOUR_MS },
  baseMs: { usual: 60000, min: 100, max: 10 * HOUR_MS },
  incMs: { usual: 600, min: 0, max: HOUR_MS },
};
const LIMIT_KINDS = ['nodes', 'depth', 'time', 'clock'];

/** Games are played side by side, so each engine gets a small part of the computer unless it is given more. */
const USUAL_OPTIONS = { threads: 1, hash_mb: 64 };

/** Engine 'A' or 'B' of a match, with the options it is given before each game. */
export const engineOf = (key, { id = '', name = id || key, options } = {}) => ({
  key, id: String(id), name: String(name), options: { ...USUAL_OPTIONS, ...options },
});

/** The `numbers` in `given`, whole and in range. One that is missing, or no number, is the one in `others`, or as usual. */
const numbersOf = (given, numbers, others = {}) => Object.fromEntries(Object.entries(numbers).map(([name, { usual, min, max }]) => {
  const n = Math.round(Number(given[name] ?? NaN));
  return [name, Number.isNaN(n) ? others[name] ?? usual : Math.min(max, Math.max(min, n))];
}));

/**
 * Settings with every value in range, and what is missing as usual:
 *
 * - `engines`: A and B, each { key, id, name, options }
 * - `games`, and `concurrency`, how many are played at a time
 * - `limits`: { kind, nodes, depth, timeMs, baseMs, incMs }, and as `B` the engine's own, of the same kind, or null
 * - `openings`: 'paired', with the seed of the layouts in `seed` if it is given, or 'random'
 * - `rules`: a ruleset (rules, section 11)
 * - `maxMoves`: a game that gets this long is a draw
 * - `sprt`: { elo0, elo1 } to stop the match as soon as this test has decided (stats.js), or null
 * - `graceMs`: how late a move may come
 * - `idleTimeoutMs`: how long an engine may take for a move under a limit that is not one of time
 */
export function normalizeConfig({ engines = [], limits = {}, sprt, seed, openings, rules, ...numbers } = {}) {
  const kind = LIMIT_KINDS.includes(limits.kind) ? limits.kind : 'nodes';
  const shared = numbersOf(limits, LIMIT_NUMBERS);
  const [elo0, elo1] = [sprt?.elo0, sprt?.elo1].map((elo) => Number(elo ?? NaN));
  return {
    engines: ['A', 'B'].map((key, i) => engineOf(key, engines[i])),
    ...numbersOf(numbers, NUMBERS),
    limits: { kind, ...shared, B: limits.B ? { kind, ...numbersOf(limits.B, LIMIT_NUMBERS, shared) } : null },
    openings: openings === 'random' ? 'random' : 'paired',
    seed: String(seed ?? '').trim(),
    rules: parseRuleset(rules || undefined).id,
    sprt: elo1 > elo0 ? { elo0, elo1 } : null,
  };
}
