// The statistics of a match, from engine A's side: a win is 1, a draw 1/2, a loss 0. The server
// stops a match by them, and the page shows them.

const Z95 = 1.959964;

/** Both error rates of the sequential test, α and β, and the log-likelihood ratio at which it decides, either way. */
const ERROR_RATE = 0.05;
const DECIDES_AT = Math.log((1 - ERROR_RATE) / ERROR_RATE);

/** The error function (Abramowitz and Stegun, 7.1.26). */
function erf(x) {
  const t = 1 / (1 + 0.3275911 * Math.abs(x));
  const tail = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
  return Math.sign(x) * (1 - tail * Math.exp(-x * x));
}

/** The Elo difference that gives an expected score, on the logistic scale. */
export function eloFromScore(score) {
  const share = Math.min(Math.max(score, 1e-6), 1 - 1e-6);
  return -400 * Math.log10(1 / share - 1);
}

export const scoreFromElo = (elo) => 1 / (1 + 10 ** (-elo / 400));

/**
 * The 95% interval of a mean score over n samples with this variance, by the normal approximation.
 * With no spread at all it is the Wilson interval, which bounds the variance by p(1 − p).
 */
function scoreInterval(score, variance, n) {
  if (variance > 1e-12) {
    const half = Z95 * Math.sqrt(variance / n);
    return [Math.max(0, score - half), Math.min(1, score + half)];
  }
  const k = (Z95 * Z95) / n;
  const center = (score + k / 2) / (1 + k);
  const half = (Z95 / (1 + k)) * Math.sqrt((score * (1 - score)) / n + k / (4 * n));
  return [Math.max(0, center - half), Math.min(1, center + half)];
}

/** What n samples from 0 to 1 say: their mean `score` and its `variance`, and the `elo` difference with its 95% interval, `lo` to `hi`. */
function estimate(samples) {
  const n = samples.length;
  if (!n) return { n };
  const score = samples.reduce((sum, x) => sum + x, 0) / n;
  const variance = samples.reduce((sum, x) => sum + (x - score) ** 2, 0) / n;
  const [lo, hi] = scoreInterval(score, variance, n).map(eloFromScore);
  return { n, score, variance, elo: eloFromScore(score), lo, hi };
}

/** Games one by one: what they say, how many were won, drawn and lost, and the likelihood of superiority. */
export function scoreSummary(scores) {
  const [W, D, L] = [1, 0.5, 0].map((score) => scores.filter((x) => x === score).length);
  const los = W + L ? 0.5 * (1 + erf((W - L) / Math.sqrt(2 * (W + L)))) : 0.5;
  return { kind: 'games', ...estimate(scores), W, D, L, los };
}

/**
 * Pairs of games, one layout with both colors: what they say, with a variance that leaves out most of
 * the luck of the layout, and how many pairs gave 0, ½, 1, 1½ and 2 points.
 */
export function pairSummary(results) {
  const pairs = [...Map.groupBy(results, ({ pair }) => pair).values()].filter((games) => games.length === 2);
  const points = pairs.map(([first, second]) => first.scoreA + second.scoreA);
  const counts = [0, 0.5, 1, 1.5, 2].map((p) => points.filter((x) => x === p).length);
  return { kind: 'pairs', ...estimate(points.map((x) => x / 2)), counts };
}

/**
 * The sequential probability ratio test of H0, Elo = elo0, against H1, Elo = elo1, in its
 * generalized form: the log-likelihood ratio `llr` of a normal model of the samples, games or pairs.
 * It decides once the ratio leaves [−bound, bound]. Early on the variance is pulled toward a cautious
 * prior, so that a few lucky results cannot decide it.
 */
export function sprt({ kind, n, score, variance }, { elo0, elo1 }) {
  if (!n) return { llr: 0, bound: DECIDES_AT, decision: null };
  const prior = kind === 'pairs' ? 0.125 : 0.25;
  const cautious = (n * variance + prior) / (n + 1);
  const [s0, s1] = [scoreFromElo(elo0), scoreFromElo(elo1)];
  const llr = (n * (s1 - s0) * (2 * score - s0 - s1)) / (2 * cautious);
  return { llr, bound: DECIDES_AT, decision: llr >= DECIDES_AT ? 'H1' : llr <= -DECIDES_AT ? 'H0' : null };
}

/** How an engine searched: its average depth, nodes and time a move, each null if it told none. */
function searchAverages(results, key) {
  const told = results.map(({ search }) => search?.[key]).filter(Boolean);
  const average = (field, count) => {
    const [sum, n] = [field, count].map((name) => told.reduce((total, s) => total + s[name], 0));
    return n ? sum / n : null;
  };
  return { depth: average('depth', 'depthN'), nodes: average('nodes', 'nodesN'), ms: average('ms', 'moves') };
}

/** All that a match with these settings shows of its results, where `elo` is the summary the Elo difference is taken from. */
export function summarize(results, { openings, sprt: bounds }) {
  const games = scoreSummary(results.map(({ scoreA }) => scoreA));
  const pairs = openings === 'paired' ? pairSummary(results) : null;
  const count = (outcome) => results.filter((r) => r.outcome === outcome).length;
  const byReason = Map.groupBy(results, ({ reason }) => reason);
  return {
    games,
    pairs,
    elo: pairs?.n ? pairs : games,
    sprt: bounds && sprt(pairs ?? games, bounds),
    reasons: Object.fromEntries([...byReason].map(([reason, { length }]) => [reason, length])),
    search: { A: searchAverages(results, 'A'), B: searchAverages(results, 'B') },
    colors: { red: count('red-win'), black: count('black-win') },
  };
}

/** A match in one line of the history. */
export function historyEntry({ id, created, state, busy = false, verdict, config, results }) {
  const { games: { W, D, L }, elo: { elo = null } } = summarize(results, config);
  return {
    id, created, state, busy, verdict, W, D, L, elo,
    engines: config.engines.map(({ name }) => name),
    games: config.games,
    played: results.length,
  };
}
