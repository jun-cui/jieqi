// Match statistics, from engine A's side: a win is 1, a draw 1/2, a loss 0.
// Pure functions, used by the server (to stop a match by SPRT) and by the page.

const Z95 = 1.959964;

/** Whether a match in this state has games in progress: running, or on its way to a pause or a stop. */
export const isBusy = (state) => state === 'running' || state === 'pausing' || state === 'stopping';

export function erf(x) {
  // Abramowitz and Stegun 7.1.26
  const s = Math.sign(x);
  const a = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * a);
  const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-a * a);
  return s * y;
}

/** The Elo difference that gives an expected score (logistic). */
export function eloFromScore(s) {
  const c = Math.min(Math.max(s, 1e-6), 1 - 1e-6);
  return -400 * Math.log10(1 / c - 1);
}

export function scoreFromElo(elo) {
  return 1 / (1 + 10 ** (-elo / 400));
}

/**
 * A 95% interval for a mean score over n samples with the given variance (normal approximation).
 * With no spread at all, the Wilson interval, which bounds the variance by p(1 − p).
 */
export function scoreInterval(s, variance, n) {
  if (variance > 1e-12) {
    const se = Math.sqrt(variance / n);
    return [Math.max(0, s - Z95 * se), Math.min(1, s + Z95 * se)];
  }
  const k = (Z95 * Z95) / n;
  const center = (s + k / 2) / (1 + k);
  const half = (Z95 / (1 + k)) * Math.sqrt((s * (1 - s)) / n + k / (4 * n));
  return [Math.max(0, center - half), Math.min(1, center + half)];
}

/** Games one by one: W/D/L, the score, Elo with its 95% interval, and the likelihood of superiority. */
export function scoreSummary(scores) {
  const n = scores.length;
  const W = scores.filter((x) => x === 1).length;
  const D = scores.filter((x) => x === 0.5).length;
  const L = n - W - D;
  if (!n) return { kind: 'games', n, W, D, L, score: null };
  const s = (W + D / 2) / n;
  const variance = (W * (1 - s) ** 2 + D * (0.5 - s) ** 2 + L * s ** 2) / n;
  const [lo, hi] = scoreInterval(s, variance, n);
  const los = W + L > 0 ? 0.5 * (1 + erf((W - L) / Math.sqrt(2 * (W + L)))) : 0.5;
  return { kind: 'games', n, W, D, L, score: s, variance, elo: eloFromScore(s), eloLo: eloFromScore(lo), eloHi: eloFromScore(hi), los };
}

/**
 * Paired games (one layout, both colors): the pentanomial counts of pair scores 0, ½, 1, 1½, 2,
 * and Elo from the pairs, whose variance leaves out most of the luck of the layout.
 */
export function pairSummary(results) {
  const byPair = new Map();
  for (const r of results) {
    if (!byPair.has(r.pair)) byPair.set(r.pair, []);
    byPair.get(r.pair).push(r);
  }
  const counts = [0, 0, 0, 0, 0];
  const xs = [];
  for (const list of byPair.values()) {
    if (list.length !== 2) continue;
    const x = list[0].scoreA + list[1].scoreA;
    counts[Math.round(x * 2)]++;
    xs.push(x / 2);
  }
  const n = xs.length;
  if (!n) return { kind: 'pairs', n, counts, score: null };
  const s = xs.reduce((a, b) => a + b, 0) / n;
  const variance = xs.reduce((a, x) => a + (x - s) ** 2, 0) / n;
  const [lo, hi] = scoreInterval(s, variance, n);
  return { kind: 'pairs', n, counts, score: s, variance, elo: eloFromScore(s), eloLo: eloFromScore(lo), eloHi: eloFromScore(hi) };
}

/**
 * The sequential probability ratio test of H0: Elo = elo0 against H1: Elo = elo1 (logistic Elo),
 * in its generalized form: the log-likelihood ratio of a normal model of the samples (games, or
 * pairs when the openings are paired). It decides once the ratio leaves
 * [ln(β / (1 − α)), ln((1 − β) / α)]. Early on, the variance is pulled toward a cautious prior so
 * that a few lucky results cannot decide it.
 */
export function sprt(summary, { elo0, elo1, alpha = 0.05, beta = 0.05 }) {
  const lower = Math.log(beta / (1 - alpha));
  const upper = Math.log((1 - beta) / alpha);
  if (!summary || !summary.n || summary.score === null) return { llr: 0, lower, upper, decision: null };
  const n = summary.n;
  const prior = summary.kind === 'pairs' ? 0.125 : 0.25;
  const variance = (n * summary.variance + prior) / (n + 1);
  const s0 = scoreFromElo(elo0);
  const s1 = scoreFromElo(elo1);
  const llr = (n * (s1 - s0) * (2 * summary.score - s0 - s1)) / (2 * variance);
  return { llr, lower, upper, decision: llr >= upper ? 'H1' : llr <= lower ? 'H0' : null };
}

/** Everything the match page shows, from the results so far. */
export function summarize(results, config) {
  const games = scoreSummary(results.map((r) => r.scoreA));
  const pairs = config?.openings === 'paired' ? pairSummary(results) : null;
  const best = pairs && pairs.n ? pairs : games;
  const reasons = {};
  for (const r of results) reasons[r.reason] = (reasons[r.reason] ?? 0) + 1;
  const search = {};
  for (const k of ['A', 'B']) {
    const t = { moves: 0, depth: 0, depthN: 0, nodes: 0, nodesN: 0, ms: 0 };
    for (const r of results) {
      const x = r.search?.[k];
      if (!x) continue;
      for (const f of Object.keys(t)) t[f] += x[f] ?? 0;
    }
    search[k] = {
      depth: t.depthN ? t.depth / t.depthN : null,
      nodes: t.nodesN ? t.nodes / t.nodesN : null,
      ms: t.moves ? t.ms / t.moves : null,
    };
  }
  const red = results.filter((r) => r.outcome === 'red-win').length;
  const black = results.filter((r) => r.outcome === 'black-win').length;
  return {
    games,
    pairs,
    elo: best.score === null ? null : { elo: best.elo, lo: best.eloLo, hi: best.eloHi, from: best.kind },
    sprt: config?.sprt ? sprt(best, config.sprt) : null,
    reasons,
    search,
    colors: { red, black, draw: results.length - red - black },
    plies: results.length ? results.reduce((a, r) => a + r.plies, 0) / results.length : null,
  };
}
