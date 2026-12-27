// Scores, results and files in words, as the GUI writes them.

import { REASONS } from 'jieqi-shared/web/text.js';

const signed = (n) => String(n).replace('-', '−');

/**
 * A score { ev, kill } by the setting `evalStyle`: 'pct' is the expected score in percent, "54.4",
 * and 'score' the scale engines use, "+71". A proven kill is "#3", or "#−3" for one by the other side.
 */
export function scoreText({ ev, kill }, style) {
  if (kill) return `#${signed(kill)}`;
  if (style === 'pct') return (ev * 100).toFixed(1);
  const share = Math.min(Math.max(ev, 1e-6), 1 - 1e-6);
  const score = Math.round(400 * Math.log(share / (1 - share)));
  return `${score > 0 ? '+' : ''}${signed(score)}`;
}

const OUTCOMES = { 'red-win': 'Red wins', 'black-win': 'Black wins', draw: 'Draw' };

/** A result: { who, why }, as "Red wins" and "kill". */
export const resultText = ({ outcome, reason }) => ({ who: OUTCOMES[outcome], why: REASONS[reason] ?? reason });

/** The last part of a path. */
export const fileName = (path) => String(path).split(/[\\/]/).pop();

/** A file's time: "5 Dec 01:09". */
export function fileTime(ms) {
  const d = new Date(ms);
  const two = (n) => String(n).padStart(2, '0');
  return `${d.getDate()} ${d.toLocaleString('en', { month: 'short' })} ${two(d.getHours())}:${two(d.getMinutes())}`;
}
