// Numbers, times, rules and results in words, as both apps write them.

const two = (n) => String(n).padStart(2, '0');

/** So many of something: "1 game", "12 games". */
export const counted = (n, noun) => `${n} ${noun}${n === 1 ? '' : 's'}`;

/** A count of nodes: "950", "1.2K", "35K", "2.0M". */
export function formatNodes(n) {
  if (!Number.isFinite(n)) return '';
  const [size, unit] = n >= 999.5e6 ? [1e9, 'G'] : n >= 999.5e3 ? [1e6, 'M'] : n >= 1e3 ? [1e3, 'K'] : [1, ''];
  const x = n / size;
  return `${unit && x < 9.95 ? x.toFixed(1) : Math.round(x)}${unit}`;
}

/** How long something took: "850ms", "2.5s", "42s", "1:05", "2h07". */
export function formatMs(ms) {
  if (!Number.isFinite(ms)) return '';
  if (ms < 999.5) return `${Math.round(ms)}ms`;
  if (ms < 9950) return `${(ms / 1000).toFixed(1)}s`;
  const s = Math.round(ms / 1000);
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  return m < 60 ? `${m}:${two(s % 60)}` : `${Math.floor(m / 60)}h${two(m % 60)}`;
}

/** The time left on a clock: "9:58", "1:02:03", and tenths in the last ten seconds, "0:07.4". */
export function formatClock(ms) {
  const t = Math.max(0, ms);
  if (t < 10000) return `0:0${(Math.floor(t / 100) / 10).toFixed(1)}`;
  const s = Math.floor(t / 1000);
  const m = Math.floor(s / 60);
  return m < 60 ? `${m}:${two(s % 60)}` : `${Math.floor(m / 60)}:${two(m % 60)}:${two(s % 60)}`;
}

/** A game clock: "10 min + 5 s", "30 s + 0.3 s", "5 min". */
export function clockLabel(baseMs, incMs) {
  const base = baseMs >= 60000 && baseMs % 30000 === 0 ? `${baseMs / 60000} min` : `${baseMs / 1000} s`;
  return incMs ? `${base} + ${incMs / 1000} s` : base;
}

/** The last lines a program wrote to stderr, as one: with three, the message of a program in Rust that panicked is among them. */
export const lastWords = (stderr) => stderr.trim().split(/\s*\n\s*/).slice(-3).join(' ').slice(0, 300);

/** The rulesets to choose from (rules, section 11), each with its name. */
export const RULESETS = [
  ['jieqi', 'Jieqi'],
  ['jieqi+open-capture', 'Jieqi, captures told to both'],
];

/** The reasons a game can end for (spec 5, section 7). */
export const REASONS = {
  kill: 'kill',
  trap: 'no legal move',
  'perpetual-jiang': 'perpetual jiang',
  'perpetual-chase': 'perpetual chase',
  repetition: 'repetition',
  'move-limit': 'move limit',
  'bare-generals': 'bare Generals',
  resignation: 'resignation',
  time: 'time',
  forfeit: 'forfeit',
  agreement: 'agreement',
  adjudication: 'adjudication',
};
