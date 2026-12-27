// The match: how it stands, its games, and one of them on the board.

import { arrange, fill, h } from 'jieqi-shared/web/dom.js';
import { icon } from 'jieqi-shared/web/icons.js';
import { toastError } from 'jieqi-shared/web/popups.js';
import { api } from 'jieqi-shared/web/server.js';
import { formatMs, formatNodes } from 'jieqi-shared/web/text.js';
import { Games } from './games.js';
import { summarize } from './stats.js';
import { Viewer } from './viewer.js';
import { eloText, limitText, pointsText, reasonText } from './words.js';

const STATES = {
  running: 'running', pausing: 'pausing…', stopping: 'stopping…', paused: 'paused', stopped: 'stopped', finished: 'finished',
};

const percent = (part, whole) => `${Math.round((part / whole) * 100)}%`;
const measure = (content, title) => h('span', { class: 'm', title }, content);
const detail = (name, text) => h('span', {}, h('span', { class: 'k' }, name), text);

/** Who plays whom, with the points of both. */
function versus(match, { W, D, L }) {
  const side = (key) => h('span', { class: 'side' }, h('span', { class: ['key', key] }, key), match.nameOf(key));
  const points = h('span', { class: 'score' }, pointsText(W + D / 2), h('span', { class: 'sep' }, '–'), pointsText(L + D / 2));
  return [side('A'), points, side('B')];
}

/** The Elo difference, what it comes from, and what the sequential test has decided. */
function headline(match, { games, pairs, elo }) {
  const { W, D, L, los } = games;
  const from = elo === pairs ? 'From the pairs of games: the same layout, both colors' : 'From the games';
  const a = match.nameOf('A');
  return [
    h('span', { class: 'elo', title: from }, eloText(elo.elo),
      Math.abs(elo.elo) <= 1200 && h('small', {}, `± ${((elo.hi - elo.lo) / 2).toFixed(1)}`), h('small', {}, 'Elo')),
    games.n > 0 && [
      measure(['LOS ', h('b', {}, `${(los * 100).toFixed(1)}%`)], 'The likelihood that A is the stronger engine'),
      measure(['W ', h('b', {}, W), '  D ', h('b', {}, D), '  L ', h('b', {}, L)]),
    ],
    pairs?.n > 0 && measure(['Pairs ', h('b', {}, pairs.counts.join(' · '))], 'Pairs by points for A: 0, ½, 1, 1½, 2'),
    match.verdict && h('span', { class: ['verdict', match.verdict] }, `${a} is ${match.verdict === 'H1' ? '' : 'not '}stronger`),
  ];
}

/** How the games went, as shares of a bar as long as the match. */
function bar({ config }, { W, D, L }) {
  const share = (count) => `${(count / config.games) * 100}%`;
  return Object.entries({ w: W, d: D, l: L }).map(([name, count]) => h('div', { class: name, style: { width: share(count) } }));
}

/** How far the match is, how fast it goes, and what it is played with. */
function progress({ config, results, state, playedMs }) {
  const { games, limits, openings, rules } = config;
  const done = results.length;
  const perMinute = playedMs ? done / (playedMs / 60000) : 0;
  const pace = state === 'running' && done && done < games
    && `${perMinute.toFixed(perMinute < 10 ? 1 : 0)} a minute · ${formatMs(((games - done) / perMinute) * 60000)} to go`;
  return [
    `${done} of ${games} games`,
    STATES[state],
    playedMs > 0 && `${formatMs(playedMs)} ${state === 'finished' ? 'in all' : 'so far'}`,
    pace,
    [limitText(limits) + (limits.B ? ` (B: ${limitText(limits.B)})` : ''), openings, rules].join(' · '),
  ].filter(Boolean).map((text) => h('span', {}, text));
}

/** The sequential test, how each engine searched, and how the games ended. */
function details(match, { sprt, search, reasons, colors }) {
  const { config, results } = match;
  const searched = (key) => {
    const { depth, nodes, ms } = search[key];
    const told = [
      depth !== null && `depth ${depth.toFixed(1)}`,
      nodes !== null && `${formatNodes(nodes)} nodes`,
      ms !== null && `${formatMs(ms)} a move`,
    ].filter(Boolean);
    return told.length > 0 && detail(match.nameOf(key), told.join(' · '));
  };
  const ends = Object.entries(reasons).sort((a, b) => b[1] - a[1]).map(([reason, count]) => `${reasonText(reason)} ${count}`);
  const bound = sprt?.bound.toFixed(2);
  return [
    sprt && detail(`SPRT [${config.sprt.elo0}, ${config.sprt.elo1}]`, `LLR ${sprt.llr.toFixed(2)} (−${bound}, ${bound})`),
    searched('A'),
    searched('B'),
    results.length > 0 && [
      detail('Ends', ends.join(' · ')),
      detail('Red', `${percent(colors.red, results.length)} wins · Black ${percent(colors.black, results.length)}`),
    ],
  ];
}

export class MatchPage {
  constructor(app) {
    this.app = app;
    const button = (image, label, onclick) => h('button', { class: 'btn', onclick }, icon(image), label);
    this.pause = button('pause', 'Pause', () => api('/api/pause', {}).catch(toastError));
    this.stop = button('stop', 'Stop', () => api('/api/stop', {}).catch(toastError));
    this.goOn = button('play', 'Continue', () => app.goOn(app.match.id));
    this.download = h('a', { class: 'btn ghost', title: 'All games, as the arbiter’s records' }, icon('download'), 'Games');

    const box = (name) => h('div', { class: name });
    this.names = box('names');
    this.actions = box('actions');
    this.headline = box('headline');
    this.bar = box('progress');
    this.progress = box('progline');
    this.details = box('details');
    this.error = box('err-line');
    this.viewer = new Viewer(app);
    this.games = new Games((index) => this.viewer.pick(index));
    this.none = h('div', { class: 'empty-page' },
      'No match yet. ', h('button', { class: 'btn', onclick: () => app.show('new') }, 'Start one'));
    this.parts = [
      h('section', { class: 'summary' },
        h('div', { class: 'versus' }, this.names, this.actions), this.headline, this.bar, this.progress, this.details, this.error),
      h('div', { class: 'split' }, this.games.el, this.viewer.el),
    ];
    this.el = h('div');
    setInterval(() => this._renderProgress(), 1000); // the time goes on
  }

  render() {
    const { match } = this.app;
    arrange(this.el, match ? this.parts : this.none);
    if (!match) return;
    const summary = summarize(match.results, match.config);
    fill(this.names, versus(match, summary.games));
    this._renderActions(match);
    fill(this.headline, headline(match, summary));
    fill(this.bar, bar(match, summary.games));
    this._renderProgress();
    fill(this.details, details(match, summary));
    this.error.textContent = match.error ?? '';
    this.renderGames();
  }

  /** The games and the board, which change with every move in a game in progress. */
  renderGames() {
    const { match } = this.app;
    this.viewer.render();
    this.games.render(match, this.viewer.index);
  }

  _renderActions({ id, state, results }) {
    this.download.href = `/api/download?${new URLSearchParams({ id })}`;
    arrange(this.actions,
      state === 'running' && this.pause,
      ['pausing', 'paused', 'stopped'].includes(state) && this.goOn,
      ['running', 'pausing'].includes(state) && this.stop,
      results.length > 0 && this.download);
  }

  _renderProgress() {
    if (this.app.match) fill(this.progress, progress(this.app.match));
  }
}
