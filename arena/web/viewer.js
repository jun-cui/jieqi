// One game of a match on a board: the one that was picked or, until one is, what is being played.

import { BLACK, Game, Position, RED, sideName } from 'jieqi-standard';
import { Board } from 'jieqi-shared/web/board.js';
import { iconButton } from 'jieqi-shared/web/controls.js';
import { arrange, h, s } from 'jieqi-shared/web/dom.js';
import { icon } from 'jieqi-shared/web/icons.js';
import { toast, toastError } from 'jieqi-shared/web/popups.js';
import { redScore } from 'jieqi-shared/web/score.js';
import { api } from 'jieqi-shared/web/server.js';
import { formatClock } from 'jieqi-shared/web/text.js';
import { markText, reasonText, remarks } from './words.js';

const SIDES = [RED, BLACK];
/** How often a clock that runs is drawn. */
const CLOCK_MS = 100;
/** The height of the graph in its own units; its width is 100. */
const GRAPH = 40;

/** A game that is shown: its positions, and what each move came with. */
class Replay {
  constructor({ config }, { index, red, black }, start = Position.start()) {
    this.index = index;
    /** The engine of each side, 'A' or 'B'. */
    this.keys = { [RED]: red, [BLACK]: black };
    this.game = new Game(start, { rules: config.rules });
    /** The codes of the moves; and every position, from the start, with the move that led to it. */
    this.codes = [];
    this.positions = [this.game.position.clone()];
    this.moves = [null];
    /** Red's expected score by the engine that made each move, where it told one. */
    this.evals = [];
    /** What Red and Black had left in every position; null without a game clock. */
    this.clocks = null;
    /** The moment the side to move began to think, while the game is in progress. */
    this.since = null;
    /** The result, once the game has ended and its record has been read. */
    this.result = null;
  }

  /** How many moves have been played. */
  get last() {
    return this.codes.length;
  }

  /** Whether `codes` go on from the moves played here. A game that was called off begins anew. */
  leadsTo(codes) {
    return this.codes.every((code, i) => code === codes[i]);
  }

  /** Plays those of `codes`, the moves of the game so far, that have not been played here. */
  play(codes) {
    for (const code of codes.slice(this.last)) {
      this.moves.push(this.game.play(code));
      this.positions.push(this.game.position.clone());
      this.codes.push(code);
    }
  }
}

/** A finished game, from the arbiter's record of it. */
function replayOf(match, result, record) {
  const replay = new Replay(match, result, Position.parse(record.start));
  replay.play(record.moves);
  replay.result = result;
  const { limits } = match.config;
  if (limits.kind === 'clock') {
    replay.clocks = [SIDES.map((side) => ((replay.keys[side] === 'B' && limits.B) || limits).baseMs)];
  }
  for (const { after, visibility, score, clock } of record.annotations) {
    if (clock && replay.clocks) replay.clocks[after] = [clock.red_ms, clock.black_ms];
    if (score) replay.evals[after - 1] = redScore(score, SIDES.find((side) => sideName(side) === visibility)).ev;
  }
  return replay;
}

/** Each engine's expected score for Red, move by move, and where the position on the board is. */
class Graph {
  constructor() {
    this.lines = { A: s('polyline', { class: 'a' }), B: s('polyline', { class: 'b' }) };
    this.now = s('line', { y1: 0, y2: GRAPH, class: 'now' });
    const middle = s('line', { x1: 0, x2: 100, y1: GRAPH / 2, y2: GRAPH / 2, class: 'mid' });
    this.el = h('div', { class: 'spark', title: 'Each engine’s expected score for Red' },
      s('svg', { viewBox: `0 0 100 ${GRAPH}`, preserveAspectRatio: 'none' }, middle, this.lines.A, this.lines.B, this.now));
  }

  draw({ keys, evals, last }, at) {
    const x = (move) => ((move / Math.max(last, 1)) * 100).toFixed(2);
    const points = { A: [], B: [] };
    evals.forEach((ev, i) => {
      if (ev !== null) points[keys[SIDES[i % 2]]].push(`${x(i + 1)},${((1 - ev) * GRAPH).toFixed(2)}`);
    });
    for (const [key, line] of Object.entries(this.lines)) line.setAttribute('points', points[key].join(' '));
    for (const end of ['x1', 'x2']) this.now.setAttribute(end, x(at));
    this.el.classList.toggle('hidden', !points.A.length && !points.B.length);
  }
}

export class Viewer {
  constructor(app) {
    this.app = app;
    this.match = null;
    /** The index of the game that was picked, or null to follow the games in progress; and of the one to show. */
    this.picked = null;
    this.index = null;
    /** The game on the board, and how many of its moves have been played there. */
    this.replay = null;
    this.at = 0;
    /** The index of the game whose record was asked for last. */
    this.asked = null;

    this.title = h('b');
    this.state = h('span', { class: 'faint' });
    this.outcome = h('span', { class: 'r' });
    this.remarks = h('div', { class: 'remarks' });
    /** By side: which engine it is, its name, and its clock. */
    this.sides = Object.fromEntries(SIDES.map((side) => [side, { key: h('span'), name: h('span'), clock: h('span') }]));
    this.board = new Board({ interactive: false });
    this.board.setOptions({ coords: 'none', animate: false });
    this.count = h('span', { class: 'count' });
    this.graph = new Graph();
    this.inGui = h('button', { class: 'btn', onclick: () => this._openInGui() }, icon('external'), 'Open in GUI');
    this.follow = h('button', { class: 'btn ghost', onclick: () => this.pick(null) }, 'Follow live');
    this.foot = h('div', { class: 'foot' });

    const who = (side) => {
      const { key, name, clock } = this.sides[side];
      return h('div', { class: 'who' }, h('span', { class: ['disc', sideName(side)] }), key, name, clock);
    };
    const step = (image, title, to) => iconButton(icon(image), title, () => this._go(to()), 'sm');
    this.el = h('div', { class: 'viewer' },
      h('div', { class: 'vh' }, this.title, this.state, this.outcome),
      this.remarks,
      who(BLACK), this.board.el, who(RED),
      h('div', { class: 'vnav' },
        step('first', 'Start', () => 0),
        step('prev', 'Back', () => this.at - 1),
        this.count,
        step('next', 'Forward', () => this.at + 1),
        step('last', 'End', () => this.replay.last)),
      this.graph.el,
      this.foot);
    setInterval(() => this.replay?.since && this._drawClocks(), CLOCK_MS);
  }

  /** Shows game `index` from now on, or with null the games in progress. */
  pick(index) {
    this.picked = index;
    this.asked = null;
    if (index === null) this.at = this.replay.last;
    this.app.render();
  }

  /**
   * Shows the game that was picked or, without a pick, the first of those in progress. When there
   * are none it stays with the one it showed last, unless that was called off, or takes the last one
   * played.
   */
  render() {
    const { match } = this.app;
    if (match.id !== this.match?.id) {
      this.picked = null;
      this.asked = null;
      this.replay = null;
    }
    this.match = match;
    const ended = match.results.find(({ index }) => index === this.replay?.index);
    this.index = this.picked ?? (match.live[0] ?? ended ?? match.results.at(-1))?.index ?? null;
    const isShown = ({ index }) => index === this.index;
    const live = match.live.find(isShown);
    const result = match.results.find(isShown);
    if (live) this._take(live);
    else if (this.replay) this.replay.since = null;
    if (result && !(this.replay?.result && isShown(this.replay))) this._read(result);
    this._draw();
  }

  /** Puts a game in progress on the board. It goes on there with the game, unless someone is looking at an earlier move. */
  _take({ moves, evals, clocks, since, ...game }) {
    const { replay } = this;
    const goesOn = replay?.index === game.index && !replay.result && replay.leadsTo(moves);
    const atEnd = !goesOn || this.at === replay.last;
    if (!goesOn) {
      this.replay = new Replay(this.match, game);
      this.asked = null; // what was read before is no longer on the board
    }
    this.replay.play(moves);
    Object.assign(this.replay, { evals, clocks, since });
    if (atEnd) this.at = this.replay.last;
  }

  /** Reads the record of a game that has been played, and puts it on the board. */
  async _read(result) {
    const { match } = this;
    const { index } = result;
    if (this.asked === index) return;
    this.asked = index;
    try {
      const record = await api(`/api/game?${new URLSearchParams({ id: match.id, game: index + 1 })}`);
      if (this.match.id !== match.id || this.index !== index) return; // another one is wanted by now
      const atEnd = this.replay?.index !== index || this.at === this.replay.last;
      this.replay = replayOf(match, result, record);
      if (atEnd) this.at = this.replay.last;
      this._draw();
    } catch (err) {
      toastError(err);
    }
  }

  /** Goes to the position after `at` moves. Whoever looks around in a game no longer follows the others. */
  _go(at) {
    this.picked = this.replay.index;
    this.at = Math.min(this.replay.last, Math.max(0, at));
    this._draw();
  }

  _openInGui() {
    const game = this.replay.index + 1;
    api('/api/open-in-gui', { id: this.match.id, game }).then(() => toast(`Game ${game} opens in the GUI`), toastError);
  }

  // ---------------------------------------------------------------- Drawing

  _draw() {
    const { match, replay, at, picked } = this;
    this.el.classList.toggle('hidden', !replay);
    if (!replay) return;
    const { index, keys, positions, moves, last, since, result } = replay;
    this.title.textContent = `Game ${index + 1}`;
    this.state.textContent = since === null ? '' : picked === null ? 'live, following' : 'live';
    this.outcome.textContent = result ? `${markText(result)} · ${reasonText(result.reason)}` : '';
    this.remarks.textContent = result ? remarks(result) : '';
    for (const side of SIDES) {
      const { key, name } = this.sides[side];
      key.className = `key ${keys[side]}`;
      key.textContent = keys[side];
      name.textContent = match.nameOf(keys[side]);
    }
    this.board.setPosition(positions[at], { lastMove: moves[at] });
    this.count.textContent = `${at} / ${last}`;
    this.graph.draw(replay, at);
    arrange(this.foot, result && this.inGui, picked !== null && match.live.length > 0 && this.follow);
    this._drawClocks();
  }

  /** What each side had left in the position on the board. In a game in progress the time of the side to move runs. */
  _drawClocks() {
    const { replay, at } = this;
    const { clocks, positions, last, since, result } = replay;
    SIDES.forEach((side, i) => {
      const { clock } = this.sides[side];
      const thinking = at === last && positions[at].turn === side;
      const runs = thinking && since !== null;
      clock.className = clocks ? `clock${runs ? ' on' : ''}` : 'hidden';
      if (!clocks) return;
      const fell = thinking && result?.reason === 'time';
      clock.textContent = formatClock(fell ? 0 : clocks[at][i] - (runs ? performance.now() - since : 0));
    });
  }
}
