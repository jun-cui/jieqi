// The stage: the board and, at each end of it, what belongs to the side there: its name, hidden
// pieces, clock, score and captures. Under it, the bar for going through the game.

import { RED, BLACK, parseMoveCode, sideName } from 'jieqi-standard';
import { h, fill } from 'jieqi-shared/web/dom.js';
import { icon } from 'jieqi-shared/web/icons.js';
import { iconButton } from 'jieqi-shared/web/controls.js';
import { Board, glyph } from 'jieqi-shared/web/board.js';
import { redScore } from 'jieqi-shared/web/score.js';
import { formatClock } from 'jieqi-shared/web/text.js';
import { engineArrows } from './arrows.js';
import { parseControl, timeLabel, timesAt } from './clock.js';
import { openTime } from './dialogs.js';
import { SIDES, capturedPieces, poolOf, scoreAt, sideLabel } from './jieqi.js';
import { resultText, scoreText } from './words.js';

/** Captured pieces a column holds (style.css sizes them to fit eight in half the board). */
const CAPTURES_PER_COLUMN = 8;
const DECIDED = { 'red-win': 1, draw: 0.5, 'black-win': 0 };

export class Stage {
  constructor(app) {
    this.app = app;
    this.flipped = false;
    /** A move that is shown while it is looked at, or while its outcome is chosen: { from, to }. */
    this.preview = null;
    /** The end of a game whose result was put away. */
    this.dismissed = null;

    this.board = new Board();
    this.board.addEventListener('move', ({ detail }) => app.moves.byHand(detail));
    this.board.addEventListener('edit-click', ({ detail }) => app.editor.onClick(detail));
    this.board.addEventListener('edit-drag', ({ detail }) => app.editor.onDrag(detail));

    const box = (name) => h('div', { class: name });
    const end = () => ({ strip: box('strip'), score: box('pct-num'), captures: box('cap-list') });
    const [top, bottom] = this.ends = [end(), end()];
    this.clocks = Object.fromEntries(Object.keys(SIDES)
      .map((side) => [side, h('button', { class: 'clock', onclick: (e) => openTime(app, e.currentTarget) })]));
    this.captures = h('div', { class: 'captures' }, top.captures, bottom.captures);
    this.banner = h('button', { class: 'result-banner hidden', title: 'Hide', onclick: () => this._dismiss() });
    this.playThrough = iconButton(icon('play'), 'Play through the moves', () => app.moves.togglePlayThrough());
    this.el = h('section', { class: 'stage' }, h('div', { class: 'stage-inner' },
      top.strip,
      h('div', { class: 'board-row' },
        h('div', { class: 'pct' }, top.score, bottom.score),
        h('div', { class: 'board-wrap' }, this.board.el, this.banner),
        this.captures),
      bottom.strip,
      h('nav', { class: 'nav' },
        iconButton(icon('dfirst'), 'Start (Home)', () => app.moves.toStart()),
        iconButton(icon('prev'), 'Back (←)', () => app.moves.back()),
        this.playThrough,
        iconButton(icon('next'), 'Forward (→)', () => app.moves.forward()),
        iconButton(icon('dlast'), 'End (End)', () => app.moves.toEnd()))));
  }

  flip() {
    this.flipped = !this.flipped;
    this.render();
  }

  /** Draws it all. With `slide`, the move that led to the position slides. */
  render({ slide = false } = {}) {
    const { app, board } = this;
    const { settings, editor, tree, players } = app;
    const { coords, glyphs, showRoles, showLegal, animate } = settings;
    board.setOptions({ flipped: this.flipped, coords, glyphs, showRoles, showLegal, animate });
    board.setEditMode(!!editor);
    if (editor) board.setPosition(editor.pos);
    else {
      const { game, entry, layout } = tree.current;
      const yours = !players.thinking && !players.byEngine[sideName(game.turn)] && !app.engines.review && !players.resultAt(tree.current);
      board.setPosition(game.position, {
        legal: yours ? game.legalMoves() : [], lastMove: entry, slide: slide && entry, peek: app.peek ? layout : null,
      });
    }
    this.renderEnds();
    this.renderClocks();
    this.renderArrows();
    this.renderScore();
    this._renderResult();
  }

  /** Calls `draw(end, side)` for the top and the bottom of the board. */
  _eachEnd(draw) {
    const top = this.flipped ? RED : BLACK;
    draw(this.ends[0], top);
    draw(this.ends[1], -top);
  }

  /** The names, the hidden pieces and the captures of both sides, as the view in use knows them. */
  renderEnds() {
    const { app } = this;
    const { settings, editor, tree, players } = app;
    const node = tree.current;
    const game = editor ? null : tree.viewGame(node, app.displayView(node));
    const position = editor?.pos ?? game.position;
    const captured = game ? capturedPieces(game) : { [RED]: [], [BLACK]: [] };
    const ended = game && players.resultAt(node);
    this._eachEnd(({ strip, captures }, side) => {
      const name = sideName(side);
      const engine = game && players.byEngine[name] && app.engines.slotFor(name).name;
      strip.classList.toggle('turn', position.turn === side && !ended);
      fill(strip,
        h('div', { class: 'who' }, h('span', { class: ['disc', name] }), h('span', { class: 'name' }, SIDES[name]),
          engine && h('span', { class: 'engine-tag', title: 'The engine plays this side' }, engine)),
        settings.pools && this._pool(position, side),
        game && this.clocks[name]);
      // What a side has captured is the other's.
      fill(captures, captured[-side].map(({ type, dark, round }) => h('span', {
        class: ['cap', sideName(-side), dark && 'was-dark', !type && 'unknown'],
        title: `${type ? '' : 'Not identified: '}${dark ? 'dark when captured' : 'captured'}, move ${round}`,
      }, type ? glyph(-side, type, settings.glyphs) : '?')));
    });
    this.captures.classList.toggle('two-columns', Object.values(captured).some((pieces) => pieces.length > CAPTURES_PER_COLUMN));
  }

  _pool(position, side) {
    const { items, unknown } = poolOf(position, side);
    return items.length > 0 && h('div', { class: 'pool', title: `${sideLabel(side)}'s dark pieces can still be these` },
      items.map(({ type, count }) => h('span', { class: ['chip-piece', sideName(side)] },
        h('span', { class: 'g' }, glyph(side, type, this.app.settings.glyphs)), h('span', {}, count))),
      unknown > 0
        && h('span', { class: 'unknown-note', title: 'Captured dark pieces whose identity this view was not told' }, `+${unknown} unseen`));
  }

  /** What each side has left: on the clock, or as the record of the game says. */
  renderClocks() {
    const { tree, players, settings } = this.app;
    const node = tree.current;
    const { clock, onClock } = players;
    const left = onClock ? clock.left(node) : timesAt(node);
    const low = Math.min(60000, Math.max(10000, parseControl(clock.control).baseMs / 8));
    for (const [side, label] of Object.entries(SIDES)) {
      const el = this.clocks[side];
      const ms = left?.[`${side}_ms`];
      el.classList.toggle('hidden', !left);
      el.classList.toggle('past', !onClock);
      el.classList.toggle('on', !!clock.running && sideName(node.game.turn) === side);
      el.classList.toggle('low', onClock && ms < low);
      el.title = onClock ? `${label}'s time left (${timeLabel(settings)})` : 'The time left, from the record of the game';
      el.textContent = left ? formatClock(ms) : '';
    }
  }

  /** What the engines would play here, and over it the move that is looked at. */
  renderArrows() {
    const { app } = this;
    const { engines, players, settings } = app;
    const shown = settings.arrows && (engines.analyzing || players.thinking);
    const arrows = engineArrows(engines.slots
      .map((slot, color) => ({ color, best: shown && slot.bestAt(app.tree.current) }))
      .filter(({ best }) => best));
    if (this.preview) arrows.push({ ...this.preview, colors: ['preview'], width: 7 });
    this.board.setArrows(arrows);
  }

  /** Shows a move, given by its code, as an arrow; or none (null). */
  showMove(code) {
    const { from, to } = code ? parseMoveCode(code) : {};
    this.preview = code && { from, to };
    this.renderArrows();
  }

  /** Red's score { ev, kill } of the position on the board, or null. */
  get _score() {
    const { app } = this;
    if (app.editor) return null;
    const node = app.tree.current;
    if (node.game.result) return { ev: DECIDED[node.game.result.outcome] };
    const { out } = app.engines.main;
    const now = out?.node === node && out.iterations[0];
    return now ? redScore(now.score, node.game.turn) : scoreAt(node, app.viewFor(node));
  }

  /** Each side's expected score, beside its half of the board. */
  renderScore() {
    const score = this._score;
    const style = this.app.settings.evalStyle;
    this._eachEnd(({ score: el }, side) => {
      el.className = `pct-num ${sideName(side)}`;
      el.classList.toggle('idle', !score);
      if (!score) {
        el.title = '';
        fill(el, '–');
        return;
      }
      const mine = redScore(score, side);
      const text = scoreText(mine, style);
      const unit = !mine.kill && style === 'pct' ? '%' : '';
      const killer = mine.kill > 0 ? side : -side;
      el.title = `${sideLabel(side)}: ${mine.kill ? `${sideLabel(killer)} kills in ${Math.abs(mine.kill)}` : text + unit}`;
      fill(el, mine.kill < 0 ? 0 : text, unit && h('small', {}, unit));
    });
  }

  /** How the game ended, over the board, until it is put away. */
  _renderResult() {
    const { tree, editor, players } = this.app;
    const result = !editor && tree.current !== this.dismissed && players.resultAt(tree.current);
    this.banner.classList.toggle('hidden', !result);
    if (!result) return;
    const { who, why } = resultText(result);
    fill(this.banner, h('b', {}, who), h('span', {}, why));
  }

  _dismiss() {
    this.dismissed = this.app.tree.current;
    this._renderResult();
  }

  /** Whether the game is being played through. */
  renderNav() {
    fill(this.playThrough, icon(this.app.moves.playingThrough ? 'pause' : 'play'));
  }
}
