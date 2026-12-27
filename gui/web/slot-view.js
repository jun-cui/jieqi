// How an engine panel looks: the engine, the network it says it loaded, the value of each reveal of
// its best move, its best moves, and one entry per completed depth, the newest first.

import { sideName } from 'jieqi-standard';
import { h, fill, arrange } from 'jieqi-shared/web/dom.js';
import { icon, engineSideIcon } from 'jieqi-shared/web/icons.js';
import { iconButton } from 'jieqi-shared/web/controls.js';
import { glyph } from 'jieqi-shared/web/board.js';
import { redScore } from 'jieqi-shared/web/score.js';
import { formatMs, formatNodes } from 'jieqi-shared/web/text.js';
import { SIDES, notateLine } from './jieqi.js';
import { choiceLabel } from './networks.js';
import { openSlotOptions } from './slot-options.js';
import { scoreText } from './words.js';

/** How many depths are shown. */
const DEPTHS = 14;

/**
 * An engine reports many times a second, and what the user has open or is about to click has to
 * outlive that: render() changes the parts of the panel that stay where they are, and builds a line
 * of the output again only when it says something else.
 */
export class SlotView {
  constructor(slot) {
    const { app } = slot;
    this.slot = slot;
    /** What was drawn, by what it was drawn for. */
    this.drawn = new WeakMap();
    this.listed = null;

    this.swatch = h('span', { class: 'swatch' });
    this.select = h('select', { title: 'Engine', onchange: () => app.engines.choose(slot, this.select.value || null) });
    this.verb = h('span', { class: 'verb' });
    this.speed = h('span', { class: 'speed' });
    this.state = h('span', { class: 'state' }, this.verb, this.speed);
    this.sides = Object.keys(SIDES).map((side) => iconButton(engineSideIcon(side), '', () => app.players.take(slot, side), 'sm plays'));
    this.closer = iconButton(icon('x'), 'Close this engine', () => app.engines.remove(slot), 'sm');
    this.head = h('div', { class: 'slot-head' }, this.swatch, this.select, this.state, this.sides,
      iconButton(icon('sliders'), 'Engine settings', (e) => openSlotOptions(slot, e.currentTarget), 'sm'), this.closer);
    this.el = h('div', { class: 'slot' }, this.head);
  }

  /** The element `make` builds for `owner`, kept under `name` and built again only for another `key`. */
  _kept(owner, name, key, make) {
    if (!this.drawn.has(owner)) this.drawn.set(owner, new Map());
    const mine = this.drawn.get(owner);
    if (mine.get(name)?.key !== key) mine.set(name, { key, el: make() });
    return mine.get(name).el;
  }

  /**
   * The output that belongs to the board now. An engine's search for the move it has just played
   * stays in view until something else starts.
   */
  get _output() {
    const { app, out, searching } = this.slot;
    const node = app.tree.current;
    const justPlayed = out?.mode === 'play' && !searching && out.node === node.parent;
    return out?.node === node || justPlayed ? out : null;
  }

  render() {
    const out = this._output;
    this._renderHead(out);
    arrange(this.el, this.head, this._network(), this._message(out) ?? this._lines(out));
  }

  _renderHead(out) {
    const { slot } = this;
    const { app, entry, searching } = slot;
    const { list, slots } = app.engines;
    const listed = JSON.stringify(list.map((e) => [e.id, e.name]));
    if (this.listed !== listed) {
      this.listed = listed;
      fill(this.select, h('option', { value: '' }, 'No engine'), list.map((e) => h('option', { value: e.id }, e.name)));
    }
    const chosen = entry?.id ?? '';
    if (this.select.value !== chosen) this.select.value = chosen;
    this.swatch.style.background = `var(--arrow-${slot.index})`;

    const starting = slot.session && !slot.ready;
    const doing = out?.mode === 'play' ? 'thinking' : 'analyzing';
    this.state.classList.toggle('busy', searching);
    this.verb.textContent = starting ? 'starting…' : searching ? doing : '';
    this.speed.textContent = searching && out?.nps ? `${formatNodes(out.nps)}/s` : '';

    // Which sides it plays is a question only among several engines: the toolbar turns them on and off.
    const several = slots.length > 1;
    this.closer.classList.toggle('hidden', !several);
    Object.entries(SIDES).forEach(([side, label], i) => {
      const button = this.sides[i];
      const mine = app.engines.slotFor(side) === slot;
      const plays = mine && app.players.byEngine[side];
      button.classList.toggle('hidden', !several);
      button.classList.toggle('mine', mine);
      button.classList.toggle('on', plays);
      button.title = plays ? `Plays ${label}` : `Let this engine play ${label}`;
      button.setAttribute('aria-pressed', plays);
      button.disabled = !entry;
    });
  }

  /**
   * Under the engine's name: the network it says it runs, green when that is the one it was given,
   * red with the reason when it is not. A click chooses another.
   */
  _network() {
    const { slot } = this;
    const { app, entry, network, session } = slot;
    if (!entry?.ours || !session) return null;
    if (!network) {
      return this._kept(slot, 'network', '',
        () => h('div', { class: 'net-line wait' }, h('span', { class: 'dot' }), 'loading the network…'));
    }
    const { id, description, problem, why } = network;
    const choice = app.networks.choiceFor(entry);
    const title = (problem ? [
      problem + (why && `: ${why}`),
      id && `It runs ${description} (${id}) instead.`,
    ] : [
      `The engine reports ${description} (${id}),`,
      `the network in ${session.files.network?.path ?? 'its folder'}.`,
      choice.kind === 'newest' && `A newer generation of ${choice.run} is loaded as soon as training makes it.`,
      choice.kind === 'bundled' && 'Training replaces it when it installs a new generation, and it is reloaded then.',
    ]).concat('Click to choose another network.').filter(Boolean).join('\n');
    return this._kept(slot, 'network', title, () => h('button', {
      class: ['net-line', problem ? 'bad' : 'ok'],
      title,
      onclick: (e) => app.networks.openMenu(slot, e.currentTarget),
    }, h('span', { class: 'dot' }),
    h('span', { class: 'what' }, problem ?? description, why && h('span', { class: 'why' }, ` — ${why}`)),
    !problem && h('span', { class: 'how' }, choiceLabel(choice)),
    h('span', { class: 'chev' }, icon('next'))));
  }

  /** What there is to say instead of lines: an error, or what is missing for them. */
  _message(out) {
    const { slot } = this;
    const { app, entry, error, searching, session } = slot;
    if (error) {
      return this._kept(slot, 'message', `${error} ${!session}`, () => h('div', { class: 'empty err' }, h('span', {}, error),
        // An engine that stopped can be started again here, without choosing it anew.
        entry && !session && h('button', { class: 'btn', onclick: () => slot.restart('started again') }, icon('restart'), 'Start again')));
    }
    if (entry && out && (out.iterations.length || searching)) return null;
    const waiting = app.engines.analyzing || out;
    const text = !entry ? 'Choose an engine to analyze with.' : waiting ? 'Waiting for the engine…' : 'Press Analyze (Space) to start.';
    return this._kept(slot, 'message', text, () => h('div', { class: 'empty' }, text));
  }

  _lines(out) {
    const { slot } = this;
    const { notation, glyphs, evalStyle } = slot.app.settings;
    const shown = [notation, glyphs, evalStyle];
    const mover = out.position.turn;
    const red = (score) => scoreText(redScore(score, mover), evalStyle);
    const [best] = out.candidates;
    const candidates = out.candidates.slice(0, slot.lines);
    const parts = [];
    if (best?.reveals.length) {
      parts.push(this._kept(out, 'breakdown', JSON.stringify([best.reveals, shown]), () => h('div', {
        class: 'breakdown', title: "Red's score if the moving dark piece turns out to be…",
      }, best.reveals.map(({ type, p, score }) => h('span', {
        class: ['chip-piece', sideName(mover)], title: `${Math.round(p * 1000) / 10}% likely`,
      },
        h('span', { class: 'g' }, glyph(mover, type, glyphs)), h('span', { class: 'v' }, red(score)))))));
    }
    if (candidates.length > 1) {
      parts.push(this._kept(out, 'candidates', JSON.stringify([candidates, shown]), () => h('div', { class: 'cands' },
        candidates.map(({ move, score, line }) => h('div', {
          class: 'cand',
          onclick: () => slot.app.moves.playLine(out, line, 0),
          onmouseenter: () => slot.app.stage.showMove(move),
          onmouseleave: () => slot.app.stage.showMove(null),
        }, h('span', { class: 'v' }, red(score)), this._line(out, line, { playable: false }))))));
    }
    // "Depth · Red · Time · NPS" over the moves.
    const log = this._kept(out, 'log', '', () => h('div', { class: 'log' }));
    parts.push(arrange(log, out.iterations.slice(0, DEPTHS).map((entry, i) => {
      const { depth, score, line, time_ms, nps } = entry;
      const el = this._kept(entry, 'entry', shown.join(), () => h('div', { class: 'it' },
        h('div', { class: 'hd' }, [
          `Depth ${depth}`, `Red ${red(score)}`, `Time ${formatMs(time_ms)}`, nps && `NPS ${formatNodes(nps)}`,
        ].map((text) => text && h('span', {}, text))),
        this._line(out, line, { playable: true })));
      el.classList.toggle('old', i > 0);
      return el;
    })));
    return parts;
  }

  /** A line in notation. If it is `playable`, a click on a move plays the line up to it. */
  _line(out, line, { playable }) {
    const { app } = this.slot;
    const moves = notateLine(out.position, line, app.settings.notation);
    return h('div', { class: 'main-line' }, moves.map(({ code, text, full }, i) => [
      h('span', {
        class: 'm', title: full === code ? code : `${full}  ${code}`, onclick: playable && (() => app.moves.playLine(out, line, i)),
      }, text), ' ',
    ]));
  }
}
