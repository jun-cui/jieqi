// Engine panels. Each slot runs one engine process: it analyzes the current
// position, and plays the sides it is given. The panel shows the network the
// engine says it loaded, the score for Red, the reveal breakdown of the best
// move, the candidate lines, and one entry per completed depth, newest first.

import { RED, sideName } from 'jieqi-standard';
import { h, fill, arrange, popover, menu, segmented, formatNodes, formatMs, clockLabel, toast, api, optionControl } from '/shared/dom.js';
import { icon, engineSideIcon } from '/shared/icons.js';
import { glyph } from '/shared/board.js';
import { EngineSession } from './session.js';
import { notateLine, typeOf, SIDES } from './jieqi.js';
import { parseControl } from './clock.js';

export const MAX_SLOTS = 4;
const KEEP_ITERATIONS = 24;
const SHOW_ITERATIONS = 14;

/** Red's share of an expected score given for the side to move. */
export const redShare = (ev, turn) => (turn === RED ? ev : 1 - ev);

/** An evaluation for display: 'pct' (54.4) or 'score' (+71, on the engine's logistic scale). */
export function formatEval(evRed, killRed, style = 'pct', { long = false } = {}) {
  if (Number.isInteger(killRed) && killRed !== 0) {
    if (long) return `${killRed > 0 ? 'Red' : 'Black'} kills in ${Math.abs(killRed)}`;
    return `#${killRed > 0 ? '' : '−'}${Math.abs(killRed)}`;
  }
  if (!Number.isFinite(evRed)) return '';
  if (style === 'score') {
    const c = Math.min(Math.max(evRed, 1e-6), 1 - 1e-6);
    const sc = Math.round(400 * Math.log(c / (1 - c)));
    return sc > 0 ? `+${sc}` : sc < 0 ? `−${-sc}` : '0';
  }
  return (evRed * 100).toFixed(1);
}

/** The limits of a move by the settings' `play`; none under a game clock, when the engine takes its own time. */
export function limitsOf({ play, clock }) {
  if (clock?.on) return null;
  const v = Number(play?.value);
  if (play?.kind === 'depth') return { depth: Math.max(1, Math.round(v) || 8) };
  if (play?.kind === 'nodes') return { nodes: Math.max(1, Math.round(v) || 100000) };
  return { time_ms: Math.max(10, Math.round(v) || 1000) };
}

/** The time the engine plays with, in words: "5s a move", or the game clock, "10 min + 5 s". */
export function timeLabel({ play, clock }) {
  if (clock.on) {
    const { baseMs, incMs } = parseControl(clock.control);
    return clockLabel(baseMs, incMs);
  }
  const { depth, nodes, time_ms } = limitsOf({ play });
  return depth ? `depth ${depth}` : nodes ? `${formatNodes(nodes)} nodes a move` : `${formatMs(time_ms)} a move`;
}

const fileName = (path) => String(path ?? '').split(/[\\/]/).pop();

/** The element `make` builds, kept in `store` under `name` and built again only when `key` changes. */
function kept(store, name, key, make) {
  if (store[name]?.key !== key) store[name] = { key, el: make() };
  return store[name].el;
}

/** An engine's exit code in words: ended from outside, crashed (a Windows status), or the code. */
function exitText(code) {
  if (code === 4294967295 || code === -1 || typeof code === 'string') return 'its process was ended';
  if (Number.isInteger(code) && code > 255) return `it crashed (0x${code.toString(16).toUpperCase()})`;
  return `exit code ${code}`;
}

/** A file's time as "5 Dec 01:09". */
export function fileTime(ms) {
  if (!ms) return '';
  const d = new Date(ms);
  return `${d.getDate()} ${d.toLocaleString('en', { month: 'short' })} ${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`;
}

/** How a network choice reads: "with the engine", "newest of taida", or the file's name. */
export function choiceLabel(choice) {
  if (!choice) return '';
  if (choice.kind === 'newest') return `newest of ${choice.run}`;
  if (choice.kind === 'file') return fileName(choice.path);
  return 'with the engine';
}

/**
 * What one of this repository's engines says it loaded (its hello's x_net, "91958c17 taida gen 172"), checked against
 * the network file it was started with: { got: { id, description }, want, problem }.
 */
function checkNetwork(session) {
  const x = session.hello?.engine?.x_net;
  const got = typeof x === 'string' && x.trim() ? { id: x.trim().split(' ')[0], description: x.trim().split(' ').slice(1).join(' ') } : null;
  const want = session.files?.network ?? null;
  let problem = null;
  if (want?.missing) problem = `${fileName(want.path)} is not there`;
  else if (want && got?.id !== want.id) problem = `${fileName(want.path)} did not load`;
  else if (!want && got?.description === 'zero') problem = 'No network: it plays untrained';
  return { got, want, problem };
}

/** Why the engine could not load the network at `path`, from what it wrote on stderr. */
function loadError(stderr, path) {
  const line = stderr.split('\n').find((l) => l.includes('JIEQI_NET'));
  if (!line) return '';
  const at = path ? line.indexOf(`${path}: `) : -1;
  const why = at >= 0 ? line.slice(at + path.length + 2) : line;
  const m = /version (\d+) with sizes .*?reads version (\d+)/.exec(why);
  if (m) return m[1] !== m[2] ? `it is format ${m[1]}, this engine reads format ${m[2]}` : 'its layer sizes do not fit this engine';
  return why.trim();
}

export class EngineSlot {
  constructor(app, index, config) {
    this.app = app;
    this.index = index;
    this.engineId = config.engine ?? null;
    this.lines = config.lines ?? 1;
    // What the best move is worth for each identity its dark piece could have: up to half again
    // the work per depth, so it is asked for only when wanted.
    this.breakdown = !!config.breakdown;
    // The sides that are this engine's when an engine plays them: 'red', 'black' (app.takeSide).
    this.sides = Object.keys(SIDES).filter((side) => config.sides?.includes(side));
    this.session = null;
    this.error = null;
    this.out = null;
    this.files = null; // the program and network it was started with
    this.loaded = null; // checkNetwork()
    this._raf = 0;
    this._kept = {};
    this._build();
  }

  get color() {
    return this.index;
  }

  get entry() {
    return this.app.engines.find((e) => e.id === this.engineId) ?? null;
  }

  config() {
    return { engine: this.engineId, lines: this.lines, breakdown: this.breakdown, sides: this.sides };
  }

  // -------------------------------------------------------------- Process

  async setEngine(id) {
    this.close();
    this.engineId = id;
    this.error = null;
    this.out = null;
    this.files = null;
    this.loaded = null;
    this.render();
    const entry = this.entry;
    if (!entry) return;
    const presets = { ...(this.app.settings.engineOptions?.[id] ?? {}) };
    // This repository's engines are given their network when they start (see the server), not
    // as an option.
    if (entry.ours) delete presets.net;
    const network = entry.ours ? this.app.networkChoice(id) : null;
    const session = new EngineSession(this.app.socket, { ...entry, presets, network });
    this.session = session;
    session.addEventListener('search', (e) => this._search(e.detail.request));
    session.addEventListener('info', (e) => this._info(e.detail.info, e.detail.request));
    // The search's last word: the panel stops saying it is analyzing.
    session.addEventListener('bestmove', () => this._schedule());
    session.addEventListener('exit', (e) => {
      if (this.session !== session) return;
      const why = e.detail.error ?? (e.detail.stderr?.trim().split('\n').pop() || exitText(e.detail.code));
      this.error = `${entry.name} stopped: ${why}`;
      this.session = null;
      this.render();
      this.app.onSlotChange(this);
    });
    session.addEventListener('engine-error', (e) => {
      if (['bad-option', 'busy', 'unknown-type'].includes(e.detail.code)) toast(`${entry.name}: ${e.detail.message}`, { error: true });
      else if (e.detail.code !== 'illegal-move') this.error = `${e.detail.code}: ${e.detail.message}`;
      this.render();
    });
    this.render();
    try {
      await session.start();
    } catch (err) {
      if (this.session === session) {
        this.session = null;
        this.error = err.message;
        this.render();
      }
      return;
    }
    if (this.session !== session) return;
    this.files = session.files;
    if (entry.ours) this.loaded = checkNetwork(session);
    this.applyThreads();
    this.render();
    this.app.onSlotChange(this);
  }

  /** Start the engine again, for a new build or network; analysis goes on where it was. */
  async restart(reason) {
    await this.setEngine(this.engineId);
    const l = this.loaded;
    if (l?.problem) toast(`${this.entry?.name}: ${l.problem}`, { error: true });
    else if (reason) toast(`${this.entry?.name}: ${reason}`);
  }

  /**
   * Threads, unless set by hand: all the cores for one engine panel, an equal share for each of
   * several, so that their searches do not fight over the processor. Changing them clears the
   * engine's table, so they are only sent when the share changes.
   */
  applyThreads() {
    const option = this.session?.options.find((o) => o.name === 'threads');
    if (!option || this.manualThreads) return;
    const panels = Math.max(1, this.app.slots.filter((x) => x.engineId).length);
    const want = Math.max(option.min ?? 1, Math.floor(this.app.cores / panels));
    const now = this.session.optionValues.threads ?? option.default;
    if (want !== now) this.session.setOption('threads', want);
  }

  get manualThreads() {
    return this.app.settings.engineOptions?.[this.engineId]?.threads !== undefined;
  }

  close() {
    this.session?.quit();
    this.session = null;
  }

  supports(rules, view) {
    const hello = this.session?.hello;
    if (!hello) return false;
    return (hello.rules ?? []).includes(rules) && (hello.views ?? []).includes(view);
  }

  /** Analyze `node` from `view` until told otherwise. */
  analyze(tree, node, view) {
    if (!this.session || this.session.state === 'dead') return;
    if (!this.supports(tree.rules.id, view)) {
      this.stop();
      this.error = `${this.entry?.name ?? 'This engine'} cannot analyze ${tree.rules.id} from the ${view} view`;
      this.render();
      return;
    }
    this.error = null;
    const key = `${node.id}|${view}|a`;
    if (this.session.busy && this.out?.key === key && this.out.mode === 'analysis') return;
    this.session.analyze({
      rules: tree.rules.id,
      position: tree.enginePosition(node, view),
      infinite: true,
      candidates: this._candidates(),
      node,
      view,
      tree,
      key,
      mode: 'analysis',
    }).catch(() => {});
  }

  /**
   * Search `node` as the player of `side` and resolve with the engine's move message. Under a game
   * clock, `clock` is called as the search starts and gives both sides' times.
   */
  play(tree, node, side, { limits = null, clock = null } = {}) {
    if (!this.session) return Promise.reject(new Error('choose an engine first'));
    if (!this.supports(tree.rules.id, side)) return Promise.reject(new Error(`${this.entry?.name} cannot play ${tree.rules.id} as ${side}`));
    return this.session.analyze({
      rules: tree.rules.id,
      side,
      position: tree.enginePosition(node, side),
      limits,
      clock,
      node,
      view: side,
      tree,
      key: `${node.id}|${side}|p`,
      mode: 'play',
    });
  }

  /** Candidates for an analysis: the lines wanted, or one for the breakdown, or none (the fastest). */
  _candidates() {
    if (!this.session?.features.includes('candidates')) return 0;
    if (this.lines > 1) return this.lines;
    return this.breakdown ? 1 : 0;
  }

  stop() {
    this.session?.stop();
  }

  get searching() {
    return !!this.session?.busy;
  }

  // -------------------------------------------------------------- Output

  _search(req) {
    if (this.out?.key !== req.key) {
      const game = req.tree.viewGame(req.node, req.view);
      this.out = {
        key: req.key, node: req.node, view: req.view, mode: req.mode, game,
        pos: game.position, turn: game.position.turn, iterations: [], candidates: [], progress: null, reached: 0, kept: {},
      };
    } else {
      // The same position again, after a pause: the engine starts over, faster than the first time,
      // and what it had found stays until it is as deep again.
      this.out.mode = req.mode;
      this.out.reached = this.out.iterations[0]?.depth ?? 0;
    }
    this._schedule();
  }

  _info(info, req) {
    const out = this.out;
    if (!out || out.key !== req.key) return;
    const turn = out.turn;
    out.progress = {
      nodes: info.nodes ?? out.progress?.nodes,
      nps: info.nps ?? out.progress?.nps,
      time: info.time_ms ?? out.progress?.time,
      depth: info.depth ?? out.progress?.depth,
      seldepth: info.seldepth ?? out.progress?.seldepth,
    };
    if (info.depth < out.reached) {
      this._schedule();
      return;
    }
    if (info.score && typeof info.score.ev === 'number' && Number.isInteger(info.depth)) {
      const it = {
        depth: info.depth,
        seldepth: info.seldepth,
        ev: redShare(info.score.ev, turn),
        kill: Number.isInteger(info.score.kill) ? (turn === RED ? info.score.kill : -info.score.kill) : null,
        time: info.time_ms,
        nodes: info.nodes,
        nps: info.nps,
        line: Array.isArray(info.line) ? info.line : [],
        kept: {},
      };
      const top = out.iterations[0];
      if (top && top.depth === it.depth) out.iterations[0] = it;
      else out.iterations.unshift(it);
      if (out.iterations.length > KEEP_ITERATIONS) out.iterations.length = KEEP_ITERATIONS;
      // The game keeps what the first engine says, and what each engine says about its own moves.
      if (this.index === 0 || req.mode === 'play') {
        req.node.evals[req.view] = { score: info.score, depth: info.depth, line: it.line };
      }
    }
    if (Array.isArray(info.candidates) && info.candidates.length) out.candidates = info.candidates;
    this._schedule();
  }

  /** Red's expected score now, and the kill if one is proven. */
  evaluation() {
    const it = this.out?.iterations[0];
    return it ? { ev: it.ev, kill: it.kill, depth: it.depth } : null;
  }

  _schedule() {
    if (this._raf) return;
    this._raf = requestAnimationFrame(() => {
      this._raf = 0;
      this.render();
      this.app.onSlotUpdate(this);
    });
  }

  // -------------------------------------------------------------- Panel

  /**
   * The parts of the panel that stay. An engine reports many times a second, and what the user has
   * open or is about to click has to outlive that: render() changes these parts where they are, and
   * builds a line of the output again only when it says something else.
   */
  _build() {
    this.swatch = h('span', { class: 'swatch' });
    this.select = h('select', {
      title: 'Engine',
      onchange: (e) => {
        this.setEngine(e.target.value || null);
        this.app.saveSlots();
      },
    });
    this.verbEl = h('span', { class: 'verb' });
    this.speedEl = h('span', { class: 'speed' });
    this.stateEl = h('span', { class: 'state' }, this.verbEl, this.speedEl);
    this.sideButtons = Object.keys(SIDES).map((side) => h('button', { onclick: () => this.app.takeSide(this, side) }, engineSideIcon(side)));
    const options = h('button', { class: 'icon-btn sm', title: 'Engine settings', onclick: (e) => this.openOptions(e.currentTarget) }, icon('sliders'));
    this.closeButton = h('button', { class: 'icon-btn sm', title: 'Close this engine', onclick: () => this.app.removeSlot(this) }, icon('x'));
    this.head = h('div', { class: 'slot-head' }, this.swatch, this.select, this.stateEl, this.sideButtons, options, this.closeButton);
    this.el = h('div', { class: 'slot' }, this.head);
  }

  _renderHead(verb, speed, busy) {
    const app = this.app;
    const { engines } = app;
    const listed = JSON.stringify(engines.map((e) => [e.id, e.name]));
    if (this._listed !== listed) {
      this._listed = listed;
      fill(this.select, h('option', { value: '' }, 'No engine'), engines.map((e) => h('option', { value: e.id }, e.name)));
    }
    const chosen = this.entry ? this.engineId : '';
    if (this.select.value !== chosen) this.select.value = chosen;
    this.swatch.style.background = `var(--arrow-${this.color})`;
    this.stateEl.classList.toggle('busy', busy);
    if (this.verbEl.textContent !== verb) this.verbEl.textContent = verb;
    if (this.speedEl.textContent !== speed) this.speedEl.textContent = speed;
    // Which sides it plays is a question only among several engines: the toolbar turns them on and off.
    const several = app.slots.length > 1;
    this.closeButton.classList.toggle('hidden', !several);
    Object.entries(SIDES).forEach(([side, label], i) => {
      const button = this.sideButtons[i];
      const mine = app.slotFor(side) === this;
      const plays = mine && app.players[side];
      const look = ['icon-btn sm plays', !several && 'hidden', mine && 'mine', plays && 'on'].filter(Boolean).join(' ');
      if (button.className !== look) {
        button.className = look;
        button.title = plays ? `Plays ${label}` : `Let this engine play ${label}`;
        button.setAttribute('aria-pressed', String(plays));
      }
      button.disabled = !this.entry;
    });
  }

  render() {
    const app = this.app;
    const s = app.settings;
    const entry = this.entry;
    const cur = app.tree.current;
    // The engine's own search for the move it just played stays in view until something else starts.
    const out = this.out && (this.out.node === cur || (this.out.mode === 'play' && this.out.node === cur.parent && !this.searching)) ? this.out : null;
    const busy = this.searching;
    const nps = busy && out?.progress?.nps;
    const verb = this.error ? '' : !this.session ? (entry ? 'starting…' : '') : busy ? (out?.mode === 'play' ? 'thinking' : 'analyzing') : '';
    this._renderHead(verb, verb && nps ? `${formatNodes(nps)}/s` : '', busy);

    const parts = [this.head, this._networkLine()];
    const note = (text) => kept(this._kept, 'note', text, () => h('div', { class: 'empty' }, text));
    if (this.error) {
      // An engine that stopped can be started again here, without choosing it anew.
      const again = !!entry && !this.session;
      parts.push(kept(this._kept, 'error', JSON.stringify([this.error, again]), () => h('div', { class: 'empty err' }, h('span', {}, this.error),
        again ? h('button', { class: 'btn', onclick: () => this.restart('started again') }, icon('restart'), 'Start again') : null)));
    } else if (!entry) parts.push(note('Choose an engine to analyze with.'));
    else if (!out || (!out.iterations.length && !busy)) {
      parts.push(note(app.analyzing || out ? 'Waiting for the engine…' : 'Press Analyze (Space) to start.'));
    } else parts.push(...this._renderOutput(out, s));
    arrange(this.el, parts);
  }

  /**
   * Under the engine's name: the network it says it loaded, green when that is the file it was
   * given, red with the reason when it is not. A click chooses another.
   */
  _networkLine() {
    const entry = this.entry;
    if (!entry?.ours || !this.session) return null;
    const l = this.loaded;
    const choice = this.app.networkChoice(this.engineId);
    if (!l) return kept(this._kept, 'net', 'wait', () => h('div', { class: 'net-line wait' }, h('span', { class: 'dot' }), 'loading the network…'));
    const why = this._loadError();
    const title = l.problem
      ? [l.problem + (why ? `: ${why}` : ''), l.got ? `It runs ${l.got.description} (${l.got.id}) instead.` : '', 'Click to choose another network.'].filter(Boolean).join('\n')
      : [`The engine reports ${l.got?.description} (${l.got?.id}),`, `the network in ${l.want?.path ?? 'its folder'}.`,
        choice?.kind === 'newest' ? `A newer generation of ${choice.run} is loaded as soon as training makes it.` : '',
        choice?.kind === 'bundled' ? 'Training replaces it when it installs a new generation, and it is reloaded then.' : '',
        'Click to choose another network.'].filter(Boolean).join('\n');
    return kept(this._kept, 'net', title, () => h('button', {
      class: ['net-line', l.problem ? 'bad' : 'ok'],
      title,
      onclick: (e) => this.networkMenu(e.currentTarget),
    },
    h('span', { class: 'dot' }),
    l.problem
      ? h('span', { class: 'what' }, l.problem, why ? h('span', { class: 'why' }, ` — ${why}`) : null)
      : h('span', { class: 'what' }, l.got?.description || '?'),
    l.problem ? null : h('span', { class: 'how' }, choiceLabel(choice)),
    h('span', { class: 'chev' }, icon('next'))));
  }

  /** Why the network the engine was given did not load, when it can be told. */
  _loadError() {
    const want = this.loaded?.problem ? this.loaded.want : null;
    return want && !want.missing ? loadError(this.session?.stderr ?? '', want.path) : '';
  }

  /**
   * Choose the network: the one with the engine, a run's newest (it follows training), or a file.
   * A run whose newest is the network the engine already has with it is not listed a second time.
   */
  async networkMenu(anchor) {
    const app = this.app;
    const id = this.engineId;
    const entry = this.entry;
    if (!entry) return;
    await app.refreshNetworks();
    const choice = app.networkChoice(id);
    const pick = (c) => app.setNetwork(id, c);
    const item = (label, sub, on, onClick, title) => ({ label, sub, onClick, icon: on ? icon('check') : h('span', { class: 'menu-gap' }), checked: on, title });
    const items = [{ head: `Network for ${entry.name}` }];
    const following = (r) => choice?.kind === 'newest' && choice.run === r.run;
    const runs = app.runsOf(entry);
    const same = runs.filter((r) => r.newest.id === entry.bundled?.id);
    if (entry.bundled) {
      const on = choice?.kind === 'bundled' || same.some(following);
      items.push(item(entry.bundled.description, 'with the engine', on, () => pick(on ? choice : { kind: 'bundled' })));
    }
    for (const r of runs) {
      if (!same.includes(r)) items.push(item(r.newest.description || `gen ${r.newest.gen}`, `newest of ${r.run}`, following(r), () => pick({ kind: 'newest', run: r.run })));
    }
    if (choice?.kind === 'file') items.push(item(this.files?.network?.description || fileName(choice.path), fileName(choice.path), true, () => pick(choice)));
    items.push('sep', { label: 'Choose a file…', icon: icon('open'), onClick: () => this.browseNetwork() });
    menu(anchor, items, { className: 'net-menu' });
  }

  async browseNetwork() {
    let path = null;
    try {
      path = (await api('/api/browse', { kind: 'network', start: this.files?.network?.path ?? null })).path;
    } catch (err) {
      // Not on this computer (a phone), or not on Windows: the path, typed.
      path = window.prompt(`${err.message}.\nThe network file:`, this.files?.network?.path ?? '');
    }
    if (!path) return;
    try {
      await api('/api/network-info', { path });
    } catch (err) {
      toast(err.message, { error: true });
      return;
    }
    this.app.setNetwork(this.engineId, { kind: 'file', path });
  }

  _renderOutput(out, s) {
    const nodes = [];
    // The best move's outcomes, by what its dark piece turns out to be.
    const best = out.candidates[0];
    if (best?.reveals?.length) {
      const mover = out.turn;
      nodes.push(kept(out.kept, 'breakdown', JSON.stringify([best.reveals, s.glyphs, s.evalStyle]), () => h('div', { class: 'breakdown', title: "Red's score if the moving dark piece turns out to be…" },
        best.reveals.slice().sort((a, b) => typeOf(a.as) - typeOf(b.as)).map((r) => h('span', {
          class: ['chip-piece', sideName(mover)],
          title: `${Math.round(r.p * 1000) / 10}% likely`,
        }, h('span', { class: 'g' }, glyph(mover, typeOf(r.as), s.glyphs)), h('span', { class: 'v' }, formatEval(redShare(r.ev, mover), null, s.evalStyle)))))));
    }
    if (this.lines > 1 && out.candidates.length > 1) {
      const shown = out.candidates.slice(0, this.lines);
      nodes.push(kept(out.kept, 'cands', JSON.stringify([shown, s.notation, s.evalStyle]), () => h('div', { class: 'cands' }, shown.map((c) => {
        const line = Array.isArray(c.line) && c.line.length ? c.line : [c.move];
        return h('div', {
          class: 'cand',
          onclick: () => this.app.playLine(out, line, 0),
          onmouseenter: () => this.app.previewMove(c.move),
          onmouseleave: () => this.app.previewMove(null),
        }, h('span', { class: 'v' }, formatEval(redShare(c.ev, out.turn), null, s.evalStyle)), this._pv(out, line, notateLine(out.pos, line, s.notation), false));
      }))));
    }
    // One entry per completed depth, newest first, as "Depth · Red · Time · NPS" over the line.
    const log = kept(out.kept, 'log', '', () => h('div', { class: 'log' }));
    nodes.push(arrange(log, out.iterations.slice(0, SHOW_ITERATIONS).map((x, i) => {
      const entry = kept(x.kept, 'entry', `${s.notation} ${s.evalStyle}`, () => h('div', { class: 'it' },
        h('div', { class: 'hd' },
          h('span', {}, `Depth ${x.depth}`),
          h('span', {}, `Red ${formatEval(x.ev, x.kill, s.evalStyle)}`),
          h('span', {}, `Time ${formatMs(x.time)}`),
          x.nps ? h('span', {}, `NPS ${formatNodes(x.nps)}`) : null),
        this._pv(out, x.line, notateLine(out.pos, x.line, s.notation), true)));
      entry.classList.toggle('old', i > 0);
      return entry;
    })));
    return nodes;
  }

  /** A line in notation; each move can be clicked to play the line up to it. */
  _pv(out, codes, items, clickable) {
    const el = h('div', { class: 'pv' });
    items.forEach((st, i) => {
      el.append(h('span', {
        class: 'm',
        title: st.full === st.code ? st.code : `${st.full}  ${st.code}`,
        onclick: clickable ? (e) => {
          e.stopPropagation();
          this.app.playLine(out, codes, i);
        } : null,
      }, st.text), ' ');
    });
    return el;
  }

  // -------------------------------------------------------------- Options

  openOptions(anchor) {
    const app = this.app;
    const entry = this.entry;
    const hello = this.session?.hello;
    const rows = h('div', { class: 'rows' });
    const row = (label, hint, ...controls) => h('div', { class: 'row' },
      h('div', { class: 'label' }, label, hint ? h('small', {}, hint) : null), h('div', { class: 'ctl' }, controls));

    if (entry?.ours) {
      const l = this.loaded;
      rows.append(h('div', { class: 'section-title' }, 'Network'));
      const current = h('button', { class: ['btn', 'net-pick', l?.problem && 'bad'], onclick: (e) => this.networkMenu(e.currentTarget) },
        h('span', { class: 'dot' }),
        h('span', { class: 'grow' }, l?.problem ?? l?.got?.description ?? '…'),
        h('span', { class: 'faint' }, choiceLabel(app.networkChoice(this.engineId))),
        icon('next'));
      rows.append(current);
      if (l?.got && !l.problem) {
        rows.append(h('p', { class: 'opt-note' }, `Checked: the engine reports ${l.got.description} (${l.got.id}), the network in ${l.want ? fileName(l.want.path) : 'its folder'}.`));
      } else if (l?.problem) {
        const why = this._loadError();
        rows.append(h('p', { class: 'opt-note bad' }, [why, l.got ? `It runs ${l.got.description} instead.` : ''].filter(Boolean).join('. ')));
      }
    }

    rows.append(h('div', { class: 'section-title' }, 'Analysis'));
    rows.append(row('Lines', 'Best moves shown, each with its line',
      segmented([1, 2, 3, 4, 5].map((n) => [n, String(n)]), this.lines, (n) => {
        this.lines = n;
        app.saveSlots();
        app.restartAnalysis(true);
      })));
    rows.append(row('Reveal breakdown', 'The best move by what its dark piece turns out to be (slower)',
      h('input', {
        type: 'checkbox', checked: this.breakdown,
        onchange: (e) => {
          this.breakdown = e.target.checked;
          app.saveSlots();
          app.restartAnalysis(true);
        },
      })));

    rows.append(h('div', { class: 'section-title' }, 'Playing'));
    rows.append(row('Time', 'So much for each move, or a game clock',
      h('button', { class: 'btn', onclick: (e) => app.openTime(e.currentTarget) }, icon('clock'), timeLabel(app.settings))));

    if (hello) {
      const opts = (hello.options ?? []).filter((o) => !(entry?.ours && o.name === 'net'));
      if (opts.length) rows.append(h('div', { class: 'section-title' }, 'Engine'));
      for (const o of opts) rows.append(o.name === 'threads' ? this._threadsRow(o, row) : this._optionRow(o, row));
      const built = this.files?.program?.modified;
      rows.append(h('p', { class: 'opt-foot' },
        [hello.engine?.name, hello.engine?.version, built ? `built ${fileTime(built)}` : ''].filter(Boolean).join(' · '),
        h('br'),
        h('span', { class: 'path' }, this.files?.program?.path ?? entry?.command ?? '')));
    } else if (entry) rows.append(h('p', { class: 'faint' }, 'The engine is not running.'));
    popover(anchor, h('div', { class: 'slot-options' }, rows), { align: 'end' });
  }

  /** Threads: shared out automatically between the engine panels, or set by hand. */
  _threadsRow(o, row) {
    const app = this.app;
    const id = this.engineId;
    const value = () => this.session?.optionValues.threads ?? o.default;
    const input = h('input', {
      type: 'number', min: o.min ?? 1, max: o.max ?? null, step: 1, value: value(), disabled: !this.manualThreads, style: { width: '76px' },
      onchange: (e) => {
        const v = Math.max(o.min ?? 1, Math.min(o.max ?? 1024, Math.round(Number(e.target.value) || 1)));
        e.target.value = v;
        this.session?.setOption('threads', v);
        app.setEngineOption(id, 'threads', v);
        app.restartAnalysis(true);
      },
    });
    const auto = h('input', {
      type: 'checkbox', checked: !this.manualThreads,
      onchange: (e) => {
        app.setEngineOption(id, 'threads', e.target.checked ? undefined : value());
        input.disabled = e.target.checked;
        this.applyThreads();
        input.value = value();
        app.restartAnalysis(true);
      },
    });
    return row(o.label ?? 'Threads', 'Auto: the cores, shared between the engine panels',
      h('label', { class: 'check' }, auto, 'Auto'), input);
  }

  _optionRow(o, row) {
    const app = this.app;
    const id = this.engineId;
    const current = this.session?.optionValues[o.name] ?? app.settings.engineOptions?.[id]?.[o.name] ?? o.default;
    const set = (value) => {
      this.session?.setOption(o.name, value);
      app.setEngineOption(id, o.name, value === o.default ? undefined : value);
      // Options wait for the engine to be idle: restart the analysis so that this one counts now.
      app.restartAnalysis(true);
    };
    const control = o.kind === 'action'
      ? h('button', { class: 'btn', onclick: () => this.session?.setOption(o.name, true) }, 'Run')
      : optionControl(o, current, set);
    const el = row(o.label ?? o.name, null, control);
    el.title = o.name;
    return el;
  }
}
