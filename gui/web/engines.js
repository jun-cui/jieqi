// Engine panels. Each slot runs one engine process: it analyzes the current
// position, and the first slot also plays when the engine has a side. The
// panel shows the network the engine says it loaded, the score for Red, the
// reveal breakdown of the best move, the candidate lines, and one entry per
// completed depth, newest first.

import { RED, sideName, parseMoveCode } from 'jieqi-standard';
import { h, fill, popover, menu, segmented, formatNodes, formatMs, toast, api, optionControl } from '/shared/dom.js';
import { icon } from '/shared/icons.js';
import { glyph } from '/shared/board.js';
import { EngineSession } from './session.js';
import { notateLine, typeOf } from './jieqi.js';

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

export function limitsOf(play) {
  const v = Number(play?.value);
  if (play?.kind === 'depth') return { depth: Math.max(1, Math.round(v) || 8) };
  if (play?.kind === 'nodes') return { nodes: Math.max(1, Math.round(v) || 100000) };
  return { time_ms: Math.max(10, Math.round(v) || 1000) };
}

const fileName = (path) => String(path ?? '').split(/[\\/]/).pop();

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

/** How a network choice reads: "with the engine", "newest of jieqifish", or the file's name. */
export function choiceLabel(choice) {
  if (!choice) return '';
  if (choice.kind === 'newest') return `newest of ${choice.run}`;
  if (choice.kind === 'file') return fileName(choice.path);
  return 'with the engine';
}

/**
 * What one of this repository's engines says it loaded (its hello's x_net, "91958c17 jieqifish gen 172"), checked against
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
    this.session = null;
    this.error = null;
    this.out = null;
    this.files = null; // the program and network it was started with
    this.loaded = null; // checkNetwork()
    this.el = h('div', { class: 'slot' });
    this._raf = 0;
  }

  get color() {
    return this.index;
  }

  get entry() {
    return this.app.engines.find((e) => e.id === this.engineId) ?? null;
  }

  config() {
    return { engine: this.engineId, lines: this.lines, breakdown: this.breakdown };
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

  /** Search `node` as the player of `side` and resolve with the engine's move message. */
  play(tree, node, side, limits) {
    if (!this.session) return Promise.reject(new Error('choose an engine first'));
    if (!this.supports(tree.rules.id, side)) return Promise.reject(new Error(`${this.entry?.name} cannot play ${tree.rules.id} as ${side}`));
    return this.session.analyze({
      rules: tree.rules.id,
      side,
      position: tree.enginePosition(node, side),
      limits,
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
        pos: game.position, turn: game.position.turn, iterations: [], candidates: [], progress: null, started: performance.now(),
      };
    } else {
      this.out.mode = req.mode;
      this.out.started = performance.now();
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
      };
      const top = out.iterations[0];
      if (top && top.depth === it.depth) out.iterations[0] = it;
      else out.iterations.unshift(it);
      if (out.iterations.length > KEEP_ITERATIONS) out.iterations.length = KEEP_ITERATIONS;
      if (this.index === 0) {
        req.node.evals[req.view] = { score: info.score, depth: info.depth, line: it.line };
      }
    }
    if (Array.isArray(info.candidates) && info.candidates.length) out.candidates = info.candidates;
    this._schedule();
  }

  /** The best move now, as { from, to }, for the board's arrow. */
  best() {
    const out = this.out;
    const code = out?.candidates?.[0]?.move ?? out?.iterations[0]?.line?.[0];
    if (!code) return null;
    try {
      const m = parseMoveCode(code);
      return { from: m.from, to: m.to, code };
    } catch {
      return null;
    }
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

  render() {
    const app = this.app;
    const s = app.settings;
    const entry = this.entry;
    const cur = app.tree.current;
    // The engine's own search for the move it just played stays in view until something else starts.
    const out = this.out && (this.out.node === cur || (this.out.mode === 'play' && this.out.node === cur.parent && !this.searching)) ? this.out : null;
    const busy = this.searching;
    const select = h('select', {
      title: 'Engine',
      onchange: (e) => {
        this.setEngine(e.target.value || null);
        app.saveSlots();
      },
    },
    h('option', { value: '' }, 'No engine'),
    app.engines.map((e) => h('option', { value: e.id, selected: e.id === this.engineId }, e.name)));

    const p = out?.progress;
    const state = this.error ? '' : !this.session ? (entry ? 'starting…' : '')
      : busy ? [out?.mode === 'play' ? 'thinking' : 'analyzing', p?.nps ? ` · ${formatNodes(p.nps)}/s` : ''].join('') : '';
    const head = h('div', { class: 'slot-head' },
      h('span', { class: 'swatch', style: { background: `var(--arrow-${this.color})` } }),
      select,
      h('span', { class: ['state', busy && 'busy'] }, state),
      h('button', { class: 'icon-btn sm', title: 'Engine settings', onclick: (e) => this.openOptions(e.currentTarget) }, icon('sliders')),
      this.index > 0 ? h('button', { class: 'icon-btn sm', title: 'Close this engine', onclick: () => app.removeSlot(this) }, icon('x')) : null);

    const parts = [head, this._networkLine()];
    if (this.error) {
      // An engine that stopped can be started again here, without choosing it anew.
      parts.push(h('div', { class: 'empty err' }, h('span', {}, this.error),
        entry && !this.session ? h('button', { class: 'btn', onclick: () => this.restart('started again') }, icon('restart'), 'Start again') : null));
    } else if (!entry) parts.push(h('div', { class: 'empty' }, 'Choose an engine to analyze with.'));
    else if (!out || (!out.iterations.length && !busy)) {
      parts.push(h('div', { class: 'empty' }, app.analyzing || out ? 'Waiting for the engine…' : 'Press Analyze (Space) to start.'));
    } else {
      parts.push(...this._renderOutput(out, s));
    }
    fill(this.el, parts);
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
    if (!l) return h('div', { class: 'net-line wait' }, h('span', { class: 'dot' }), 'loading the network…');
    const why = this._loadError();
    const title = l.problem
      ? [l.problem + (why ? `: ${why}` : ''), l.got ? `It runs ${l.got.description} (${l.got.id}) instead.` : '', 'Click to choose another network.'].filter(Boolean).join('\n')
      : [`The engine reports ${l.got?.description} (${l.got?.id}),`, `the network in ${l.want?.path ?? 'its folder'}.`,
        choice?.kind === 'newest' ? `A newer generation of ${choice.run} is loaded as soon as training makes it.` : '',
        choice?.kind === 'bundled' ? 'Training replaces it when it installs a new generation, and it is reloaded then.' : '',
        'Click to choose another network.'].filter(Boolean).join('\n');
    return h('button', {
      class: ['net-line', l.problem ? 'bad' : 'ok'],
      title,
      onclick: (e) => this.networkMenu(e.currentTarget),
    },
    h('span', { class: 'dot' }),
    l.problem
      ? h('span', { class: 'what' }, l.problem, why ? h('span', { class: 'why' }, ` — ${why}`) : null)
      : h('span', { class: 'what' }, l.got?.description || '?'),
    l.problem ? null : h('span', { class: 'how' }, choiceLabel(choice)),
    h('span', { class: 'chev' }, icon('next')));
  }

  /** Why the network the engine was given did not load, when it can be told. */
  _loadError() {
    const want = this.loaded?.problem ? this.loaded.want : null;
    return want && !want.missing ? loadError(this.session?.stderr ?? '', want.path) : '';
  }

  /** Choose the network: the one with the engine, a run's newest (it follows training), or a file. */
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
    if (entry.bundled) {
      items.push(item('With the engine', entry.bundled.description, choice?.kind === 'bundled', () => pick({ kind: 'bundled' })));
    }
    for (const r of app.runsOf(entry)) {
      items.push(item(`Newest of ${r.run}`, `gen ${r.newest.gen}`, choice?.kind === 'newest' && choice.run === r.run, () => pick({ kind: 'newest', run: r.run })));
    }
    if (choice?.kind === 'file') items.push(item(fileName(choice.path), this.loaded?.got?.description ?? '', true, () => pick(choice)));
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
      nodes.push(h('div', { class: 'breakdown', title: "Red's score if the moving dark piece turns out to be…" },
        best.reveals.slice().sort((a, b) => typeOf(a.as) - typeOf(b.as)).map((r) => h('span', {
          class: ['chip-piece', sideName(mover)],
          title: `${Math.round(r.p * 1000) / 10}% likely`,
        }, h('span', { class: 'g' }, glyph(mover, typeOf(r.as), s.glyphs)), h('span', { class: 'v' }, formatEval(redShare(r.ev, mover), null, s.evalStyle))))));
    }
    if (this.lines > 1 && out.candidates.length > 1) {
      nodes.push(h('div', { class: 'cands' }, out.candidates.slice(0, this.lines).map((c) => {
        const line = Array.isArray(c.line) && c.line.length ? c.line : [c.move];
        return h('div', {
          class: 'cand',
          onclick: () => this.app.playLine(out, line, 0),
          onmouseenter: () => this.app.previewMove(c.move),
          onmouseleave: () => this.app.previewMove(null),
        }, h('span', { class: 'v' }, formatEval(redShare(c.ev, out.turn), null, s.evalStyle)), this._pv(out, line, notateLine(out.pos, line, s.notation), false));
      })));
    }
    // One entry per completed depth, newest first, as "Depth · Red · Time · NPS" over the line.
    nodes.push(h('div', { class: 'log' }, out.iterations.slice(0, SHOW_ITERATIONS).map((x, i) => {
      if (x.pv?.mode !== s.notation) x.pv = { mode: s.notation, items: notateLine(out.pos, x.line, s.notation) };
      return h('div', { class: ['it', i > 0 && 'old'] },
        h('div', { class: 'hd' },
          h('span', {}, `Depth ${x.depth}`),
          h('span', {}, `Red ${formatEval(x.ev, x.kill, s.evalStyle)}`),
          h('span', {}, `Time ${formatMs(x.time)}`),
          x.nps ? h('span', {}, `NPS ${formatNodes(x.nps)}`) : null),
        this._pv(out, x.line, x.pv.items, true));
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

    if (this.index === 0) {
      const play = { ...app.settings.play };
      const unit = { time: 'ms', depth: 'plies', nodes: 'nodes' };
      const val = h('input', { type: 'number', min: 1, value: play.value, style: { width: '92px' } });
      const kind = h('select', { style: { width: '92px' } }, ['time', 'depth', 'nodes'].map((k) => h('option', { value: k, selected: k === play.kind }, k[0].toUpperCase() + k.slice(1))));
      const unitEl = h('span', { class: 'faint unit' }, unit[play.kind]);
      const save = () => {
        const next = { kind: kind.value, value: Math.max(1, Number(val.value) || 1) };
        unitEl.textContent = unit[next.kind];
        app.saveSettings({ play: next });
      };
      kind.onchange = () => {
        val.value = { time: 2000, depth: 12, nodes: 1000000 }[kind.value];
        save();
      };
      val.onchange = save;
      rows.append(h('div', { class: 'section-title' }, 'Playing'));
      rows.append(row('Each move', null, kind, val, unitEl));
    }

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
