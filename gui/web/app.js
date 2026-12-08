// Jieqi GUI: the page. A toolbar on top, the board, and one panel (Engine,
// Moves, Position) beside the board, or under it on a phone.

import {
  Position, START_JPS, RED, BLACK, DARK, POOL_TYPES, sideIndex, sideName, parseMoveCode, randomLayout, letterPiece,
} from 'jieqi-standard';
import { h, fill, api, toast, menu, closePopover, popoverOpen } from '/shared/dom.js';
import { icon, engineSideIcon } from '/shared/icons.js';
import { Board, glyph } from '/shared/board.js';
import { Socket } from '/shared/socket.js';
import { AnalysisTree } from './tree.js';
import { XIANGQI_JPS, XIANGQI_RULES, poolOf, capturedPieces, sideLabel } from './jieqi.js';
import { EngineSlot, MAX_SLOTS, limitsOf, redShare, formatEval } from './engines.js';
import { renderMoves, renderInfo, resultText } from './panels.js';
import { Editor } from './editor.js';
import { pickOutcome } from './picker.js';
import { openSettings, openEngines, openSave, chooseGame, openShortcuts } from './dialogs.js';
import { sound } from './sound.js';
import { placeWindow } from './window.js';

/** Captured pieces a column holds (style.css sizes them to fit eight in half the board). */
const CAPTURES_PER_COLUMN = 8;

const DEFAULTS = {
  theme: 'light',
  notation: 'zh',
  glyphs: 'traditional',
  coords: 'files',
  evalStyle: 'pct',
  showLegal: true,
  showRoles: false,
  animate: true,
  sound: true,
  arrows: true,
  pools: true,
  slots: null,
  play: { kind: 'time', value: 1000 },
  reveals: 'choose',
  batchMs: 1000,
  engineOptions: {},
  // Each engine's network: { kind: 'bundled' | 'newest', run } or { kind: 'file', path }.
  networks: {},
};

const app = {
  settings: { ...DEFAULTS },
  engines: [],
  runs: [], // the runs with networks, each with its newest (GET /api/networks)
  socket: null,
  tree: null,
  board: null,
  players: { red: false, black: false },
  analyzing: false,
  slots: [],
  tab: 'engine',
  view: 'side',
  peek: false,
  flipped: false,
  editor: null,
  thinking: null,
  batch: null,
  autoplay: null,
  preview: null,
  dismissedResult: null,
  inactive: false,
  cores: navigator.hardwareConcurrency || 4,
  els: {},
};
window.jieqiApp = app;

// ================================================================== Layout

function build() {
  const e = app.els;
  const button = (name, title, onclick, iconEl) => h('button', { class: 'icon-btn', title, 'aria-label': title, onclick }, iconEl ?? icon(name));
  const sep = () => h('span', { class: 'sep' });
  e.menu = button('menu', 'Menu', (ev) => openMenu(ev.currentTarget));
  e.new = button('new', 'New game (N)', (ev) => newMenu(ev.currentTarget));
  e.edit = button('edit', 'Edit the position (E)', () => toggleEdit());
  e.flip = button('flip', 'Flip the board (F)', () => flip());
  e.red = button(null, 'Engine plays Red', () => togglePlayer('red'), engineSideIcon('red'));
  e.black = button(null, 'Engine plays Black', () => togglePlayer('black'), engineSideIcon('black'));
  e.analyze = button('search', 'Analyze (Space)', () => toggleAnalyze());
  e.now = button('zap', 'Move now (M)', () => moveNow());
  e.status = h('div', { class: 'status', role: 'status' });
  const toolbar = h('header', { class: 'toolbar' }, e.menu, sep(), e.new, e.edit, e.flip, sep(), e.red, e.black, sep(), e.analyze, e.now, e.status);

  e.stripTop = h('div', { class: 'strip' });
  e.stripBottom = h('div', { class: 'strip' });
  e.pctTop = h('div', { class: 'pct-num' });
  e.pctBottom = h('div', { class: 'pct-num' });
  e.pct = h('div', { class: 'pct' }, e.pctTop, e.pctBottom);
  e.capTop = h('div', { class: 'cap-list top' });
  e.capBottom = h('div', { class: 'cap-list bottom' });
  e.captures = h('div', { class: 'captures' }, e.capTop, e.capBottom);
  const boardHost = h('div');
  e.boardWrap = h('div', { class: 'board-wrap' }, boardHost);
  app.board = new Board(boardHost);
  app.board.addEventListener('move', (ev) => userMove(ev.detail));
  app.board.addEventListener('edit-click', (ev) => app.editor?.onClick(ev.detail.point, ev.detail.button));
  app.board.addEventListener('edit-drag', (ev) => app.editor?.onDrag(ev.detail.from, ev.detail.to));

  e.play = button('play', 'Play through the moves', () => toggleAutoplay());
  const nav = h('nav', { class: 'nav' },
    button('dfirst', 'Start (Home)', () => goTo(app.tree.root)),
    button('prev', 'Back (←)', () => goTo(app.tree.current.parent)),
    e.play,
    button('next', 'Forward (→)', () => goTo(app.tree.current.children[0])),
    button('dlast', 'End (End)', () => goTo(lineEnd(app.tree.current))));
  const stage = h('section', { class: 'stage' }, h('div', { class: 'stage-inner' },
    e.stripTop, h('div', { class: 'board-row' }, e.pct, e.boardWrap, e.captures), e.stripBottom, nav));

  e.tabs = h('div', { class: 'tabs', role: 'tablist' });
  e.tabBody = h('div', { class: 'tab-body' });
  const side = h('aside', { class: 'side' }, e.tabs, e.tabBody);
  e.main = h('main', { class: 'main' }, stage, side);
  fill(document.getElementById('app'), toolbar, e.main);
}

// ================================================================== Rendering

function render(opts = {}) {
  applyTheme();
  renderBoard(opts);
  renderStrips();
  renderCaptures();
  renderEvalBar();
  renderToolbar();
  renderStatus();
  renderTab();
}
app.render = render;

function applyTheme() {
  const t = app.settings.theme;
  if (t === 'light' || t === 'dark') document.documentElement.dataset.theme = t;
  else delete document.documentElement.dataset.theme;
  sound.enabled = !!app.settings.sound;
}

function renderBoard(opts = {}) {
  const s = app.settings;
  app.board.setOptions({ flipped: app.flipped, coords: s.coords, glyphs: s.glyphs, showRoles: s.showRoles, showLegal: s.showLegal, animate: s.animate });
  if (app.editor) {
    app.board.setEditMode(true);
    app.board.setPosition(app.editor.pos);
    renderResult(null);
    return;
  }
  app.board.setEditMode(false);
  const node = app.tree.current;
  const game = node.game;
  const side = sideName(game.position.turn);
  const canMove = !game.result && !app.thinking && !app.players[side] && !app.batch;
  app.board.setPosition(game.position, {
    legal: canMove ? game.legalMoves() : [],
    lastMove: node.entry ? { from: node.entry.from, to: node.entry.to } : null,
    slide: opts.slide ?? null,
    peek: app.peek && node.layout ? node.layout : null,
  });
  renderArrows();
  renderResult(game.result ? node : null);
}
app.renderBoard = renderBoard;

function renderArrows() {
  const arrows = [];
  if (app.settings.arrows && !app.editor && (app.analyzing || app.thinking)) {
    for (const slot of app.slots) {
      if (slot.out?.node !== app.tree.current || slot.out.mode === 'batch') continue;
      const b = slot.best();
      // The first engine's arrow is the widest, so another engine's arrow for the same move shows inside it.
      if (b) arrows.push({ from: b.from, to: b.to, color: slot.color, width: slot.index === 0 ? 9.5 : 5 });
    }
  }
  if (app.preview) arrows.push({ ...app.preview, className: 'preview', width: 7 });
  app.board.setArrows(arrows);
}

function renderResult(node) {
  app.els.banner?.remove();
  app.els.banner = null;
  if (!node || app.dismissedResult === node) return;
  const r = resultText(node.game.result);
  app.els.banner = h('div', {
    class: 'result-banner',
    title: 'Hide',
    onclick: () => {
      app.dismissedResult = node;
      renderResult(null);
    },
  }, h('b', {}, r.who), h('span', {}, r.why));
  app.els.boardWrap.append(app.els.banner);
}

function renderStrips() {
  const top = app.flipped ? RED : BLACK;
  renderStrip(app.els.stripTop, top);
  renderStrip(app.els.stripBottom, -top);
}

function renderStrip(el, side) {
  const s = app.settings;
  const name = sideName(side);
  if (app.editor) {
    const pos = app.editor.pos;
    fill(el, h('div', { class: 'who' }, h('span', { class: ['disc', name] }), h('span', { class: 'name' }, sideLabel(side))),
      s.pools ? poolChips(pos, side) : null);
    el.className = ['strip', pos.turn === side && 'turn'].filter(Boolean).join(' ');
    return;
  }
  const node = app.tree.current;
  const view = app.displayView(node);
  const game = app.tree.viewGame(node, view);
  const turn = node.game.position.turn === side && !node.game.result;
  const engine = app.players[name] ? (app.slots[0]?.entry?.name ?? 'Engine') : null;
  fill(el,
    h('div', { class: 'who' },
      h('span', { class: ['disc', name] }),
      h('span', { class: 'name' }, sideLabel(side)),
      engine ? h('span', { class: 'engine-tag', title: 'The engine plays this side' }, engine) : null),
    s.pools ? poolChips(game.position, side) : null);
  el.className = ['strip', turn && 'turn'].filter(Boolean).join(' ');
}

function poolChips(pos, side) {
  const info = poolOf(pos, side);
  if (!info.items.length) return null;
  return h('div', { class: 'pool', title: `${sideLabel(side)}'s dark pieces can still be these` },
    info.items.map((x) => h('span', { class: ['chip-piece', sideName(side)] },
      h('span', { class: 'g' }, glyph(side, x.type, app.settings.glyphs)), h('span', {}, String(x.count)))),
    info.unknown > 0 ? h('span', { class: 'unknown-note', title: 'Captured dark pieces whose identity this view was not told' }, `+${info.unknown} unseen`) : null);
}

function currentEval() {
  const node = app.tree.current;
  const result = node.game.result;
  if (result) return { ev: result.outcome === 'red-win' ? 1 : result.outcome === 'black-win' ? 0 : 0.5, kill: null };
  const slot = app.slots[0];
  if (slot?.out?.node === node) {
    const e = slot.evaluation();
    if (e) return e;
  }
  const stored = Object.values(node.evals).find((x) => x?.score);
  if (stored) {
    const turn = node.game.position.turn;
    const k = stored.score.kill;
    return { ev: redShare(stored.score.ev, turn), kill: Number.isInteger(k) ? (turn === RED ? k : -k) : null };
  }
  return null;
}

/** Each side's expected score, beside its half of the board: the top side's above, the bottom side's below. */
function renderEvalBar() {
  const e = currentEval();
  const style = app.settings.evalStyle;
  const top = app.flipped ? RED : BLACK;
  for (const [el, side] of [[app.els.pctTop, top], [app.els.pctBottom, -top]]) {
    el.className = ['pct-num', sideName(side), !e && 'idle'].filter(Boolean).join(' ');
    if (!e) {
      fill(el, '–');
      el.title = '';
      continue;
    }
    const mine = side === RED ? e.ev : 1 - e.ev;
    const kill = e.kill ? (side === RED ? e.kill : -e.kill) : null;
    el.title = `${sideLabel(side)}: ${formatEval(mine, kill, style, { long: true })}${kill || style === 'score' ? '' : '%'}`;
    if (kill) fill(el, kill > 0 ? `#${kill}` : '0');
    else if (style === 'score') fill(el, formatEval(mine, null, 'score'));
    else fill(el, (mine * 100).toFixed(1), h('small', {}, '%'));
  }
}

/** The pieces each side has captured, on its own side of the board, as the view knows them. */
function renderCaptures() {
  const e = app.els;
  if (app.editor) {
    fill(e.capTop);
    fill(e.capBottom);
    e.main.classList.remove('cap-2');
    return;
  }
  const node = app.tree.current;
  const view = app.displayView(node);
  const caps = capturedPieces(app.tree.viewGame(node, view));
  const top = app.flipped ? RED : BLACK;
  const chips = (owner) => caps[owner].map((c) => h('span', {
    class: ['cap', sideName(owner), c.dark && 'was-dark', !c.type && 'unknown'],
    title: `${c.type ? '' : 'Not identified: '}${c.dark ? 'dark when captured' : 'captured'}, move ${Math.ceil(c.ply / 2)}`,
  }, c.type ? glyph(owner, c.type, app.settings.glyphs) : '?'));
  fill(e.capTop, chips(-top));
  fill(e.capBottom, chips(top));
  e.main.classList.toggle('cap-2', Math.max(caps[RED].length, caps[BLACK].length) > CAPTURES_PER_COLUMN);
}

function renderToolbar() {
  const e = app.els;
  const editing = !!app.editor;
  e.red.classList.toggle('on', app.players.red);
  e.black.classList.toggle('on', app.players.black);
  e.analyze.classList.toggle('on', app.analyzing);
  e.edit.classList.toggle('on', editing);
  for (const b of [e.red, e.black, e.analyze, e.now, e.flip]) b.disabled = editing && b !== e.flip;
  e.now.disabled = editing || !app.slots[0]?.session || !!app.batch;
  fill(e.play, icon(app.autoplay ? 'pause' : 'play'));
}

function renderStatus() {
  const el = app.els.status;
  if (app.batch) {
    fill(el, h('span', { class: 'dot' }), `Analyzing the game · ${app.batch.i} of ${app.batch.n}`,
      h('button', { class: 'btn stop-batch', onclick: () => stopBatch() }, 'Stop'));
    return;
  }
  if (app.editor) {
    fill(el, 'Editing the position');
    return;
  }
  if (app.asking) {
    fill(el, app.asking === 'You' ? 'Choose the outcome of your move' : ['Choose the outcome of ', h('b', {}, app.asking), '’s move']);
    return;
  }
  if (app.thinking) {
    fill(el, h('span', { class: 'dot' }), h('b', {}, app.slots[0]?.entry?.name ?? 'The engine'), ' is thinking');
    return;
  }
  const node = app.tree.current;
  const game = node.game;
  if (game.result) {
    const r = resultText(game.result);
    fill(el, h('b', {}, r.who), ` · ${r.why}`);
    return;
  }
  const pos = game.position;
  const forbidden = game.forbidden().size;
  fill(el, h('b', {}, sideLabel(pos.turn)), ' to move',
    node.ply ? ` · move ${pos.round}` : '',
    pos.limitCount >= 100 ? ` · ${120 - pos.limitCount} to the move limit` : '',
    forbidden ? h('span', { title: 'Moves forbidden by the repetition rules (rule 9.8)', style: { color: 'var(--warn)' } }, ` · ${forbidden} forbidden`) : '');
}

const TABS = [['engine', 'Engine'], ['moves', 'Moves'], ['info', 'Position']];

function renderTab() {
  const e = app.els;
  if (app.editor) {
    fill(e.tabs, h('button', { class: 'on' }, 'Edit position'));
    fill(e.tabBody, app.editor.el);
    return;
  }
  fill(e.tabs, TABS.map(([id, label]) => h('button', {
    class: app.tab === id ? 'on' : null,
    role: 'tab',
    onclick: () => {
      app.tab = id;
      renderTab();
    },
  }, label)));
  if (app.tab === 'engine') {
    for (const slot of app.slots) slot.render();
    fill(e.tabBody, app.slots.map((s) => s.el),
      app.slots.length < MAX_SLOTS ? h('button', { class: 'btn ghost add-slot', onclick: () => addSlot() }, icon('plus'), 'Add an engine') : null);
  } else if (app.tab === 'moves') {
    const keep = e.tabBody.scrollTop;
    fill(e.tabBody, renderMoves(app));
    e.tabBody.scrollTop = keep;
    e.tabBody.querySelector('.mv.cur, .vm.cur')?.scrollIntoView({ block: 'nearest' });
  } else {
    fill(e.tabBody, renderInfo(app));
  }
}

// ================================================================== Views

app.viewFor = (node) => {
  const v = app.view;
  if (v === 'side') return sideName(node.game.position.turn);
  if (v === 'arbiter' && !app.tree.hasLayout) return 'public';
  return v;
};

/**
 * The knowledge shown beside the board (hidden pieces and captures). Without a dealt layout
 * everything was entered here, so all of it is shown; with one, a human playing one side sees what
 * that side knows, and otherwise the knowledge view decides.
 */
app.displayView = (node) => {
  if (!app.tree.hasLayout) return 'full';
  if (app.players.red !== app.players.black) return app.players.red ? 'black' : 'red';
  return app.viewFor(node);
};

app.setView = (v) => {
  app.view = v;
  for (const s of app.slots) s.out = null;
  render();
  restartAnalysis();
};

app.setPeek = (on) => {
  app.peek = on;
  renderBoard();
};

app.playerNames = () => {
  const engine = app.slots[0]?.entry?.name;
  const any = app.players.red || app.players.black;
  return {
    red: any ? (app.players.red ? engine : 'Human') : undefined,
    black: any ? (app.players.black ? engine : 'Human') : undefined,
  };
};

// ================================================================== Moves

function lineEnd(node) {
  let n = node;
  while (n.children.length) n = n.children[0];
  return n;
}

function positionChanged(opts = {}) {
  closePopover();
  app.preview = null;
  render(opts);
  restartAnalysis();
}

function goTo(node) {
  if (!node || node === app.tree.current || app.editor) return;
  cancelThinking();
  const prev = app.tree.current;
  app.tree.goTo(node);
  const slide = node.parent === prev && node.entry ? { from: node.entry.from, to: node.entry.to } : null;
  if (slide) sound.play(node.entry.capture ? 'capture' : 'move');
  positionChanged({ slide });
}
app.goTo = goTo;

async function userMove({ from, to, dropped }) {
  if (app.editor || app.thinking || app.batch) return;
  const node = app.tree.current;
  await playDecision(node, from, to, { slide: !dropped });
}

/**
 * Play a decision from `node`. When it reveals a dark piece or captures one, the outcome is chosen
 * in the picker, for the engine's moves as for yours; with random reveals on, it comes from the
 * dealt layout or is drawn with the pool odds.
 */
async function playDecision(node, from, to, { slide = true, who = 'You' } = {}) {
  const info = app.tree.outcomeInfo(node, from, to);
  let outcome = { reveal: 0, captured: 0 };
  if (info.reveal || info.capture) {
    if (app.settings.reveals === 'random') outcome = app.tree.randomOutcome(node, from, to);
    else {
      app.preview = { from, to };
      app.asking = who;
      renderArrows();
      renderStatus();
      outcome = await pickOutcome(app, info, { to, who });
      app.asking = null;
      app.preview = null;
      renderStatus();
      if (!outcome || app.tree.current !== node) {
        renderBoard();
        return null;
      }
    }
  }
  return play(node, { from, to, ...outcome }, { slide });
}

function play(node, move, { slide = true } = {}) {
  let child;
  try {
    child = app.tree.play(node, move);
  } catch (err) {
    toast(err.message, { error: true });
    renderBoard();
    return null;
  }
  app.tree.goTo(child);
  sound.play(child.entry.capture ? 'capture' : 'move');
  positionChanged({ slide: slide ? { from: move.from, to: move.to } : null });
  if (child.game.result) setTimeout(() => sound.play('end'), 220);
  else maybeEngineMove();
  return child;
}

app.deleteFrom = (node) => {
  if (!node?.parent || app.editor) return;
  cancelThinking();
  app.tree.remove(node);
  positionChanged();
};

/** Play an engine line from the position it was found in, up to its move `index`. */
app.playLine = (out, codes, index) => {
  if (app.thinking || app.batch || app.editor || out.node !== app.tree.current) return;
  let node = out.node;
  for (let i = 0; i <= index && i < codes.length; i++) {
    let m;
    try {
      m = parseMoveCode(codes[i]);
    } catch {
      break;
    }
    const known = !!node.layout;
    const info = app.tree.outcomeInfo(node, m.from, m.to);
    const move = { from: m.from, to: m.to, reveal: known ? 0 : m.reveal, captured: known ? 0 : m.captured };
    if (!known && info.capture && !info.capture.allowUnknown && move.captured < 0) break;
    try {
      node = app.tree.play(node, move);
    } catch {
      break;
    }
    // With a known layout the piece may turn out otherwise than the line assumed: stop there.
    if (known && node.entry.code !== codes[i]) break;
  }
  if (node === out.node) return;
  const single = node.parent === out.node;
  app.tree.goTo(node);
  sound.play(node.entry.capture ? 'capture' : 'move');
  positionChanged({ slide: single ? { from: node.entry.from, to: node.entry.to } : null });
  if (!node.game.result) maybeEngineMove();
};

app.previewMove = (code) => {
  if (!code) app.preview = null;
  else {
    try {
      const m = parseMoveCode(code);
      app.preview = { from: m.from, to: m.to };
    } catch {
      app.preview = null;
    }
  }
  renderArrows();
};

// ================================================================== Engines

function initSlots() {
  let configs = app.settings.slots;
  if (!Array.isArray(configs) || !configs.length) configs = [{ engine: defaultEngine()?.id ?? null, lines: 1 }];
  app.slots = configs.slice(0, MAX_SLOTS).map((c, i) => new EngineSlot(app, i, c));
  for (const s of app.slots) {
    // An engine that is gone (its folder was removed): the first panel falls back to the default.
    if (s.engineId && !s.entry) s.engineId = s.index === 0 ? (defaultEngine()?.id ?? null) : null;
    if (s.engineId) s.setEngine(s.engineId);
  }
}

function defaultEngine() {
  const found = app.engines.filter((e) => e.source === 'found')
    .sort((a, b) => (b.id.startsWith('engines/') - a.id.startsWith('engines/')) || (b.modified ?? 0) - (a.modified ?? 0));
  return found[0] ?? app.engines.find((e) => e.id === 'baseline') ?? null;
}

function addSlot() {
  if (app.slots.length >= MAX_SLOTS) return;
  const used = new Set(app.slots.map((s) => s.engineId));
  const pick = app.engines.find((e) => !used.has(e.id) && e.source === 'found') ?? app.engines.find((e) => !used.has(e.id)) ?? app.engines[0];
  const slot = new EngineSlot(app, app.slots.length, { engine: pick?.id ?? null, lines: 1 });
  app.slots.push(slot);
  app.saveSlots();
  if (slot.engineId) slot.setEngine(slot.engineId);
  shareThreads();
  renderTab();
}

/** Split the cores among the engine panels, so that their searches do not fight over them. */
function shareThreads() {
  for (const s of app.slots) s.applyThreads();
  if (app.analyzing) restartAnalysis(true);
}
app.shareThreads = shareThreads;

app.removeSlot = (slot) => {
  slot.close();
  app.slots.splice(app.slots.indexOf(slot), 1);
  app.slots.forEach((s, i) => {
    s.index = i;
  });
  app.saveSlots();
  shareThreads();
  renderTab();
  renderArrows();
};

app.saveSlots = () => app.saveSettings({ slots: app.slots.map((s) => s.config()) });

/** Remembers an option set by hand for an engine, sent each time it starts; undefined forgets it. */
app.setEngineOption = (id, name, value) => {
  const mine = { ...(app.settings.engineOptions?.[id] ?? {}) };
  if (value === undefined) delete mine[name];
  else mine[name] = value;
  app.saveSettings({ engineOptions: { ...(app.settings.engineOptions ?? {}), [id]: mine } });
};

/** An engine started or stopped. */
app.onSlotChange = (slot) => {
  renderToolbar();
  renderStrips();
  if (slot.session && !app.thinking) restartAnalysis();
  if (slot.index === 0 && slot.session) maybeEngineMove();
};

let movesTabTimer = 0;
app.onSlotUpdate = (slot) => {
  renderArrows();
  if (slot.index === 0) {
    renderEvalBar();
    if (app.tab === 'moves' && !movesTabTimer) {
      movesTabTimer = setTimeout(() => {
        movesTabTimer = 0;
        if (app.tab === 'moves' && !app.editor) renderTab();
      }, 1000);
    }
  }
};

app.enginesChanged = () => {
  for (const s of app.slots) if (s.engineId && !s.entry) s.setEngine(null);
  renderTab();
};

// ================================================================== Networks

app.refreshNetworks = async () => {
  try {
    app.runs = await api('/api/networks');
  } catch {
    // keep the last list
  }
  return app.runs;
};

/**
 * The network an engine is started with: the one chosen for it, else the one beside it (which
 * training replaces with each new generation), else the newest of the most recent run of its engine.
 */
app.networkChoice = (id) => {
  const saved = app.settings.networks?.[id];
  if (saved?.kind) return saved;
  const entry = app.engines.find((e) => e.id === id);
  if (!entry?.ours) return null;
  if (entry.bundled) return { kind: 'bundled' };
  const run = app.runsOf(entry)[0];
  return run ? { kind: 'newest', run: run.run } : null;
};

/** The runs that train `entry`'s engine, the most recently trained first. */
app.runsOf = (entry) => app.runs.filter((r) => r.engine === entry?.ours?.engine);

app.setNetwork = (id, choice) => {
  app.saveSettings({ networks: { ...(app.settings.networks ?? {}), [id]: choice } });
  for (const s of app.slots) {
    if (s.engineId === id) s.restart(`network ${choice.kind === 'file' ? choice.path.split(/[\\/]/).pop() : choice.kind === 'newest' ? `newest of ${choice.run}` : 'with the engine'}`);
  }
};

/**
 * Every few seconds each panel looks at its program and network: when training installs a new
 * build, cargo rebuilds one, or a run has a new generation, the engine starts again with it. A file
 * must hold still for two looks first, so that one being written is not taken half done; and an
 * engine playing a move finishes it first.
 */
let watching = false;
async function watchEngineFiles() {
  if (watching || app.inactive || document.hidden) return;
  watching = true;
  try {
    for (const slot of app.slots) await watchSlot(slot);
  } finally {
    watching = false;
  }
}

async function watchSlot(slot) {
  if (!slot.session || !slot.files || slot.session.state === 'starting') return;
  let now;
  try {
    now = await api('/api/engine-files', { id: slot.engineId, network: slot.entry?.ours ? app.networkChoice(slot.engineId) : null });
  } catch {
    return;
  }
  const was = slot.files;
  const build = now.program.modified !== was.program.modified;
  const net = !now.network?.missing && (now.network?.id ?? null) !== (was.network?.id ?? null);
  if (!build && !net) {
    slot.seen = null;
    return;
  }
  const stamp = JSON.stringify(now);
  if (slot.seen !== stamp) {
    slot.seen = stamp;
    return;
  }
  if ((app.thinking || app.batch) && slot.index === 0) return;
  slot.seen = null;
  await slot.restart(build ? `new build (${new Date(now.program.modified).toLocaleTimeString()})` : `now ${now.network.description}`);
}

function restartAnalysis(force = false) {
  const node = app.tree.current;
  const view = app.viewFor(node);
  app.slots.forEach((slot, i) => {
    if (app.batch || app.thinking) {
      if (i > 0) slot.stop();
      return;
    }
    if (app.analyzing && !app.editor && !node.game.result) {
      if (force) slot.out = null;
      slot.analyze(app.tree, node, view);
    } else slot.stop();
  });
  renderArrows();
  renderEvalBar();
}
app.restartAnalysis = restartAnalysis;

function toggleAnalyze() {
  if (app.editor) return;
  app.analyzing = !app.analyzing;
  restartAnalysis();
  render();
}

function togglePlayer(side) {
  if (app.editor) return;
  app.players[side] = !app.players[side];
  if (!app.players[side] && app.thinking?.side === side) cancelThinking();
  render();
  maybeEngineMove();
}

function maybeEngineMove() {
  const node = app.tree.current;
  const side = sideName(node.game.position.turn);
  if (!app.players[side] || node.game.result || app.editor || app.batch || app.thinking) return;
  if (!app.slots[0]?.session || app.slots[0].session.state === 'starting') return;
  engineMove(node, side);
}

async function engineMove(node, side, { limits = limitsOf(app.settings.play) } = {}) {
  const slot = app.slots[0];
  app.thinking = { node, side };
  for (const s of app.slots.slice(1)) s.stop();
  render();
  let msg;
  try {
    msg = await slot.play(app.tree, node, side, limits);
  } catch (err) {
    if (app.thinking?.node === node) {
      app.thinking = null;
      render();
      restartAnalysis();
    }
    if (!/superseded|stopped|closed/.test(err.message)) toast(err.message, { error: true });
    return;
  }
  if (app.thinking?.node !== node) return;
  app.thinking = null;
  if (app.tree.current !== node) {
    render();
    return;
  }
  if (msg.type === 'resign') {
    toast(`${slot.entry?.name ?? 'The engine'} resigns`);
    render();
    restartAnalysis();
    return;
  }
  let m;
  try {
    m = parseMoveCode(msg.move);
  } catch {
    toast(`${slot.entry?.name} sent "${msg.move}", which is not a move`, { error: true });
    render();
    return;
  }
  const child = await playDecision(node, m.from, m.to, { who: slot.entry?.name ?? 'The engine' });
  if (!child) {
    render();
    restartAnalysis();
  }
}

function cancelThinking() {
  if (!app.thinking) return;
  app.thinking = null;
  app.slots[0]?.stop();
}

/**
 * Move now: the best move any engine has found for this position so far is played at once. If
 * none has reported yet, the search running (or about to run) is told to answer immediately;
 * with nothing running, a short search decides.
 */
function moveNow() {
  if (app.editor || app.batch) return;
  const node = app.tree.current;
  const slot = app.slots[0];
  if (node.game.result || !slot?.session) {
    if (!slot?.session) toast('Choose an engine in the first engine panel', { error: true });
    return;
  }
  const known = app.slots.map((s) => (s.out?.node === node && s.out.mode !== 'batch' ? s.best() : null)).find(Boolean);
  if (known) {
    if (app.thinking?.node === node) cancelThinking();
    playDecision(node, known.from, known.to, { who: slot.entry?.name ?? 'The engine' });
    return;
  }
  if (app.thinking) {
    slot.session.moveNow();
    return;
  }
  engineMove(node, sideName(node.game.position.turn), { limits: { time_ms: 300 } });
}

// ================================================================== Analyze game

async function analyzeGame() {
  const slot = app.slots[0];
  if (!slot?.session) {
    toast('Choose an engine in the first engine panel first', { error: true });
    return;
  }
  if (app.editor) return;
  cancelThinking();
  const line = [app.tree.root, ...app.tree.mainline()].filter((n) => !n.game.result);
  app.batch = { i: 0, n: line.length, cancel: false };
  app.slots.slice(1).forEach((s) => s.stop());
  render();
  const tree = app.tree;
  for (const node of line) {
    if (!app.batch || app.batch.cancel || app.tree !== tree) break;
    app.batch.i++;
    renderStatus();
    const view = app.viewFor(node);
    if (!slot.supports(tree.rules.id, view)) break;
    try {
      await slot.session.analyze({
        rules: tree.rules.id, position: tree.enginePosition(node, view), limits: { time_ms: app.settings.batchMs },
        candidates: 0, node, view, tree, key: `${node.id}|${view}|b`, mode: 'batch',
      });
    } catch {
      break;
    }
    if (app.tab === 'moves') renderTab();
  }
  app.batch = null;
  render();
  restartAnalysis();
}

function stopBatch() {
  if (!app.batch) return;
  app.batch.cancel = true;
  app.slots[0]?.stop();
}

// ================================================================== Games, files

function newGame(kind = 'jieqi') {
  if (app.editor) app.editor = null;
  stopBatch();
  cancelThinking();
  setTree(freshTree(kind));
}

/** A game from the start: Xiangqi, or Jieqi, dealt at random when reveals are random. */
function freshTree(kind = 'jieqi') {
  if (kind === 'xiangqi') return AnalysisTree.fromJPS(XIANGQI_JPS, XIANGQI_RULES);
  if (app.settings.reveals === 'random') return new AnalysisTree({ start: dealt(Position.parse(START_JPS)) });
  return AnalysisTree.fromJPS(START_JPS);
}

/** Deal the hidden identities of a position; identities left over belong to captured pieces and leave the pools. */
function dealt(pos) {
  const letters = randomLayout(pos);
  const p = pos.clone();
  for (const side of [RED, BLACK]) {
    const pool = p.pools[sideIndex(side)];
    for (const t of POOL_TYPES) pool[t] = 0;
    for (const ch of letters) {
      const piece = letterPiece(ch);
      if (Math.sign(piece) === side) pool[Math.abs(piece)]++;
    }
  }
  return p.setLayout(letters);
}

function setTree(tree) {
  app.tree = tree;
  app.peek = false;
  app.dismissedResult = null;
  if (app.view === 'arbiter' && !tree.hasLayout) app.view = 'side';
  for (const s of app.slots) s.out = null;
  positionChanged();
  maybeEngineMove();
}

function toggleEdit() {
  if (app.editor) app.endEdit(null);
  else startEdit();
}

function startEdit() {
  stopBatch();
  cancelThinking();
  stopAutoplay();
  app.slots.forEach((s) => s.stop());
  app.editor = new Editor(app, app.tree.current.game.position, app.tree.rules.id);
  closePopover();
  render();
}

app.endEdit = (editor) => {
  if (editor) {
    let tree;
    try {
      let pos = editor.pos.clone();
      pos.confined = false;
      if (editor.deal && pos.board.some((v) => Math.abs(v) === DARK)) pos = dealt(pos);
      tree = new AnalysisTree({ start: pos, rules: editor.rules });
    } catch (err) {
      toast(err.message, { error: true });
      return;
    }
    app.editor = null;
    app.players = { red: false, black: false };
    setTree(tree);
    return;
  }
  app.editor = null;
  render();
  restartAnalysis();
};

function flip() {
  app.flipped = !app.flipped;
  renderBoard();
  renderStrips();
  renderCaptures();
  renderEvalBar();
}

function openFile() {
  const input = h('input', { type: 'file', accept: '.jgr,.jgrl,.jps,.txt,.json' });
  input.onchange = async () => {
    const f = input.files?.[0];
    if (f) openText(await f.text(), f.name);
  };
  input.click();
}

async function openText(raw, name = '') {
  const text = String(raw).replace(/^\uFEFF/, '').trim();
  if (!text) return;
  try {
    if (text.startsWith('{')) {
      const lines = text.split(/\r?\n/).filter((l) => l.trim());
      let records = null;
      if (lines.length > 1) {
        try {
          records = lines.map((l) => JSON.parse(l));
        } catch {
          records = null;
        }
      }
      records ??= [JSON.parse(text)];
      const record = records.length > 1 ? await chooseGame(records) : records[0];
      if (record) loadRecord(record);
    } else {
      const pos = Position.parse(text.split(/\r?\n/)[0].trim());
      setTree(new AnalysisTree({ start: pos, rules: app.tree?.rules.id ?? 'jieqi' }));
    }
  } catch (err) {
    toast(`Could not open ${name || 'that'}: ${err.message}`, { error: true });
  }
}

function loadRecord(record) {
  const tree = AnalysisTree.fromRecord(record);
  app.players = { red: false, black: false };
  stopAutoplay();
  setTree(tree);
}

/** The position on the board, as the knowledge view in use knows it. */
function currentJPS() {
  const node = app.tree.current;
  return app.tree.viewGame(node, app.viewFor(node)).position.toJPS();
}

function copyPosition() {
  const jps = currentJPS();
  navigator.clipboard.writeText(jps).then(() => toast('Position copied'), () => toast(jps));
}

async function pasteFromClipboard() {
  try {
    openText(await navigator.clipboard.readText(), 'the clipboard');
  } catch {
    toast('Press Ctrl+V to paste', { error: true });
  }
}

// ================================================================== Autoplay

function toggleAutoplay() {
  if (app.autoplay) stopAutoplay();
  else {
    if (!app.tree.current.children.length) goTo(app.tree.root);
    app.autoplay = setInterval(() => {
      const next = app.tree.current.children[0];
      if (!next) stopAutoplay();
      else goTo(next);
    }, 900);
    renderToolbar();
  }
}

function stopAutoplay() {
  if (!app.autoplay) return;
  clearInterval(app.autoplay);
  app.autoplay = null;
  renderToolbar();
}

// ================================================================== Menus

function openMenu(anchor) {
  menu(anchor, [
    { label: 'Open…', icon: icon('open'), sub: 'Ctrl O', onClick: openFile },
    { label: 'Save…', icon: icon('save'), sub: 'Ctrl S', onClick: () => openSave(app) },
    { label: 'Copy position', icon: icon('copy'), sub: 'Ctrl C', onClick: copyPosition },
    { label: 'Paste', icon: icon('paste'), sub: 'Ctrl V', onClick: pasteFromClipboard },
    'sep',
    app.batch
      ? { label: 'Stop analyzing the game', icon: icon('stop'), onClick: stopBatch }
      : { label: 'Analyze game', icon: icon('chart'), sub: `${app.settings.batchMs / 1000} s a move`, onClick: analyzeGame },
    'sep',
    { label: 'Engines…', icon: icon('engine'), onClick: () => openEngines(app) },
    { label: 'Settings…', icon: icon('sliders'), onClick: () => openSettings(app) },
    { label: 'Keys', icon: icon('help'), onClick: openShortcuts },
  ]);
}

function newMenu(anchor) {
  menu(anchor, [
    { label: 'New game', icon: icon('new'), onClick: () => newGame('jieqi') },
    { label: 'New Xiangqi game', icon: icon('board'), onClick: () => newGame('xiangqi') },
    'sep',
    { label: 'Edit position…', icon: icon('edit'), sub: 'E', onClick: startEdit },
  ]);
}

// ================================================================== Settings

let pendingSettings = {};
let settingsTimer = 0;
app.saveSettings = (patch, { rerender = false } = {}) => {
  Object.assign(app.settings, patch);
  Object.assign(pendingSettings, patch);
  clearTimeout(settingsTimer);
  settingsTimer = setTimeout(() => {
    const body = pendingSettings;
    pendingSettings = {};
    api('/api/settings', body).catch(() => {});
  }, 300);
  if (rerender) {
    render();
    for (const s of app.slots) s.render();
  }
};

// ================================================================== Keys, clipboard, files dropped

function bindKeys() {
  document.addEventListener('keydown', (e) => {
    if (e.target.closest?.('input, textarea, select, [contenteditable]')) return;
    if (popoverOpen() || document.querySelector('.scrim')) return;
    if (e.ctrlKey || e.metaKey) {
      const k = e.key.toLowerCase();
      if (k === 'o') {
        e.preventDefault();
        openFile();
      } else if (k === 's') {
        e.preventDefault();
        openSave(app);
      }
      return;
    }
    if (e.altKey) return;
    const node = app.tree.current;
    const go = (n) => {
      e.preventDefault();
      stopAutoplay();
      goTo(n);
    };
    switch (e.key) {
      case 'ArrowLeft': go(node.parent); break;
      case 'ArrowRight': go(node.children[0]); break;
      case 'Home': go(app.tree.root); break;
      case 'End': go(lineEnd(node)); break;
      case 'ArrowUp':
      case 'ArrowDown': {
        if (!node.parent) break;
        const sib = node.parent.children;
        const i = sib.indexOf(node) + (e.key === 'ArrowUp' ? -1 : 1);
        if (i >= 0 && i < sib.length) go(sib[i]);
        else e.preventDefault();
        break;
      }
      case ' ': e.preventDefault(); toggleAnalyze(); break;
      case 'f': case 'F': flip(); break;
      case 'e': case 'E': toggleEdit(); break;
      case 'n': case 'N': newMenu(app.els.new); break;
      case 'm': case 'M': moveNow(); break;
      case 'Delete': if (node.parent) app.deleteFrom(node); break;
      case 'Escape': stopBatch(); stopAutoplay(); break;
      default: break;
    }
  });
  document.addEventListener('copy', (e) => {
    if (e.target.closest?.('input, textarea') || String(getSelection()).length) return;
    e.clipboardData.setData('text/plain', currentJPS());
    e.preventDefault();
    toast('Position copied');
  });
  document.addEventListener('paste', (e) => {
    if (e.target.closest?.('input, textarea')) return;
    const text = e.clipboardData?.getData('text');
    if (text) {
      e.preventDefault();
      if (app.editor) app.editor.load(text);
      else openText(text, 'the clipboard');
    }
  });
  window.addEventListener('dragover', (e) => e.preventDefault());
  window.addEventListener('drop', async (e) => {
    e.preventDefault();
    const f = e.dataTransfer?.files?.[0];
    if (f) openText(await f.text(), f.name);
  });
}

// ================================================================== Start

/** A game of an arena match, shown here: from the address (?match=&game=) or sent by the arena. */
async function openArenaGame(match, game) {
  try {
    loadRecord(await api(`/api/arena-game?match=${encodeURIComponent(match)}&game=${encodeURIComponent(game)}`));
    app.tab = 'moves';
    renderTab();
    toast(`Game ${game} of the arena match`);
    window.focus();
  } catch (err) {
    toast(err.message, { error: true });
  }
}

/** Another window took over: this one lets go of its engines and says so. */
function goInactive() {
  if (app.inactive) return;
  app.inactive = true;
  app.socket.close();
  stopBatch();
  stopAutoplay();
  cancelThinking();
  app.analyzing = false;
  for (const s of app.slots) s.close();
  closePopover();
  document.body.append(h('div', { class: 'inactive' }, h('div', { class: 'inactive-box' },
    h('b', {}, 'Jieqi is open in another window'),
    h('p', {}, 'Engines run in one window at a time, so that two windows never share the processor.'),
    h('button', { class: 'btn primary', onclick: () => location.reload() }, 'Use this window'))));
}

async function start() {
  build();
  app.socket = new Socket('/ws');
  app.socket.on('message', (m) => {
    if (m.op === 'inactive') goInactive();
    else if (m.op === 'open-arena-game') openArenaGame(m.match, m.game);
  });
  let saved = {};
  const system = api('/api/system').catch(() => null);
  try {
    [saved, app.engines, app.runs] = await Promise.all([api('/api/settings'), api('/api/engines'), api('/api/networks').catch(() => [])]);
    const cores = (await system)?.cores;
    if (cores > 0) app.cores = cores;
  } catch (err) {
    toast(`The server did not answer: ${err.message}`, { error: true });
  }
  app.settings = { ...DEFAULTS, ...saved, play: { ...DEFAULTS.play, ...(saved.play ?? {}) } };
  placeWindow(app.settings.window, (place) => app.saveSettings({ window: place }));
  app.tree = freshTree();
  bindKeys();
  initSlots();
  render();
  setInterval(watchEngineFiles, 4000);
  const q = new URLSearchParams(location.search);
  if (q.get('match') && q.get('game')) {
    history.replaceState(null, '', location.pathname);
    await openArenaGame(q.get('match'), q.get('game'));
  }
  // After the server comes back (it was restarted), start the engines again.
  app.socket.on('open', () => {
    if (app.inactive) return;
    for (const s of app.slots) if (s.engineId && !s.session) s.setEngine(s.engineId);
  });
}

start();
