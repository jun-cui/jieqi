// Jieqi Arena: the page. New match, the match itself, and the matches before it.

import { Position, Game, START_JPS, RED, BLACK } from 'jieqi-standard';
import {
  h, s, fill, api, toast, popover, segmented, dialog, formatNodes, formatMs, formatClock, clockLabel, clockFields, optionControl,
} from '/shared/dom.js';
import { icon } from '/shared/icons.js';
import { Board } from '/shared/board.js';
import { Socket } from '/shared/socket.js';
import { summarize, isBusy } from './stats.js';

const REASONS = {
  kill: 'kill', trap: 'no move', 'perpetual-jiang': 'perpetual jiang', 'perpetual-chase': 'perpetual chase',
  repetition: 'repetition', 'move-limit': 'move limit', 'bare-generals': 'bare Generals', resignation: 'resigned',
  time: 'time', forfeit: 'forfeit', agreement: 'agreed', adjudication: 'move cap',
};
const RULESETS = [
  ['jieqi', 'Jieqi'],
  ['jieqi+open-capture', 'Jieqi, captures told to both'],
];
const LIMITS = [['nodes', 'Nodes a move'], ['depth', 'Depth'], ['time', 'Time a move'], ['clock', 'Game clock']];
const USUAL_CLOCKS = [[10000, 100], [60000, 600], [180000, 2000], [300000, 3000], [600000, 5000]];

const st = {
  engines: [],
  hellos: {},
  match: null,
  runningId: null,
  runningState: null,
  matches: [],
  live: new Map(),
  view: 'new',
  follow: true,
  selected: null,
  viewer: { index: null, positions: [], moves: [], ply: 0, evals: [], record: null, live: false },
  showAll: false,
  form: null,
};

const el = {};
let board = null;

// ================================================================== Helpers

const sideKeys = (index) => (index % 2 === 0 ? { red: 'A', black: 'B' } : { red: 'B', black: 'A' });
const nameOf = (m, key) => m.config.engines.find((e) => e.key === key)?.name ?? key;
const signed = (x, digits = 0) => `${x >= 0 ? '+' : '−'}${Math.abs(x).toFixed(digits)}`;

/** An Elo difference, or – without one; beyond ±1200 it is all wins or all losses. */
function eloValue(e) {
  if (!e) return '–';
  if (e.elo > 1200) return '+∞';
  if (e.elo < -1200) return '−∞';
  return signed(e.elo, 1);
}

/** The Elo difference with its 95% interval. */
function eloText(e) {
  if (!e || Math.abs(e.elo) > 1200) return eloValue(e);
  const half = Math.min(Math.abs(e.hi - e.elo), 9999) + Math.min(Math.abs(e.elo - e.lo), 9999);
  return [eloValue(e), h('small', {}, `± ${(half / 2).toFixed(1)}`)];
}

function resultMark(r) {
  if (r.outcome === 'draw') return ['½–½', 'draw'];
  return [r.outcome === 'red-win' ? '1–0' : '0–1', r.winner];
}

function limitText(l) {
  if (!l) return '';
  if (l.kind === 'nodes') return `${formatNodes(l.nodes)} nodes`;
  if (l.kind === 'depth') return `depth ${l.depth}`;
  if (l.kind === 'time') return `${formatMs(l.timeMs)} a move`;
  return clockLabel(l.baseMs, l.incMs);
}

// ================================================================== Layout

function build() {
  el.nav = h('div', {});
  el.status = h('div', { class: 'status' });
  el.page = h('main', { class: 'page' });
  fill(document.getElementById('app'),
    h('header', { class: 'top' }, h('div', { class: 'brand' }, h('img', { src: '/shared/icon.svg', alt: '' }), 'Jieqi Arena'), el.nav, el.status),
    el.page);
}

function render() {
  const tabs = [['match', 'Match'], ['new', 'New match'], ['history', 'History']];
  fill(el.nav, segmented(tabs, st.view, (v) => {
    st.view = v;
    if (v === 'match' && st.runningId && st.match?.id !== st.runningId) openMatch(st.runningId);
    render();
  }));
  const running = st.runningId && isBusy(st.runningState);
  fill(el.status, running ? [h('span', { class: 'dot' }), st.runningState === 'running' ? 'A match is running' : `Match ${st.runningState}`] : '');
  if (st.view === 'new') renderSetup();
  else if (st.view === 'history') renderHistory();
  else renderMatch();
}

// ================================================================== New match

function defaultForm(last) {
  // The newest of engines/ first: usually the one in training.
  const found = st.engines.filter((e) => e.source === 'found').sort((a, b) => (b.modified ?? 0) - (a.modified ?? 0));
  const first = found[0] ?? st.engines[0];
  const second = found[1] ?? st.engines.find((e) => e !== first) ?? first;
  const base = {
    engines: [{ id: first?.id, options: {} }, { id: second?.id, options: {} }],
    games: 200,
    concurrency: Math.max(1, Math.floor((navigator.hardwareConcurrency || 4) / 2)),
    limits: { kind: 'nodes', nodes: 10000, depth: 8, timeMs: 200, baseMs: 60000, incMs: 600 },
    limitsB: null,
    openings: 'paired',
    seed: '',
    rules: 'jieqi',
    maxMoves: 400,
    sprt: null,
  };
  if (!last) return base;
  const known = (id) => st.engines.some((e) => e.id === id);
  const limits = { ...base.limits, ...(last.limits ?? {}) };
  return {
    ...base,
    ...last,
    engines: (last.engines ?? base.engines).map((e, i) => (known(e.id) ? { id: e.id, options: e.options ?? {} } : base.engines[i])),
    limits,
    limitsB: last.limitsB ? { ...limits, ...last.limitsB, kind: limits.kind } : null,
  };
}

function engineSelect(i) {
  const f = st.form;
  const pick = h('select', {
    onchange: (e) => {
      f.engines[i] = { id: e.target.value, options: {} };
      renderSetup();
    },
  }, st.engines.map((e) => h('option', { value: e.id, selected: e.id === f.engines[i].id }, e.name)));
  return h('div', { class: 'engine-pick' },
    h('span', { class: ['key', i ? 'B' : 'A'] }, i ? 'B' : 'A'),
    pick,
    h('button', { class: 'icon-btn sm', title: 'Engine options', onclick: (e) => engineOptions(e.currentTarget, i) }, icon('sliders')));
}

/** Options sent to an engine before each game. Threads and hash default low: games run side by side. */
async function engineOptions(anchor, i) {
  const f = st.form;
  const id = f.engines[i].id;
  let hello = st.hellos[id];
  if (!hello) {
    try {
      hello = await api('/api/engines/hello', { id });
      st.hellos[id] = hello;
    } catch (err) {
      toast(err.message, { error: true });
      return;
    }
  }
  const opts = f.engines[i].options;
  const rows = (hello.options ?? []).filter((o) => o.kind !== 'action').map((o) => {
    const set = (v) => {
      if (v === arenaDefault(o)) delete opts[o.name];
      else opts[o.name] = v;
    };
    return h('div', { class: 'row' }, h('div', { class: 'label' }, o.label ?? o.name, h('small', { class: 'mono' }, o.name)),
      optionControl(o, opts[o.name] ?? arenaDefault(o), set));
  });
  popover(anchor, h('div', { style: { padding: '8px 10px', width: '340px' } },
    h('div', { class: 'rows' }, rows.length ? rows : h('p', { class: 'faint' }, 'This engine has no options.')),
    h('p', { class: 'faint', style: { fontSize: '12px', margin: '8px 0 0' } }, [hello.name, hello.version, hello.net && `net ${hello.net}`].filter(Boolean).join(' · '))), { align: 'end' });
}

const arenaDefault = (o) => (o.name === 'threads' ? 1 : o.name === 'hash_mb' ? 64 : o.default);

/** The fields of a limit, and with `onChange` the choice of its kind (B's own limit is of A's kind). */
function limitControls(l, onChange = null) {
  const kind = onChange && h('select', {
    onchange: (e) => {
      l.kind = e.target.value;
      onChange();
    },
  }, LIMITS.map(([k, label]) => h('option', { value: k, selected: k === l.kind }, label)));
  const num = (key, unit) => [
    h('input', {
      type: 'number', min: 1, step: 1, value: l[key],
      onchange: (e) => {
        l[key] = Math.max(1, Math.round(Number(e.target.value)));
      },
    }),
    h('span', { class: 'unit' }, unit),
  ];
  const fields = l.kind === 'nodes' ? num('nodes', 'nodes')
    : l.kind === 'depth' ? num('depth', 'plies')
      : l.kind === 'time' ? num('timeMs', 'ms')
        : [clockFields(l.baseMs, l.incMs, USUAL_CLOCKS, (baseMs, incMs) => Object.assign(l, { baseMs, incMs }))];
  return [kind, ...fields];
}

function renderSetup() {
  if (!st.form) st.form = defaultForm(null);
  const f = st.form;
  const err = h('span', { class: 'err' });
  const field = (label, ...ctl) => h('div', { class: 'field' }, h('span', { class: 'lbl' }, label), h('div', { class: 'ctl' }, ctl));
  const num = (key, min, max, width = 110) => h('input', {
    type: 'number', min, max, value: f[key], style: { width: `${width}px` },
    onchange: (e) => {
      f[key] = Math.min(max, Math.max(min, Math.round(Number(e.target.value) || min)));
      e.target.value = f[key];
    },
  });
  const start = h('button', {
    class: 'btn primary',
    onclick: async () => {
      if (!f.engines[0].id || !f.engines[1].id) {
        err.textContent = 'Choose two engines.';
        return;
      }
      start.disabled = true;
      err.textContent = '';
      const names = f.engines.map((e) => st.engines.find((x) => x.id === e.id)?.name ?? e.id);
      if (names[0] === names[1]) names[1] += ' (B)';
      const config = {
        ...f,
        engines: f.engines.map((e, i) => ({ id: e.id, name: names[i], options: withArenaDefaults(e) })),
      };
      try {
        followMatch(await api('/api/start', { config }));
      } catch (e2) {
        err.textContent = e2.message;
      }
      start.disabled = false;
    },
  }, icon('play'), 'Start');
  const running = st.runningId && isBusy(st.runningState);
  if (running) start.disabled = true;

  fill(el.page, h('div', { class: 'setup' },
    h('h1', {}, 'New match'),
    h('div', { class: 'form' },
      field('Engines', engineSelect(0), h('span', { class: 'vs' }, 'vs'), engineSelect(1)),
      field('Games', num('games', 1, 1000000), h('span', { class: 'unit' }, 'played'), num('concurrency', 1, 64, 70), h('span', { class: 'unit' }, 'at a time')),
      field('Limit', ...limitControls(f.limits, () => {
        if (f.limitsB) f.limitsB.kind = f.limits.kind;
        renderSetup();
      })),
      f.limits.kind === 'clock' ? h('div', { class: 'hint' }, 'For the whole game, and what every move adds. The engines divide it up themselves; one that runs out of time loses.') : null,
      f.limitsB ? field('Limit for B', ...limitControls(f.limitsB)) : null,
      h('div', { class: 'hint' }, h('label', { class: 'check' }, h('input', {
        type: 'checkbox', checked: !!f.limitsB,
        onchange: (e) => {
          f.limitsB = e.target.checked ? { ...f.limits } : null;
          renderSetup();
        },
      }), 'Give B a different limit')),
      field('Openings', segmented([['paired', 'Paired'], ['random', 'Random']], f.openings, (v) => {
        f.openings = v;
        renderSetup();
      }), f.openings === 'paired' ? h('input', { placeholder: 'seed (optional)', value: f.seed, style: { width: '150px' }, oninput: (e) => { f.seed = e.target.value; } }) : null),
      h('div', { class: 'hint' }, f.openings === 'paired' ? 'Every layout twice, colors swapped: most of the luck cancels out.' : 'A fresh secret layout every game.'),
      field('Rules', h('select', { onchange: (e) => { f.rules = e.target.value; } }, RULESETS.map(([id, label]) => h('option', { value: id, selected: id === f.rules }, label)))),
      field('Move cap', num('maxMoves', 2, 100000, 90), h('span', { class: 'unit' }, 'plies, then a draw')),
      field('Stop early', h('label', { class: 'check' }, h('input', {
        type: 'checkbox', checked: !!f.sprt,
        onchange: (e) => {
          f.sprt = e.target.checked ? { elo0: 0, elo1: 5 } : null;
          renderSetup();
        },
      }), 'SPRT'), f.sprt ? [
        h('input', { type: 'number', step: 'any', value: f.sprt.elo0, style: { width: '70px' }, onchange: (e) => { f.sprt.elo0 = Number(e.target.value); } }),
        h('span', { class: 'unit' }, 'to'),
        h('input', { type: 'number', step: 'any', value: f.sprt.elo1, style: { width: '70px' }, onchange: (e) => { f.sprt.elo1 = Number(e.target.value); } }),
        h('span', { class: 'unit' }, 'Elo, α = β = 0.05')] : null),
      h('div', { class: 'go' }, err, running ? h('span', { class: 'faint', style: { fontSize: '13px' } }, 'A match is running.') : null, start))));
}

function withArenaDefaults(e) {
  const hello = st.hellos[e.id];
  const out = { ...e.options };
  const names = hello ? new Set(hello.options.map((o) => o.name)) : new Set(['threads', 'hash_mb']);
  if (names.has('threads') && out.threads === undefined) out.threads = 1;
  if (names.has('hash_mb') && out.hash_mb === undefined) out.hash_mb = 64;
  return out;
}

// ================================================================== Match

/** Show a match that has just started or continued, and follow its games. */
function followMatch(snap) {
  setMatch(snap);
  st.runningId = snap.id;
  st.runningState = snap.state;
  st.view = 'match';
  render();
}

/** The games in progress, as the server sent them just now. */
function setLive(games) {
  const at = performance.now();
  st.live = new Map(games.map((g) => [g.index, { ...g, at }]));
}

function setMatch(snap) {
  st.match = snap;
  setLive(snap?.running ?? []);
  st.viewer = { index: null, positions: [], moves: [], ply: 0, evals: [], record: null, live: false };
  st.selected = null;
  st.follow = true;
}

async function openMatch(id) {
  try {
    setMatch(await api(`/api/match?id=${encodeURIComponent(id)}`));
    st.view = 'match';
    render();
  } catch (err) {
    toast(err.message, { error: true });
  }
}

function matchActions(m) {
  const live = m.id === st.runningId;
  const state = live ? st.runningState : m.state;
  const post = (path) => api(path, path === '/api/continue' ? { id: m.id } : {}).then((snap) => {
    if (path === '/api/continue' && snap?.id) followMatch(snap);
  }).catch((err) => toast(err.message, { error: true }));
  const out = [];
  if (live && state === 'running') out.push(h('button', { class: 'btn', onclick: () => post('/api/pause') }, icon('pause'), 'Pause'));
  if (live && (state === 'paused' || state === 'pausing')) out.push(h('button', { class: 'btn', onclick: () => post('/api/resume') }, icon('play'), 'Resume'));
  if (live && ['running', 'pausing', 'paused'].includes(state)) out.push(h('button', { class: 'btn', onclick: () => post('/api/stop') }, icon('stop'), 'Stop'));
  if ((!live || state === 'stopped') && m.state !== 'finished' && m.results.length < m.config.games && !m.verdict) {
    out.push(h('button', { class: 'btn', onclick: () => post('/api/continue') }, icon('play'), 'Continue'));
  }
  if (m.results.length) out.push(h('a', { class: 'btn ghost', href: `/api/download?id=${encodeURIComponent(m.id)}`, title: 'All games, as the arbiter’s records' }, icon('download'), 'Games'));
  return out;
}

function renderMatch() {
  const m = st.match;
  if (!m) {
    fill(el.page, h('div', { class: 'empty-page' }, 'No match yet. ', h('a', { href: '#', onclick: (e) => { e.preventDefault(); st.view = 'new'; render(); } }, 'Start one')));
    return;
  }
  const c = m.config;
  const sum = summarize(m.results, c);
  const g = sum.games;
  const total = c.games;
  const done = m.results.length;
  const live = m.id === st.runningId;
  const state = live ? st.runningState : m.state;

  const scoreA = g.W + g.D / 2;
  const scoreB = g.L + g.D / 2;
  const versus = h('div', { class: 'versus' },
    h('span', { class: 'side' }, h('span', { class: 'key A' }, 'A'), nameOf(m, 'A')),
    h('span', { class: 'score' }, fmtScore(scoreA), h('span', { class: 'sep' }, '–'), fmtScore(scoreB)),
    h('span', { class: 'side' }, nameOf(m, 'B'), h('span', { class: 'key B' }, 'B')),
    h('div', { class: 'actions' }, matchActions(m)));

  const headline = h('div', { class: 'headline' },
    h('span', { class: 'elo', title: sum.elo?.from === 'pairs' ? 'From the pairs of games: the same layout, both colors' : 'From the games' }, eloText(sum.elo), h('small', {}, 'Elo')),
    g.n ? h('span', { class: 'm' }, 'LOS ', h('b', {}, `${(g.los * 100).toFixed(1)}%`)) : null,
    g.n ? h('span', { class: 'm' }, 'W ', h('b', {}, g.W), '  D ', h('b', {}, g.D), '  L ', h('b', {}, g.L)) : null,
    sum.pairs?.n ? h('span', { class: 'm', title: 'Pairs by points for A: 0, ½, 1, 1½, 2' }, 'Pairs ', h('b', {}, sum.pairs.counts.join(' · '))) : null,
    m.verdict ? h('span', { class: ['verdict', m.verdict] }, m.verdict === 'H1' ? `${nameOf(m, 'A')} is stronger` : `${nameOf(m, 'A')} is not stronger`) : null);

  const elapsed = m.elapsedMs ?? 0;
  const rate = elapsed > 0 ? done / (elapsed / 60000) : 0;
  const left = total - done;
  const progress = h('div', { class: 'progress', title: `${done} of ${total}` },
    h('div', { class: 'w', style: { width: `${(g.W / total) * 100}%` } }),
    h('div', { class: 'd', style: { width: `${(g.D / total) * 100}%` } }),
    h('div', { class: 'l', style: { width: `${(g.L / total) * 100}%` } }));
  const stateText = { running: 'running', pausing: 'pausing…', paused: 'paused', stopping: 'stopping…', stopped: 'stopped', finished: 'finished', ready: 'ready' }[state] ?? state;
  const progline = h('div', { class: 'progline' },
    h('span', {}, `${done} of ${total} games`),
    h('span', {}, stateText),
    elapsed ? h('span', {}, `${formatMs(elapsed)} so far`) : null,
    rate && state === 'running' && left ? h('span', {}, `${rate.toFixed(rate < 10 ? 1 : 0)} a minute · ${formatMs((left / rate) * 60000)} to go`) : null,
    h('span', {}, `${limitText(c.limits)}${c.limits.B ? ` (B: ${limitText(c.limits.B)})` : ''} · ${c.openings} · ${c.rules}`));

  const details = h('div', { class: 'details' },
    sum.sprt ? h('span', {}, h('span', { class: 'k' }, `SPRT [${c.sprt.elo0}, ${c.sprt.elo1}]`), `LLR ${sum.sprt.llr.toFixed(2)} (${sum.sprt.lower.toFixed(2)}, ${sum.sprt.upper.toFixed(2)})`) : null,
    ...['A', 'B'].map((k) => {
      const x = sum.search[k];
      if (x.depth === null && x.ms === null) return null;
      return h('span', {}, h('span', { class: 'k' }, nameOf(m, k)),
        [x.depth !== null ? `depth ${x.depth.toFixed(1)}` : null, x.nodes !== null ? `${formatNodes(x.nodes)} nodes` : null, x.ms !== null ? `${formatMs(x.ms)} a move` : null].filter(Boolean).join(' · '));
    }),
    done ? h('span', {}, h('span', { class: 'k' }, 'Ends'), Object.entries(sum.reasons).sort((a, b) => b[1] - a[1]).map(([r, n]) => `${REASONS[r] ?? r} ${n}`).join(' · ')) : null,
    done ? h('span', {}, h('span', { class: 'k' }, 'Red'), `${Math.round((sum.colors.red / done) * 100)}% wins · Black ${Math.round((sum.colors.black / done) * 100)}%`) : null);

  const summary = h('section', { class: 'summary' }, versus, headline, progress, progline, details,
    m.error ? h('div', { class: 'err-line' }, m.error) : null);

  el.viewer = h('div', { class: 'viewer' });
  fill(el.page, summary, h('div', { class: 'split' }, h('div', {}, gamesTable(m)), el.viewer));
  renderViewer();
}

const fmtScore = (x) => (Number.isInteger(x) ? String(x) : x.toFixed(1));

function gamesTable(m) {
  const rows = [];
  const liveGames = [...st.live.values()].sort((a, b) => a.index - b.index);
  for (const lg of liveGames) {
    rows.push(h('tr', { class: st.viewer.index === lg.index ? 'sel' : null, onclick: () => selectGame(lg.index) },
      h('td', { class: 'n' }, lg.index + 1),
      h('td', {}, engineCell(m, lg.red)),
      h('td', {}, engineCell(m, lg.black)),
      h('td', {}, h('span', { class: 'live-dot' }), 'live'),
      h('td', { class: 'why' }, ''),
      h('td', { class: 't' }, `${lg.moves.length}`),
      h('td', { class: 't' }, '')));
  }
  const finished = m.results.slice().sort((a, b) => b.index - a.index);
  const shown = st.showAll ? finished : finished.slice(0, 150);
  for (const r of shown) {
    const [mark, cls] = resultMark(r);
    rows.push(h('tr', { class: st.viewer.index === r.index ? 'sel' : null, onclick: () => selectGame(r.index), title: r.note ?? '' },
      h('td', { class: 'n' }, r.index + 1),
      h('td', {}, engineCell(m, r.red)),
      h('td', {}, engineCell(m, r.black)),
      h('td', { class: ['res', cls] }, mark),
      h('td', { class: 'why' }, REASONS[r.reason] ?? r.reason, r.verified ? '' : ' ⚠'),
      h('td', { class: 't' }, `${r.plies}`),
      h('td', { class: 't' }, formatMs(r.ms))));
  }
  if (!rows.length) return h('div', { class: 'empty-page' }, 'The first games are starting…');
  return h('div', {},
    h('table', { class: 'games' },
      h('thead', {}, h('tr', {}, h('th', {}, '#'), h('th', {}, 'Red'), h('th', {}, 'Black'), h('th', {}, 'Result'), h('th', {}, 'How'), h('th', {}, 'Plies'), h('th', {}, 'Time'))),
      h('tbody', {}, rows)),
    !st.showAll && finished.length > shown.length
      ? h('button', { class: 'btn ghost more', onclick: () => { st.showAll = true; renderMatch(); } }, `Show all ${finished.length} games`)
      : null);
}

function engineCell(m, key) {
  return h('span', { class: 'eng' }, h('span', { class: 'k', style: { background: `var(--key-${key === 'A' ? 'a' : 'b'})` } }), nameOf(m, key));
}

// ================================================================== Viewer

function selectGame(index) {
  st.follow = false;
  loadViewer(index);
}

async function loadViewer(index) {
  const m = st.match;
  const v = { index, positions: [], moves: [], ply: 0, evals: [], record: null, live: false, result: null };
  st.viewer = v;
  const lg = st.live.get(index);
  if (lg) {
    v.live = true;
    fillLive(v, lg);
    v.ply = v.positions.length - 1;
  } else {
    renderViewer();
    try {
      const record = await api(`/api/game?id=${encodeURIComponent(m.id)}&n=${index + 1}`);
      if (st.viewer !== v) return;
      fillRecord(v, record);
      v.ply = v.positions.length - 1;
    } catch (err) {
      toast(err.message, { error: true });
    }
  }
  if (st.view === 'match') {
    renderViewer();
    for (const tr of el.page.querySelectorAll('.games tr.sel')) tr.classList.remove('sel');
  }
}

/** Puts a game's positions and moves in the viewer, from `start` with `codes` played. */
function replay(v, start, rules, codes) {
  const game = new Game(start, { rules });
  v.positions = [game.position.clone()];
  v.moves = [null];
  for (const code of codes) {
    try {
      v.moves.push(game.play(code));
      v.positions.push(game.position.clone());
    } catch {
      break;
    }
  }
}

function fillLive(v, lg) {
  replay(v, Position.parse(START_JPS), lg.rules, lg.moves);
  v.evals = lg.evals;
  v.clocks = lg.clocks;
  v.since = lg.at - lg.thinkingMs; // when the side to move began to think
}

function fillRecord(v, record) {
  const start = Position.parse(record.start);
  if (record.shuffle?.layout) start.setLayout(record.shuffle.layout);
  replay(v, start, record.rules, record.moves);
  v.record = record;
  v.result = record.result;
  const evals = [];
  const { limits } = st.match.config;
  const keys = sideKeys(v.index);
  const base = (key) => (key === 'B' && limits.B ? limits.B : limits).baseMs;
  v.clocks = limits.kind === 'clock' ? [[base(keys.red), base(keys.black)]] : null;
  for (const a of record.annotations ?? []) {
    if (v.clocks && a.clock) v.clocks[a.after] = [a.clock.red_ms, a.clock.black_ms];
    if (!a.score || !a.after) continue;
    evals[a.after - 1] = a.visibility === 'black' ? 1 - a.score.ev : a.score.ev;
  }
  v.evals = evals;
}

function spark(v) {
  const n = Math.max(v.positions.length - 1, 1);
  const keys = sideKeys(v.index);
  const series = { A: [], B: [] };
  v.evals.forEach((ev, i) => {
    if (typeof ev !== 'number') return;
    const mover = i % 2 === 0 ? keys.red : keys.black;
    series[mover].push([i + 1, ev]);
  });
  const path = (pts) => pts.map(([i, e], k) => `${k ? 'L' : 'M'}${((i / n) * 100).toFixed(2)},${((1 - e) * 40).toFixed(2)}`).join('');
  return h('div', { class: 'spark', title: 'Each engine’s expected score for Red' },
    s('svg', { viewBox: '0 0 100 40', preserveAspectRatio: 'none' },
      s('line', { x1: 0, x2: 100, y1: 20, y2: 20, class: 'mid' }),
      series.A.length ? s('path', { d: path(series.A), class: 'a' }) : null,
      series.B.length ? s('path', { d: path(series.B), class: 'b' }) : null,
      s('line', { x1: (v.ply / n) * 100, x2: (v.ply / n) * 100, y1: 0, y2: 40, class: 'now' })));
}

/** What each side had left at the move shown. In a game in progress the side to move's time runs. */
function showClocks() {
  const v = st.viewer;
  const left = v.clocks?.[v.ply];
  if (!left || !el.clocks) return;
  const last = v.ply === v.positions.length - 1;
  const turn = v.positions[v.ply].turn === RED ? 0 : 1;
  [el.clocks.red, el.clocks.black].forEach((box, i) => {
    const runs = v.live && last && i === turn;
    const lost = !v.live && last && i === turn && v.result?.reason === 'time';
    box.classList.toggle('on', runs);
    box.textContent = formatClock(lost ? 0 : runs ? left[i] - (performance.now() - v.since) : left[i]);
  });
}

function renderViewer() {
  const box = el.viewer;
  if (!box) return;
  const m = st.match;
  if (st.follow) {
    const first = [...st.live.keys()].sort((a, b) => a - b)[0];
    if (first !== undefined && st.viewer.index !== first) {
      st.viewer = { index: first, positions: [], moves: [], ply: 0, evals: [], live: true };
    }
    if (first === undefined && st.viewer.index === null && m.results.length) {
      loadViewer(m.results.reduce((a, r) => (r.index > a.index ? r : a)).index);
      return;
    }
    if (st.viewer.live && st.live.has(st.viewer.index)) {
      fillLive(st.viewer, st.live.get(st.viewer.index));
      st.viewer.ply = st.viewer.positions.length - 1;
    }
  }
  const v = st.viewer;
  if (v.index === null || !v.positions.length) {
    fill(box, h('div', { class: 'empty' }, v.index === null ? 'Pick a game to see it here.' : 'Loading…'));
    board = null;
    el.clocks = null;
    return;
  }
  const keys = sideKeys(v.index);
  const result = v.result ?? m.results.find((r) => r.index === v.index) ?? null;
  const pos = v.positions[v.ply];
  const last = v.moves[v.ply];
  const host = h('div', {});
  el.clocks = v.clocks ? { red: h('span', { class: 'clock' }), black: h('span', { class: 'clock' }) } : null;
  const who = (side) => {
    const key = side === RED ? keys.red : keys.black;
    return h('div', { class: 'who' }, h('span', { class: ['disc', side === RED ? 'red' : 'black'] }), h('span', { class: ['key', key] }, key), nameOf(m, key),
      el.clocks?.[side === RED ? 'red' : 'black']);
  };
  const r = result?.outcome ? result : null;
  const go = (ply) => {
    st.follow = false;
    v.ply = Math.max(0, Math.min(v.positions.length - 1, ply));
    renderViewer();
  };
  fill(box,
    h('div', { class: 'vh' }, h('b', {}, `Game ${v.index + 1}`),
      v.live ? h('span', { class: 'faint' }, st.follow ? 'live, following' : 'live') : null,
      h('span', { class: 'r' }, r ? `${resultMark(r)[0]} · ${REASONS[r.reason] ?? r.reason}` : '')),
    who(BLACK), host, who(RED),
    h('div', { class: 'vnav' },
      h('button', { class: 'icon-btn sm', title: 'Start', onclick: () => go(0) }, icon('first')),
      h('button', { class: 'icon-btn sm', title: 'Back', onclick: () => go(v.ply - 1) }, icon('prev')),
      h('span', { class: 'ply' }, `${v.ply} / ${v.positions.length - 1}`),
      h('button', { class: 'icon-btn sm', title: 'Forward', onclick: () => go(v.ply + 1) }, icon('next')),
      h('button', { class: 'icon-btn sm', title: 'End', onclick: () => go(v.positions.length - 1) }, icon('last'))),
    v.evals.some((x) => typeof x === 'number') ? spark(v) : null,
    h('div', { class: 'foot' },
      !v.live ? h('button', { class: 'btn', onclick: () => openInGui(m.id, v.index + 1) }, icon('external'), 'Open in GUI') : null,
      !st.follow && st.live.size ? h('button', { class: 'btn ghost', onclick: () => { st.follow = true; renderViewer(); } }, 'Follow live') : null));
  showClocks();
  board = new Board(host, { interactive: false });
  board.setOptions({ coords: 'none', animate: false });
  board.setPosition(pos, { lastMove: last ? { from: last.from, to: last.to } : null });
}

async function openInGui(id, n) {
  try {
    const { shown } = await api('/api/open-in-gui', { id, n });
    toast(shown === 'window' ? `Game ${n} is in the GUI window` : `Game ${n} opens in the GUI`);
  } catch (err) {
    toast(err.message, { error: true });
  }
}

// ================================================================== History

function renderHistory() {
  if (!st.matches.length) {
    fill(el.page, h('div', { class: 'empty-page' }, 'No matches yet.'));
    return;
  }
  fill(el.page, h('div', { class: 'history' }, st.matches.map((x) => {
    const state = x.id === st.runningId ? st.runningState : x.state;
    const canContinue = state !== 'finished' && x.played < x.games && !x.verdict && !(x.id === st.runningId && isBusy(state));
    return h('div', { class: 'hrow', onclick: () => openMatch(x.id) },
      h('span', { class: 'when' }, new Date(x.created).toLocaleString([], { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' })),
      h('span', { class: 'names' }, x.engines[0], h('span', { class: 'vs' }, 'vs'), x.engines[1]),
      h('span', { class: 'sc' }, `${x.W + x.D / 2} – ${x.L + x.D / 2}`, h('span', { class: 'faint' }, `  ·  ${x.played}/${x.games}`)),
      h('span', { class: 'el' }, `${eloValue(x.elo)} Elo`, x.verdict ? h('span', { class: ['verdict', x.verdict], style: { marginLeft: '6px', padding: '1px 7px' } }, x.verdict) : null),
      h('span', { class: 'acts', onclick: (e) => e.stopPropagation() },
        h('span', { class: 'st' }, state),
        canContinue ? h('button', {
          class: 'icon-btn sm', title: 'Continue',
          onclick: async () => {
            try {
              followMatch(await api('/api/continue', { id: x.id }));
            } catch (err) {
              toast(err.message, { error: true });
            }
          },
        }, icon('play')) : null,
        h('button', { class: 'icon-btn sm', title: 'Delete', onclick: () => confirmDelete(x) }, icon('trash'))));
  })));
}

function confirmDelete(x) {
  dialog({
    title: 'Delete this match?',
    body: h('p', {}, `${x.engines[0]} vs ${x.engines[1]}, ${x.played} games. Its folder and every record in it are deleted for good.`),
    actions: [
      { label: 'Cancel' },
      {
        label: 'Delete',
        danger: true,
        onClick: async () => {
          try {
            const res = await api('/api/delete', { id: x.id });
            st.matches = res.matches;
            if (st.match?.id === x.id) setMatch(null);
            render();
          } catch (err) {
            toast(err.message, { error: true });
          }
        },
      },
    ],
  });
}

// ================================================================== Live updates

let renderTimer = 0;
function soon() {
  if (renderTimer) return;
  renderTimer = setTimeout(() => {
    renderTimer = 0;
    if (st.view !== 'new') render();
  }, 300);
}

function onMessage(msg) {
  if (msg.type === 'match') {
    if (msg.match) {
      st.runningId = msg.match.id;
      st.runningState = msg.match.state;
      if (!st.match || st.match.id === msg.match.id || st.view !== 'match') setMatch(msg.match);
      if (['running', 'pausing'].includes(msg.match.state) && st.view === 'new') st.view = 'match';
    } else {
      st.runningId = null;
      st.runningState = null;
    }
    render();
  } else if (msg.type === 'state') {
    if (msg.id === st.runningId) st.runningState = msg.state;
    if (st.match?.id === msg.id) {
      Object.assign(st.match, { state: msg.state, verdict: msg.verdict, error: msg.error, elapsedMs: msg.elapsedMs });
      for (const k of [...st.live.keys()]) if (!msg.running.includes(k)) st.live.delete(k);
    }
    render();
  } else if (msg.type === 'result') {
    if (st.match?.id === msg.id && !st.match.results.some((r) => r.index === msg.result.index)) {
      st.match.results.push(msg.result);
      st.live.delete(msg.result.index);
      if (st.viewer.index === msg.result.index && st.viewer.live) {
        st.viewer.live = false;
        if (!st.follow) loadViewer(msg.result.index);
      }
    }
    soon();
  } else if (msg.type === 'live') {
    if (st.match?.id !== msg.id) return;
    setLive(msg.games);
    const v = st.viewer;
    if (st.view === 'match') {
      if (st.follow || (v.live && st.live.has(v.index))) {
        if (v.live && st.live.has(v.index) && !st.follow) {
          const atEnd = v.ply === v.positions.length - 1;
          fillLive(v, st.live.get(v.index));
          if (atEnd) v.ply = v.positions.length - 1;
        }
        renderViewer();
      }
      soon();
    }
  } else if (msg.type === 'matches') {
    st.matches = msg.matches;
    if (st.view === 'history') renderHistory();
  }
}

// ================================================================== Start

async function start() {
  build();
  try {
    const [state, engines] = await Promise.all([api('/api/state'), api('/api/engines')]);
    // The arena looks like the GUI: it follows the theme chosen there.
    if (state.theme === 'light' || state.theme === 'dark') document.documentElement.dataset.theme = state.theme;
    st.engines = engines;
    st.matches = state.matches;
    st.form = defaultForm(state.defaults);
    if (state.match) {
      setMatch(state.match);
      st.runningId = state.match.id;
      st.runningState = state.match.state;
      st.view = 'match';
    }
  } catch (err) {
    toast(`The server did not answer: ${err.message}`, { error: true });
  }
  render();
  setInterval(showClocks, 100);
  const socket = new Socket('/ws');
  socket.on('message', onMessage);
}

start();
