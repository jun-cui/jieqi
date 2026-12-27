// Record viewer: replays a JGR file in any view it allows, using the
// reference implementation directly. Serve the folder of the standard (for example
// `node reference/bin/jieqi.js serve`) and open /viewer/.

import {
  Position, Game, RED, BLACK, DARK, ROLE, TYPE_NAMES, COLUMN_LETTERS, POINTS, NARROWER, colOf, rowOf, sideName,
  displayMove, chineseName, revealOdds, unknownCaptured, recordStart, validateRecord, redactRecord, verifyCommitment,
} from '../reference/src/index.js';

const $ = (id) => document.getElementById(id);
/** Text from a record, made safe to put into markup: records come from anywhere. */
const escape = (text) => String(text).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
const NAMES = { [RED]: 'Red', [BLACK]: 'Black' };
const VIEW_NOTES = {
  arbiter: 'Everything: the layout (faint characters on dark pieces), every reveal, every capture disclosure.',
  red: 'What Red knew: every reveal, and the identities of the Black dark pieces Red captured.',
  black: 'What Black knew: every reveal, and the identities of the Red dark pieces Black captured.',
  public: 'What a spectator knew: every reveal, but no capture disclosure.',
};
const OUTCOMES = { 'red-win': 'Red wins', 'black-win': 'Black wins', draw: 'Draw' };

/**
 * The opened record (`base`) with its validation (`check`), what `view` sees of it (`record`), and
 * its replay: positions[i] is the position after i moves, and entries[i] the move played there.
 */
const state = { base: null, check: null, record: null, view: 'public', positions: [], entries: [], index: 0, lang: 'zh' };

/** Show the record that `read` resolves with, or why there is nothing to show. */
async function open(read) {
  try {
    const base = await read();
    const check = validateRecord(base);
    if (!check.game) throw new Error(check.errors[0]);
    Object.assign(state, { base, check, index: 0 });
    showView(base.view);
  } catch (err) {
    $('meta').textContent = `Could not open the record: ${err.message}`;
  }
}

function showView(view) {
  const record = redactRecord(state.base, view);
  const game = new Game(recordStart(record), { rules: record.rules });
  const positions = [game.position.clone()];
  const entries = record.moves.map((code) => {
    const entry = game.play(code);
    positions.push(game.position.clone());
    return entry;
  });
  Object.assign(state, { view, record, positions, entries });
  render();
}

// ---------------------------------------------------------------------------
// The board

const INK = { [RED]: '#b3261e', [BLACK]: '#1f2a33' };
const DARK_RIM = { [RED]: '#b3261e', [BLACK]: '#8aa4b4' };
const DARK_IDENTITY = { [RED]: '#ff9b8f', [BLACK]: '#cfe3f0' };
const X = (col) => 46 + col * 60;
const Y = (row) => 40 + (9 - row) * 60;

function el(name, attrs = {}, ...content) {
  const node = document.createElementNS('http://www.w3.org/2000/svg', name);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  node.append(...content);
  return node;
}
const label = (text, attrs) => el('text', { 'text-anchor': 'middle', ...attrs }, text);

function renderBoard() {
  const pos = state.positions[state.index];
  const last = state.entries[state.index - 1];
  const marks = [];
  const pieces = [];
  if (last) {
    const at = (p) => ({ cx: X(colOf(p)), cy: Y(rowOf(p)), fill: 'var(--highlight)' });
    marks.push(el('circle', { ...at(last.from), r: 9, stroke: 'var(--accent)', 'stroke-width': 2 }));
    marks.push(el('circle', { ...at(last.to), r: 30 }));
  }
  for (let p = 0; p < POINTS; p++) {
    if (pos.board[p] !== 0) pieces.push(el('g', { transform: `translate(${X(colOf(p))} ${Y(rowOf(p))})` }, ...pieceShapes(pos, p)));
  }
  $('board').replaceChildren(...boardShapes(), ...marks, ...pieces);
}

/** The board without pieces: its lines, the river and the names of the columns and rows. */
function boardShapes() {
  const line = (c1, r1, c2, r2) => (
    el('line', { x1: X(c1), y1: Y(r1), x2: X(c2), y2: Y(r2), stroke: 'var(--grid)', 'stroke-width': 1.6 }));
  const river = { y: (Y(4) + Y(5)) / 2 + 9, 'font-size': 26, fill: 'var(--grid)', opacity: 0.75 };
  const name = { 'font-size': 11, fill: 'var(--grid)' };
  const shapes = [el('rect', { x: 4, y: 4, width: 564, height: 624, rx: 14, fill: 'var(--board)' })];
  for (let r = 0; r < 10; r++) shapes.push(line(0, r, 8, r), el('text', { x: 12, y: Y(r) + 4, ...name }, r));
  for (let c = 0; c < 9; c++) {
    const edge = c === 0 || c === 8;
    shapes.push(...(edge ? [line(c, 0, c, 9)] : [line(c, 0, c, 4), line(c, 5, c, 9)]));
    shapes.push(label(COLUMN_LETTERS[c], { x: X(c), y: 621, ...name }));
  }
  for (const r of [0, 7]) shapes.push(line(3, r, 5, r + 2), line(5, r, 3, r + 2));
  shapes.push(label('楚 河', { x: X(2), ...river }), label('汉 界', { x: X(6), ...river }));
  return shapes;
}

function pieceShapes(pos, p) {
  const piece = pos.board[p];
  const side = piece > 0 ? RED : BLACK;
  if (Math.abs(piece) !== DARK) {
    return [
      el('circle', { r: 25, fill: '#f8efd8', stroke: INK[side], 'stroke-width': 3 }),
      el('circle', { r: 20, fill: 'none', stroke: INK[side], 'stroke-width': 1 }),
      label(chineseName(piece), { y: 9, 'font-size': 26, 'font-weight': 600, fill: INK[side] }),
    ];
  }
  return [
    el('circle', { r: 25, fill: 'var(--dark-piece)', stroke: DARK_RIM[side], 'stroke-width': 3 }),
    pos.layout
      ? label(chineseName(side * pos.layout[p]), { y: 6, 'font-size': 20, fill: DARK_IDENTITY[side], opacity: 0.55 })
      : label('暗', { y: 5, 'font-size': 15, fill: '#d9d1c1' }),
    label(chineseName(side * ROLE[p]), { y: 18, 'font-size': 10, fill: '#a39d90' }),
    el('title', {}, `${NAMES[side]} dark piece in the ${TYPE_NAMES[ROLE[p]]} role`),
  ];
}

// ---------------------------------------------------------------------------
// The panels

const share = (p) => `<span class="track"><i style="width:${(p * 100).toFixed(1)}%"></i></span>`;

function renderPools() {
  const pos = state.positions[state.index];
  $('pools').innerHTML = [RED, BLACK].map((side) => {
    const unknown = unknownCaptured(pos, side);
    const dark = `${pos.darkCount(side)} dark${unknown ? `, ${unknown} captured and unknown` : ''}`;
    const bars = revealOdds(pos, side)
      .map((o) => `<div class="bar"><span>${chineseName(side * o.type)}</span>${share(o.p)}<span>${o.count}/${o.total}</span></div>`);
    return `<div>
      <strong class="${sideName(side)}">${NAMES[side]}</strong><span class="note">: ${dark}</span>
      ${bars.join('') || '<p class="note">No hidden identities left.</p>'}
    </div>`;
  }).join('');
}

function renderMoves() {
  const box = $('moves');
  const { turn, round } = state.positions[0];
  // The number of each move's cell: when Black begins, Red's in the first row stays empty.
  const first = turn === BLACK ? 1 : 0;
  const rows = Array.from({ length: Math.ceil((state.entries.length + first) / 2) }, (_, r) => {
    const cells = [0, 1].map((c) => {
      const i = r * 2 + c - first;
      const entry = state.entries[i];
      if (!entry) return '<td></td>';
      const shown = displayMove(state.positions[i], entry, { lang: state.lang });
      return `<td data-move="${i + 1}" class="${i + 1 === state.index ? 'current' : ''}">${shown}<code>${entry.code}</code></td>`;
    });
    return `<tr><td class="n">${round + r}.</td>${cells.join('')}</tr>`;
  });
  box.innerHTML = `<table>${rows.join('')}</table>`;
  // Keep the current move in sight, scrolling vertically only.
  const current = box.querySelector('.current')?.getBoundingClientRect();
  if (current) {
    const view = box.getBoundingClientRect();
    if (current.top < view.top) box.scrollTop -= view.top - current.top;
    else if (current.bottom > view.bottom) box.scrollTop += current.bottom - view.bottom;
  }
  const { result } = state.record;
  $('result').textContent = result ? `${OUTCOMES[result.outcome]}, ${result.reason}` : 'Unfinished';
}

function renderEval() {
  const note = state.record.annotations?.find((a) => a.after === state.index && a.score);
  const last = state.entries[state.index - 1];
  $('evalcard').hidden = !note || !last;
  if (!note || !last) return;
  const { score, depth, visibility = state.record.view } = note;
  const facts = [
    `expected score ${Number(score.ev).toFixed(3)}${depth ? ` at depth ${escape(depth)}` : ''}`,
    ...(score.kill ? [`forced kill within ${escape(score.kill)}`] : []),
  ].join(', ');
  $('eval').innerHTML = `<div class="eval"><span>Red</span>${share(last.side === RED ? score.ev : 1 - score.ev)}<span>Black</span></div>
    <p class="note">${NAMES[last.side]}'s engine, before its move: ${facts}. Visible to: ${escape(visibility)}.</p>`;
}

function renderMeta() {
  const { tags = {}, rules, start } = state.record;
  const { ok, errors } = state.check;
  const verdict = (good, text) => `<span class="${good ? 'ok' : 'bad'}">${escape(text)}</span>`;
  const players = [`${tags.red ?? 'Red'} vs ${tags.black ?? 'Black'}`, tags.event, tags.date].filter(Boolean);
  const validity = verdict(ok, ok ? 'valid record' : `invalid: ${errors[0]}`);
  $('meta').innerHTML = `${escape(players.join(', '))}<br>${escape(rules)}, ${validity}, ${seal()}`;
  $('jps').textContent = state.positions[state.index].toJPS({ layout: true });

  function seal() {
    const { commitment, layout, salt } = state.base.shuffle ?? {};
    if (!commitment) return 'no commitment';
    if (!layout) return 'shuffle not published yet';
    if (!salt) return 'commitment cannot be checked without the salt';
    const genuine = verifyCommitment(commitment, Position.parse(start).boardField(), layout, salt);
    return verdict(genuine, `shuffle ${genuine ? 'matches' : 'does not match'} its commitment`);
  }
}

function renderViews() {
  $('views').innerHTML = NARROWER[state.base.view]
    .map((view) => `<button data-view="${view}" aria-pressed="${view === state.view}">${view}</button>`).join('');
  const hidden = state.record.moves.filter((code) => code.endsWith(':?')).length;
  const note = hidden ? ` In this view, ${hidden} capture disclosure${hidden === 1 ? ' is' : 's are'} written ":?".` : '';
  $('viewnote').textContent = VIEW_NOTES[state.view] + note;
}

function render() {
  renderBoard();
  renderPools();
  renderMoves();
  renderEval();
  renderMeta();
  renderViews();
  const { index, entries } = state;
  $('counter').textContent = index === 0 ? 'start' : `move ${index} of ${entries.length}`;
  $('first').disabled = $('prev').disabled = index === 0;
  $('last').disabled = $('next').disabled = index === entries.length;
}

// ---------------------------------------------------------------------------
// Controls

function go(index) {
  state.index = Math.max(0, Math.min(state.entries.length, index));
  if (state.record) render();
}

const KEYS = {
  Home: () => go(0),
  ArrowLeft: () => go(state.index - 1),
  ArrowRight: () => go(state.index + 1),
  End: () => go(state.entries.length),
};
$('first').onclick = KEYS.Home;
$('prev').onclick = KEYS.ArrowLeft;
$('next').onclick = KEYS.ArrowRight;
$('last').onclick = KEYS.End;
document.addEventListener('keydown', (e) => KEYS[e.key]?.());

$('moves').onclick = (e) => {
  const cell = e.target.closest('[data-move]');
  if (cell) go(Number(cell.dataset.move));
};
$('views').onclick = (e) => {
  const { view } = e.target.dataset;
  if (view) showView(view);
};
$('lang').onchange = (e) => {
  state.lang = e.target.value;
  if (state.record) renderMoves();
};
$('file').onchange = ({ target }) => {
  const [file] = target.files;
  if (file) open(async () => JSON.parse(await file.text()));
};

function openExample() {
  return open(async () => {
    const res = await fetch($('example').value);
    if (!res.ok) throw new Error(`${res.url}: ${res.status} ${res.statusText}`);
    return res.json();
  });
}
$('example').onchange = openExample;
openExample();
