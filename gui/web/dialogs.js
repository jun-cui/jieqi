// The settings, the time the engines play with, and the keys.

import { h, fill } from 'jieqi-shared/web/dom.js';
import { icon } from 'jieqi-shared/web/icons.js';
import { checkbox, clockFields, heading, numberField, row, segmented, select } from 'jieqi-shared/web/controls.js';
import { dialog, popover } from 'jieqi-shared/web/popups.js';
import { formatControl, parseControl } from './clock.js';

export function openSettings(app) {
  const { settings } = app;
  const set = (name) => (value) => app.changeSettings({ [name]: value });
  const choice = (name, label, hint, options) => row(label, hint, segmented(options, settings[name], set(name)));
  const onOff = (name, label, hint) => row(label, hint, checkbox(settings[name], set(name)));
  dialog({
    title: 'Settings',
    body: h('div', { class: 'rows' },
      heading('Game'),
      choice('reveals', 'Reveals and hidden captures',
        'Choose each one, for the engine’s moves too, or let them come out at random (new games are then dealt)',
        [['choose', 'Choose'], ['random', 'Random']]),
      heading('Look'),
      choice('theme', 'Theme', null, [['system', 'System'], ['light', 'Light'], ['dark', 'Dark']]),
      choice('glyphs', 'Piece characters', null, [['traditional', '帥 車 馬'], ['simplified', '帅 车 马']]),
      choice('coords', 'Coordinates', null, [['files', '九…一'], ['algebraic', 'a0'], ['none', 'Off']]),
      choice('notation', 'Notation', 'For moves and engine lines', [['zh', '炮二平五'], ['en', 'C2.5'], ['code', 'h2e2']]),
      choice('evalStyle', 'Evaluation', 'Red’s expected score, or the engine’s score scale', [['pct', '54.4%'], ['score', '+71']]),
      heading('Board'),
      onOff('pools', 'Hidden pieces beside the board', 'What each side’s dark pieces can still be'),
      onOff('arrows', 'Engine arrows', 'Each engine’s best move; engines that agree share a striped one'),
      onOff('showLegal', 'Legal moves of the selected piece'),
      onOff('showRoles', 'Roles of dark pieces', 'A faint character on each dark piece'),
      onOff('animate', 'Slide pieces'),
      onOff('sound', 'Sounds'),
      heading('Analyze game'),
      row('Time per position', 'Used by Menu → Analyze game',
        numberField(settings.batchMs, { min: 50, step: 50 }, set('batchMs')), h('span', { class: 'faint' }, 'ms'))),
  });
}

/** The limits of a move: the unit of each kind, and the value it starts with. */
const LIMITS = {
  time: { label: 'Time', unit: 'ms', usual: 2000 },
  depth: { label: 'Depth', unit: 'moves', usual: 12 },
  nodes: { label: 'Nodes', unit: 'nodes', usual: 1000000 },
};
const USUAL_CLOCKS = [[60000, 0], [180000, 2000], [300000, 3000], [600000, 5000], [900000, 10000], [1800000, 20000]];

const note = (text) => h('p', { class: 'note' }, text);

/** The time the engines play with: so much for each move, or a game clock for both sides. */
export function openTime(app, anchor) {
  const { settings, players } = app;
  const body = h('div', { class: 'time-pop' });
  const draw = () => fill(body,
    segmented([[false, 'Each move'], [true, 'Game clock']], settings.clock.on, (on) => {
      players.setClock({ on });
      draw();
    }),
    settings.clock.on ? gameClock() : eachMove());

  const eachMove = () => {
    const { kind, value } = settings.play;
    const setValue = (v) => app.changeSettings({ play: { kind, value: v } });
    const setKind = (k) => {
      app.changeSettings({ play: { kind: k, value: LIMITS[k].usual } });
      draw();
    };
    return [
      h('div', { class: 'line' },
        select(Object.entries(LIMITS).map(([k, { label }]) => [k, label]), kind, setKind),
        numberField(value, { min: 1, width: 110 }, setValue),
        h('span', { class: 'faint' }, LIMITS[kind].unit)),
      note('The engine may use this much for every move it plays. You have all the time you want.'),
    ];
  };
  const gameClock = () => {
    const { baseMs, incMs } = parseControl(settings.clock.control);
    return [
      clockFields(baseMs, incMs, USUAL_CLOCKS, (base, inc) => players.setClock({ control: formatControl(base, inc) })),
      note('Each side has this much for the whole game, and every move adds the increment. The clocks run while the engine '
        + 'plays a side, yours from the first move on; whoever runs out of time loses.'),
      h('button', {
        class: 'btn', title: 'Both sides get the full time again, from the position on the board', onclick: () => players.restartClock(),
      }, icon('restart'), 'Restart the clocks'),
    ];
  };
  draw();
  popover(anchor, body, { align: 'center' });
}

const KEYS = [
  ['← →', 'Back and forward'],
  ['Home End', 'Start and end'],
  ['↑ ↓', 'Other variations'],
  ['Space', 'Analyze on or off'],
  ['M', 'Move now'],
  ['F', 'Flip the board'],
  ['E', 'Edit the position'],
  ['N', 'New game'],
  ['Delete', 'Delete the current move and what follows'],
  ['Ctrl O', 'Open a record or position'],
  ['Ctrl S', 'Save the game'],
  ['Ctrl C', 'Copy the position'],
  ['Ctrl V', 'Paste a record or position'],
];

export function openKeys() {
  dialog({
    title: 'Keys',
    body: h('div', { class: 'keys' }, KEYS.map(([keys, what]) => [
      h('span', {}, keys.split(' ').map((key) => h('span', { class: 'kbd' }, key))), h('span', {}, what),
    ])),
  });
}
