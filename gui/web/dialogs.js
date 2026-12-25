// Dialogs: settings, engines, saving a record, picking a game from a collection, keys.

import { h, fill, dialog, popover, segmented, clockFields, api, toast, download } from '/shared/dom.js';
import { icon } from '/shared/icons.js';
import { formatRecord } from 'jieqi-standard';
import { VIEW_LABELS } from './jieqi.js';
import { fileTime } from './engines.js';
import { parseControl, formatControl } from './clock.js';

const row = (label, hint, control) => h('div', { class: 'row' }, h('div', { class: 'label' }, label, hint ? h('small', {}, hint) : null), control);
const check = (value, onChange) => h('input', { type: 'checkbox', checked: value, onchange: (e) => onChange(e.target.checked) });

export function openSettings(app) {
  const s = app.settings;
  const set = (patch) => app.saveSettings(patch, { rerender: true });
  dialog({
    title: 'Settings',
    body: h('div', { class: 'rows' },
      h('div', { class: 'section-title' }, 'Game'),
      row('Reveals and hidden captures', 'Choose each one, for the engine’s moves too, or let them come out at random (new games are then dealt)',
        segmented([['choose', 'Choose'], ['random', 'Random']], s.reveals, (v) => set({ reveals: v }))),
      h('div', { class: 'section-title' }, 'Look'),
      row('Theme', null, segmented([['system', 'System'], ['light', 'Light'], ['dark', 'Dark']], s.theme, (v) => set({ theme: v }))),
      row('Piece characters', null, segmented([['traditional', '帥 車 馬'], ['simplified', '帅 车 马']], s.glyphs, (v) => set({ glyphs: v }))),
      row('Coordinates', null, segmented([['files', '九…一'], ['algebraic', 'a0'], ['none', 'Off']], s.coords, (v) => set({ coords: v }))),
      row('Notation', 'For moves and engine lines', segmented([['zh', '炮二平五'], ['en', 'C2.5'], ['code', 'h2e2']], s.notation, (v) => set({ notation: v }))),
      row('Evaluation', 'Red’s expected score, or the engine’s score scale', segmented([['pct', '54.4%'], ['score', '+71']], s.evalStyle, (v) => set({ evalStyle: v }))),
      h('div', { class: 'section-title' }, 'Board'),
      row('Hidden pieces beside the board', 'What each side’s dark pieces can still be', check(s.pools, (v) => set({ pools: v }))),
      row('Engine arrows', 'Each engine’s best move; engines that agree share a striped one', check(s.arrows, (v) => set({ arrows: v }))),
      row('Legal moves of the selected piece', null, check(s.showLegal, (v) => set({ showLegal: v }))),
      row('Roles of dark pieces', 'A faint character on each dark piece', check(s.showRoles, (v) => set({ showRoles: v }))),
      row('Slide pieces', null, check(s.animate, (v) => set({ animate: v }))),
      row('Sounds', null, check(s.sound, (v) => set({ sound: v }))),
      h('div', { class: 'section-title' }, 'Analyze game'),
      row('Time per position', 'Used by Menu → Analyze game', h('span', { style: { display: 'flex', gap: '6px', alignItems: 'center' } },
        h('input', { type: 'number', min: 50, step: 50, value: s.batchMs, style: { width: '90px' }, onchange: (e) => set({ batchMs: Math.max(50, Number(e.target.value) || 1000) }) }),
        h('span', { class: 'faint' }, 'ms')))),
  });
}

const USUAL_CLOCKS = [[60000, 0], [180000, 2000], [300000, 3000], [600000, 5000], [900000, 10000], [1800000, 20000]];

/** The time the engine plays with: so much for each move, or a game clock for both sides. */
export function openTime(app, anchor) {
  const body = h('div', { class: 'time-pop' });
  const note = (text) => h('p', { class: 'opt-note' }, text);
  const eachMove = () => {
    const unit = { time: 'ms', depth: 'plies', nodes: 'nodes' };
    const { play } = app.settings;
    const val = h('input', { type: 'number', min: 1, value: play.value, style: { width: '110px' } });
    const kind = h('select', {}, ['time', 'depth', 'nodes'].map((k) => h('option', { value: k, selected: k === play.kind }, k[0].toUpperCase() + k.slice(1))));
    const unitEl = h('span', { class: 'faint' }, unit[play.kind]);
    const save = () => {
      unitEl.textContent = unit[kind.value];
      app.saveSettings({ play: { kind: kind.value, value: Math.max(1, Number(val.value) || 1) } });
      app.timeChanged();
    };
    kind.onchange = () => {
      val.value = { time: 2000, depth: 12, nodes: 1000000 }[kind.value];
      save();
    };
    val.onchange = save;
    return [h('div', { class: 'line' }, kind, val, unitEl), note('The engine may use this much for every move it plays. You have all the time you want.')];
  };
  const gameClock = () => {
    const { baseMs, incMs } = parseControl(app.settings.clock.control);
    return [
      clockFields(baseMs, incMs, USUAL_CLOCKS, (base, inc) => app.setClock({ control: formatControl(base, inc) })),
      note('Each side has this much for the whole game, and every move adds the increment. The clocks run while the engine plays a side, yours from the first move on; whoever runs out of time loses.'),
      h('button', { class: 'btn', title: 'Both sides get the full time again, from the position on the board', onclick: () => app.restartClocks() }, icon('restart'), 'Restart the clocks'),
    ];
  };
  const draw = () => fill(body,
    segmented([[false, 'Each move'], [true, 'Game clock']], app.settings.clock.on, (on) => {
      app.setClock({ on });
      draw();
    }),
    app.settings.clock.on ? gameClock() : eachMove());
  draw();
  popover(anchor, body, { align: 'center' });
}

/** What an engine runs with: its build, and for one of this repository's engines the network beside it, or none. */
function engineFacts(e) {
  if (e.source === 'builtin') return 'the standard’s small engine, built in';
  return [
    e.modified ? `built ${fileTime(e.modified)}` : 'program not found',
    e.ours ? (e.bundled ? `network ${e.bundled.description}` : 'no network beside it') : '',
    e.protocol === 'uci' ? 'UCI, through the bridge' : '',
  ].filter(Boolean).join(' · ');
}

export function openEngines(app) {
  const list = h('div', { class: 'engine-list' });
  const draw = () => fill(list, app.engines.map((e) => {
    const facts = h('div', { class: 'facts' }, engineFacts(e));
    const path = h('div', { class: 'det' }, e.command === '{node}' ? `node ${e.args.join(' ')}` : [e.command, ...e.args].join(' '));
    const test = h('button', {
      class: 'btn ghost',
      title: 'Start it and ask what it is',
      onclick: async () => {
        test.disabled = true;
        test.textContent = 'Testing…';
        try {
          const info = await api('/api/engines/hello', { id: e.id });
          facts.textContent = ['✓', info.name, info.version, info.net && `network ${info.net.split(' ').slice(1).join(' ')}`, `${info.rules.length} rulesets`].filter(Boolean).join(' ');
          facts.style.color = 'var(--good)';
        } catch (err) {
          facts.textContent = err.message;
          facts.style.color = 'var(--bad)';
        }
        test.disabled = false;
        test.textContent = 'Test';
      },
    }, 'Test');
    return h('div', { class: 'engine-item' },
      h('div', { class: 'grow' }, h('div', { class: 'nm' }, e.name, h('span', { class: 'src' }, e.source === 'found' ? 'found' : e.source === 'builtin' ? 'built in' : 'added')), facts, path),
      test,
      e.source === 'added' ? h('button', {
        class: 'icon-btn sm', title: 'Remove',
        onclick: async () => {
          app.engines = await api('/api/engines/remove', { id: e.id });
          app.enginesChanged();
          draw();
        },
      }, icon('trash')) : null);
  }));
  draw();
  const command = h('input', { placeholder: 'The program, such as C:\\engines\\my-engine.exe' });
  const name = h('input', { placeholder: 'Name' });
  const protocol = h('select', { title: 'The protocol the program speaks' },
    h('option', { value: 'jep' }, 'JEP'),
    h('option', { value: 'uci' }, 'UCI (Pikafish Jieqi)'));
  const args = h('input', { placeholder: 'Arguments' });
  const cwd = h('input', { placeholder: 'Working folder' });
  // A program chosen by browsing is named after its folder unless a name is typed.
  let suggested = '';
  const browse = h('button', {
    class: 'btn',
    onclick: async () => {
      try {
        const { path } = await api('/api/browse', { kind: 'program', start: command.value || null });
        if (path) {
          command.value = path;
          suggested = path.split(/[\\/]/).slice(-2, -1)[0] ?? '';
          name.placeholder = suggested || 'Name';
        }
      } catch (err) {
        toast(err.message, { error: true });
      }
    },
  }, icon('open'), 'Browse…');
  const add = h('button', {
    class: 'btn primary',
    onclick: async () => {
      add.disabled = true;
      try {
        const res = await api('/api/engines/add', { name: name.value || suggested, command: command.value, args: args.value, cwd: cwd.value, protocol: protocol.value });
        app.engines = res.engines;
        app.enginesChanged();
        name.value = command.value = args.value = cwd.value = '';
        protocol.value = 'jep';
        suggested = '';
        name.placeholder = 'Name';
        draw();
        toast('Engine added');
      } catch (err) {
        toast(err.message, { error: true });
      }
      add.disabled = false;
    },
  }, 'Add');
  const more = h('details', { class: 'more' }, h('summary', {}, 'Arguments and working folder'), h('div', { class: 'two' }, args, cwd));
  dialog({
    title: 'Engines',
    wide: true,
    body: h('div', {},
      h('p', { class: 'faint', style: { margin: '0 0 6px' } }, 'Every folder in engines/ with an engine in it is found by itself. A new build or network is picked up while the app runs. A UCI Jieqi engine (AB-JChess, jqe, Pikafish’s Jieqi branches) runs through the bridge.'),
      list,
      h('div', { class: 'add-form' },
        h('div', { class: 'section-title', style: { margin: '0 0 2px' } }, 'Add another program'),
        h('div', { class: 'pick' }, command, browse),
        h('div', { class: 'pick three' }, name, protocol, add),
        more)),
  });
}

export function openSave(app) {
  const tree = app.tree;
  const views = [...(tree.hasLayout ? ['arbiter'] : []), 'red', 'black', 'public'];
  let view = views.find((v) => !tree.recordProblems(v).length) ?? views[0];
  const tags = { ...(tree.meta.tags ?? {}) };
  const names = app.playerNames();
  tags.red ||= names.red;
  tags.black ||= names.black;
  const note = h('p', { class: 'faint', style: { margin: '8px 0 0', fontSize: '12.5px' } });
  const redIn = h('input', { value: tags.red ?? '' });
  const blackIn = h('input', { value: tags.black ?? '' });
  const describe = () => {
    const problems = tree.recordProblems(view);
    note.textContent = problems.length ? problems[0] : {
      arbiter: 'Everything, the layout included: the complete record.',
      red: 'What Red knew: Black’s captures of Red’s dark pieces are not identified.',
      black: 'What Black knew: Red’s captures of Black’s dark pieces are not identified.',
      public: 'What a spectator saw: no capture of a dark piece is identified.',
    }[view];
    note.style.color = problems.length ? 'var(--bad)' : '';
  };
  describe();
  dialog({
    title: 'Save the game',
    body: h('div', { class: 'rows' },
      row('Record for', null, segmented(views.map((v) => [v, VIEW_LABELS[v]]), view, (v) => {
        view = v;
        describe();
      })),
      note,
      row('Red', null, redIn),
      row('Black', null, blackIn)),
    actions: [
      { label: 'Cancel' },
      {
        label: 'Save',
        primary: true,
        onClick: () => {
          try {
            const record = tree.toRecord(view, { tags: { red: redIn.value || undefined, black: blackIn.value || undefined } });
            const stamp = new Date().toISOString().slice(0, 16).replace(/[-:T]/g, '');
            download(`jieqi-${stamp}${view === 'arbiter' ? '' : `-${view}`}.jgr`, formatRecord(record) + '\n');
            return true;
          } catch (err) {
            toast(err.message, { error: true });
            return false;
          }
        },
      },
    ],
  });
}

/** A collection holds several games: pick one. Resolves with the record or null. */
export function chooseGame(records) {
  return new Promise((resolve) => {
    let picked = null;
    const d = dialog({
      title: `${records.length} games`,
      body: h('div', { class: 'games-list' }, records.map((r, i) => h('button', {
        onclick: () => {
          picked = r;
          d.close();
        },
      }, h('span', { class: 'faint num', style: { width: '34px' } }, r.tags?.round ?? String(i + 1)),
      h('span', { style: { flex: 1 } }, `${r.tags?.red ?? '?'} – ${r.tags?.black ?? '?'}`),
      h('span', { class: 'faint' }, r.result ? r.result.outcome.replace('-win', ' wins').replace('draw', 'draw') : `${r.moves?.length ?? 0} moves`)))),
      onClose: () => resolve(picked),
    });
  });
}

export function openShortcuts() {
  const keys = [
    ['← →', 'Back and forward'], ['Home End', 'Start and end'], ['↑ ↓', 'Other variations'], ['Space', 'Analyze on or off'],
    ['M', 'Move now'], ['F', 'Flip the board'], ['E', 'Edit the position'], ['N', 'New game'], ['Delete', 'Delete the current move and what follows'],
    ['Ctrl O', 'Open a record or position'], ['Ctrl S', 'Save the game'], ['Ctrl C', 'Copy the position'], ['Ctrl V', 'Paste a record or position'],
  ];
  dialog({
    title: 'Keys',
    body: h('div', { class: 'shortcuts' }, keys.map(([k, what]) => [h('span', {}, k.split(' ').map((x) => h('span', { class: 'kbd', style: { marginRight: '4px' } }, x))), h('span', {}, what)])),
  });
}
