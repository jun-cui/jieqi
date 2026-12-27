// The settings of an engine panel, over the page: its network, how it analyzes, the time it plays
// with, and the options of the engine itself.

import { h } from 'jieqi-shared/web/dom.js';
import { icon } from 'jieqi-shared/web/icons.js';
import { check, checkbox, heading, numberField, optionControl, row, segmented } from 'jieqi-shared/web/controls.js';
import { popover } from 'jieqi-shared/web/popups.js';
import { timeLabel } from './clock.js';
import { openTime } from './dialogs.js';
import { choiceLabel } from './networks.js';
import { fileName, fileTime } from './words.js';

export function openSlotOptions(slot, anchor) {
  const { app, entry } = slot;
  // A new way to search counts at once: the analysis starts again.
  const again = () => app.engines.analyze({ again: true });
  const change = (changes) => {
    Object.assign(slot, changes);
    app.engines.save();
    again();
  };
  popover(anchor, h('div', { class: 'slot-options' }, h('div', { class: 'rows' },
    entry?.ours && networkRows(slot),
    heading('Analysis'),
    row('Lines', 'Best moves shown, each with its line',
      segmented([1, 2, 3, 4, 5].map((n) => [n, n]), slot.lines, (lines) => change({ lines }))),
    row('Reveal breakdown', 'The best move by what its dark piece turns out to be (slower)',
      checkbox(slot.breakdown, (breakdown) => change({ breakdown }))),
    heading('Playing'),
    row('Time', 'So much for each move, or a game clock',
      h('button', { class: 'btn', onclick: (e) => openTime(app, e.currentTarget) }, icon('clock'), timeLabel(app.settings))),
    slot.ready ? engineRows(slot, again) : entry && h('p', { class: 'note' }, 'The engine is not running.'))), { align: 'end' });
}

function networkRows(slot) {
  const { app, entry, network, session } = slot;
  const { id, description, problem, why } = network ?? {};
  const given = session?.files?.network;
  const checked = `Checked: the engine reports ${description} (${id}), the network in ${given ? fileName(given.path) : 'its folder'}.`;
  const wrong = [why, id && `It runs ${description} instead.`].filter(Boolean).join('. ');
  return [
    heading('Network'),
    h('button', { class: ['btn', 'net-pick', problem && 'bad'], onclick: (e) => app.networks.openMenu(slot, e.currentTarget) },
      h('span', { class: 'dot' }), h('span', { class: 'grow' }, problem ?? description ?? '…'),
      h('span', { class: 'faint' }, choiceLabel(app.networks.choiceFor(entry))), icon('next')),
    network && h('p', { class: ['note', problem && 'bad'] }, problem ? wrong : checked),
  ];
}

/** The engine's own options, and which engine it is. */
function engineRows(slot, again) {
  const { app, entry, session } = slot;
  const { engine } = session.hello;
  const { program } = session.files;
  const set = (option, value) => {
    session.setOption(option.name, value);
    app.engines.rememberOption(slot.engineId, option.name, value === option.default ? undefined : value);
    again();
  };
  const optionRow = (option) => {
    const control = option.kind === 'action'
      ? h('button', { class: 'btn', onclick: () => session.setOption(option.name, true) }, 'Run')
      : optionControl(option, slot.valueOf(option), (value) => set(option, value));
    const el = row(option.label ?? option.name, null, control);
    el.title = option.name;
    return el;
  };
  // This repository's engines get their network as they start, not as an option.
  const options = session.options.filter(({ name }) => !(entry.ours && name === 'net'));
  const built = program.modified && `built ${fileTime(program.modified)}`;
  return [
    options.length > 0 && heading('Engine'),
    options.map((option) => (option.name === 'threads' ? threadsRow(slot, option, again) : optionRow(option))),
    h('p', { class: 'opt-foot' }, [engine?.name, engine?.version, built].filter(Boolean).join(' · '),
      h('br'), h('span', { class: 'path' }, program.path)),
  ];
}

/** Threads: shared out among the engine panels, or set by hand. */
function threadsRow(slot, option, again) {
  const { app, session } = slot;
  const remember = (threads) => app.engines.rememberOption(slot.engineId, 'threads', threads);
  const { min = 1, max } = option;
  const field = numberField(slot.valueOf(option), { min, max, width: 76, disabled: !slot.manualThreads }, (threads) => {
    session.setOption('threads', threads);
    remember(threads);
    again();
  });
  const auto = check('Auto', !slot.manualThreads, (on) => {
    remember(on ? undefined : slot.valueOf(option));
    field.disabled = on;
    slot.applyThreads();
    field.value = slot.valueOf(option);
    again();
  });
  return row(option.label ?? 'Threads', 'Auto: the cores, shared between the engine panels', auto, field);
}
