// The list of engines: those found, each with what it runs and a test, and a form to add another.

import { h, fill } from 'jieqi-shared/web/dom.js';
import { icon } from 'jieqi-shared/web/icons.js';
import { heading, iconButton, select } from 'jieqi-shared/web/controls.js';
import { dialog, toast, toastError } from 'jieqi-shared/web/popups.js';
import { api } from 'jieqi-shared/web/server.js';
import { counted } from 'jieqi-shared/web/text.js';
import { fileTime } from './words.js';

const SOURCES = { found: 'found', builtin: 'built in', added: 'added' };
const PROTOCOLS = [['jep', 'JEP'], ['uci', 'UCI (Pikafish Jieqi)']];
const ABOUT = 'Every folder in engines/ with an engine in it is found by itself. A new build or network is picked up while '
  + 'the app runs. A UCI Jieqi engine (AB-JChess, jqe, Pikafish’s Jieqi branches) runs through the bridge.';

export function openEngines(app) {
  const list = h('div', { class: 'engine-list' });
  const show = (engines) => {
    app.engines.setList(engines);
    fill(list, engines.map((entry) => engineItem(entry, show)));
  };
  show(app.engines.list);
  dialog({
    title: 'Engines',
    wide: true,
    body: [
      h('p', { class: 'note' }, ABOUT),
      list,
      addForm(show),
    ],
  });
}

/** What an engine runs with: its build, and for one of this repository's engines the network beside it, or none. */
function facts({ source, modified, ours, bundled, protocol }) {
  if (source === 'builtin') return 'the standard’s small engine, built in';
  return [
    modified ? `built ${fileTime(modified)}` : 'program not found',
    ours && (bundled ? `network ${bundled.description}` : 'no network beside it'),
    protocol === 'uci' && 'UCI, through the bridge',
  ].filter(Boolean).join(' · ');
}

/** An engine of the list. `show` gets the new list if it is removed. */
function engineItem(entry, show) {
  const said = h('div', { class: 'facts' }, facts(entry));
  const test = h('button', { class: 'btn ghost', title: 'Start it and ask what it is', onclick: () => tryOut() }, 'Test');
  const tryOut = async () => {
    test.disabled = true;
    test.textContent = 'Testing…';
    try {
      const { name, version, net, rules } = await api('/api/engines/hello', { id: entry.id });
      const network = net.split(' ').slice(1).join(' '); // after its id
      const who = [name, version].filter(Boolean).join(' ');
      said.textContent = [`✓ ${who}`, network && `network ${network}`, counted(rules.length, 'ruleset')].filter(Boolean).join(' · ');
      said.className = 'facts good';
    } catch (err) {
      said.textContent = err.message;
      said.className = 'facts bad';
    }
    test.disabled = false;
    test.textContent = 'Test';
  };
  const remove = () => api('/api/engines/remove', { id: entry.id }).then(show, toastError);
  return h('div', { class: 'engine-item' },
    h('div', {},
      h('div', { class: 'nm' }, entry.name, h('span', { class: 'src' }, SOURCES[entry.source])),
      said,
      h('div', { class: 'det' }, [entry.command, ...entry.args].join(' '))),
    test,
    entry.source === 'added' && iconButton(icon('trash'), 'Remove', remove, 'sm'));
}

/** The form that adds a program. `show` gets the new list. */
function addForm(show) {
  const command = h('input', { placeholder: 'The program, such as C:\\engines\\my-engine.exe' });
  const args = h('input', { placeholder: 'Arguments' });
  const cwd = h('input', { placeholder: 'Working folder' });
  const name = h('input');
  const protocol = select(PROTOCOLS, 'jep', () => {}, { title: 'The protocol the program speaks' });
  // A program chosen by browsing is named after its folder unless a name is typed.
  let folder;
  const suggest = (text) => {
    folder = text;
    name.placeholder = folder || 'Name';
  };
  suggest('');

  const browse = async () => {
    try {
      const { path } = await api('/api/browse', { kind: 'program', start: command.value });
      if (!path) return;
      command.value = path;
      suggest(path.split(/[\\/]/).at(-2) ?? '');
    } catch (err) {
      toastError(err);
    }
  };
  const add = async () => {
    button.disabled = true;
    try {
      show(await api('/api/engines/add', {
        name: name.value || folder, command: command.value, args: args.value, cwd: cwd.value, protocol: protocol.value,
      }));
      for (const field of [name, command, args, cwd]) field.value = '';
      protocol.value = 'jep';
      suggest('');
      toast('Engine added');
    } catch (err) {
      toastError(err);
    }
    button.disabled = false;
  };
  const button = h('button', { class: 'btn primary', onclick: add }, 'Add');
  return h('div', { class: 'add-form' },
    heading('Add another program'),
    h('div', { class: 'pick' }, command, h('button', { class: 'btn', onclick: browse }, icon('open'), 'Browse…')),
    h('div', { class: 'pick three' }, name, protocol, button),
    h('details', { class: 'more' }, h('summary', {}, 'Arguments and working folder'), h('div', { class: 'two' }, args, cwd)));
}
