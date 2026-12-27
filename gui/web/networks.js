// The networks of this repository's engines: which one each is given, whether it runs that one, and
// the menu to choose another.

import { h } from 'jieqi-shared/web/dom.js';
import { icon } from 'jieqi-shared/web/icons.js';
import { menu, toastError } from 'jieqi-shared/web/popups.js';
import { api } from 'jieqi-shared/web/server.js';
import { fileName } from './words.js';

/** How a choice of network (settings.js) reads: "with the engine", "newest of taida", or the file's name. */
export function choiceLabel(choice) {
  if (choice?.kind === 'newest') return `newest of ${choice.run}`;
  if (choice?.kind === 'file') return fileName(choice.path);
  return 'with the engine';
}

/** Why the engine could not load the network at `path`, from what it wrote on stderr; '' if it did not say. */
function loadError(stderr, path) {
  const line = stderr.split('\n').find((l) => l.includes('JIEQI_NET'));
  if (!line) return '';
  const why = line.split(`${path}: `).pop();
  const [, version, reads] = /version (\d+) with sizes .*?reads version (\d+)/.exec(why) ?? [];
  if (!version) return why.trim();
  return version === reads ? 'its layer sizes do not fit this engine' : `it is format ${version}, this engine reads format ${reads}`;
}

/**
 * The network an engine runs, as it says itself (its hello's x_net: "91958c17 taida gen 172"), and
 * `problem`, if it is not the one it was given, with `why`, if it said that too.
 */
export function networkOf({ hello, files, stderr }) {
  const [id, ...words] = String(hello.engine?.x_net ?? '').trim().split(' ');
  const running = { id, description: words.join(' ') };
  const given = files.network;
  if (!given) return { ...running, problem: running.description === 'zero' ? 'No network: it plays untrained' : null, why: '' };
  if (given.missing) return { ...running, problem: `${fileName(given.path)} is not there`, why: '' };
  if (given.id !== id) return { ...running, problem: `${fileName(given.path)} did not load`, why: loadError(stderr, given.path) };
  return { ...running, problem: null, why: '' };
}

export class Networks {
  constructor(app) {
    this.app = app;
    /** The training runs that have networks, the last trained first: [{ run, engine, newest }]. */
    this.runs = [];
  }

  async refresh() {
    this.runs = await api('/api/networks');
  }

  /** The runs that train the engine of `entry` (a line of the engine list). */
  _runsOf(entry) {
    return this.runs.filter((r) => r.engine === entry.ours.engine);
  }

  /**
   * The network an engine is started with: the one chosen for it, else the one beside it, which
   * training replaces with each new generation, else the newest of the last run that trained it.
   * Null for the engines of others.
   */
  choiceFor(entry) {
    if (!entry.ours) return null;
    const chosen = this.app.settings.networks[entry.id];
    if (chosen) return chosen;
    const [last] = this._runsOf(entry);
    return !entry.bundled && last ? { kind: 'newest', run: last.run } : { kind: 'bundled' };
  }

  /** Gives an engine another network: it starts again with it. */
  choose(id, choice) {
    const { settings, engines } = this.app;
    settings.save({ networks: { ...settings.networks, [id]: choice } });
    for (const slot of engines.slots) if (slot.engineId === id) slot.restart(`network ${choiceLabel(choice)}`);
  }

  /**
   * The menu of networks for the engine of `slot`: the one with it, the newest of each run (which
   * is followed as training goes on), or a file. A run whose newest is the one with the engine is
   * not listed a second time.
   */
  async openMenu(slot, anchor) {
    const { entry } = slot;
    try {
      await this.refresh();
    } catch {
      // the last list, then
    }
    const choice = this.choiceFor(entry);
    const item = (label, sub, checked, to) => ({
      label, sub, checked, icon: checked ? icon('check') : h('span', { class: 'menu-gap' }), onClick: () => this.choose(entry.id, to),
    });
    const follows = (r) => choice.kind === 'newest' && choice.run === r.run;
    const isBundled = (r) => r.newest.id === entry.bundled?.id;
    const runs = this._runsOf(entry);

    const items = [{ head: `Network for ${entry.name}` }];
    if (entry.bundled) {
      const on = choice.kind === 'bundled' || runs.some((r) => isBundled(r) && follows(r));
      items.push(item(entry.bundled.description, 'with the engine', on, on ? choice : { kind: 'bundled' }));
    }
    for (const r of runs) {
      if (isBundled(r)) continue;
      items.push(item(r.newest.description || `gen ${r.newest.gen}`, `newest of ${r.run}`, follows(r), { kind: 'newest', run: r.run }));
    }
    if (choice.kind === 'file') {
      const file = fileName(choice.path);
      items.push(item(slot.session?.files?.network?.description || file, file, true, choice));
    }
    items.push('sep', { label: 'Choose a file…', icon: icon('open'), onClick: () => this._browse(slot) });
    menu(anchor, items, { className: 'net-menu' });
  }

  async _browse(slot) {
    const now = slot.session?.files?.network?.path;
    try {
      let path;
      try {
        ({ path } = await api('/api/browse', { kind: 'network', start: now }));
      } catch (err) {
        // Not on this computer (a phone), or not on Windows: the path, typed.
        path = window.prompt(`${err.message}.\nThe network file:`, now ?? '');
      }
      if (!path) return;
      await api('/api/network-info', { path });
      this.choose(slot.engineId, { kind: 'file', path });
    } catch (err) {
      toastError(err);
    }
  }
}
