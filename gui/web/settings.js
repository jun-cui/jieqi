// The settings: kept on the server (gui/settings.json), and as in DEFAULTS until they are changed.

import { api } from 'jieqi-shared/web/server.js';
import { parseControl } from './clock.js';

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
  // The engine panels (slot.js); null before the first one has been set up.
  slots: null,
  // The engine's time: so much for each move, or, with the clock on, a game clock for both sides (clock.js).
  play: { kind: 'time', value: 1000 },
  clock: { on: false, control: '600+5' },
  reveals: 'choose',
  batchMs: 1000,
  // By engine: the options set by hand, and the network, { kind: 'bundled' }, { kind: 'newest', run } or { kind: 'file', path }.
  engineOptions: {},
  networks: {},
  // The window's size and place (window.js).
  window: null,
};

/** How long a change waits for others before it is sent. */
const SEND_MS = 300;

export class Settings {
  #unsent = {};
  #timer = 0;

  constructor() {
    Object.assign(this, structuredClone(DEFAULTS));
  }

  /** Takes the settings as they were saved. */
  load(saved) {
    const { play, clock } = this;
    Object.assign(this, saved, { play: { ...play, ...saved.play }, clock: { ...clock, ...saved.clock } });
    if (!parseControl(this.clock.control)) this.clock.control = clock.control;
  }

  /** Changes settings, and has the server keep them. */
  save(changes) {
    Object.assign(this, changes);
    Object.assign(this.#unsent, changes);
    clearTimeout(this.#timer);
    this.#timer = setTimeout(() => this.#send(), SEND_MS);
  }

  #send() {
    const changes = this.#unsent;
    this.#unsent = {};
    api('/api/settings', changes).catch(() => {}); // shown as they are, though not kept
  }

  /** The page closes: sends what has not been sent, in a way that outlives it. */
  flush() {
    clearTimeout(this.#timer);
    if (!Object.keys(this.#unsent).length) return;
    navigator.sendBeacon('/api/settings', new Blob([JSON.stringify(this.#unsent)], { type: 'application/json' }));
    this.#unsent = {};
  }
}
