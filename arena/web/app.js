// Jieqi Arena: the page. A match with its games, the form for a new one, and the matches before it.

import { arrange, fill, h, setTheme } from 'jieqi-shared/web/dom.js';
import { segmented } from 'jieqi-shared/web/controls.js';
import { toastError } from 'jieqi-shared/web/popups.js';
import { Socket, api } from 'jieqi-shared/web/server.js';
import { History } from './history.js';
import { MatchInfo } from './match-info.js';
import { MatchPage } from './match-page.js';
import { Setup } from './setup.js';

const VIEWS = [['match', 'Match'], ['new', 'New match'], ['history', 'History']];
/** What the page's head says of a match that has games in progress; and while the server is not there. */
const STATUS = { running: 'A match is running', pausing: 'The match is pausing', stopping: 'The match is stopping' };
const OFFLINE = 'No connection to the server';

class App {
  constructor() {
    /** The match the server is playing, or played last, or null; and the one on the Match page. */
    this.current = null;
    this.match = null;
    /** Every match, the newest first, as in stats.js (`historyEntry`). */
    this.matches = [];
    this.online = true;
    this.view = 'new';
    this.views = { match: new MatchPage(this), new: new Setup(this), history: new History(this) };
    this.nav = h('div');
    this.statusText = h('span');
    this.status = h('div', { class: 'status' }, h('span', { class: 'dot' }), this.statusText);
    this.page = h('main', { class: 'page' });
  }

  async start() {
    const brand = h('div', { class: 'brand' }, h('img', { src: '/shared/icon.svg', alt: '' }), 'Jieqi Arena');
    document.getElementById('app').append(h('header', { class: 'top' }, brand, this.nav, this.status), this.page);
    try {
      const { match, matches, last, theme } = await api('/api/state');
      setTheme(theme);
      this.matches = matches;
      this.views.new.config = last;
      this._setCurrent(match);
    } catch (err) {
      toastError(err);
    }
    this.show(this.match ? 'match' : 'new');
    const socket = new Socket();
    socket.on('message', (message) => this._take(message));
    socket.on('open', () => this._setOnline(true));
    socket.on('close', () => this._setOnline(false));
  }

  // ---------------------------------------------------------------- What is shown

  show(view) {
    this.view = view;
    fill(this.nav, segmented(VIEWS, view, (chosen) => {
      if (chosen === 'match') this.match = this.current ?? this.match;
      this.show(chosen);
    }));
    arrange(this.page, this.views[view].el);
    this.views[view].open?.();
    this.render();
  }

  render() {
    const status = this.online ? STATUS[this.current?.state] : OFFLINE;
    this.status.classList.toggle('hidden', !status);
    this.status.classList.toggle('offline', !this.online);
    this.statusText.textContent = status ?? '';
    this.views[this.view].render();
  }

  /** Shows match `id` with its games. */
  async open(id) {
    try {
      this.match = this.current?.id === id ? this.current : new MatchInfo(await api(`/api/match?${new URLSearchParams({ id })}`));
      this.show('match');
    } catch (err) {
      toastError(err);
    }
  }

  /** Has match `id` go on, and shows it. */
  goOn(id) {
    return api('/api/continue', { id }).then(() => this.open(id), toastError);
  }

  // ---------------------------------------------------------------- What the server says

  _setOnline(online) {
    this.online = online;
    this.render();
  }

  _take(message) {
    const { current } = this;
    if (message.type === 'match') this._setCurrent(message.match);
    else if (message.type === 'matches') this._setMatches(message.matches);
    else if (message.id !== current?.id) return;
    else if (message.type === 'live') {
      current.setLive(message.live);
      if (this.view === 'match' && this.match === current) this.views.match.renderGames();
      return;
    } else {
      current.setStatus(message.status);
      if (message.type === 'result') current.addResult(message.result);
    }
    this.render();
  }

  /** The server has another match, or the same after a restart or a lost connection. */
  _setCurrent(match) {
    if (this.current?.id !== match?.id) this.current?.drop();
    this.current = match && new MatchInfo(match);
    if (!match) return;
    // Whoever is looking at another match goes on doing so.
    if (this.view !== 'match' || !this.match || this.match.id === match.id) this.match = this.current;
    if (this.view === 'new' && match.busy) this.show('match');
  }

  _setMatches(matches) {
    this.matches = matches;
    if (this.match !== this.current && !matches.some(({ id }) => id === this.match.id)) this.match = null; // deleted
  }
}

new App().start();
