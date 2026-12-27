// Jieqi GUI: the page. A toolbar on top, the board on its stage, and a panel beside it, or under it
// on a phone. This holds the game on the board, and the parts of the app together.

import { Position } from 'jieqi-standard';
import { h, setTheme } from 'jieqi-shared/web/dom.js';
import { closePopover, toast, toastError } from 'jieqi-shared/web/popups.js';
import { Socket, api } from 'jieqi-shared/web/server.js';
import { Editor } from './editor.js';
import { Engines } from './engines.js';
import { Files } from './files.js';
import { deal, turnAt } from './jieqi.js';
import { bindKeys } from './keys.js';
import { Moves } from './moves.js';
import { Networks } from './networks.js';
import { Players } from './players.js';
import { EngineLink } from './session.js';
import { Settings } from './settings.js';
import { sound } from './sound.js';
import { Stage } from './stage.js';
import { Tabs } from './tabs.js';
import { Toolbar } from './toolbar.js';
import { GameTree } from './tree.js';
import { placeWindow } from './window.js';

/** How often the engines' files are looked at (Engines.watch). */
const WATCH_MS = 4000;

class App {
  constructor(settings) {
    this.settings = settings;
    this.socket = new Socket();
    this.link = new EngineLink(this.socket);
    /** The game (tree.js), or the position that is being set up instead (editor.js). */
    this.tree = this._freshTree();
    this.editor = null;
    /** Whose knowledge is in use: 'side', the side to move, or a view of spec 5, section 4. */
    this.view = 'side';
    /** Whether the board shows what its dark pieces are, if that is known. */
    this.peek = false;
    /** Whether another window has taken the engines over. */
    this.inactive = false;

    this.networks = new Networks(this);
    this.engines = new Engines(this);
    this.players = new Players(this);
    this.moves = new Moves(this);
    this.files = new Files(this);
    this.stage = new Stage(this);
    this.toolbar = new Toolbar(this);
    this.tabs = new Tabs(this);
  }

  async start() {
    this._applyLook();
    document.getElementById('app').append(this.toolbar.el, h('main', { class: 'main' }, this.stage.el, this.tabs.el));
    this.socket.on('message', (message) => {
      if (message.op === 'inactive') this._letGo();
      else if (message.op === 'open-arena-game') this._openArenaGame(message);
    });
    try {
      await Promise.all([this.engines.load(), this.networks.refresh()]);
    } catch (err) {
      toastError(err);
    }
    this.engines.open(this.settings.slots);
    this.render();
    bindKeys(this);
    setInterval(() => this.engines.watch(), WATCH_MS);
    // The server is back after a restart: the engines start again.
    this.socket.on('open', () => this.engines.startAll());
    // The address may ask for a game of the arena.
    const { match, game } = Object.fromEntries(new URLSearchParams(location.search));
    if (match && game) {
      history.replaceState(null, '', location.pathname);
      this._openArenaGame({ match, game });
    }
  }

  // ---------------------------------------------------------------- Drawing

  /** Draws it all. With `slide`, the move that led to the position on the board slides. */
  render({ slide = false } = {}) {
    this.players.syncClock();
    this.stage.render({ slide });
    this.toolbar.render();
    this.tabs.render();
  }

  /** Another position is on the board: what was open for the last one closes. */
  arrive(options) {
    this.moves.dropQuestion();
    closePopover();
    this.stage.preview = null;
    this.render(options);
  }

  changeSettings(changes) {
    this.settings.save(changes);
    this._applyLook();
    this.render();
  }

  _applyLook() {
    setTheme(this.settings.theme);
    sound.enabled = this.settings.sound;
  }

  // ---------------------------------------------------------------- Whose knowledge

  /** The view the engines use at `node`, and the Position tab. */
  viewFor(node) {
    return this.view === 'side' ? turnAt(node) : this.view;
  }

  /**
   * The view shown beside the board, of the hidden pieces and the captures. Without a known layout
   * everything was chosen here, so all of it is shown. With one, if you play one side against an
   * engine it is what that side knows, and otherwise the view in use.
   */
  displayView(node) {
    if (!this.tree.hasLayout) return 'full';
    const { red, black } = this.players.byEngine;
    if (red !== black) return red ? 'black' : 'red';
    return this.viewFor(node);
  }

  setView(view) {
    this.view = view;
    this.engines.forget();
    this.render();
    this.engines.analyze();
  }

  setPeek(on) {
    this.peek = on;
    this.stage.render();
  }

  // ---------------------------------------------------------------- The game

  /** A game from the start, dealt at once if its reveals are to come at random. */
  _freshTree() {
    const start = Position.start();
    return new GameTree(this.settings.reveals === 'random' ? deal(start) : start);
  }

  newGame() {
    this.setTree(this._freshTree());
  }

  /** Puts another game on the board, with the same players. */
  setTree(tree) {
    this._pause();
    this.tree = tree;
    this.editor = null;
    this.peek = false;
    if (this.view === 'arbiter' && !tree.hasLayout) this.view = 'side';
    this.engines.forget();
    this.arrive();
    this.engines.run();
  }

  /** Shows the game of a record. Nobody but you moves on in it. */
  loadRecord(record) {
    const tree = GameTree.fromRecord(record);
    this.players.releaseAll();
    this.setTree(tree);
  }

  /** Shows a game of an arena match: one the address asks for, or the arena. */
  async _openArenaGame({ match, game }) {
    try {
      this.loadRecord(await api(`/api/arena-game?${new URLSearchParams({ match, game })}`));
      this.tabs.show('moves');
      toast(`Game ${game} of the arena match`);
      window.focus();
    } catch (err) {
      toastError(err);
    }
  }

  /** Ends what goes on by itself: an engine's turn, going through the game with one, and playing it through. */
  _pause() {
    this.players.cancel();
    this.engines.stopReview();
    this.moves.stopPlayThrough();
  }

  // ---------------------------------------------------------------- The editor

  toggleEdit() {
    if (this.editor) this.endEdit();
    else {
      this._pause();
      this.editor = new Editor(this, this.tree);
      this.arrive();
      this.engines.analyze(); // which stops for now
    }
  }

  /** Back to the game as it was. */
  endEdit() {
    this.editor = null;
    this.arrive();
    this.engines.run();
  }

  /** A new game, from the position that was set up. */
  finishEdit() {
    let tree;
    try {
      tree = this.editor.newTree();
    } catch (err) {
      toastError(err);
      return;
    }
    this.players.releaseAll();
    this.setTree(tree);
  }

  // ---------------------------------------------------------------- Another window

  /** Another window has taken over: this one lets go of its engines, and says so. */
  _letGo() {
    this.inactive = true;
    this._pause();
    this.engines.closeAll();
    this.socket.close();
    this.arrive();
    document.body.append(h('div', { class: ['scrim', 'inactive'] }, h('div', { class: 'inactive-box' },
      h('b', {}, 'Jieqi is open in another window'),
      h('p', {}, 'Engines run in one window at a time, so that two windows never share the processor.'),
      h('button', { class: 'btn primary', onclick: () => location.reload() }, 'Use this window'))));
  }
}

const settings = new Settings();
try {
  settings.load(await api('/api/settings'));
} catch {
  // As they are without any; start() says that the server does not answer.
}
placeWindow(settings.window, (place) => settings.save({ window: place }));
addEventListener('pagehide', () => settings.flush());
new App(settings).start();
