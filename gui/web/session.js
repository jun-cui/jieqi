// The host side of JEP for the GUI (spec 7). The engines' processes run on the server, which passes
// on what is said. A session keeps up the dialogue with one: hello, options, newgame, position, go
// and stop. While it searches an engine takes only stop, ping and quit, so a new search stops the
// one that runs and waits for its move.

import { lastWords } from 'jieqi-shared/web/text.js';

const HOST = { name: 'Jieqi GUI' };
/** How long an engine may take to say hello. */
const HELLO_MS = 15000;
const STDERR_KEEP = 4000;
/** The errors after which there is no answer to a `go` (spec 7, section 10). */
const NO_SEARCH = new Set(['bad-position', 'unsupported-view', 'unsupported-rules', 'internal']);

/** What a search or a start ends with that was called off here. */
export class CalledOff extends Error {}

/** The page's engines: has the server start and end their processes, and tells each session what its process says. */
export class EngineLink {
  constructor(socket) {
    this.socket = socket;
    this.sessions = new Map();
    this.count = 0;
    socket.on('message', ({ op, handle, ...event }) => {
      if (op === 'engine') this.sessions.get(handle)?.hear(event);
    });
    // The server ends a page's engines when its connection drops.
    socket.on('close', () => {
      for (const session of [...this.sessions.values()]) session.hear({ kind: 'exit', error: 'the connection to the server was lost' });
    });
  }

  /** Starts the engine `id` for `session`, with the network chosen for it, and gives it its handle. */
  open(session, { id, network }) {
    const handle = ++this.count;
    this.sessions.set(handle, session);
    this.socket.send({ op: 'spawn', handle, id, network });
    return handle;
  }

  send(handle, msg) {
    this.socket.send({ op: 'send', handle, msg });
  }

  kill(handle) {
    this.socket.send({ op: 'kill', handle });
  }

  /** The process is of no interest any more. */
  forget(handle) {
    this.sessions.delete(handle);
  }
}

/** An engine's exit code in words: ended from outside, crashed (a Windows status), or the code. */
function exitText(code) {
  if (code === 4294967295 || code === -1 || typeof code === 'string') return 'its process was ended';
  return code > 255 ? `it crashed (0x${code.toString(16).toUpperCase()})` : `exit code ${code}`;
}

export class EngineSession {
  /**
   * @param {EngineLink} link
   * @param {{id, name, network, options}} engine  the engine, the network it is given, and the options set for it
   * @param {object} listener   what happens is told to its onSearch(request) as a search starts,
   *                            onInfo(info, request), onDone() after a search, onError({ code, message }),
   *                            and onExit(text) if the engine stops by itself
   */
  constructor(link, engine, listener) {
    this.link = link;
    this.engine = engine;
    this.listener = listener;
    this.state = 'starting';   // then idle, searching, stopping, and at last dead
    this.hello = null;
    /** What it was started from, as the server's filesOf says: { program, network }. */
    this.files = null;
    this.stderr = '';
    /** The options set since it started, and those of them the engine has not been sent. */
    this.values = {};
    this.unsent = {};
    this.starting = null;      // the promise of start(), while it is open
    this.timer = 0;            // for its hello
    this.current = null;       // the search that runs
    this.pending = null;       // the one after it
    this.game = null;          // the game the engine knows, and its rules
    this.searches = 0;
  }

  /** The options the engine has. */
  get options() {
    return Array.isArray(this.hello?.options) ? this.hello.options : [];
  }

  get searching() {
    return !!this.current;
  }

  /** Starts the engine. Resolves once it is ready. */
  start() {
    return new Promise((resolve, reject) => {
      this.starting = { resolve, reject };
      this.timer = setTimeout(() => {
        const said = lastWords(this.stderr);
        this._end(new Error(`${this.engine.name} did not say hello within ${HELLO_MS / 1000} s${said && `: ${said}`}`), { kill: true });
      }, HELLO_MS);
      this.handle = this.link.open(this, this.engine);
    });
  }

  /** Ends the engine. What waits for it is called off. */
  close() {
    this._end(new CalledOff('closed'), { kill: true });
  }

  _end(error, { kill = false } = {}) {
    if (this.state === 'dead') return;
    this.state = 'dead';
    clearTimeout(this.timer);
    if (kill) this.link.kill(this.handle);
    this.link.forget(this.handle);
    const { starting, current, pending } = this;
    this.starting = this.current = this.pending = null;
    for (const waiting of [starting, current, pending]) waiting?.reject(error);
  }

  _send(msg) {
    this.link.send(this.handle, msg);
  }

  // ---------------------------------------------------------------- What the engine says

  hear({ kind, files, msg, text, code, error }) {
    if (kind === 'started') {
      this.files = files;
      this._send({ type: 'hello', protocol: 'jep', host: HOST });
    } else if (kind === 'stderr') this.stderr = (this.stderr + text).slice(-STDERR_KEEP);
    else if (kind === 'exit') this._exited(code, error);
    else this._message(msg);
  }

  _exited(code, error) {
    const why = error ?? (lastWords(this.stderr) || exitText(code));
    const wasReady = !this.starting;
    const stopped = new Error(`${this.engine.name} stopped: ${why}`);
    this._end(stopped);
    if (wasReady) this.listener.onExit(stopped.message);
  }

  _message(msg) {
    const { current } = this;
    const ours = current && msg.id === current.id;
    if (msg.type === 'hello' && this.starting) this._ready(msg);
    else if (msg.type === 'info' && ours) this.listener.onInfo(msg, current);
    else if ((msg.type === 'move' || msg.type === 'resign') && ours) this._done(() => current.resolve(msg));
    else if (msg.type === 'error') {
      this.listener.onError(msg);
      if (current && NO_SEARCH.has(msg.code)) this._done(() => current.reject(new Error(`${msg.code}: ${msg.message}`)));
    }
  }

  _ready(hello) {
    clearTimeout(this.timer);
    this.hello = hello;
    this.state = 'idle';
    for (const { name } of this.options) {
      if (name in this.engine.options) this.setOption(name, this.engine.options[name]);
    }
    this.starting.resolve();
    this.starting = null;
    this._next();
  }

  _done(settle) {
    this.current = null;
    this.state = 'idle';
    settle();
    this.listener.onDone();
    this._next();
  }

  // ---------------------------------------------------------------- What it is told

  /** Sets an option: at once, or as soon as the search that runs is over. */
  setOption(name, value) {
    this.values[name] = value;
    this.unsent[name] = value;
    if (this.state === 'idle') this._sendOptions();
  }

  _sendOptions() {
    for (const [name, value] of Object.entries(this.unsent)) this._send({ type: 'option', name, value });
    this.unsent = {};
  }

  /**
   * Searches a position. `request` has the `position` message, the `rules`, the `game` it belongs
   * to (any object that stands for it), and for `go` its `limits`, `candidates`, `infinite`, and
   * `clock`, a function that gives the clocks as the search starts. Whatever else it has is for the
   * listener. A search that runs is stopped, and one that waits is called off. Resolves with the
   * engine's `move` or `resign`.
   */
  search(request) {
    return new Promise((resolve, reject) => {
      if (this.state === 'dead') throw new Error(`${this.engine.name} is not running`);
      this.pending?.reject(new CalledOff('superseded'));
      this.pending = { ...request, resolve, reject };
      this._stopSearch();
      this._next();
    });
  }

  /** Stops: the search that runs answers with its move, and nothing new starts. */
  stop() {
    this.pending?.reject(new CalledOff('stopped'));
    this.pending = null;
    this._stopSearch();
  }

  /** Asks for the move now: of the search that runs, or of the next one as soon as it has started. */
  moveNow() {
    if (this.pending) this.pending.hurry = true;
    else this._stopSearch();
  }

  _stopSearch() {
    if (this.state !== 'searching') return;
    this.state = 'stopping';
    this._send({ type: 'stop' });
  }

  _next() {
    if (this.state !== 'idle' || !this.pending) return;
    const request = this.pending;
    const { game, rules, position, limits, candidates, infinite, clock, hurry } = request;
    this.pending = null;
    this._sendOptions();
    // newgame clears what the engine remembers, so it is sent for another game only, and not each
    // time the engine goes from analyzing to playing.
    if (game !== this.game) {
      this.game = game;
      this._send({ type: 'newgame', rules });
    }
    this._send(position);
    this.current = request;
    this.current.id = `a${++this.searches}`;
    this.state = 'searching';
    this._send({
      type: 'go',
      id: this.current.id,
      ...(infinite && { infinite }),
      ...(limits && { limits }),
      // Read only now, so that waiting for the search before this one costs the engine no time.
      ...(clock && { clock: clock() }),
      ...(candidates && { candidates }),
    });
    if (hurry) this._stopSearch();
    this.listener.onSearch(request);
  }
}
