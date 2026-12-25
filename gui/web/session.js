// The host side of JEP for the GUI (spec 7). The engine process runs on the
// server; this class holds the dialogue: hello, options, newgame, position,
// go and stop. Only stop, ping and quit may be sent during a search, so a new
// request stops the running search and waits for its move before it is sent.

const HOST = { name: 'Jieqi GUI' };

let refs = 0;
const byHandle = new Map();
const byRef = new Map();
let routed = null;

function route(socket) {
  if (routed === socket) return;
  routed = socket;
  socket.on('message', (m) => {
    if (m.op === 'engine') byHandle.get(m.handle)?._event(m);
    else if (m.op === 'spawned' || m.op === 'spawn-error') {
      const w = byRef.get(m.ref);
      byRef.delete(m.ref);
      if (m.op === 'spawned') w?.resolve(m);
      else w?.reject(new Error(m.error));
    }
  });
  // The server ends a page's engines when its connection drops.
  socket.on('close', () => {
    for (const s of [...byHandle.values()]) s._event({ kind: 'exit', code: null, error: 'the connection to the server was lost' });
  });
}

export class EngineSession extends EventTarget {
  constructor(socket, entry) {
    super();
    this.socket = socket;
    this.entry = entry;
    this.handle = null;
    this.hello = null;
    this.state = 'starting'; // starting | idle | searching | stopping | dead
    this.searchId = null;
    this.current = null;
    this.pending = null;
    this.rules = null;
    this.counter = 0;
    this.waiters = [];
    this.stderr = '';
    this.optionValues = {};
    route(socket);
  }

  get name() {
    return this.entry.name;
  }

  get options() {
    return Array.isArray(this.hello?.options) ? this.hello.options : [];
  }

  get features() {
    return this.hello?.features ?? [];
  }

  get busy() {
    return this.state === 'searching' || this.state === 'stopping';
  }

  /** The files the engine was started from: { program: { path, modified }, network } (see the server). */
  async start() {
    const ref = `r${++refs}`;
    const spawned = await new Promise((resolve, reject) => {
      byRef.set(ref, { resolve, reject });
      this.socket.send({ op: 'spawn', ref, id: this.entry.id, network: this.entry.network ?? null });
    });
    this.handle = spawned.handle;
    this.files = spawned.files ?? null;
    byHandle.set(this.handle, this);
    this.send({ type: 'hello', protocol: 'jep', host: HOST });
    try {
      this.hello = await this.expect((m) => m.type === 'hello', 15000);
    } catch (err) {
      this.quit();
      throw new Error(`${this.name} did not say hello: ${err.message}${this.stderr ? ` (${this.stderr.trim().slice(-200)})` : ''}`);
    }
    for (const [name, value] of Object.entries(this.entry.presets ?? {})) {
      if (this.options.some((o) => o.name === name)) this.setOption(name, value);
    }
    this.state = 'idle';
    this._dispatch('ready', {});
    this._next();
    return this.hello;
  }

  send(msg) {
    if (!this.handle || this.state === 'dead') return;
    this.socket.send({ op: 'send', handle: this.handle, msg });
  }

  _dispatch(type, detail) {
    this.dispatchEvent(new CustomEvent(type, { detail }));
  }

  expect(match, timeoutMs = 10000) {
    return new Promise((resolve, reject) => {
      const w = { match, resolve, reject };
      w.timer = setTimeout(() => {
        const k = this.waiters.indexOf(w);
        if (k >= 0) this.waiters.splice(k, 1);
        reject(new Error(`no answer within ${timeoutMs / 1000} s`));
      }, timeoutMs);
      this.waiters.push(w);
    });
  }

  _event(ev) {
    if (ev.kind === 'message') {
      const msg = ev.msg;
      const i = this.waiters.findIndex((w) => w.match(msg));
      if (i >= 0) {
        const [w] = this.waiters.splice(i, 1);
        clearTimeout(w.timer);
        w.resolve(msg);
      }
      this._message(msg);
    } else if (ev.kind === 'stderr') {
      this.stderr = (this.stderr + ev.text).slice(-4000);
    } else if (ev.kind === 'exit') {
      if (this.state === 'dead') return;
      this.state = 'dead';
      byHandle.delete(this.handle);
      for (const w of this.waiters.splice(0)) {
        clearTimeout(w.timer);
        w.reject(new Error('the engine exited'));
      }
      this.current?.reject?.(new Error('the engine exited'));
      this.pending?.reject?.(new Error('the engine exited'));
      this.current = null;
      this.pending = null;
      this._dispatch('exit', { code: ev.code, error: ev.error, stderr: this.stderr });
    }
  }

  _message(msg) {
    if (msg.type === 'info') {
      if (msg.id === this.searchId && this.current) this._dispatch('info', { info: msg, request: this.current });
    } else if (msg.type === 'move' || msg.type === 'resign') {
      if (msg.id !== this.searchId) return;
      const req = this.current;
      this.searchId = null;
      this.current = null;
      this.state = 'idle';
      this._dispatch('bestmove', { msg, request: req });
      req?.resolve?.(msg);
      this._next();
    } else if (msg.type === 'error') {
      this._dispatch('engine-error', { code: msg.code, message: msg.message });
      if (this.busy && ['bad-position', 'unsupported-view', 'unsupported-rules', 'internal'].includes(msg.code)) {
        const req = this.current;
        this.searchId = null;
        this.current = null;
        this.state = 'idle';
        req?.reject?.(new Error(`${msg.code}: ${msg.message}`));
        this._next();
      }
    }
  }

  setOption(name, value) {
    this.optionValues[name] = value;
    if (this.busy || this.state === 'starting') {
      this.pendingOptions = { ...(this.pendingOptions ?? {}), [name]: value };
      return;
    }
    this.send({ type: 'option', name, value });
  }

  /**
   * Search a position: { rules, position: {type:'position', view, start, moves}, candidates, infinite, limits,
   * clock }, where `clock` is a function giving the clocks (spec 7, section 9). A running search is stopped
   * first. Resolves with the engine's move message.
   */
  analyze(req) {
    if (this.state === 'dead') return Promise.reject(new Error('the engine is not running'));
    this.pending?.reject?.(new Error('superseded'));
    const p = new Promise((resolve, reject) => {
      this.pending = { ...req, resolve, reject };
    });
    p.catch(() => {});
    if (this.state === 'idle') this._next();
    else if (this.state === 'searching') {
      this.state = 'stopping';
      this.send({ type: 'stop' });
    }
    return p;
  }

  /** Stop: the running search answers with its move; nothing new starts. */
  stop() {
    if (this.pending) {
      this.pending.reject?.(new Error('stopped'));
      this.pending = null;
    }
    if (this.state === 'searching') {
      this.state = 'stopping';
      this.send({ type: 'stop' });
    }
  }

  /** Ask for the move now: the running search stops, or the next one stops as soon as it starts. */
  moveNow() {
    if (this.state === 'searching') {
      this.state = 'stopping';
      this.send({ type: 'stop' });
    } else if (this.pending) this.pending.hurry = true;
  }

  _next() {
    if (this.state !== 'idle' || !this.pending) return;
    if (this.pendingOptions) {
      for (const [name, value] of Object.entries(this.pendingOptions)) this.send({ type: 'option', name, value });
      this.pendingOptions = null;
    }
    const req = this.pending;
    this.pending = null;
    // newgame clears the engine's hash table, so it is sent only when the game itself changes,
    // not each time the engine switches between analyzing and playing.
    if (req.rules !== this.rules || req.tree !== this.tree) {
      this.send({ type: 'newgame', rules: req.rules });
      this.rules = req.rules;
      this.tree = req.tree;
    }
    this.send(req.position);
    const id = `a${++this.counter}`;
    const go = { type: 'go', id };
    if (req.infinite) go.infinite = true;
    if (req.limits) go.limits = req.limits;
    // Read only now, so that waiting for the search before this one costs the engine no time.
    if (req.clock) go.clock = req.clock();
    if (req.candidates) go.candidates = req.candidates;
    this.searchId = id;
    this.current = { ...req, id, startedAt: performance.now() };
    this.state = 'searching';
    this.send(go);
    // Move now was pressed before this search could start: it answers at once.
    if (req.hurry) {
      this.state = 'stopping';
      this.send({ type: 'stop' });
    }
    this._dispatch('search', { request: this.current });
  }

  quit() {
    if (this.handle) {
      this.socket.send({ op: 'kill', handle: this.handle });
      byHandle.delete(this.handle);
    }
    if (this.state !== 'dead') {
      this.state = 'dead';
      this.current?.reject?.(new Error('closed'));
      this.pending?.reject?.(new Error('closed'));
    }
  }
}
