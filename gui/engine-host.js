// The engines of the page. A page has engines started, talks to them and has them ended, over its
// WebSocket (web/session.js is the other end):
//
//   { op: 'spawn', handle, id, network }   starts engine `id`; the page picks the handle
//   { op: 'send', handle, msg }            passes on a JEP message
//   { op: 'kill', handle }                 ends it
//
// and hears of each { op: 'engine', handle, kind, … }: 'started' with its files, 'message' with a
// `msg`, 'stderr' with `text`, and 'exit' with `code` and `error`.
//
// One page is in charge at a time, the newest. The others lose their engines and are told
// { op: 'inactive' }, so that two windows never fight over the processor.

import { filesOf } from '../shared/server/engine-files.js';
import { EngineProcess } from '../shared/server/engine-process.js';

/** How long an engine has to end by itself. */
const GRACE_MS = 500;

export class EngineHost {
  /** @param {EngineRegistry} registry  the engines there are */
  constructor(registry) {
    this.registry = registry;
    /** The WebSocket of the page in charge, or null; and its engines, by handle. */
    this.page = null;
    this.engines = new Map();
  }

  /** A page has connected: it takes over. */
  connect(ws) {
    this.page?.send({ op: 'inactive' });
    this._endAll();
    this.page = ws;
    ws.on('message', (message) => this._handle(ws, message));
    ws.on('close', () => {
      if (this.page !== ws) return;
      this.page = null;
      this._endAll();
    });
  }

  _handle(ws, { op, handle, id, network, msg }) {
    if (op === 'spawn') this._spawn(ws, handle, id, network);
    else if (this.page !== ws) return; // its engines are gone
    else if (op === 'send') this.engines.get(handle)?.send(msg);
    else if (op === 'kill') this._end(handle);
  }

  _spawn(ws, handle, id, network) {
    const tell = (event) => ws.send({ op: 'engine', handle, ...event });
    if (this.page !== ws) {
      tell({ kind: 'exit', code: null, error: 'Jieqi is open in another window' });
      return;
    }
    let spec;
    try {
      spec = this.registry.spec(id, { network });
    } catch (err) {
      tell({ kind: 'exit', code: null, error: err.message });
      return;
    }
    const engine = new EngineProcess(spec, { label: id, queued: false });
    this.engines.set(handle, engine);
    engine.on('message', (msg) => tell({ kind: 'message', msg }));
    engine.on('invalid', (line) => tell({ kind: 'stderr', text: `not a JEP message: ${line.slice(0, 200)}\n` }));
    engine.on('stderr', (text) => tell({ kind: 'stderr', text }));
    engine.on('exit', ({ code, error }) => {
      if (this.engines.get(handle) === engine) this.engines.delete(handle);
      tell({ kind: 'exit', code, error });
    });
    // What it was started from, to check against what it says it loaded, and to tell when a new
    // build or network is there.
    tell({ kind: 'started', files: filesOf(spec.program, spec.network) });
  }

  _end(handle) {
    this.engines.get(handle)?.quit(GRACE_MS);
    this.engines.delete(handle);
  }

  _endAll() {
    for (const handle of this.engines.keys()) this._end(handle);
  }
}
