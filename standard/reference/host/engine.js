// A JEP client (spec 7): an engine in a process of its own, and one analysis by it.

import { spawn } from 'node:child_process';
import { createInterface } from 'node:readline';
import { fileURLToPath } from 'node:url';

/** The command that starts the baseline engine. */
export const BASELINE = `node "${fileURLToPath(new URL('../engine/baseline.js', import.meta.url))}"`;

export class EngineProcess {
  /**
   * Start `command`. What it writes to stderr goes to this program's own. `transcript`, if given,
   * is an array that collects every message as a line.
   */
  constructor(command, { label = 'engine', transcript = null } = {}) {
    this.label = label;
    this.transcript = transcript;
    this.queue = [];
    this.waiters = new Set();
    this.exited = false;
    this.child = spawn(command, { shell: true, stdio: ['pipe', 'pipe', 'inherit'] });
    createInterface({ input: this.child.stdout }).on('line', (line) => this._receive(line));
    // An engine that has just exited cannot take a message any more: `exit` reports it.
    this.child.stdin.on('error', () => {});
    this.child.on('exit', () => {
      this.exited = true;
      for (const waiter of this.waiters) waiter.reject(new Error(`${label} exited`));
    });
  }

  send(message) {
    const text = JSON.stringify(message);
    this.transcript?.push(`>> ${this.label} ${text}`);
    if (!this.exited) this.child.stdin.write(`${text}\n`);
  }

  _receive(line) {
    if (!line.trim()) return;
    this.transcript?.push(`<< ${this.label} ${line}`);
    let message;
    try {
      message = JSON.parse(line);
    } catch {
      message = { type: 'invalid', raw: line };
    }
    const waiter = [...this.waiters].find((w) => w.match(message));
    if (waiter) waiter.resolve(message);
    else this.queue.push(message);
  }

  /** Resolve with the next message that satisfies `match`; reject after `timeoutMs`, or if the engine exits. */
  expect(match, timeoutMs = 10000) {
    const i = this.queue.findIndex(match);
    if (i >= 0) return Promise.resolve(this.queue.splice(i, 1)[0]);
    if (this.exited) return Promise.reject(new Error(`${this.label} exited`));
    return new Promise((resolve, reject) => {
      let timer;
      const settle = (how) => (value) => {
        clearTimeout(timer);
        this.waiters.delete(waiter);
        how(value);
      };
      const waiter = { match, resolve: settle(resolve), reject: settle(reject) };
      this.waiters.add(waiter);
      if (Number.isFinite(timeoutMs)) {
        timer = setTimeout(() => waiter.reject(new Error(`${this.label} did not answer in ${timeoutMs} ms`)), timeoutMs);
      }
    });
  }

  /** Greet the engine as `host`, and resolve with its own hello. */
  async hello(host) {
    this.send({ type: 'hello', protocol: 'jep', host: { name: host } });
    const hello = await this.expect((m) => m.type === 'hello');
    if (hello.protocol !== 'jep') throw new Error(`${this.label} speaks ${hello.protocol}, not jep`);
    return hello;
  }

  /** Send `go` with an ID, and resolve with the engine's answer to it: a move or a resignation. */
  go(message, timeoutMs) {
    this.send({ type: 'go', ...message });
    return this.expect((m) => (m.type === 'move' || m.type === 'resign') && m.id === message.id, timeoutMs);
  }

  /** The messages of a type that have arrived since the last call and nobody has waited for. */
  drain(type) {
    const taken = this.queue.filter((m) => m.type === type);
    this.queue = this.queue.filter((m) => m.type !== type);
    return taken;
  }

  /** Ask the engine to quit; kill it if it has not two seconds later. */
  async quit() {
    if (this.exited) return;
    this.send({ type: 'quit' });
    await new Promise((resolve) => {
      const timer = setTimeout(() => this.child.kill(), 2000);
      this.child.once('exit', () => {
        clearTimeout(timer);
        resolve();
      });
    });
  }
}

/**
 * One analysis on a fresh process: of the position after `moves` from `start`, seen from `view`,
 * to `depth`, with the best `candidates` moves in full. Resolves with { hello, move, info }: the
 * engine's hello, its answer and its last report.
 */
export async function analyze(command, { view, start, moves = [], depth, candidates }) {
  const engine = new EngineProcess(command);
  try {
    const hello = await engine.hello('jieqi-standard analysis');
    engine.send({ type: 'position', view, start, moves });
    const move = await engine.go({ id: 'a', limits: { depth }, candidates }, Infinity);
    return { hello, move, info: engine.drain('info').pop() };
  } finally {
    await engine.quit();
  }
}
