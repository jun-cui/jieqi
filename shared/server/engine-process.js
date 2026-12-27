// A JEP engine running as a child process (spec 7, section 2): one JSON
// object per line on stdin and stdout, anything else on stderr.

import { spawn } from 'node:child_process';
import { createInterface } from 'node:readline';
import { EventEmitter } from 'node:events';
import { lastWords } from '../web/text.js';

const STDERR_KEEP = 16 * 1024;
const QUEUE_KEEP = 5000;

/**
 * Emits 'message' for each message of the engine, 'invalid' for a line that is none, 'stderr' for
 * what it writes there, and 'exit' with { code, error } once it has ended or could not be started.
 */
export class EngineProcess extends EventEmitter {
  /**
   * @param {{command: string, args?: string[], cwd?: string, env?: object}} spec
   * @param {object} [o]
   * @param {string} [o.label]        what it is called in errors
   * @param {boolean} [o.queued]      whether messages nobody waits for are kept, for `expect` and
   *                                  `drain`; not needed for listening to 'message' alone
   * @param {string[]} [o.transcript] gets every message to and from the engine
   */
  constructor(spec, { label = 'engine', queued = true, transcript = null } = {}) {
    super();
    this.label = label;
    this.queue = queued ? [] : null;
    this.transcript = transcript;
    this.waiters = [];
    this.exited = false;
    this.stderr = '';
    this.child = null;
    try {
      this.child = spawn(spec.command, spec.args ?? [], {
        cwd: spec.cwd || undefined,
        env: spec.env ?? process.env,
        windowsHide: true,
      });
    } catch (err) {
      queueMicrotask(() => this._exit(null, err));
      return;
    }
    this.child.on('error', (err) => this._exit(null, err));
    this.child.on('exit', (code, signal) => this._exit(code ?? signal));
    this.child.stdin.on('error', () => {}); // its exit says more
    createInterface({ input: this.child.stdout }).on('line', (line) => this._receive(line));
    this.child.stderr.on('data', (d) => {
      const text = d.toString();
      this.stderr = (this.stderr + text).slice(-STDERR_KEEP);
      this.emit('stderr', text);
    });
  }

  _exit(code, err = null) {
    if (this.exited) return;
    this.exited = true;
    const error = this._error(err ? `could not start (${err.message})` : `exited (${code})`);
    for (const w of this.waiters.splice(0)) w.reject(error);
    this.emit('exit', { code, error: err?.message ?? null });
  }

  /** The error that the engine did `what`, with the last of what it wrote to stderr. */
  _error(what) {
    const said = lastWords(this.stderr);
    return new Error(`${this.label} ${what}${said && `: ${said}`}`);
  }

  /** Send a message; a string goes out as it is. */
  send(msg) {
    const text = typeof msg === 'string' ? msg : JSON.stringify(msg);
    this.transcript?.push(`>> ${this.label} ${text}`);
    if (!this.exited && this.child?.stdin.writable) this.child.stdin.write(`${text}\n`);
  }

  _receive(line) {
    if (!line.trim()) return;
    this.transcript?.push(`<< ${this.label} ${line}`);
    let msg = null;
    try {
      msg = JSON.parse(line);
    } catch {
      // not a message
    }
    if (typeof msg?.type !== 'string') {
      this.emit('invalid', line);
      return;
    }
    this.emit('message', msg);
    const waiter = this.waiters.find((w) => w.match(msg));
    if (waiter) waiter.resolve(msg);
    else if (this.queue) {
      this.queue.push(msg);
      if (this.queue.length > QUEUE_KEEP) this.queue.shift();
    }
  }

  /** Resolve with the next message that satisfies `match`, or reject after `timeoutMs`. */
  expect(match, timeoutMs = 10000) {
    const i = this.queue.findIndex(match);
    if (i >= 0) return Promise.resolve(this.queue.splice(i, 1)[0]);
    if (this.exited) return Promise.reject(this._error('is not running'));
    return new Promise((resolve, reject) => {
      const settle = (how) => (value) => {
        clearTimeout(timer);
        this.waiters = this.waiters.filter((w) => w !== waiter);
        how(value);
      };
      const waiter = { match, resolve: settle(resolve), reject: settle(reject) };
      const timer = setTimeout(() => {
        waiter.reject(Object.assign(this._error(`did not answer within ${timeoutMs} ms`), { timeout: true }));
      }, timeoutMs);
      this.waiters.push(waiter);
    });
  }

  /** Says hello for `host` ({ name }), and gives the engine's own hello. */
  async hello(host, timeoutMs = 10000) {
    this.send({ type: 'hello', protocol: 'jep', host });
    const hello = await this.expect((m) => m.type === 'hello', timeoutMs);
    if (hello.protocol !== 'jep') throw this._error(`speaks "${hello.protocol}", not jep`);
    return hello;
  }

  /** Remove and return the queued messages that satisfy `match`. */
  drain(match) {
    const out = this.queue.filter((m) => match(m));
    this.queue = this.queue.filter((m) => !match(m));
    return out;
  }

  /** Ask the engine to quit; kill it if it is still running after `graceMs`. */
  async quit(graceMs = 1500) {
    if (this.exited || !this.child) return;
    this.send({ type: 'quit' });
    this.child.stdin.end();
    await new Promise((resolve) => {
      const timer = setTimeout(() => {
        this.kill();
        resolve();
      }, graceMs);
      this.once('exit', () => {
        clearTimeout(timer);
        resolve();
      });
    });
  }

  kill() {
    if (!this.exited) this.child?.kill();
  }
}

/** Split a command line into words, honoring double and single quotes. */
export function splitArgs(text) {
  const words = [];
  let word = null;
  let quote = null;
  for (const ch of String(text ?? '')) {
    if (ch === quote) quote = null;
    else if (quote) word += ch;
    else if (ch === '"' || ch === "'") {
      quote = ch;
      word ??= '';
    } else if (!/\s/.test(ch)) word = (word ?? '') + ch;
    else if (word !== null) {
      words.push(word);
      word = null;
    }
  }
  if (word !== null) words.push(word);
  return words;
}
