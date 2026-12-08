// A JEP engine running as a child process (spec 7, section 2): one JSON
// object per line on stdin and stdout, anything else on stderr.

import { spawn } from 'node:child_process';
import { createInterface } from 'node:readline';
import { EventEmitter } from 'node:events';

const STDERR_KEEP = 16 * 1024;

export class EngineProcess extends EventEmitter {
  /**
   * @param {{command: string, args?: string[], cwd?: string, env?: object}} spec
   * @param {{label?: string, transcript?: string[] | null}} options
   */
  constructor(spec, { label = 'engine', transcript = null } = {}) {
    super();
    this.label = label;
    this.transcript = transcript;
    this.queue = [];
    this.waiters = [];
    /** Whether messages nobody waits for are kept for `expect` and `drain`; off for a listener of 'message' alone. */
    this.keepQueue = true;
    this.exited = false;
    this.exitCode = null;
    this.stderr = '';
    try {
      this.child = spawn(spec.command, spec.args ?? [], {
        cwd: spec.cwd || undefined,
        env: spec.env ?? process.env,
        stdio: ['pipe', 'pipe', 'pipe'],
        windowsHide: true,
        shell: false,
      });
    } catch (err) {
      this.child = null;
      queueMicrotask(() => this._exit(null, err));
      return;
    }
    this.child.on('error', (err) => this._exit(null, err));
    this.child.on('exit', (code, signal) => this._exit(code ?? signal));
    this.child.stdin.on('error', () => {});
    createInterface({ input: this.child.stdout }).on('line', (line) => this._receive(line));
    this.child.stderr.on('data', (d) => {
      const text = d.toString();
      this.stderr = (this.stderr + text).slice(-STDERR_KEEP);
      this.emit('stderr', text);
    });
  }

  _exit(code, err) {
    if (this.exited) return;
    this.exited = true;
    this.exitCode = code;
    this.spawnError = err ? err.message : null;
    const why = err ? `could not start (${err.message})` : `exited (${code})`;
    for (const w of this.waiters.splice(0)) w.reject(new Error(`${this.label} ${why}`));
    this.emit('exit', { code, error: this.spawnError, stderr: this.stderr });
  }

  _log(direction, text) {
    if (this.transcript) this.transcript.push(`${direction} ${this.label} ${text}`);
  }

  send(msg) {
    const text = typeof msg === 'string' ? msg : JSON.stringify(msg);
    this._log('>>', text);
    if (!this.exited && this.child?.stdin.writable) this.child.stdin.write(text + '\n');
  }

  _receive(line) {
    if (!line.trim()) return;
    this._log('<<', line);
    let msg;
    try {
      msg = JSON.parse(line);
      if (typeof msg !== 'object' || msg === null || Array.isArray(msg) || typeof msg.type !== 'string') throw new Error('not JEP');
    } catch {
      this.emit('invalid', line);
      return;
    }
    this.emit('message', msg);
    const w = this.waiters.findIndex((x) => x.match(msg));
    if (w >= 0) this.waiters.splice(w, 1)[0].resolve(msg);
    else if (this.keepQueue) {
      this.queue.push(msg);
      if (this.queue.length > 5000) this.queue.splice(0, this.queue.length - 5000);
    }
  }

  /** Resolve with the next message that satisfies `match`, or reject after `timeoutMs`. */
  expect(match, timeoutMs = 10000) {
    const i = this.queue.findIndex(match);
    if (i >= 0) return Promise.resolve(this.queue.splice(i, 1)[0]);
    if (this.exited) return Promise.reject(new Error(`${this.label} is not running`));
    return new Promise((resolve, reject) => {
      const waiter = { match, resolve: null, reject: null };
      const timer = Number.isFinite(timeoutMs)
        ? setTimeout(() => {
          const k = this.waiters.indexOf(waiter);
          if (k >= 0) this.waiters.splice(k, 1);
          const err = new Error(`${this.label} did not answer within ${timeoutMs} ms`);
          err.timeout = true;
          reject(err);
        }, timeoutMs)
        : null;
      waiter.resolve = (m) => {
        clearTimeout(timer);
        resolve(m);
      };
      waiter.reject = (e) => {
        clearTimeout(timer);
        reject(e);
      };
      this.waiters.push(waiter);
    });
  }

  /** Remove and return the queued messages that satisfy `match`. */
  drain(match) {
    const test = typeof match === 'string' ? (m) => m.type === match : match;
    const out = this.queue.filter(test);
    this.queue = this.queue.filter((m) => !test(m));
    return out;
  }

  /** Ask the engine to quit; kill it if it is still running after `graceMs`. */
  async quit(graceMs = 1500) {
    if (this.exited || !this.child) return;
    this.send({ type: 'quit' });
    try {
      this.child.stdin.end();
    } catch {
      // closed already
    }
    await new Promise((resolve) => {
      const t = setTimeout(() => {
        this.kill();
        resolve();
      }, graceMs);
      this.once('exit', () => {
        clearTimeout(t);
        resolve();
      });
    });
  }

  kill() {
    if (this.exited || !this.child) return;
    try {
      this.child.kill();
    } catch {
      // gone
    }
  }
}

/** Split a command line into words, honoring double and single quotes. */
export function splitArgs(text) {
  if (Array.isArray(text)) return text.map(String);
  const out = [];
  let cur = '';
  let quote = null;
  let any = false;
  for (const ch of String(text ?? '')) {
    if (quote) {
      if (ch === quote) quote = null;
      else cur += ch;
    } else if (ch === '"' || ch === "'") {
      quote = ch;
      any = true;
    } else if (/\s/.test(ch)) {
      if (cur || any) out.push(cur);
      cur = '';
      any = false;
    } else cur += ch;
  }
  if (cur || any) out.push(cur);
  return out;
}
