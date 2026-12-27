// The UCI engine behind the bridge: how to run it, its process, and what it says about itself.

import { spawn } from 'node:child_process';
import { existsSync, readFileSync } from 'node:fs';
import { basename, dirname, isAbsolute, resolve } from 'node:path';
import { createInterface } from 'node:readline';
import { setTimeout as delay } from 'node:timers/promises';
import { parseRuleset } from 'jieqi-standard';
import { isPikafishFamily } from './dialect.js';
import { parseOption, setOptionCommand } from './options.js';

const RULES = ['jieqi', 'jieqi+open-capture'];
/** How long an engine may take to say what it is, and to get ready (it may have a network to load). */
const HELLO_MS = 30000;
const READY_MS = 60000;

/** How to run an engine, from the command line and the engine.json it names. */
export function readConfig(argv) {
  const config = {
    program: null, args: [], cwd: null, name: null, options: {}, padReveals: null, evScale: 430, rules: RULES, log: null,
  };
  for (let i = 0; i < argv.length; i++) {
    const flag = argv[i];
    const value = () => {
      if (i + 1 >= argv.length) throw new Error(`${flag} needs a value`);
      return argv[++i];
    };
    if (flag === '--config') readManifest(config, resolve(value()));
    else if (flag === '--program') config.program = resolve(value());
    else if (flag === '--cwd') config.cwd = resolve(value());
    else if (flag === '--name') config.name = value();
    else if (flag === '--log') config.log = resolve(value());
    else if (flag === '--pad-reveals') config.padReveals = true;
    else if (flag === '--no-pad-reveals') config.padReveals = false;
    else if (flag === '--ev-scale') config.evScale = positive(value(), flag);
    else if (flag === '--set') {
      const [, name, to] = /^([^=]+)=(.*)$/s.exec(value()) ?? [];
      if (!name) throw new Error(`--set takes Name=Value, not "${argv[i]}"`);
      config.options[name] = to;
    } else if (flag === '--') {
      config.args.push(...argv.slice(i + 1));
      break;
    } else throw new Error(`unknown argument "${flag}"`);
  }
  if (!config.program) throw new Error('no engine to run: give --config engine.json or --program');
  config.cwd ??= dirname(config.program);
  return config;
}

/**
 * Takes over what engine.json, beside the engine, says: { "protocol": "uci", "program", "args",
 * "name", "options", "pad_reveals", "ev_scale", "rules" }. A path in it is relative to its folder.
 */
function readManifest(config, file) {
  const said = JSON.parse(readFileSync(file, 'utf8'));
  const folder = dirname(file);
  if (said.protocol !== 'uci') throw new Error(`${file}: "protocol" must be "uci"`);
  if (typeof said.program !== 'string' || !said.program) throw new Error(`${file}: "program" names the engine`);
  config.program = resolve(folder, said.program);
  config.cwd = folder;
  if (Array.isArray(said.args)) config.args = said.args.map(String);
  if (typeof said.name === 'string' && said.name) config.name = said.name;
  if (typeof said.pad_reveals === 'boolean') config.padReveals = said.pad_reveals;
  if (said.ev_scale !== undefined) config.evScale = positive(said.ev_scale, `${file}: "ev_scale"`);
  if (Array.isArray(said.rules)) config.rules = said.rules.map((id) => parseRuleset(id).id);
  for (const [name, value] of Object.entries(said.options ?? {})) {
    const isFile = typeof value === 'string' && value && !isAbsolute(value) && existsSync(resolve(folder, value));
    config.options[name] = isFile ? resolve(folder, value) : value;
  }
}

function positive(value, what) {
  const n = Number(value);
  if (!(n > 0)) throw new Error(`${what} must be a positive number`);
  return n;
}

export class UciEngine {
  /**
   * Starts the engine's process. `onLine` gets every line it writes but for the answers waited for
   * here, `onExit` a message that says why it is gone, unless it was told to quit, and `log` every
   * line in both directions.
   */
  constructor(config, { onLine, onExit, log = null }) {
    this.config = config;
    this.onLine = onLine;
    this.log = log;
    /** What it is called in errors. */
    this.label = basename(config.program);
    this.name = '';
    this.author = '';
    /** Its options in the order it listed them (parseOption). */
    this.options = [];
    /** Whether a lone reveal has to be padded for it (toToken); settled once it has said its name. */
    this.padReveals = config.padReveals;
    this.exited = false;
    this.quitting = false;
    /** The one answer waited for: { word, resolve, reject }. */
    this.waiting = null;
    const couldNotStart = (err) => `${this.label} could not start: ${err.message}`;
    try {
      this.child = spawn(config.program, config.args, { cwd: config.cwd, stdio: ['pipe', 'pipe', 'inherit'], windowsHide: true });
    } catch (err) {
      throw new Error(couldNotStart(err));
    }
    this.gone = new Promise((resolve) => {
      const exit = (why) => {
        if (this.exited) return;
        this.exited = true;
        this.waiting?.reject(new Error(why));
        if (!this.quitting) onExit(why);
        resolve();
      };
      this.child.on('error', (err) => exit(couldNotStart(err)));
      this.child.on('exit', (code, signal) => exit(`${this.label} exited (${code ?? signal})`));
    });
    this.child.stdin.on('error', () => {}); // its exit says more
    createInterface({ input: this.child.stdout }).on('line', (line) => this._receive(line.trim()));
  }

  send(line) {
    this.log?.(`>>uci ${line}`);
    if (!this.exited && this.child.stdin.writable) this.child.stdin.write(`${line}\n`);
  }

  _receive(line) {
    if (!line) return;
    this.log?.(`<<uci ${line}`);
    if (line.split(/\s/, 1)[0] === this.waiting?.word) this.waiting.resolve();
    else this.onLine(line);
  }

  /** Sends `command` and waits until the engine has answered it with `word`. */
  async _ask(command, word, timeoutMs) {
    if (this.exited) throw new Error(`${this.label} is not running`);
    let timer;
    const answered = new Promise((resolve, reject) => {
      timer = setTimeout(() => reject(new Error(`${this.label} did not answer ${command} within ${timeoutMs / 1000} s`)), timeoutMs);
      this.waiting = { word, resolve, reject };
    });
    this.send(command);
    try {
      await answered;
    } finally {
      clearTimeout(timer);
      this.waiting = null;
    }
  }

  /** Waits until the engine has done everything it was told. */
  ready(timeoutMs = READY_MS) {
    return this._ask('isready', 'readyok', timeoutMs);
  }

  /**
   * Learns what the engine is and sets the options of its configuration. Resolves once it is ready,
   * with what is wrong with those options.
   */
  async start() {
    const { onLine } = this;
    this.onLine = (line) => {
      const [, what, text] = /^(id name|id author|option)\s+(.*)$/.exec(line) ?? [];
      if (what === 'id name') this.name = text;
      else if (what === 'id author') this.author = text;
      else if (what === 'option') this.options.push(parseOption(line));
      else onLine(line);
    };
    await this._ask('uci', 'uciok', HELLO_MS);
    this.onLine = onLine;
    this.padReveals ??= isPikafishFamily(this.name);
    const problems = [];
    for (const [name, value] of Object.entries(this.config.options)) {
      const option = this.options.find((o) => o.name.toLowerCase() === name.toLowerCase());
      try {
        if (!option) throw new Error(`${this.label} has no option "${name}"`);
        this.send(setOptionCommand(option, value));
        option.default = String(value);
      } catch (err) {
        problems.push(err.message);
      }
    }
    await this.ready();
    return problems;
  }

  /** Asks the engine to quit, and kills it if it has not within `graceMs`. */
  async quit(graceMs = 1500) {
    this.quitting = true;
    this.send('quit');
    await Promise.race([this.gone, delay(graceMs, null, { ref: false })]);
    if (!this.exited) this.child.kill();
  }
}
