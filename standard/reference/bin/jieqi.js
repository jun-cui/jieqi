#!/usr/bin/env node
// jieqi: the command-line tool of the jieqi-standard reference implementation.

import { readFileSync, readdirSync, writeFileSync, mkdirSync, statSync } from 'node:fs';
import { createServer } from 'node:http';
import { resolve, dirname, join, extname, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import {
  Position, Game, START_JPS, RED, BLACK, DARK, VIEWS, legalMoves, moveFrom, moveTo, decisionCode, displayMove,
  chineseName, revealOdds, unknownCaptured, treeCount, treeCountByMove, seededLayout, sealShuffle, layoutNumbers,
  recordStart, validateRecord, redactRecord, verifyOpenedShuffle, formatRecord, pieceLetter, pointOf, sideName,
} from '../src/index.js';
import { analyze, BASELINE } from '../host/engine.js';
import { runMatch } from '../host/match.js';

const HELP = `jieqi <command> [arguments]

  board   [JPS] [--zh]                     draw a position
  moves   [JPS] [--zh]                     list legal moves as move codes and in traditional notation
  odds    [JPS]                            pools and reveal odds for both sides
  count   [JPS] [--depth N] [--seed S | --layout L] [--divide]
                                           tree counts (chance mode, or layout mode with a layout)
  shuffle [JPS] [--seed S] [--salt HEX]    draw and seal a layout
  validate FILE.jgr|FOLDER...              check records completely
  redact  FILE.jgr [--view V] [--out FILE] what a narrower view may see of a record
  verify  FILE.jgr --layout L --salt HEX   check a record against an opened shuffle
  replay  FILE.jgr [--zh]                  print a game in traditional notation
  match   [--red CMD] [--black CMD] [--seed S] [--depth N] [--red-depth N] [--black-depth N]
          [--move-time MS] [--tc 60+1] [--event TEXT] [--out FOLDER] [--name NAME] [--log FILE] [--quiet]
          [--salt HEX]  (seeded demonstrations only: makes the commitment reproducible)
                                           play two JEP engines, the host acting as arbiter
  analyze [JPS] [--moves "m1 m2"] [--view V] [--engine CMD] [--depth N] [--candidates K] [--zh]
                                           an engine's best moves, with what each reveal is worth
  serve   [--port 8080]                    serve the record viewer

A JPS has spaces: quote it. Without a JPS the starting position is used. A view V is red, black,
public or arbiter.`;

/** Every option of every command, with what its value is. */
const OPTIONS = {
  zh: Boolean, divide: Boolean, quiet: Boolean,
  depth: Number, 'red-depth': Number, 'black-depth': Number, 'move-time': Number, candidates: Number, port: Number,
  seed: String, salt: String, layout: String, view: String, moves: String, engine: String, red: String, black: String,
  tc: String, event: String, name: String, out: String, log: String,
};

/** The folder of the standard, which `serve` serves. */
const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..');

const color = process.stdout.isTTY && !process.env.NO_COLOR;
const paint = (text, side) => (color ? `\x1b[${side === RED ? '31' : '36'}m${text}\x1b[0m` : text);

/** Text diagram with Red at the bottom. */
function diagram(pos, zh) {
  const lines = [zh ? '   ａ ｂ ｃ ｄ ｅ ｆ ｇ ｈ ｉ' : '   a b c d e f g h i'];
  for (let r = 9; r >= 0; r--) {
    let row = `${r}  `;
    for (let c = 0; c < 9; c++) {
      const v = pos.board[pointOf(c, r)];
      const cell = v === 0 ? (zh ? '十' : '.') : paint(zh ? chineseName(v) : pieceLetter(v), v > 0 ? RED : BLACK);
      row += cell + (zh ? '' : ' ');
    }
    lines.push(row.trimEnd());
    if (r === 5) lines.push(zh ? '   ～～～～ 河界 ～～～～' : '   ~~~~~~ river ~~~~~~');
  }
  return lines.join('\n');
}

const readRecord = (file) => JSON.parse(readFileSync(file, 'utf8'));

/** The record files `path` stands for: itself, or those in the folder it is. */
function recordFiles(path) {
  if (!statSync(path).isDirectory()) return [path];
  return readdirSync(path).filter((name) => name.endsWith('.jgr')).map((name) => join(path, name));
}

/** Each command, called with its arguments and the options. */
const commands = {
  board([jps = START_JPS], { zh }) {
    const pos = Position.parse(jps);
    console.log(diagram(pos, zh));
    console.log(`\n${sideName(pos.turn)} to move, round ${pos.round}, limit count ${pos.limitCount}`);
  },

  moves([jps = START_JPS], { zh }) {
    const pos = Position.parse(jps);
    const moves = legalMoves(pos);
    for (const m of moves) {
      const from = moveFrom(m);
      const shown = displayMove(pos, { from, to: moveTo(m) }, { lang: zh ? 'zh' : 'en' });
      console.log(`${decisionCode(m)}  ${shown}${Math.abs(pos.board[from]) === DARK ? '  (reveals)' : ''}`);
    }
    console.log(`\n${moves.length} legal moves`);
  },

  odds([jps = START_JPS]) {
    const pos = Position.parse(jps);
    for (const side of [RED, BLACK]) {
      const [darks, pool, unknown] = [pos.darkCount(side), pos.poolSize(side), unknownCaptured(pos, side)];
      console.log(`${sideName(side)}: ${darks} dark pieces, pool of ${pool}, ${unknown} captured unknown`);
      for (const o of revealOdds(pos, side)) console.log(`  ${o.letter}  ${o.count}/${o.total}  ${(o.p * 100).toFixed(2)}%`);
    }
  },

  count([jps = START_JPS], { depth = 2, seed, layout, divide }) {
    const pos = Position.parse(jps);
    if (seed !== undefined) layout = seededLayout(pos, seed);
    if (layout !== undefined) pos.setLayout(layout);
    if (divide) for (const { move, count } of treeCountByMove(pos, depth)) console.log(`${move} ${count}`);
    for (let d = 1; d <= depth; d++) console.log(`depth ${d} (${pos.layout ? 'layout' : 'chance'}): ${treeCount(pos, d)}`);
  },

  shuffle([jps = START_JPS], { seed, salt }) {
    const pos = Position.parse(jps);
    const sealed = sealShuffle(pos, { seed, salt });
    console.log(JSON.stringify({
      ...sealed,
      layout_numbers: jps === START_JPS ? layoutNumbers(sealed.layout) : undefined,
      arbiter_position: pos.setLayout(sealed.layout).toJPS({ layout: true }),
    }, null, 2));
  },

  validate(paths) {
    for (const file of paths.flatMap(recordFiles)) {
      const { ok, errors } = validateRecord(readRecord(file));
      console.log(`${ok ? 'valid  ' : 'INVALID'} ${file}`);
      for (const e of errors) console.log(`  - ${e}`);
      if (!ok) process.exitCode = 1;
    }
  },

  redact([file], { view = 'public', out }) {
    const text = formatRecord(redactRecord(readRecord(file), view));
    if (out) writeFileSync(out, text);
    else process.stdout.write(text);
  },

  verify([file], { layout, salt }) {
    const { ok, problems } = verifyOpenedShuffle(readRecord(file), layout, salt);
    console.log(ok ? 'the opened shuffle matches the record' : 'the opened shuffle does NOT match:');
    for (const p of problems) console.log(`  - ${p}`);
    if (!ok) process.exitCode = 1;
  },

  replay([file], { zh }) {
    const record = readRecord(file);
    const { ok, errors } = validateRecord(record);
    if (!ok) throw new Error(`invalid record:\n  - ${errors.join('\n  - ')}`);
    const { tags = {}, rules, view, moves, result } = record;
    const game = new Game(recordStart(record), { rules });
    const rows = [];
    for (const code of moves) {
      const { turn, round } = game.position;
      const text = displayMove(game.position, code, { lang: zh ? 'zh' : 'en' });
      if (turn === RED || rows.length === 0) rows.push(`${String(round).padStart(3)}. ${turn === RED ? '' : '...  '}`);
      rows[rows.length - 1] += `${text.padEnd(zh ? 10 : 12)} ${code.padEnd(10)} `;
      game.play(code);
    }
    console.log(`${tags.red ?? 'Red'} vs ${tags.black ?? 'Black'} (${rules}, ${view} view)\n`);
    console.log(rows.map((r) => r.trimEnd()).join('\n'));
    console.log(`\n${diagram(game.position, zh)}`);
    if (result) console.log(`\nresult: ${result.outcome} by ${result.reason}`);
  },

  async match(_, {
    red = BASELINE, black = BASELINE, seed, salt, depth, 'red-depth': redDepth = depth, 'black-depth': blackDepth = depth,
    'move-time': moveTimeMs, tc, event = 'jieqi-standard match', out, name = 'game', log, quiet,
  }) {
    const transcript = log ? [] : null;
    const [base, increment = 0] = tc ? tc.split('+').map((seconds) => Number(seconds) * 1000) : [];
    const { game, record } = await runMatch({
      red,
      black,
      seed,
      salt,
      depth: { red: redDepth, black: blackDepth },
      moveTimeMs,
      timeControl: tc ? { baseMs: base, incMs: increment } : undefined,
      tags: { event, date: new Date().toISOString().slice(0, 10) },
      transcript,
      onMove: quiet ? undefined : (entry) => process.stderr.write(`${entry.code} `),
    });
    if (!quiet) process.stderr.write('\n');
    console.log(`${game.result.outcome} by ${game.result.reason} after ${game.history.length} moves`);
    if (out) {
      mkdirSync(out, { recursive: true });
      for (const view of VIEWS) writeFileSync(join(out, `${name}-${view}.jgr`), formatRecord(redactRecord(record, view)));
      console.log(`records written to ${out}`);
    }
    if (transcript) writeFileSync(log, `${transcript.join('\n')}\n`);
  },

  async analyze([start = START_JPS], { moves = '', view = 'public', engine = BASELINE, depth = 2, candidates = 5, zh }) {
    const codes = moves.split(/[\s,]+/).filter(Boolean);
    const { position } = Game.fromMoves(Position.parse(start), codes);
    const { hello, move, info } = await analyze(engine, { view, start, moves: codes, depth, candidates });
    const searched = info ? `, depth ${info.depth}, ${info.nodes} nodes` : '';
    console.log(`${hello.engine.name}${searched}, ${sideName(position.turn)} to move\n`);
    for (const c of info?.candidates ?? []) {
      const shown = displayMove(position, c.move, { lang: zh ? 'zh' : 'en' });
      console.log(`${c.move}  ${shown.padEnd(10)} expected score ${c.ev.toFixed(3)}`);
      for (const r of c.reveals ?? []) console.log(`      if revealed as ${r.as}  p=${r.p.toFixed(4)}  expected score ${r.ev.toFixed(3)}`);
    }
    console.log(`\nengine plays ${move.move ?? 'resigns'}`);
  },

  serve(_, { port = 8080 }) {
    const types = {
      '.html': 'text/html', '.js': 'text/javascript', '.json': 'application/json', '.jgr': 'application/json',
      '.md': 'text/markdown', '.log': 'text/plain',
    };
    const server = createServer((req, res) => {
      let path;
      try {
        path = decodeURIComponent(new URL(req.url, 'http://localhost').pathname);
      } catch {
        return res.writeHead(400).end('bad request');
      }
      if (path === '/' || path === '/viewer') return res.writeHead(302, { location: '/viewer/' }).end();
      // Only files inside the standard: not those of a sibling folder whose name merely starts
      // the same way.
      const file = join(ROOT, path.endsWith('/') ? `${path}index.html` : path);
      if (!file.startsWith(ROOT + sep)) return res.writeHead(403).end('forbidden');
      let body;
      try {
        body = readFileSync(file);
      } catch {
        return res.writeHead(404).end('not found');
      }
      return res.writeHead(200, { 'content-type': `${types[extname(file)] ?? 'application/octet-stream'}; charset=utf-8` }).end(body);
    });
    server.on('error', fail);
    server.listen(port, 'localhost', () => console.log(`viewer: http://localhost:${port}/viewer/`));
  },

  help() {
    console.log(HELP);
  },
};

function fail(error) {
  console.error(`jieqi: ${error.message}`);
  process.exitCode = 2;
}

/** The command, its arguments and its options, from the command line. */
function parseCommand(args) {
  const { positionals: [name = 'help', ...rest], values } = parseArgs({
    args,
    allowPositionals: true,
    options: Object.fromEntries(Object.entries(OPTIONS)
      .map(([option, kind]) => [option, { type: kind === Boolean ? 'boolean' : 'string' }])),
  });
  if (!Object.hasOwn(commands, name)) throw new Error(`there is no command "${name}"; "jieqi help" lists them`);
  const options = Object.fromEntries(Object.entries(values).map(([option, text]) => {
    const value = OPTIONS[option](text);
    if (Number.isNaN(value)) throw new Error(`--${option} must be a number, not "${text}"`);
    return [option, value];
  }));
  return { command: commands[name], rest, options };
}

try {
  const { command, rest, options } = parseCommand(process.argv.slice(2));
  await command(rest, options);
} catch (error) {
  fail(error);
}
