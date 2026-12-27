#!/usr/bin/env node
// Checks that a UCI Jieqi engine reads the dialect exactly as the bridge writes it.
//
//   node bridge/check.js --config engines/abjchess/engine.json [--games 20] [--moves 200]
//                        [--seed check] [--rules jieqi] [--pad-reveals | --no-pad-reveals]
//   node bridge/check.js --program C:\engines\jqe.exe --set EvalFile=C:\engines\it014.jqn
//
// It plays random games on seeded layouts, with the standard's reference implementation as the
// arbiter. After every move, and for every view (Red, Black, a spectator), it sends the engine the
// game as the bridge would and asks it for the position it now holds (its `d` command): the board,
// the side to move and both pools have to be exactly those of that view. Every tenth move it also
// lets the engine search and checks that its move is legal. Exit status 0 only if all of it held.

import {
  Position, Game, SeedStream, uniformInt, legalMoves, decisionCode, seededLayout, viewCode, sideName,
} from 'jieqi-standard';
import { FEN_VIEWS, decisionOf, fenToJps, positionCommand } from './dialect.js';
import { readConfig, UciEngine } from './engine.js';

const SEARCH_EVERY = 10;
const SEARCH_NODES = 3000;
const SEARCH_MS = 30000;
/** How many of the failures are printed. */
const SHOWN = 8;

const print = (text) => process.stdout.write(`${text}\n`);

/** This program's own settings; everything else on the command line says how to run the engine. */
function parseArgs(argv) {
  const settings = { games: 20, moves: 200, seed: 'check', rules: 'jieqi' };
  const end = argv.indexOf('--');
  const forEngine = [];
  for (let i = 0; i < argv.length; i++) {
    const name = argv[i].slice(2);
    if (!Object.hasOwn(settings, name) || (end >= 0 && i > end)) {
      forEngine.push(argv[i]);
      continue;
    }
    const value = argv[++i];
    const isCount = typeof settings[name] === 'number';
    if (value === undefined || (isCount && !/^[1-9]\d*$/.test(value))) {
      throw new Error(`--${name} needs a ${isCount ? 'whole number' : 'value'}`);
    }
    settings[name] = isCount ? Number(value) : value;
  }
  return { settings, config: readConfig(forEngine) };
}

class Check {
  constructor(engine, { seed, rules }) {
    this.engine = engine;
    this.seed = seed;
    this.rules = rules;
    this.random = new SeedStream(seed);
    this.positions = 0;
    this.searches = 0;
    this.failures = [];
    /** What the engine has written since it was last asked something. */
    this.lines = [];
    this.onBestmove = null;
    engine.onLine = (line) => {
      this.lines.push(line);
      if (line.startsWith('bestmove')) this.onBestmove?.(line);
    };
  }

  /** One random game: every view of every position, and now and then a search. */
  async game(index, length) {
    const { rules } = this;
    const layout = seededLayout(Position.start(), `${this.seed}-${index}`);
    const arbiter = new Game(Position.start().setLayout(layout), { rules });
    const views = Object.fromEntries(FEN_VIEWS.map((view) => [view, new Game(Position.start(), { rules })]));
    for (let move = 1; move <= length && !arbiter.result; move++) {
      const moves = arbiter.legalMoves();
      const entry = arbiter.play(decisionCode(moves[uniformInt(this.random, moves.length)]));
      for (const [view, game] of Object.entries(views)) {
        game.play(viewCode(entry, view, arbiter.rules));
        await this.position(game, { game: index, move, view, code: game.history.at(-1).code });
      }
      if (move % SEARCH_EVERY === 0 && !arbiter.result) {
        // From the view of the side to move.
        const view = sideName(arbiter.turn);
        await this.search(views[view], { game: index, move, view });
      }
    }
  }

  /** The engine has to hold exactly the position of `game`. */
  async position(game, where) {
    this.positions++;
    this.lines = [];
    this.engine.send(positionCommand(game, this.engine));
    this.engine.send('d');
    await this.engine.ready();
    const fen = this.lines.map((line) => /^fen:?\s+(.+)$/i.exec(line)?.[1]).find(Boolean);
    const errors = this.lines.filter((line) => /error|invalid|illegal|unknown/i.test(line));
    const want = game.position.key();
    const got = keyOf(fen);
    if (got !== want || errors.length) this.failures.push({ ...where, want, got, errors });
  }

  /** The move the engine finds in `game` has to be legal. */
  async search(game, where) {
    this.searches++;
    this.engine.send(positionCommand(game, this.engine));
    const answer = await new Promise((resolve) => {
      const timer = setTimeout(resolve, SEARCH_MS, null);
      this.onBestmove = (line) => {
        clearTimeout(timer);
        resolve(line);
      };
      this.engine.send(`go nodes ${SEARCH_NODES}`);
    });
    this.onBestmove = null;
    const legal = legalMoves(game.position).map(decisionCode);
    if (answer === null) this.failures.push({ ...where, search: `no bestmove within ${SEARCH_MS / 1000} s` });
    else if (!legal.includes(decisionOf(answer.split(/\s+/)[1]))) this.failures.push({ ...where, search: `${answer}, which is not legal` });
  }
}

/** The part of a FEN that has to match: the board, the side to move and the pools. */
function keyOf(fen) {
  if (!fen) return null;
  try {
    return Position.parse(fenToJps(fen), { validate: false }).key();
  } catch (err) {
    return `unreadable (${err.message}): ${fen}`;
  }
}

async function main() {
  const { settings, config } = parseArgs(process.argv.slice(2));
  const engine = new UciEngine(config, {
    onLine: () => {},
    onExit: (why) => {
      process.stderr.write(`check: ${why}\n`);
      process.exit(2);
    },
  });
  for (const problem of await engine.start()) print(problem);
  print(`${config.name ?? engine.name}: ${settings.games} games of up to ${settings.moves} moves, ${settings.rules}, `
    + `reveals ${engine.padReveals ? 'padded' : 'not padded'}`);
  const check = new Check(engine, settings);
  for (let index = 0; index < settings.games; index++) await check.game(index, settings.moves);
  await engine.quit();
  const { positions, searches, failures } = check;
  print(`${positions} positions and ${searches} searches checked: ${failures.length ? `${failures.length} failed` : 'all as intended'}`);
  for (const failure of failures.slice(0, SHOWN)) print(JSON.stringify(failure));
  process.exitCode = failures.length ? 1 : 0;
}

main().catch((err) => {
  process.stderr.write(`check: ${err.message}\n`);
  process.exit(2);
});
