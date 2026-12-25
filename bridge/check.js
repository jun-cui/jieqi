#!/usr/bin/env node
// Checks that a UCI Jieqi engine reads the dialect exactly as the bridge writes it.
//
//   node bridge/check.js --config engines/abjchess/engine.json [--games 20] [--moves 200]
//                        [--seed check] [--rules jieqi] [--pad | --no-pad]
//   node bridge/check.js --program C:\engines\jqe.exe --set EvalFile=C:\engines\it014.jqn
//
// It plays random games on seeded layouts, with the standard's reference implementation as the
// arbiter. After every move, and for every view (Red, Black, a spectator), it sends the engine the
// game as the bridge would and asks it for the position it now holds (its `d` command): the board,
// the side to move and both pools have to be exactly those of that view. Every tenth move it also
// lets the engine search and checks that its move is legal. Exit status 0 only if all of it held.

import { pathToFileURL } from 'node:url';
import { Position, Game, legalMoves, decisionCode, seededLayout, viewCode, parseRuleset } from 'jieqi-standard';
import { toFen, toToken, fenToJps, decisionOf, isPikafishFamily } from './dialect.js';
import { readConfig, UciEngine } from './uci.js';

const VIEWS = ['red', 'black', 'public'];

/** A small seeded generator, so that a check can be repeated. */
function rng(text) {
  let a = 2166136261;
  for (const ch of text) a = Math.imul(a ^ ch.charCodeAt(0), 16777619) >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export async function check(argv, { out = (s) => process.stdout.write(s + '\n') } = {}) {
  const own = { games: 20, moves: 200, seed: 'check', rules: 'jieqi', pad: null };
  const rest = [];
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--games' || a === '--moves') own[a.slice(2)] = Number(argv[++i]);
    else if (a === '--seed' || a === '--rules') own[a.slice(2)] = String(argv[++i]);
    else if (a === '--pad') own.pad = true;
    else if (a === '--no-pad') own.pad = false;
    else rest.push(a);
  }
  const cfg = readConfig(rest);
  const rules = parseRuleset(own.rules);
  let collect = null;
  let name = '';
  const best = [];
  const engine = new UciEngine(cfg, (line) => {
    if (line.startsWith('id name ')) name = line.slice(8).trim();
    if (line.startsWith('bestmove')) best.push(line);
    collect?.push(line);
  }, (code, err) => {
    if (!quitting) out(`the engine ${err ? `could not start: ${err.message}` : `exited (${code})`}`);
  });
  let quitting = false;
  engine.send('uci');
  await engine.expect('uciok', 30000);
  for (const [k, v] of Object.entries(cfg.set)) engine.send(`setoption name ${k} value ${v}`);
  engine.send('isready');
  await engine.expect('readyok', 60000);
  const pad = own.pad ?? cfg.padReveals ?? isPikafishFamily(name);
  out(`${cfg.name || name}: ${own.games} games of up to ${own.moves} moves, ${rules.id}, reveals ${pad ? 'padded' : 'not padded'}`);

  /** What the engine holds after `position`, read from its `d`. */
  async function held(game) {
    const tokens = game.history.map((e) => toToken(e, { padReveals: pad }));
    engine.send(`position fen ${toFen(game.start)}${tokens.length ? ` moves ${tokens.join(' ')}` : ''}`);
    collect = [];
    engine.send('d');
    engine.send('isready');
    await engine.expect('readyok', 10000);
    const lines = collect;
    collect = null;
    const fen = lines.map((l) => /^fen:?\s+(.+)$/i.exec(l)?.[1]).find(Boolean);
    const errors = lines.filter((l) => /error|invalid|illegal|unknown/i.test(l));
    return { fen, errors };
  }

  const random = rng(own.seed);
  let positions = 0;
  let searches = 0;
  const failures = [];
  for (let g = 0; g < own.games; g++) {
    const start = Position.start();
    const arbiter = new Game(Position.start().setLayout(seededLayout(start, `${own.seed}-${g}`)), { rules: rules.id });
    const views = Object.fromEntries(VIEWS.map((v) => [v, new Game(Position.start(), { rules: rules.id })]));
    for (let n = 0; n < own.moves && !arbiter.result; n++) {
      const moves = arbiter.legalDecisions();
      const entry = arbiter.play(moves[Math.floor(random() * moves.length)]);
      for (const view of VIEWS) {
        const game = views[view];
        game.play(viewCode(entry, view, rules));
        const { fen, errors } = await held(game);
        positions++;
        let got = null;
        try {
          got = fen ? Position.parse(fenToJps(fen), { validate: false }).key() : null;
        } catch (err) {
          got = `unreadable (${err.message}): ${fen}`;
        }
        const want = game.position.key();
        if (got !== want || errors.length) {
          failures.push({ game: g, move: n + 1, view, code: game.history.at(-1).code, want, got, errors });
        }
      }
      if ((n + 1) % 10 === 0 && !arbiter.result) {
        // A short search from the view of the side to move: its move must be legal.
        const view = arbiter.turn === 1 ? 'red' : 'black';
        const game = views[view];
        await held(game);
        const before = best.length;
        engine.send('go nodes 3000');
        const deadline = Date.now() + 30000;
        while (best.length === before && Date.now() < deadline) await new Promise((r) => setTimeout(r, 5));
        searches++;
        const move = decisionOf(best.at(-1)?.split(/\s+/)[1]);
        const legal = new Set(legalMoves(game.position).map(decisionCode));
        if (best.length === before) failures.push({ game: g, move: n + 1, view, search: 'no bestmove within 30 s' });
        else if (!legal.has(move)) failures.push({ game: g, move: n + 1, view, search: `played ${best.at(-1)}, which is not legal` });
      }
    }
  }
  quitting = true;
  engine.send('quit');
  await Promise.race([engine.done, new Promise((r) => setTimeout(r, 1500))]);
  engine.kill();
  out(`${positions} positions and ${searches} searches checked: ${failures.length ? `${failures.length} failed` : 'all as intended'}`);
  for (const f of failures.slice(0, 8)) out(JSON.stringify(f));
  return failures.length === 0;
}

if (import.meta.url === pathToFileURL(process.argv[1] ?? '').href) {
  check(process.argv.slice(2)).then((ok) => process.exit(ok ? 0 : 1), (err) => {
    process.stderr.write(`check: ${err.message}\n`);
    process.exit(2);
  });
}
