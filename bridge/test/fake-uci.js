// A UCI Jieqi engine for the bridge's tests: it speaks the Pikafish dialect, keeps every line it
// is sent in the file FAKE_UCI_LOG names, and plays the first legal move it finds. Its option Mode
// makes it misbehave: "none" answers bestmove (none), "crash" exits during a search, "losing"
// thinks it is, and "forgetful" does not take in what a captured dark piece was.

import { createInterface } from 'node:readline';
import { appendFileSync } from 'node:fs';
import { Position, Game } from 'jieqi-standard';
import { fenToJps, toFen } from '../dialect.js';
import { tokenToCode } from './tokens.js';

const log = process.env.FAKE_UCI_LOG;
const out = (line) => process.stdout.write(line + '\n');
let mode = 'normal';
let multiPv = 1;
let game = null;
let pending = null;

function bestmove() {
  if (!pending) return;
  const moves = pending.searchmoves ?? game?.legalDecisions() ?? [];
  pending = null;
  if (mode === 'none' || !moves.length) return out('bestmove (none)');
  out(`bestmove ${moves[0]}`);
}

createInterface({ input: process.stdin }).on('line', (line) => {
  if (log) appendFileSync(log, line + '\n');
  const words = line.trim().split(/\s+/);
  switch (words[0]) {
    case 'uci':
      out('Fake 1.0 by nobody');
      out('id name Fake 1.0');
      out('id author the bridge tests');
      out('option name Threads type spin default 1 min 1 max 64');
      out('option name Hash type spin default 16 min 1 max 1024');
      out('option name MultiPV type spin default 1 min 1 max 8');
      out('option name Clear Hash type button');
      out('option name EvalFile type string default fake.nnue');
      out('option name Mode type combo default normal var normal var none var crash var losing var forgetful');
      out('option name UCI_ShowWDL type check default false');
      out('uciok');
      break;
    case 'isready':
      out('readyok');
      break;
    case 'setoption': {
      const m = /^setoption name (.+?)(?: value (.*))?$/.exec(line.trim());
      if (m?.[1] === 'Mode') mode = m[2];
      if (m?.[1] === 'MultiPV') multiPv = Number(m[2]);
      if (m?.[1] === 'EvalFile') out(`info string ERROR: ${m[2]} was not loaded`);
      break;
    }
    case 'position': {
      const at = words.indexOf('moves');
      const fen = words.slice(2, at < 0 ? undefined : at).join(' ');
      game = new Game(Position.parse(fenToJps(fen)));
      for (const t of at < 0 ? [] : words.slice(at + 1)) {
        const code = tokenToCode(t, game.position);
        game.play(mode === 'forgetful' ? code.replace(/:.$/, ':?') : code);
      }
      break;
    }
    case 'd':
      out(`Fen: ${toFen(game.position)}`);
      break;
    case 'go': {
      const at = words.indexOf('searchmoves');
      pending = { searchmoves: at < 0 ? null : words.slice(at + 1) };
      if (mode === 'crash') process.exit(3);
      const moves = pending.searchmoves ?? game.legalDecisions();
      for (let k = 1; k <= Math.min(multiPv, moves.length); k++) {
        const cp = (mode === 'losing' ? -300 : 100) - 10 * k;
        out(`info depth 1 seldepth 1 multipv ${k} score cp ${cp} nodes 10 nps 1000 time 1 pv ${moves[k - 1]}`);
      }
      out('info depth 2 seldepth 3 multipv 1 score cp 120 lowerbound nodes 30 nps 1000 time 2 pv');
      out('info string thinking');
      if (!words.includes('infinite')) bestmove();
      break;
    }
    case 'stop':
      bestmove();
      break;
    case 'quit':
      process.exit(0);
      break;
    default:
      out(`Unknown command: '${line}'.`);
  }
});
