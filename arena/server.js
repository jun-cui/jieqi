#!/usr/bin/env node
// Jieqi Arena: the local server. It runs matches between two engines and
// serves the page that sets them up and follows them. A match keeps running
// when its window is closed; the server exits once no window is open and no
// match is running.
//
//   node arena/server.js [--port 7701] [--no-open] [--stay] [--lan]

import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { readFileSync, readdirSync, rmSync, existsSync } from 'node:fs';
import { spawn } from 'node:child_process';
import { request } from 'node:http';
import { startAppServer, sendJSON, readJSON, HttpError, appRunning, pageFiles } from '../shared/server/app-server.js';
import { EngineRegistry } from '../shared/server/engines.js';
import { ROOT, MATCHES, isMatchId, readJSONFile, readMatchGame, writeJSONFile } from '../shared/server/files.js';
import { announce, parseFlags } from '../shared/server/launch.js';
import { Match, newMatchId } from './arbiter.js';
import { summarize, isBusy } from './web/stats.js';

const HERE = dirname(fileURLToPath(import.meta.url));
const SETTINGS = join(HERE, 'settings.json');
const flags = parseFlags(process.argv.slice(2), { port: 7701 });
// --gui-port=N: where "Open in GUI" finds the GUI, or starts it.
const GUI_PORT = Number(flags.values['gui-port']) || 7700;
const registry = new EngineRegistry({ host: { name: 'Jieqi Arena' } });

let match = null;
let server = null;

/** The matches on disk, newest first, each with its score so far. */
function listMatches() {
  let names = [];
  try {
    names = readdirSync(MATCHES);
  } catch {
    return [];
  }
  const out = [];
  for (const id of names) {
    const data = match?.id === id ? match.snapshot() : readJSONFile(join(MATCHES, id, 'match.json'), null);
    if (!data?.config) continue;
    const s = summarize(data.results ?? [], data.config);
    out.push({
      id,
      created: data.created,
      state: data.state,
      verdict: data.verdict ?? null,
      engines: data.config.engines.map((e) => e.name),
      games: data.config.games,
      played: (data.results ?? []).length,
      W: s.games.W,
      D: s.games.D,
      L: s.games.L,
      elo: s.elo,
      limits: data.config.limits,
    });
  }
  return out.sort((a, b) => String(b.created).localeCompare(String(a.created)));
}

function broadcast(msg) {
  server?.broadcast(msg);
}

let liveDirty = false;
function attach(m) {
  m.on('state', (snap) => broadcast({ type: 'state', id: m.id, state: snap.state, verdict: snap.verdict, error: snap.error, elapsedMs: snap.elapsedMs, running: snap.running.map((g) => g.index) }));
  m.on('game-end', (result) => broadcast({ type: 'result', id: m.id, result }));
  m.on('game-start', () => {
    liveDirty = true;
  });
  m.on('move', () => {
    liveDirty = true;
  });
}
/** The games in progress, as spectators may see them. */
const liveMessage = (m) => ({ type: 'live', id: m.id, games: [...m.running.values()].map((g) => g.publicState()) });

setInterval(() => {
  if (!liveDirty || !match) return;
  liveDirty = false;
  broadcast(liveMessage(match));
}, 250).unref();

function specsFor(config) {
  return {
    ...config,
    engines: config.engines.map((e) => {
      const entry = registry.get(e.id);
      if (!entry) throw new HttpError(422, `there is no engine "${e.id}" any more`);
      return { ...e, name: e.name || entry.name, spec: registry.spec(entry) };
    }),
  };
}

function begin(m) {
  match = m;
  attach(m);
  broadcast({ type: 'match', match: m.snapshot() });
  m.start().then(() => broadcast({ type: 'matches', matches: listMatches() }));
  broadcast({ type: 'matches', matches: listMatches() });
}

const busy = () => !!match && isBusy(match.state);

/** Make sure the GUI is running, so that a game can be opened in it. */
async function ensureGui() {
  const up = () => appRunning(GUI_PORT, 'jieqi-gui', 800);
  if (await up()) return true;
  spawn(process.execPath, [join(ROOT, 'gui', 'server.js'), '--no-open', '--port', String(GUI_PORT)], { detached: true, stdio: 'ignore', windowsHide: true }).unref();
  for (let i = 0; i < 25; i++) {
    await new Promise((r) => setTimeout(r, 200));
    if (await up()) return true;
  }
  return false;
}

/** Hand a game to the GUI: its open window shows it, or it opens one. */
function showInGui(match, game) {
  const body = JSON.stringify({ match, game });
  return new Promise((resolve, reject) => {
    const req = request({
      host: '127.0.0.1', port: GUI_PORT, path: '/api/show-arena-game', method: 'POST', timeout: 5000,
      headers: { host: `127.0.0.1:${GUI_PORT}`, 'content-type': 'application/json', 'content-length': Buffer.byteLength(body) },
    }, (res) => {
      let text = '';
      res.on('data', (d) => {
        text += d;
      });
      res.on('end', () => {
        try {
          const data = JSON.parse(text);
          if (res.statusCode >= 400) reject(new HttpError(res.statusCode, data.error ?? 'the GUI refused'));
          else resolve(data);
        } catch {
          reject(new HttpError(502, 'the GUI did not answer'));
        }
      });
    });
    req.on('error', () => reject(new HttpError(502, 'the GUI did not answer')));
    req.on('timeout', () => {
      req.destroy();
      reject(new HttpError(504, 'the GUI did not answer'));
    });
    req.end(body);
  });
}

async function api(req, res, url) {
  const route = `${req.method} ${url.pathname}`;
  const q = (k) => url.searchParams.get(k);
  switch (route) {
    case 'GET /api/state':
      sendJSON(res, {
        match: match ? match.snapshot() : null,
        matches: listMatches(),
        defaults: readJSONFile(SETTINGS, {}).last ?? null,
        theme: readJSONFile(join(ROOT, 'gui', 'settings.json'), {}).theme ?? 'light',
      });
      return true;
    case 'GET /api/engines':
      sendJSON(res, registry.list());
      return true;
    case 'POST /api/engines/hello': {
      const { id } = await readJSON(req);
      try {
        sendJSON(res, await registry.hello(id));
      } catch (err) {
        throw new HttpError(422, err.message);
      }
      return true;
    }
    case 'POST /api/start': {
      if (busy()) throw new HttpError(409, 'a match is running; stop it first');
      const { config } = await readJSON(req);
      if (!config?.engines || config.engines.length !== 2) throw new HttpError(400, 'choose two engines');
      let m;
      try {
        const id = newMatchId();
        m = new Match(specsFor(config), { dir: join(MATCHES, id), id });
      } catch (err) {
        throw err instanceof HttpError ? err : new HttpError(422, err.message);
      }
      writeJSONFile(SETTINGS, { last: config });
      begin(m);
      sendJSON(res, m.snapshot());
      return true;
    }
    case 'POST /api/pause':
      match?.pause();
      sendJSON(res, { ok: true });
      return true;
    case 'POST /api/resume':
      match?.resume();
      sendJSON(res, { ok: true });
      return true;
    case 'POST /api/stop':
      match?.stop();
      sendJSON(res, { ok: true });
      return true;
    case 'POST /api/continue': {
      if (busy()) throw new HttpError(409, 'a match is running; stop it first');
      const { id } = await readJSON(req);
      if (!isMatchId(id)) throw new HttpError(400, 'bad match');
      if (match?.id === id && ['paused', 'stopped'].includes(match.state)) {
        match.resume();
        sendJSON(res, match.snapshot());
        return true;
      }
      const data = readJSONFile(join(MATCHES, id, 'match.json'), null);
      if (!data) throw new HttpError(404, 'no such match');
      let m;
      try {
        m = new Match(specsFor(data.config), {
          dir: join(MATCHES, id), id, done: data.results ?? [], prefix: data.prefix, created: data.created,
        });
      } catch (err) {
        throw err instanceof HttpError ? err : new HttpError(422, err.message);
      }
      m.elapsedBefore = data.elapsedMs ?? 0;
      m.verdict = data.verdict ?? null;
      if (m.state === 'finished') throw new HttpError(409, 'that match is complete');
      begin(m);
      sendJSON(res, m.snapshot());
      return true;
    }
    case 'GET /api/match': {
      const id = q('id');
      if (match?.id === id) {
        sendJSON(res, match.snapshot());
        return true;
      }
      if (!isMatchId(id)) throw new HttpError(400, 'bad match');
      const data = readJSONFile(join(MATCHES, id, 'match.json'), null);
      if (!data) throw new HttpError(404, 'no such match');
      sendJSON(res, { ...data, prefix: undefined, running: [] });
      return true;
    }
    case 'GET /api/game': {
      const id = q('id');
      const n = Number(q('n'));
      if (!isMatchId(id) || !Number.isInteger(n)) throw new HttpError(400, 'bad game');
      const record = readMatchGame(id, n);
      if (!record) throw new HttpError(404, `game ${n} is not finished`);
      sendJSON(res, record);
      return true;
    }
    case 'GET /api/download': {
      const id = q('id');
      if (!isMatchId(id)) throw new HttpError(400, 'bad match');
      const file = join(MATCHES, id, 'games.jgrl');
      if (!existsSync(file)) throw new HttpError(404, 'no games yet');
      res.writeHead(200, {
        'Content-Type': 'application/x-ndjson; charset=utf-8',
        'Content-Disposition': `attachment; filename="arena-${id}.jgrl"`,
      });
      res.end(readFileSync(file));
      return true;
    }
    case 'POST /api/delete': {
      const { id } = await readJSON(req);
      if (!isMatchId(id)) throw new HttpError(400, 'bad match');
      if (match?.id === id) {
        if (busy()) throw new HttpError(409, 'stop the match first');
        match = null;
        broadcast({ type: 'match', match: null });
      }
      rmSync(join(MATCHES, id), { recursive: true, force: true });
      const matches = listMatches();
      broadcast({ type: 'matches', matches });
      sendJSON(res, { matches });
      return true;
    }
    case 'POST /api/open-in-gui': {
      const { id, n } = await readJSON(req);
      if (!isMatchId(id) || !Number.isInteger(n)) throw new HttpError(400, 'bad game');
      if (!(await ensureGui())) throw new HttpError(503, 'the GUI did not start');
      sendJSON(res, await showInGui(id, n));
      return true;
    }
    default:
      return false;
  }
}

server = await startAppServer({
  app: 'jieqi-arena',
  port: flags.port,
  lan: flags.lan,
  statics: pageFiles(join(HERE, 'web')),
  api,
  onSocket: (ws) => {
    ws.send({ type: 'match', match: match ? match.snapshot() : null });
    if (match) ws.send(liveMessage(match));
  },
  idle: flags.stay ? null : { idleMs: 10000, startGraceMs: 30000, canExit: () => !busy() },
});

announce(server, { title: 'Jieqi Arena', open: flags.open, size: { width: 1280, height: 860 } });

// A match keeps going with its window closed: say how it stands now and then.
let lastLine = '';
setInterval(() => {
  if (!match || !busy()) return;
  const s = summarize(match.results, match.config);
  const e = s.elo ? `${s.elo.elo >= 0 ? '+' : ''}${s.elo.elo.toFixed(1)} Elo` : '';
  const line = `${match.config.engines[0].name} vs ${match.config.engines[1].name}: ${match.results.length}/${match.config.games}  W${s.games.W} D${s.games.D} L${s.games.L}  ${e}`;
  if (line !== lastLine) console.log(line);
  lastLine = line;
}, 15000).unref();

for (const sig of ['SIGINT', 'SIGTERM']) {
  process.on(sig, () => {
    match?.kill();
    setTimeout(() => process.exit(0), 300);
  });
}
