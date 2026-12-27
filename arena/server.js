#!/usr/bin/env node
// Jieqi Arena: the local server. It runs matches between two engines and serves the page that sets
// them up and follows them. A match keeps running when its window is closed; the server exits once
// no window is open and no match is running.
//
//   node arena/server.js [--port 7701] [--no-open] [--stay] [--lan] [--gui-port=7700]
//
// --gui-port is where "Open in GUI" finds the GUI, or starts it.

import { spawn } from 'node:child_process';
import { createReadStream, existsSync, readdirSync, rmSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { pipeline } from 'node:stream/promises';
import { setTimeout as sleep } from 'node:timers/promises';
import { fileURLToPath } from 'node:url';
import { HttpError, appRunning, attempt, pageFiles, startAppServer } from '../shared/server/app-server.js';
import { EngineRegistry } from '../shared/server/engines.js';
import { MATCHES, ROOT, isMatchId, readJSONFile, readJSONObject, readMatchGame, writeJSONFile } from '../shared/server/files.js';
import { announce, parseFlags } from '../shared/server/launch.js';
import { Match, newMatchId } from './match.js';
import { normalizeConfig } from './web/config.js';
import { historyEntry } from './web/stats.js';

const HERE = dirname(fileURLToPath(import.meta.url));
const SETTINGS = join(HERE, 'settings.json');
const GUI = join(ROOT, 'gui');
/** How long the GUI may take to start, and to answer. */
const GUI_START_MS = 6000;
const GUI_ANSWER_MS = 5000;
/** How often the pages hear of the games in progress, and the console of the match. */
const LIVE_MS = 250;
const CONSOLE_MS = 15000;

const flags = parseFlags(process.argv.slice(2), { port: 7701 });
const guiPort = parseInt(flags.values['gui-port'], 10) || 7700;
const registry = new EngineRegistry({ host: { name: 'Jieqi Arena' } });

/** The match that is being played, or was last. The others are read from their folders. */
let match = null;

// ---------------------------------------------------------------- Matches

/** The folder of match `id`. */
function folderOf(id) {
  if (!isMatchId(id)) throw new HttpError(400, `"${id}" cannot be the name of a match`);
  return join(MATCHES, id);
}

/** What match.json holds of match `id`. */
function readMatch(id) {
  const data = readJSONFile(join(folderOf(id), 'match.json'));
  if (!data?.config) throw new HttpError(404, `there is no match ${id}`);
  return { ...data, id };
}

/** Every match with how it stands, the newest first. */
function listMatches() {
  const ids = existsSync(MATCHES) ? readdirSync(MATCHES).filter(isMatchId) : [];
  const matches = ids.map((id) => ({ ...(match?.id === id ? match.snapshot() : readJSONFile(join(MATCHES, id, 'match.json'))), id }));
  return matches.filter(({ config }) => config).sort((a, b) => b.created.localeCompare(a.created)).map(historyEntry);
}

/** How to start the engines of a match, by their keys. */
const specsOf = ({ engines }) => Object.fromEntries(engines.map(({ key, id }) => [key, registry.spec(id)]));

/** The engines of a match with the names the registry has for them, told apart if it is one engine twice. */
function named(engines) {
  const [a, b] = engines.map(({ id, name }) => registry.get(id)?.name ?? name);
  return [{ ...engines[0], name: a }, { ...engines[1], name: a === b ? `${b} (B)` : b }];
}

function refuseWhileBusy() {
  if (match?.busy) throw new HttpError(409, 'a match is running; stop it first');
}

const tellMatches = () => server.broadcast({ type: 'matches', matches: listMatches() });

/** Tells the pages of the games in progress, before long: many moves may come at a time. */
let liveTimer = null;
function tellLive() {
  liveTimer ??= setTimeout(() => {
    liveTimer = null;
    if (match) server.broadcast({ type: 'live', id: match.id, live: match.live });
  }, LIVE_MS);
}

/** Has a match played, from its start or from where it stood, and keeps the pages posted. */
function play(next) {
  if (next !== match) {
    const { id } = next;
    match = next;
    match.on('change', () => {
      server.broadcast({ type: 'status', id, status: next.status });
      tellMatches();
    });
    match.on('result', (result) => server.broadcast({ type: 'result', id, result, status: next.status }));
    match.on('live', tellLive);
    server.broadcast({ type: 'match', match: match.snapshot() });
  }
  match.start();
  return match.snapshot();
}

// ---------------------------------------------------------------- The GUI

/** Sees to it that the GUI is running. */
async function startGui() {
  const running = () => appRunning(guiPort, 'jieqi-gui', 800);
  if (await running()) return;
  const args = [join(GUI, 'server.js'), '--no-open', '--port', String(guiPort)];
  spawn(process.execPath, args, { detached: true, stdio: 'ignore', windowsHide: true }).unref();
  for (const until = Date.now() + GUI_START_MS; Date.now() < until;) {
    await sleep(200);
    if (await running()) return;
  }
  throw new HttpError(503, 'the GUI did not start');
}

/** Has the GUI show a game of a match, in the window that is open or in a new one. */
async function showInGui(id, game) {
  await startGui();
  const res = await fetch(`http://127.0.0.1:${guiPort}/api/show-arena-game`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ match: id, game }),
    signal: AbortSignal.timeout(GUI_ANSWER_MS),
  }).catch(() => null);
  if (!res) throw new HttpError(502, 'the GUI did not answer');
  if (!res.ok) throw new HttpError(res.status, (await res.json()).error);
}

// ---------------------------------------------------------------- The page's requests

const routes = {
  'GET /api/state': () => ({
    match: match?.snapshot() ?? null,
    matches: listMatches(),
    last: readJSONObject(SETTINGS).last ?? null,
    // The arena looks as the GUI does.
    theme: readJSONObject(join(GUI, 'settings.json')).theme ?? 'light',
  }),

  'GET /api/engines': () => registry.list(),
  'POST /api/engines/hello': ({ body }) => attempt(() => registry.hello(body.id)),

  'POST /api/start': ({ body }) => attempt(() => {
    refuseWhileBusy();
    const config = normalizeConfig(body.config);
    config.engines = named(config.engines);
    const id = newMatchId();
    const next = new Match(config, { specs: specsOf(config), dir: folderOf(id), id });
    writeJSONFile(SETTINGS, { last: config });
    return play(next);
  }),
  'POST /api/pause': () => match?.pause(),
  'POST /api/stop': () => match?.stop(),
  'POST /api/continue': ({ body: { id } }) => attempt(() => {
    if (match?.id === id) return play(match);
    refuseWhileBusy();
    const { config, ...data } = readMatch(id);
    const next = new Match(config, { ...data, specs: specsOf(config), dir: folderOf(id) });
    if (next.over) throw new HttpError(409, 'that match is finished');
    return play(next);
  }),
  'POST /api/delete': ({ body: { id } }) => {
    const dir = folderOf(id);
    if (match?.id === id) {
      refuseWhileBusy();
      match = null;
      server.broadcast({ type: 'match', match });
    }
    rmSync(dir, { recursive: true, force: true });
    tellMatches();
  },

  'GET /api/match': ({ query }) => {
    const id = query.get('id');
    if (match?.id === id) return match.snapshot();
    const { prefix, ...data } = readMatch(id); // which would tell the layouts to come
    return { ...data, live: [] };
  },
  'GET /api/game': ({ query }) => {
    const game = query.get('game');
    const record = readMatchGame(query.get('id'), game);
    if (!record) throw new HttpError(404, `there is no game ${game} yet`);
    return record;
  },
  'GET /api/download': async ({ query, res }) => {
    const id = query.get('id');
    const file = join(folderOf(id), 'games.jgrl');
    if (!existsSync(file)) throw new HttpError(404, 'no game has been finished yet');
    res.writeHead(200, {
      'Content-Type': 'application/x-ndjson; charset=utf-8',
      'Content-Disposition': `attachment; filename="arena-${id}.jgrl"`,
    });
    await pipeline(createReadStream(file), res);
  },
  'POST /api/open-in-gui': ({ body: { id, game } }) => showInGui(id, game),
};

const server = await startAppServer({
  app: 'jieqi-arena',
  port: flags.port,
  lan: flags.lan,
  statics: pageFiles(join(HERE, 'web')),
  routes,
  onSocket: (ws) => ws.send({ type: 'match', match: match?.snapshot() ?? null }),
  idle: flags.stay ? null : { idleMs: 10000, canExit: () => !match?.busy },
});

announce(server, { title: 'Jieqi Arena', open: flags.open, size: { width: 1280, height: 860 } });

// With the window closed, the console tells how the match stands.
let said = '';
setInterval(() => {
  if (!match?.busy) return;
  const { engines, played, games, W, D, L, elo } = historyEntry(match.snapshot());
  const difference = elo === null ? '' : `  ${elo >= 0 ? '+' : ''}${elo.toFixed(1)} Elo`;
  const line = `${engines.join(' vs ')}: ${played}/${games}  W${W} D${D} L${L}${difference}`;
  if (line !== said) console.log(line);
  said = line;
}, CONSOLE_MS);

for (const signal of ['SIGINT', 'SIGTERM']) {
  process.on(signal, () => {
    match?.kill();
    process.exit(0);
  });
}
