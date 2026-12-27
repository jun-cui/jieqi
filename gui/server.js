#!/usr/bin/env node
// Jieqi GUI: the local server. It serves the page and runs the engines the page asks for, one
// process per engine panel, for as long as the page is open.
//
//   node gui/server.js [--port 7700] [--no-open] [--stay] [--lan] [--settings=FILE] [--path=PATH]
//
// The window it opens is the app; when the last window closes, the server exits. --settings keeps
// the settings elsewhere, for a server to test with, and --path opens another address of the page.

import { availableParallelism } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { HttpError, attempt, pageFiles, startAppServer } from '../shared/server/app-server.js';
import { readNetwork } from '../shared/server/engine-files.js';
import { EngineRegistry } from '../shared/server/engines.js';
import { readJSONObject, readMatchGame, writeJSONFile } from '../shared/server/files.js';
import { announce, openAppWindow, parseFlags } from '../shared/server/launch.js';
import { browse } from './browse.js';
import { EngineHost } from './engine-host.js';

const HERE = dirname(fileURLToPath(import.meta.url));
const LOOPBACK = ['127.0.0.1', '::1', '::ffff:127.0.0.1'];
const flags = parseFlags(process.argv.slice(2), { port: 7700 });
const SETTINGS = flags.values.settings || join(HERE, 'settings.json');
const registry = new EngineRegistry({ host: { name: 'Jieqi GUI' } });
const host = new EngineHost(registry);

/** The window's size and place when it was last used (web/window.js), to open it so again. */
const lastWindow = () => readJSONObject(SETTINGS).window ?? undefined;

/** One game of an arena match, from the match's records. */
function arenaGame(match, game) {
  const record = readMatchGame(match, game);
  if (!record) throw new HttpError(404, `there is no game ${game} of a match ${match} yet`);
  return record;
}

const routes = {
  'GET /api/system': () => ({ cores: availableParallelism() }),

  'GET /api/settings': () => readJSONObject(SETTINGS),
  'POST /api/settings': ({ body }) => writeJSONFile(SETTINGS, { ...readJSONObject(SETTINGS), ...body }),

  'GET /api/engines': () => registry.list(),
  'POST /api/engines/hello': ({ body }) => attempt(() => registry.hello(body.id)),
  'POST /api/engines/add': ({ body }) => attempt(() => {
    registry.add(body);
    return registry.list();
  }),
  'POST /api/engines/remove': ({ body }) => attempt(() => {
    registry.remove(body.id);
    return registry.list();
  }),
  // Every engine panel asks every few seconds: with a new build or network it starts its engine again.
  'POST /api/engine-files': ({ body: { id, network } }) => attempt(() => registry.files(id, { network })),

  'GET /api/networks': () => registry.networks(),
  'POST /api/network-info': ({ body }) => {
    const network = readNetwork(String(body.path));
    if (!network) throw new HttpError(422, `${body.path} is not a network file`);
    return network;
  },
  'POST /api/browse': async ({ body: { kind, start }, req }) => {
    // A phone on the local network would never see the dialog.
    if (!LOOPBACK.includes(req.socket.remoteAddress)) throw new HttpError(403, 'Browsing works on the computer running Jieqi');
    if (process.platform !== 'win32') throw new HttpError(501, 'Browsing needs Windows: type the path instead');
    return { path: await browse(kind, dirname(start || '')) };
  },

  'GET /api/arena-game': ({ query }) => arenaGame(query.get('match'), query.get('game')),
  // From the arena: shows one of its games in the window that is open, or in a new one.
  'POST /api/show-arena-game': ({ body: { match, game } }) => {
    arenaGame(match, game);
    if (host.page) host.page.send({ op: 'open-arena-game', match, game });
    else openAppWindow(`${server.url}?${new URLSearchParams({ match, game })}`, lastWindow());
  },
};

const server = await startAppServer({
  app: 'jieqi-gui',
  port: flags.port,
  lan: flags.lan,
  statics: pageFiles(join(HERE, 'web')),
  routes,
  onSocket: (ws) => host.connect(ws),
  idle: flags.stay ? null : { idleMs: 8000 },
});

announce(server, { title: 'Jieqi GUI', open: flags.open, path: flags.values.path, size: lastWindow() });
if (!flags.stay) console.log('It closes by itself when its last window closes.');
