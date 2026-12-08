#!/usr/bin/env node
// Jieqi GUI: the local server. It serves the page and runs the engines the page
// asks for, one process per engine panel, for as long as the page is open.
//
//   node gui/server.js [--port 7700] [--no-open] [--stay] [--lan]
//
// The window it opens is the app; when the last window closes, the server exits.
// One window is active at a time: the newest. Older ones lose their engines and
// say so, so that two windows never fight over the processor.

import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { existsSync } from 'node:fs';
import { availableParallelism } from 'node:os';
import { spawn } from 'node:child_process';
import { startAppServer, sendJSON, readJSON, HttpError, pageFiles } from '../shared/server/app-server.js';
import { EngineRegistry, readNetwork, filesOf } from '../shared/server/engines.js';
import { EngineProcess } from '../shared/server/engine-process.js';
import { ROOT, isMatchId, readJSONObject, readMatchGame, writeJSONFile } from '../shared/server/files.js';
import { announce, openAppWindow, parseFlags } from '../shared/server/launch.js';

const HERE = dirname(fileURLToPath(import.meta.url));
// --settings=FILE keeps the settings elsewhere (a test server, say); --path=… opens the page there.
const flags = parseFlags(process.argv.slice(2), { port: 7700 });
const SETTINGS = flags.values.settings || join(HERE, 'settings.json');
const registry = new EngineRegistry({ host: { name: 'Jieqi GUI' } });

/** The window's size and place when it was last used (gui/web/window.js), to open it so again. */
function lastWindow() {
  const place = readJSONObject(SETTINGS).window;
  return place?.width > 0 && place?.height > 0 ? place : undefined;
}

/** One game of an arena match, read from the match's records. */
function arenaGame(match, game) {
  if (!isMatchId(match)) throw new HttpError(400, 'bad match name');
  const n = Number(game);
  if (!Number.isInteger(n) || n < 1) throw new HttpError(400, 'bad game number');
  const record = readMatchGame(match, n);
  if (!record) throw new HttpError(404, `game ${n} of match ${match} has not been played yet`);
  return record;
}

const BROWSE = {
  network: { title: 'Choose a network', filter: 'Networks (*.jnn;*.jzn)|*.jnn;*.jzn|All files (*.*)|*.*', start: join(ROOT, 'runs') },
  program: { title: 'Choose an engine program', filter: 'Programs (*.exe)|*.exe|All files (*.*)|*.*', start: join(ROOT, 'engines') },
};

/**
 * A file chosen in Windows' own Open dialog, which opens in front of the app; null if cancelled.
 * Only for the computer the server runs on: a phone on --lan would never see the dialog.
 */
function browse(kind, start) {
  const what = BROWSE[kind];
  if (!what) throw new HttpError(400, 'browse for a network or a program');
  if (process.platform !== 'win32') throw new HttpError(501, 'Browsing needs Windows: type the path instead');
  const script = [
    "$ProgressPreference = 'SilentlyContinue'",
    '[Console]::OutputEncoding = [Text.Encoding]::UTF8',
    'Add-Type -AssemblyName System.Windows.Forms',
    '$owner = New-Object System.Windows.Forms.Form',
    '$owner.TopMost = $true; $owner.ShowInTaskbar = $false; $owner.StartPosition = "Manual"',
    '$owner.Location = New-Object System.Drawing.Point(-3000, -3000); $owner.Size = New-Object System.Drawing.Size(1, 1)',
    '$owner.Show(); $owner.Activate()',
    '$d = New-Object System.Windows.Forms.OpenFileDialog',
    '$d.Title = $env:JQ_TITLE; $d.Filter = $env:JQ_FILTER; $d.InitialDirectory = $env:JQ_START',
    'if ($d.ShowDialog($owner) -eq [System.Windows.Forms.DialogResult]::OK) { [Console]::Out.Write($d.FileName) }',
    '$owner.Close()',
  ].join('\n');
  const dir = start && existsSync(start) ? start : what.start;
  return new Promise((done, fail) => {
    const encoded = Buffer.from(script, 'utf16le').toString('base64');
    // Its stderr is not read, so it must not be a pipe: PowerShell's progress records would fill
    // it and block the dialog before it opens.
    const ps = spawn('powershell.exe', ['-NoProfile', '-NonInteractive', '-STA', '-EncodedCommand', encoded], {
      env: { ...process.env, JQ_TITLE: what.title, JQ_FILTER: what.filter, JQ_START: dir },
      stdio: ['ignore', 'pipe', 'ignore'],
      windowsHide: true,
    });
    let out = '';
    ps.stdout.on('data', (d) => {
      out += d;
    });
    ps.on('error', (err) => fail(new HttpError(500, `could not open the dialog: ${err.message}`)));
    ps.on('exit', () => done(out.trim() || null));
  });
}

const local = (req) => ['127.0.0.1', '::1', '::ffff:127.0.0.1'].includes(req.socket.remoteAddress);

async function api(req, res, url) {
  const route = `${req.method} ${url.pathname}`;
  switch (route) {
    case 'GET /api/settings':
      sendJSON(res, readJSONObject(SETTINGS));
      return true;
    case 'POST /api/settings': {
      const next = { ...readJSONObject(SETTINGS), ...(await readJSON(req)) };
      writeJSONFile(SETTINGS, next);
      sendJSON(res, next);
      return true;
    }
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
    case 'POST /api/engines/add': {
      const body = await readJSON(req);
      try {
        const id = registry.add(body);
        await registry.hello(id).catch(() => null);
        sendJSON(res, { id, engines: registry.list() });
      } catch (err) {
        throw new HttpError(422, err.message);
      }
      return true;
    }
    case 'POST /api/engines/update':
    case 'POST /api/engines/remove': {
      const body = await readJSON(req);
      try {
        if (route.endsWith('update')) registry.update(body.id, body);
        else registry.remove(body.id);
      } catch (err) {
        throw new HttpError(422, err.message);
      }
      sendJSON(res, registry.list());
      return true;
    }
    case 'GET /api/networks':
      sendJSON(res, registry.networks());
      return true;
    case 'POST /api/network-info': {
      const { path } = await readJSON(req);
      const info = path ? readNetwork(String(path)) : null;
      if (!info) throw new HttpError(422, `${path} is not a network file`);
      sendJSON(res, info);
      return true;
    }
    case 'POST /api/engine-files': {
      // Each panel asks every few seconds: a new build or network makes it restart its engine.
      const { id, network } = await readJSON(req);
      try {
        sendJSON(res, registry.files(String(id ?? ''), { network }));
      } catch (err) {
        throw new HttpError(404, err.message);
      }
      return true;
    }
    case 'POST /api/browse': {
      if (!local(req)) throw new HttpError(403, 'Browsing works on the computer running Jieqi');
      const { kind, start } = await readJSON(req);
      sendJSON(res, { path: await browse(String(kind), start ? dirname(String(start)) : null) });
      return true;
    }
    case 'GET /api/arena-game':
      sendJSON(res, arenaGame(url.searchParams.get('match') ?? '', url.searchParams.get('game')));
      return true;
    case 'GET /api/system':
      sendJSON(res, { cores: availableParallelism() });
      return true;
    case 'POST /api/show-arena-game': {
      // From the arena: open one of its games in the window that is open, or in a new one.
      const { match, game } = await readJSON(req);
      arenaGame(String(match ?? ''), game);
      if (active) {
        active.send({ op: 'open-arena-game', match, game });
        sendJSON(res, { shown: 'window' });
      } else {
        openAppWindow(`${server.url}?match=${encodeURIComponent(match)}&game=${encodeURIComponent(game)}`, lastWindow());
        sendJSON(res, { shown: 'new' });
      }
      return true;
    }
    default:
      return false;
  }
}

/** The window in charge, and each window's engines. */
let active = null;
const pages = new Map();

function endEngines(procs) {
  for (const p of procs.values()) p.quit(500);
  procs.clear();
}

/** A page's engines: spawned on request, ended when the page goes or another window takes over. */
function onSocket(ws) {
  const procs = new Map();
  pages.set(ws, procs);
  for (const [other, theirs] of pages) {
    if (other === ws) continue;
    endEngines(theirs);
    other.send({ op: 'inactive' });
  }
  active = ws;
  let next = 1;
  ws.on('message', (m) => {
    if (m.op === 'spawn') {
      if (active !== ws) {
        ws.send({ op: 'spawn-error', ref: m.ref, error: 'Jieqi is open in another window' });
        return;
      }
      let proc;
      let spec;
      try {
        spec = registry.spec(m.id, { network: m.network });
        proc = new EngineProcess(spec, { label: m.id });
      } catch (err) {
        ws.send({ op: 'spawn-error', ref: m.ref, error: err.message });
        return;
      }
      proc.keepQueue = false;
      const handle = next++;
      procs.set(handle, proc);
      proc.on('message', (msg) => ws.send({ op: 'engine', handle, kind: 'message', msg }));
      proc.on('invalid', (line) => ws.send({ op: 'engine', handle, kind: 'stderr', text: `not a JEP message: ${line.slice(0, 200)}\n` }));
      proc.on('stderr', (text) => ws.send({ op: 'engine', handle, kind: 'stderr', text }));
      proc.on('exit', ({ code, error }) => {
        procs.delete(handle);
        ws.send({ op: 'engine', handle, kind: 'exit', code, error });
      });
      // What it was started with, to check against what it says it loaded, and to tell later
      // when a new build or network is there.
      ws.send({ op: 'spawned', ref: m.ref, handle, files: filesOf(spec.program, spec.network) });
    } else if (m.op === 'send') {
      procs.get(m.handle)?.send(m.msg);
    } else if (m.op === 'kill') {
      const p = procs.get(m.handle);
      procs.delete(m.handle);
      p?.quit(500);
    }
  });
  ws.on('close', () => {
    endEngines(procs);
    pages.delete(ws);
    if (active === ws) active = null;
  });
}

const server = await startAppServer({
  app: 'jieqi-gui',
  port: flags.port,
  lan: flags.lan,
  statics: pageFiles(join(HERE, 'web')),
  api,
  onSocket,
  idle: flags.stay ? null : { idleMs: 8000, startGraceMs: 30000 },
});

announce(server, { title: 'Jieqi GUI', open: flags.open, path: flags.values.path, size: lastWindow() });
if (!flags.stay) console.log('It closes by itself when its last window closes.');
