// The local server behind each app: the page and its modules, a small JSON
// API and a WebSocket. It listens on 127.0.0.1 only, unless asked to serve the
// local network (--lan), and then only to browsers that carry its key.
//
// Pages from other sites can reach a local server too, so every request must
// name this server as its Host (which defeats DNS rebinding), and requests that
// change something must come from this server's own pages (Origin).

import { once } from 'node:events';
import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { resolve, extname, join, sep } from 'node:path';
import { networkInterfaces } from 'node:os';
import { randomBytes, timingSafeEqual } from 'node:crypto';
import { acceptWebSocket } from './websocket.js';
import { ROOT } from './files.js';

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.svg': 'image/svg+xml',
};
const MAX_BODY = 32 * 1024 * 1024;
/** How many ports are tried, from the one asked for, while other programs have them. */
const PORTS = 20;
/** How long the first page may take to open before a server without one counts as idle. */
const START_GRACE_MS = 30000;

/** What a route throws to refuse a request: the HTTP status, and why, which the page shows. */
export class HttpError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

/** What `action` gives. If it fails, what was asked for cannot be done, and its error says why (422). */
export async function attempt(action) {
  try {
    return await action();
  } catch (err) {
    throw err instanceof HttpError ? err : new HttpError(422, err.message);
  }
}

/** The folders of an app's page: its own, and the shared code and the standard's reference it imports. */
export const pageFiles = (web) => [
  ['/shared/', join(ROOT, 'shared', 'web')],
  ['/standard/', join(ROOT, 'standard', 'reference', 'src')],
  ['/', web],
];

/** Whether a server of the app named `app` answers on `port` of this machine. */
export async function appRunning(port, app, timeoutMs = 1500) {
  try {
    const res = await fetch(`http://127.0.0.1:${port}/api/hello`, {
      headers: { connection: 'close' }, // a kept one could lead the next question to a server that is gone
      signal: AbortSignal.timeout(timeoutMs),
    });
    return (await res.json()).app === app;
  } catch {
    return false;
  }
}

/**
 * Start the server.
 * @param {object} o
 * @param {string} o.app             the app's name, answered at /api/hello
 * @param {number} o.port            preferred port; the next free one is used if it is taken, any
 *                                   free one for 0
 * @param {boolean} [o.lan]          also serve the local network, with a key
 * @param {Array<[string, string]>} o.statics   [url prefix, folder] pairs
 * @param {Object<string, Function>} [o.routes]  the API, by method and path ('POST /api/start'): each
 *                                   route gets { body, query, req, res } and gives the JSON value to
 *                                   answer with, or answers `res` itself
 * @param {Function} [o.onSocket]    (ws) => void for each WebSocket
 * @param {{idleMs: number, canExit?: Function}} [o.idle]
 *                                   exit when no page has been open for idleMs, if canExit allows it
 * @returns {Promise<{port, url, lanUrl?, existing?, broadcast?, close?}>}  `existing`: this app's
 *                                   server was running at `url` already, and no other is started
 */
export async function startAppServer({ app, port: wanted, lan = false, statics, routes = {}, onSocket, idle = null }) {
  const access = new Access(lan);
  const sendFile = fileServer(statics);
  const clients = new Set();
  let lastSeen = Date.now() + START_GRACE_MS;

  async function answer(req, res, url) {
    const request = `${req.method} ${url.pathname}`;
    if (request === 'GET /api/hello') sendJSON(res, { app });
    else if (url.pathname.startsWith('/api/')) {
      const route = routes[request];
      if (!route) throw new HttpError(404, `no such request: ${request}`);
      const body = req.method === 'POST' ? await readJSON(req) : {};
      const value = await route({ body, query: url.searchParams, req, res });
      if (!res.headersSent) sendJSON(res, value ?? null);
    } else if (req.method !== 'GET' || !(await sendFile(res, url.pathname))) throw new HttpError(404, 'not found');
  }

  const server = createServer(async (req, res) => {
    const { url, refusal } = access.check(req);
    if (refusal) {
      res.writeHead(403, { 'Content-Type': 'text/plain; charset=utf-8' }).end(refusal);
      return;
    }
    if (access.isKey(url.searchParams.get('key'))) res.setHeader('Set-Cookie', access.cookie);
    try {
      await answer(req, res, url);
    } catch (err) {
      if (res.headersSent) res.end();
      else sendJSON(res, { error: err.message }, err instanceof HttpError ? err.status : 500);
    }
  });

  server.on('upgrade', (req, socket, head) => {
    const { url, refusal } = access.check(req);
    if (refusal || url.pathname !== '/ws') {
      socket.end('HTTP/1.1 403 Forbidden\r\n\r\n');
      return;
    }
    const ws = acceptWebSocket(req, socket, head);
    if (!ws) return;
    clients.add(ws);
    ws.on('close', () => {
      clients.delete(ws);
      lastSeen = Date.now();
    });
    onSocket?.(ws);
  });

  const { port, existing } = await listen(server, { host: lan ? '0.0.0.0' : '127.0.0.1', port: wanted, app });
  const url = `http://127.0.0.1:${port}/`;
  if (existing) return { existing, port, url };
  access.port = port;

  if (idle) {
    setInterval(() => {
      if (!clients.size && Date.now() - lastSeen > idle.idleMs && (idle.canExit?.() ?? true)) process.exit(0);
    }, 1000).unref();
  }

  const lanHost = lan ? lanAddress() : null;
  return {
    port,
    url,
    lanUrl: lanHost ? `http://${lanHost}:${port}/?key=${access.key}` : null,
    broadcast(msg) {
      const text = JSON.stringify(msg);
      for (const c of clients) c.send(text);
    },
    close() {
      for (const c of clients) c.close();
      server.close();
    },
  };
}

/** Who may use the server: its own pages on this computer and, with `lan`, browsers that carry the key. */
class Access {
  constructor(lan) {
    this.port = null; // once the server listens
    this.key = lan ? randomBytes(12).toString('hex') : null;
  }

  /** What a browser that came with the key is given, so that it carries it from then on. */
  get cookie() {
    return `jieqi_key=${this.key}; Path=/; HttpOnly; SameSite=Strict; Max-Age=31536000`;
  }

  isKey(text) {
    if (!this.key || !text) return false;
    const [given, key] = [Buffer.from(text), Buffer.from(this.key)];
    return given.length === key.length && timingSafeEqual(given, key);
  }

  /** The address a request asks for, as { url }, or why it is refused, as { refusal }. */
  check(req) {
    const url = URL.parse(req.url, 'http://local');
    if (!url) return { refusal: 'this is not an address' };
    const { host = '', origin, upgrade, cookie = '' } = req.headers;
    const local = ['127.0.0.1', 'localhost', '[::1]'].some((name) => host === `${name}:${this.port}`);
    if (!local) {
      if (!this.key) return { refusal: 'this server only answers on 127.0.0.1' };
      const carried = /(?:^|;\s*)jieqi_key=([0-9a-f]+)/.exec(cookie)?.[1];
      if (!this.isKey(carried) && !this.isKey(url.searchParams.get('key'))) {
        return { refusal: 'open the address with its key, as the server printed it' };
      }
    }
    const changes = req.method !== 'GET' || upgrade;
    if (changes && origin && origin !== `http://${host}`) return { refusal: 'requests from other sites are refused' };
    return { url };
  }
}

/** Answers with the files of `statics`: the first folder whose prefix a path has and that holds the file. */
function fileServer(statics) {
  const folders = statics.map(([prefix, dir]) => [prefix, resolve(dir)]);
  return async (res, pathname) => {
    const path = pathname.endsWith('/') ? `${pathname}index.html` : pathname;
    for (const [prefix, dir] of folders) {
      if (!path.startsWith(prefix)) continue;
      const file = join(dir, path.slice(prefix.length));
      if (!file.startsWith(dir + sep)) continue;
      let body;
      try {
        body = await readFile(file);
      } catch {
        continue; // not in this folder
      }
      res.writeHead(200, {
        'Content-Type': MIME[extname(file)] ?? 'application/octet-stream',
        'Cache-Control': 'no-cache',
        'X-Content-Type-Options': 'nosniff',
      });
      res.end(body);
      return true;
    }
    return false;
  };
}

function sendJSON(res, value, status = 200) {
  res.writeHead(status, { 'Content-Type': 'application/json; charset=utf-8', 'Cache-Control': 'no-store' });
  res.end(JSON.stringify(value));
}

/** The JSON object a request carries; an empty one if it carries nothing. */
async function readJSON(req) {
  const chunks = [];
  let size = 0;
  for await (const chunk of req) {
    size += chunk.length;
    if (size > MAX_BODY) throw new HttpError(413, 'request too large');
    chunks.push(chunk);
  }
  if (!size) return {};
  let value;
  try {
    value = JSON.parse(Buffer.concat(chunks).toString());
  } catch {
    // answered below
  }
  if (typeof value !== 'object' || value === null) throw new HttpError(400, 'the request is not JSON');
  return value;
}

/**
 * Listens on `port`, or on the next free one if another program has it. Gives the port, and whether
 * this app's server was `existing` there already, in which case `server` listens nowhere.
 */
async function listen(server, { host, port, app }) {
  for (let p = port; p < port + PORTS; p++) {
    server.listen(p, host);
    try {
      await once(server, 'listening');
      return { port: server.address().port, existing: false };
    } catch (err) {
      // Windows keeps some ports to itself, and says so with EACCES.
      if (err.code !== 'EADDRINUSE' && err.code !== 'EACCES') throw err;
    }
    if (await appRunning(p, app)) return { port: p, existing: true };
  }
  throw new Error(`no free port from ${port} to ${port + PORTS - 1}`);
}

/** This computer's address on the local network, or null. */
function lanAddress() {
  const all = Object.values(networkInterfaces()).flat();
  return all.find((a) => a.family === 'IPv4' && !a.internal)?.address ?? null;
}
