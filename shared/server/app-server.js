// The local server behind each app: the page and its modules, a small JSON
// API and a WebSocket. It listens on 127.0.0.1 only, unless asked to serve the
// local network (--lan), and then only to browsers that carry its key.
//
// Pages from other sites can reach a local server too, so every request must
// name this server as its Host (which defeats DNS rebinding), and requests that
// change something must come from this server's own pages (Origin).

import { createServer, get } from 'node:http';
import { readFile, stat } from 'node:fs/promises';
import { resolve, extname, join, sep } from 'node:path';
import { networkInterfaces } from 'node:os';
import { randomBytes, timingSafeEqual } from 'node:crypto';
import { acceptWebSocket } from './websocket.js';
import { ROOT } from './files.js';

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.ico': 'image/x-icon',
  '.woff2': 'font/woff2',
  '.txt': 'text/plain; charset=utf-8',
  '.webmanifest': 'application/manifest+json',
};

export class HttpError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

export function sendJSON(res, value, status = 200) {
  const body = JSON.stringify(value);
  res.writeHead(status, { 'Content-Type': 'application/json; charset=utf-8', 'Cache-Control': 'no-store' });
  res.end(body);
}

export async function readJSON(req, limit = 32 * 1024 * 1024) {
  const chunks = [];
  let size = 0;
  for await (const c of req) {
    size += c.length;
    if (size > limit) throw new HttpError(413, 'request too large');
    chunks.push(c);
  }
  if (!size) return {};
  try {
    return JSON.parse(Buffer.concat(chunks).toString('utf8'));
  } catch {
    throw new HttpError(400, 'the request is not JSON');
  }
}

/** The folders of an app's page: its own, and the shared code and the standard's reference it imports. */
export const pageFiles = (web) => [
  ['/shared/', join(ROOT, 'shared', 'web')],
  ['/standard/', join(ROOT, 'standard', 'reference', 'src')],
  ['/', web],
];

/** Whether a server of the app named `app` answers on `port` of this machine. */
export function appRunning(port, app, timeoutMs = 1500) {
  return new Promise((done) => {
    const req = get({ host: '127.0.0.1', port, path: '/api/hello', timeout: timeoutMs, headers: { host: `127.0.0.1:${port}` } }, (res) => {
      let body = '';
      res.on('data', (d) => {
        body += d;
      });
      res.on('end', () => {
        try {
          done(JSON.parse(body).app === app);
        } catch {
          done(false);
        }
      });
    });
    req.on('error', () => done(false));
    req.on('timeout', () => {
      req.destroy();
      done(false);
    });
  });
}

function lanAddress() {
  for (const list of Object.values(networkInterfaces())) {
    for (const a of list ?? []) if (a.family === 'IPv4' && !a.internal) return a.address;
  }
  return null;
}

/**
 * Start the server.
 * @param {object} o
 * @param {string} o.app             the app's name, answered at /api/hello
 * @param {number} o.port            preferred port; the next free one is used if it is taken
 * @param {boolean} [o.lan]          also serve the local network, with a key
 * @param {Array<[string, string]>} o.statics   [url prefix, folder] pairs
 * @param {Function} [o.api]         async (req, res, url) => true if it answered
 * @param {Function} [o.onSocket]    (ws, req) => void for each WebSocket
 * @param {{idleMs: number, startGraceMs?: number, canExit?: Function, onExit?: Function}} [o.idle]
 *                                   exit when no page has been open for idleMs (after a grace
 *                                   period at the start, 20 s by default), if canExit allows it
 * @returns {Promise<{url, lanUrl?, port, existing?, broadcast, clients}>}
 */
export async function startAppServer({ app, port, lan = false, statics, api, onSocket, idle = null }) {
  const key = lan ? randomBytes(12).toString('hex') : null;
  const clients = new Set();
  let lastSeen = Date.now();
  let actualPort = port;

  const loopback = () => new Set([`127.0.0.1:${actualPort}`, `localhost:${actualPort}`, `[::1]:${actualPort}`]);
  const cookieKey = (req) => /(?:^|;\s*)jieqi_key=([0-9a-f]+)/.exec(req.headers.cookie ?? '')?.[1];
  const sameKey = (a) => !!a && a.length === key.length && timingSafeEqual(Buffer.from(a), Buffer.from(key));

  /** null when the request may go on; otherwise why not. */
  function refuse(req, url) {
    const host = req.headers.host ?? '';
    const local = loopback().has(host);
    if (!local && !lan) return 'this server only answers on 127.0.0.1';
    if (!local && !sameKey(cookieKey(req)) && !sameKey(url.searchParams.get('key'))) return 'open the address with its key, as the server printed it';
    if (req.method !== 'GET' || req.headers.upgrade) {
      const origin = req.headers.origin;
      if (origin && origin !== `http://${host}`) return 'requests from other sites are refused';
    }
    return null;
  }

  const roots = statics.map(([prefix, dir]) => [prefix, resolve(dir)]);
  async function serveStatic(res, pathname) {
    for (const [prefix, dir] of roots) {
      if (!pathname.startsWith(prefix)) continue;
      let rel = pathname.slice(prefix.length);
      if (rel === '' || rel.endsWith('/')) rel += 'index.html';
      const file = resolve(dir, '.' + sep + rel);
      if (file !== dir && !file.startsWith(dir + sep)) continue;
      try {
        const info = await stat(file);
        if (!info.isFile()) continue;
        const body = await readFile(file);
        res.writeHead(200, {
          'Content-Type': MIME[extname(file).toLowerCase()] ?? 'application/octet-stream',
          'Cache-Control': 'no-cache',
          'X-Content-Type-Options': 'nosniff',
        });
        res.end(body);
        return true;
      } catch {
        // not in this folder; try the next
      }
    }
    return false;
  }

  const server = createServer(async (req, res) => {
    let url;
    try {
      url = new URL(req.url, 'http://local');
    } catch {
      res.writeHead(400).end();
      return;
    }
    const why = refuse(req, url);
    if (why) {
      res.writeHead(403, { 'Content-Type': 'text/plain; charset=utf-8' }).end(why);
      return;
    }
    if (lan && url.searchParams.get('key') && sameKey(url.searchParams.get('key'))) {
      res.setHeader('Set-Cookie', `jieqi_key=${key}; Path=/; HttpOnly; SameSite=Strict; Max-Age=31536000`);
    }
    try {
      if (url.pathname === '/api/hello') {
        sendJSON(res, { app, pid: process.pid });
        return;
      }
      if (url.pathname.startsWith('/api/')) {
        if (api && (await api(req, res, url))) return;
        throw new HttpError(404, `no such request: ${url.pathname}`);
      }
      if (req.method !== 'GET' && req.method !== 'HEAD') throw new HttpError(405, 'method not allowed');
      let pathname;
      try {
        pathname = decodeURIComponent(url.pathname);
      } catch {
        throw new HttpError(400, 'bad path');
      }
      if (await serveStatic(res, pathname)) return;
      throw new HttpError(404, 'not found');
    } catch (err) {
      if (res.headersSent) {
        res.end();
        return;
      }
      const status = err instanceof HttpError ? err.status : 500;
      sendJSON(res, { error: err.message ?? String(err) }, status);
    }
  });

  server.on('upgrade', (req, socket, head) => {
    let url;
    try {
      url = new URL(req.url, 'http://local');
    } catch {
      socket.destroy();
      return;
    }
    const why = refuse(req, url);
    if (why || url.pathname !== '/ws') {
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
    onSocket?.(ws, req);
  });

  // Find a port: ours if free, or the server of this app that already holds it.
  for (let attempt = 0; attempt < 20; attempt++) {
    actualPort = port + attempt;
    const result = await new Promise((done) => {
      const onError = (err) => done(err);
      server.once('error', onError);
      server.listen(actualPort, lan ? '0.0.0.0' : '127.0.0.1', () => {
        server.off('error', onError);
        done(null);
      });
    });
    if (!result) break;
    if (result.code !== 'EADDRINUSE') throw result;
    if (await appRunning(actualPort, app)) return { existing: true, port: actualPort, url: `http://127.0.0.1:${actualPort}/` };
    if (attempt === 19) throw new Error(`no free port from ${port} to ${port + 19}`);
  }

  if (idle) {
    lastSeen = Date.now() + (idle.startGraceMs ?? 20000);
    const timer = setInterval(() => {
      if (clients.size === 0 && Date.now() - lastSeen > idle.idleMs && (idle.canExit?.() ?? true)) {
        clearInterval(timer);
        idle.onExit?.();
        process.exit(0);
      }
    }, 1000);
    timer.unref?.();
  }

  const lanHost = lan ? lanAddress() : null;
  return {
    port: actualPort,
    url: `http://127.0.0.1:${actualPort}/`,
    lanUrl: lan && lanHost ? `http://${lanHost}:${actualPort}/?key=${key}` : null,
    clients,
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
