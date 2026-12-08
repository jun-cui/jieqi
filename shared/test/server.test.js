// The local server: files, the API, the WebSocket, and what it refuses.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { request } from 'node:http';
import { mkdtempSync, writeFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { startAppServer, sendJSON } from '../server/app-server.js';

function raw(port, path, headers = {}, method = 'GET') {
  return new Promise((resolve, reject) => {
    const req = request({ host: '127.0.0.1', port, path, method, headers: { host: `127.0.0.1:${port}`, ...headers } }, (res) => {
      let body = '';
      res.on('data', (d) => {
        body += d;
      });
      res.on('end', () => resolve({ status: res.statusCode, body }));
    });
    req.on('error', reject);
    req.end();
  });
}

test('serves files and the API, echoes over the WebSocket, and refuses other sites', { timeout: 20000 }, async () => {
  const dir = mkdtempSync(join(tmpdir(), 'jieqi-server-'));
  writeFileSync(join(dir, 'index.html'), '<p>hi</p>');
  const server = await startAppServer({
    app: 'test-app',
    port: 17900 + Math.floor(Math.random() * 80),
    statics: [['/', dir]],
    api: async (req, res, url) => {
      if (url.pathname === '/api/ping') {
        sendJSON(res, { pong: true });
        return true;
      }
      return false;
    },
    onSocket: (ws) => ws.on('message', (m) => ws.send({ echo: m })),
  });
  const port = server.port;
  try {
    assert.equal((await raw(port, '/')).body, '<p>hi</p>');
    assert.equal((await raw(port, '/../../etc/passwd')).status, 404);
    assert.deepEqual(JSON.parse((await raw(port, '/api/ping')).body), { pong: true });
    assert.equal(JSON.parse((await raw(port, '/api/hello')).body).app, 'test-app');
    // DNS rebinding: another name for this machine is refused.
    assert.equal((await raw(port, '/', { host: `evil.example:${port}` })).status, 403);
    // A page of another site may not change anything here.
    assert.equal((await raw(port, '/api/ping', { origin: 'http://evil.example' }, 'POST')).status, 403);

    const ws = new WebSocket(`ws://127.0.0.1:${port}/ws`);
    await new Promise((resolve, reject) => {
      ws.onopen = resolve;
      ws.onerror = reject;
    });
    const big = 'x'.repeat(200000);
    const sizes = ['small', 'y'.repeat(300), big];
    const got = [];
    const all = new Promise((resolve) => {
      ws.onmessage = (e) => {
        got.push(JSON.parse(e.data).echo.text);
        if (got.length === sizes.length) resolve();
      };
    });
    for (const text of sizes) ws.send(JSON.stringify({ text }));
    await all;
    assert.deepEqual(got, sizes, 'messages of every length come back in order');
    ws.close();
  } finally {
    server.close();
    rmSync(dir, { recursive: true, force: true });
  }
});
