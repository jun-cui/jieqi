// The local server: files, the API, the WebSocket, and what it refuses.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { request } from 'node:http';
import { mkdtempSync, writeFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { startAppServer, appRunning, HttpError } from '../server/app-server.js';

/** Does `work` with the server of an app of the page <p>hi</p> and a few routes, whose WebSocket echoes. */
async function withServer(options, work) {
  const dir = mkdtempSync(join(tmpdir(), 'jieqi-server-'));
  writeFileSync(join(dir, 'index.html'), '<p>hi</p>');
  const server = await startAppServer({
    app: 'test-app',
    port: 0,
    statics: [['/', dir]],
    routes: {
      'GET /api/sum': ({ query }) => ({ sum: Number(query.get('a')) + Number(query.get('b')) }),
      'POST /api/echo': async ({ body }) => body,
      'POST /api/nothing': () => {},
      'POST /api/refuse': () => {
        throw new HttpError(409, 'not now');
      },
      'POST /api/fail': () => {
        throw new Error('broken');
      },
    },
    onSocket: (ws) => ws.on('message', (m) => ws.send({ echo: m })),
    ...options,
  });
  try {
    await work(server);
  } finally {
    server.close?.();
    rmSync(dir, { recursive: true, force: true });
  }
}

/** A request as it is, whatever the address and the headers, on a connection of its own. */
function raw(port, path, { headers = {}, method = 'GET', body = '' } = {}) {
  const options = { host: '127.0.0.1', port, path, method, headers: { host: `127.0.0.1:${port}`, ...headers }, agent: false };
  return new Promise((resolve, reject) => {
    const req = request(options, (res) => {
      let text = '';
      res.on('data', (d) => {
        text += d;
      });
      res.on('end', () => resolve({ status: res.statusCode, headers: res.headers, text }));
    });
    req.on('error', reject);
    req.end(body);
  });
}
const post = (port, path, value, headers) => (
  raw(port, path, { method: 'POST', body: value === undefined ? '' : JSON.stringify(value), headers }));

test('serves files and the API', { timeout: 20000 }, () => withServer({}, async ({ port }) => {
  const page = await raw(port, '/');
  assert.equal(page.text, '<p>hi</p>');
  assert.equal(page.headers['content-type'], 'text/html; charset=utf-8');
  for (const path of ['/../../etc/passwd', '/%2e%2e/x', '/..%2f..%2fx', '/missing.js']) {
    assert.equal((await raw(port, path)).status, 404, path);
  }

  assert.deepEqual(JSON.parse((await raw(port, '/api/sum?a=2&b=3')).text), { sum: 5 });
  assert.deepEqual(JSON.parse((await post(port, '/api/echo', { a: [1, 2] })).text), { a: [1, 2] });
  assert.equal((await post(port, '/api/nothing')).text, 'null');
  assert.equal((await raw(port, '/api/echo')).status, 404, 'a route has its method');
  const refused = await post(port, '/api/refuse');
  assert.deepEqual([refused.status, refused.text], [409, '{"error":"not now"}']);
  const failed = await post(port, '/api/fail');
  assert.deepEqual([failed.status, failed.text], [500, '{"error":"broken"}']);
  for (const body of ['{ broken', '7', 'null']) assert.equal((await raw(port, '/api/echo', { method: 'POST', body })).status, 400, body);

  assert.equal(await appRunning(port, 'test-app'), true);
  assert.equal(await appRunning(port, 'another-app'), false);
}));

test('one server per app: a second one finds the first', { timeout: 20000 }, () => withServer({}, async ({ port, url }) => {
  await withServer({ port }, (second) => assert.deepEqual(second, { existing: true, port, url }));
  await withServer({ port, app: 'another-app' }, (other) => {
    assert.ok(other.port > port, 'another app takes the next free port');
  });
}));

test('answers only this computer, and refuses other sites', { timeout: 20000 }, () => withServer({}, async ({ port }) => {
  // DNS rebinding: another name for this machine is refused.
  assert.equal((await raw(port, '/', { headers: { host: `evil.example:${port}` } })).status, 403);
  // A page of another site may not change anything here.
  assert.equal((await post(port, '/api/echo', {}, { origin: 'http://evil.example' })).status, 403);
  assert.equal((await post(port, '/api/echo', {}, { origin: `http://127.0.0.1:${port}` })).status, 200);
}));

test('on the local network, only browsers that carry the key get in', { timeout: 20000 }, () => withServer({ lan: true }, async ({ port, lanUrl }) => {
  const key = new URL(lanUrl).searchParams.get('key');
  const host = `192.168.1.9:${port}`;
  assert.equal((await raw(port, '/', { headers: { host } })).status, 403);
  // As long as the key, but not in bytes.
  assert.equal((await raw(port, `/?key=${encodeURIComponent('é'.repeat(key.length))}`, { headers: { host } })).status, 403);
  const first = await raw(port, `/?key=${key}`, { headers: { host } });
  assert.equal(first.status, 200);
  const cookie = first.headers['set-cookie'][0].split(';')[0];
  assert.equal((await raw(port, '/', { headers: { host, cookie } })).status, 200);
  assert.equal((await raw(port, '/', { headers: { host, cookie: 'jieqi_key=00' } })).status, 403);
}));

test('messages of every length come back in order', { timeout: 20000 }, () => withServer({}, async ({ port }) => {
  const ws = new WebSocket(`ws://127.0.0.1:${port}/ws`);
  await new Promise((resolve, reject) => {
    ws.onopen = resolve;
    ws.onerror = reject;
  });
  const sent = ['small', 'y'.repeat(300), 'x'.repeat(200000)];
  const got = [];
  const all = new Promise((resolve) => {
    ws.onmessage = (e) => {
      got.push(JSON.parse(e.data).echo.text);
      if (got.length === sent.length) resolve();
    };
  });
  for (const text of sent) ws.send(JSON.stringify({ text }));
  await all;
  assert.deepEqual(got, sent);
  ws.close();
}));
