// The WebSocket server, frame by frame (RFC 6455).

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { connect } from 'node:net';
import { once } from 'node:events';
import { acceptWebSocket } from '../server/websocket.js';

const CONTINUATION = 0x0;
const TEXT = 0x1;
const CLOSE = 0x8;
const PING = 0x9;
const PONG = 0xa;

/** A frame as a browser sends it: masked, unless told otherwise. */
function frame(opcode, data, { fin = true, masked = true } = {}) {
  const payload = Buffer.from(data);
  const n = payload.length;
  const head = Buffer.alloc(n < 126 ? 2 : 10);
  head[0] = (fin ? 0x80 : 0) | opcode;
  head[1] = (masked ? 0x80 : 0) | (n < 126 ? n : 127);
  if (n >= 126) head.writeBigUInt64BE(BigInt(n), 2);
  if (!masked) return Buffer.concat([head, payload]);
  const mask = Buffer.from([1, 2, 3, 4]);
  return Buffer.concat([head, mask, payload.map((byte, i) => byte ^ mask[i & 3])]);
}

/** Sends `frames` to a server, and gives the messages it understood and the frames it sent `back`. */
async function converse(frames) {
  const messages = [];
  const server = createServer();
  server.on('upgrade', (req, socket, head) => {
    acceptWebSocket(req, socket, head).on('message', (m) => messages.push(m));
  });
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  const socket = connect(server.address().port, '127.0.0.1');
  try {
    return { back: await answers(socket, frames), messages };
  } finally {
    socket.destroy();
    server.close();
  }
}

/** Opens a WebSocket on `socket`, sends `frames` and closes it. Gives what came back: [opcode, text or close code] each. */
async function answers(socket, frames) {
  socket.write('GET /ws HTTP/1.1\r\nHost: x\r\nConnection: Upgrade\r\nUpgrade: websocket\r\n'
    + 'Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n');
  let got = Buffer.concat([(await once(socket, 'data'))[0]]);
  const end = got.indexOf('\r\n\r\n') + 4;
  // The example of RFC 6455, section 1.3.
  assert.match(got.toString('latin1', 0, end), /Sec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK\+xOo=\r\n/);
  got = got.subarray(end);
  socket.on('data', (d) => {
    got = Buffer.concat([got, d]);
  });
  socket.on('error', () => {}); // it may hang up while we still send
  for (const f of frames) socket.write(f);
  socket.write(frame(CLOSE, ''));
  await once(socket, 'close');
  const back = [];
  while (got.length) {
    const [opcode, n] = [got[0] & 0x0f, got[1]];
    back.push([opcode, opcode === CLOSE ? got.readUInt16BE(2) : got.toString('utf8', 2, 2 + n)]);
    got = got.subarray(2 + n);
  }
  return back;
}

test('a message in several frames is one message, with a ping in between answered', { timeout: 20000 }, async () => {
  const { messages, back } = await converse([
    frame(TEXT, '{"a":', { fin: false }), frame(PING, 'hey'), frame(CONTINUATION, '[1,', { fin: false }), frame(CONTINUATION, '2]}'),
    frame(TEXT, '"not cut"'), frame(TEXT, 'not JSON'),
  ]);
  assert.deepEqual(messages, [{ a: [1, 2] }, 'not cut']);
  assert.deepEqual(back, [[PONG, 'hey'], [CLOSE, 1000]]);
});

test('frames that break the protocol close the connection', { timeout: 20000 }, async () => {
  const wrong = {
    'a continuation of nothing': [frame(CONTINUATION, '1')],
    'a message inside another': [frame(TEXT, '[1,', { fin: false }), frame(TEXT, '2')],
    'an unmasked frame': [frame(TEXT, '1', { masked: false })],
    'an unknown kind of frame': [frame(0x3, '1')],
  };
  for (const [what, frames] of Object.entries(wrong)) {
    const { messages, back } = await converse([...frames, frame(TEXT, '"after"')]);
    assert.deepEqual(messages, [], what);
    assert.deepEqual(back, [[CLOSE, 1002]], what);
  }
});

test('a message may be 32 MB, in one frame or in many', { timeout: 20000 }, async () => {
  const half = Buffer.alloc(17 * 1024 * 1024, 0x20);
  const inOne = frame(TEXT, '');
  inOne[1] = 0x80 | 127; // a length to follow: 33 MB
  const length = Buffer.alloc(8);
  length.writeBigUInt64BE(33n * 1024n * 1024n);
  assert.deepEqual((await converse([Buffer.concat([inOne.subarray(0, 2), length, inOne.subarray(2)])])).back, [[CLOSE, 1009]]);
  assert.deepEqual((await converse([frame(TEXT, half, { fin: false }), frame(CONTINUATION, half)])).back, [[CLOSE, 1009]]);
});
