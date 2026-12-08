// A small WebSocket server (RFC 6455): JSON text messages both ways, ping and
// pong, close. It is all a page needs to talk to its own local server, so the
// apps run on Node alone, with nothing to install.

import { createHash } from 'node:crypto';
import { EventEmitter } from 'node:events';

const GUID = '258EAFA5-E914-47DA-95CA-C5AB0DC85B11';
const MAX_MESSAGE = 32 * 1024 * 1024;

/** Answer an HTTP upgrade request. Returns the connection, or null if the request was not a WebSocket one. */
export function acceptWebSocket(req, socket, head) {
  const key = req.headers['sec-websocket-key'];
  if (!key || String(req.headers.upgrade).toLowerCase() !== 'websocket') {
    socket.end('HTTP/1.1 400 Bad Request\r\n\r\n');
    return null;
  }
  const accept = createHash('sha1').update(key + GUID).digest('base64');
  socket.write(
    'HTTP/1.1 101 Switching Protocols\r\n'
    + 'Upgrade: websocket\r\n'
    + 'Connection: Upgrade\r\n'
    + `Sec-WebSocket-Accept: ${accept}\r\n\r\n`,
  );
  const ws = new WebSocketConnection(socket);
  if (head?.length) ws._data(head);
  return ws;
}

export class WebSocketConnection extends EventEmitter {
  constructor(socket) {
    super();
    this.socket = socket;
    this.buffer = Buffer.alloc(0);
    this.fragments = null;
    this.open = true;
    socket.setNoDelay(true);
    socket.on('data', (d) => this._data(d));
    socket.on('close', () => this._closed());
    socket.on('error', () => this._closed());
    // Notice a peer that went away without closing (a phone that lost the network).
    this.heartbeat = setInterval(() => {
      if (this.awaitingPong) {
        this.socket.destroy();
        return;
      }
      this.awaitingPong = true;
      this._write(0x9, Buffer.alloc(0));
    }, 30000);
    this.heartbeat.unref?.();
  }

  /** Send a JSON value (or a string as it is). */
  send(value) {
    if (!this.open) return;
    this._write(0x1, Buffer.from(typeof value === 'string' ? value : JSON.stringify(value), 'utf8'));
  }

  /** Bytes waiting to be written: a slow reader shows here. */
  get backlog() {
    return this.socket.writableLength;
  }

  close(code = 1000) {
    if (!this.open) return;
    const body = Buffer.alloc(2);
    body.writeUInt16BE(code);
    this._write(0x8, body);
    this.socket.end();
    this._closed();
  }

  _write(opcode, data) {
    if (this.socket.destroyed) return;
    const n = data.length;
    let header;
    if (n < 126) header = Buffer.from([0x80 | opcode, n]);
    else if (n < 65536) {
      header = Buffer.alloc(4);
      header[0] = 0x80 | opcode;
      header[1] = 126;
      header.writeUInt16BE(n, 2);
    } else {
      header = Buffer.alloc(10);
      header[0] = 0x80 | opcode;
      header[1] = 127;
      header.writeBigUInt64BE(BigInt(n), 2);
    }
    this.socket.write(Buffer.concat([header, data]));
  }

  _data(chunk) {
    this.buffer = this.buffer.length ? Buffer.concat([this.buffer, chunk]) : chunk;
    while (this.open) {
      const frame = this._frame();
      if (!frame) break;
      this._handle(frame);
    }
  }

  /** Take one complete frame off the buffer, or return null if it has not all arrived. */
  _frame() {
    const b = this.buffer;
    if (b.length < 2) return null;
    const fin = (b[0] & 0x80) !== 0;
    const opcode = b[0] & 0x0f;
    const masked = (b[1] & 0x80) !== 0;
    let length = b[1] & 0x7f;
    let at = 2;
    if (length === 126) {
      if (b.length < 4) return null;
      length = b.readUInt16BE(2);
      at = 4;
    } else if (length === 127) {
      if (b.length < 10) return null;
      const big = b.readBigUInt64BE(2);
      if (big > BigInt(MAX_MESSAGE)) {
        this.close(1009);
        return null;
      }
      length = Number(big);
      at = 10;
    }
    if (length > MAX_MESSAGE) {
      this.close(1009);
      return null;
    }
    const need = at + (masked ? 4 : 0) + length;
    if (b.length < need) return null;
    let payload;
    if (masked) {
      const mask = b.subarray(at, at + 4);
      payload = Buffer.from(b.subarray(at + 4, need));
      for (let i = 0; i < payload.length; i++) payload[i] ^= mask[i & 3];
    } else payload = Buffer.from(b.subarray(at, need));
    this.buffer = b.subarray(need);
    return { fin, opcode, payload };
  }

  _handle({ fin, opcode, payload }) {
    switch (opcode) {
      case 0x0: // continuation
        if (!this.fragments) return this.close(1002);
        this.fragments.push(payload);
        if (fin) {
          const data = Buffer.concat(this.fragments);
          this.fragments = null;
          this._message(data);
        }
        return undefined;
      case 0x1:
      case 0x2:
        if (fin) this._message(payload);
        else this.fragments = [payload];
        return undefined;
      case 0x8:
        this.close(1000);
        return undefined;
      case 0x9:
        this._write(0xa, payload);
        return undefined;
      case 0xa:
        this.awaitingPong = false;
        return undefined;
      default:
        this.close(1002);
        return undefined;
    }
  }

  _message(data) {
    let value;
    try {
      value = JSON.parse(data.toString('utf8'));
    } catch {
      return;
    }
    this.emit('message', value);
  }

  _closed() {
    if (!this.open) return;
    this.open = false;
    clearInterval(this.heartbeat);
    this.emit('close');
  }
}
