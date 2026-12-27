// A small WebSocket server (RFC 6455): JSON text messages both ways, ping and
// pong, close. It is all a page needs to talk to its own local server, so the
// apps run on Node alone, with nothing to install.

import { createHash } from 'node:crypto';
import { EventEmitter } from 'node:events';

const GUID = '258EAFA5-E914-47DA-95CA-C5AB0DC85B11';
const MAX_MESSAGE = 32 * 1024 * 1024;
const HEARTBEAT_MS = 30000;

/** What a frame is (section 5.2), and why a connection is closed (section 7.4.1). */
const OP = { continuation: 0x0, text: 0x1, binary: 0x2, close: 0x8, ping: 0x9, pong: 0xa };
const CLOSE = { normal: 1000, protocolError: 1002, tooBig: 1009 };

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
  // What came with the request belongs to the connection already.
  if (head.length) socket.unshift(head);
  return new WebSocketConnection(socket);
}

/** One open connection. It emits 'message' with each JSON value the page sends, and 'close' once. */
class WebSocketConnection extends EventEmitter {
  constructor(socket) {
    super();
    this.socket = socket;
    this.open = true;
    this.buffer = Buffer.alloc(0); // what has arrived and is not yet a whole frame
    this.fragments = []; // the frames so far of a message that comes in several, and their size
    this.size = 0;
    this.awaitingPong = false;
    socket.setNoDelay(true);
    socket.on('data', (chunk) => this._data(chunk));
    socket.on('close', () => this._closed());
    socket.on('error', () => this._closed());
    // Notice a peer that went away without closing (a phone that lost the network).
    this.heartbeat = setInterval(() => {
      if (this.awaitingPong) {
        socket.destroy();
        return;
      }
      this.awaitingPong = true;
      this._write(OP.ping, Buffer.alloc(0));
    }, HEARTBEAT_MS);
    this.heartbeat.unref();
  }

  /** Send a JSON value (or a string as it is). */
  send(value) {
    if (this.open) this._write(OP.text, Buffer.from(typeof value === 'string' ? value : JSON.stringify(value)));
  }

  close(code = CLOSE.normal) {
    if (!this.open) return;
    const body = Buffer.alloc(2);
    body.writeUInt16BE(code);
    this._write(OP.close, body);
    this.socket.end();
    this._closed();
  }

  _closed() {
    if (!this.open) return;
    this.open = false;
    clearInterval(this.heartbeat);
    this.emit('close');
  }

  _write(opcode, data) {
    if (this.socket.destroyed) return;
    const n = data.length;
    const header = Buffer.alloc(n < 126 ? 2 : n < 65536 ? 4 : 10);
    header[0] = 0x80 | opcode;
    if (n < 126) header[1] = n;
    else if (n < 65536) {
      header[1] = 126;
      header.writeUInt16BE(n, 2);
    } else {
      header[1] = 127;
      header.writeBigUInt64BE(BigInt(n), 2);
    }
    this.socket.write(Buffer.concat([header, data]));
  }

  _data(chunk) {
    if (!this.open) return;
    this.buffer = this.buffer.length ? Buffer.concat([this.buffer, chunk]) : chunk;
    while (this.open) {
      const frame = this._frame();
      if (!frame) break;
      this._handle(frame);
    }
  }

  /** Take one whole frame off the buffer, or return null if it has not all arrived. */
  _frame() {
    const b = this.buffer;
    if (b.length < 2) return null;
    const short = b[1] & 0x7f;
    const mask = short < 126 ? 2 : short === 126 ? 4 : 10;
    if (b.length < mask) return null;
    const length = short < 126 ? short : short === 126 ? b.readUInt16BE(2) : Number(b.readBigUInt64BE(2));
    if (length > MAX_MESSAGE) {
      this.close(CLOSE.tooBig);
      return null;
    }
    // Everything a page sends is masked (section 5.1).
    if (!(b[1] & 0x80)) {
      this.close(CLOSE.protocolError);
      return null;
    }
    const start = mask + 4;
    if (b.length < start + length) return null;
    const payload = Buffer.from(b.subarray(start, start + length));
    for (let i = 0; i < length; i++) payload[i] ^= b[mask + (i & 3)];
    this.buffer = b.subarray(start + length);
    return { fin: (b[0] & 0x80) !== 0, opcode: b[0] & 0x0f, payload };
  }

  _handle({ fin, opcode, payload }) {
    switch (opcode) {
      case OP.continuation:
      case OP.text:
      case OP.binary:
        this._fragment(opcode === OP.continuation, fin, payload);
        break;
      case OP.close:
        this.close();
        break;
      case OP.ping:
        this._write(OP.pong, payload);
        break;
      case OP.pong:
        this.awaitingPong = false;
        break;
      default:
        this.close(CLOSE.protocolError);
    }
  }

  /** A frame of a message: the first, or one that goes on with the message begun before (section 5.4). */
  _fragment(goesOn, fin, payload) {
    if (goesOn !== (this.fragments.length > 0)) {
      this.close(CLOSE.protocolError);
      return;
    }
    this.fragments.push(payload);
    this.size = goesOn ? this.size + payload.length : payload.length;
    if (this.size > MAX_MESSAGE) {
      this.close(CLOSE.tooBig);
      return;
    }
    if (!fin) return;
    const text = Buffer.concat(this.fragments).toString();
    this.fragments = [];
    let value;
    try {
      value = JSON.parse(text);
    } catch {
      return; // nothing the apps say
    }
    this.emit('message', value);
  }
}
