// The page's lines to its own server: JSON requests, and a WebSocket.

/** Asks the server for `path`, or sends it `body` if there is one. Gives its answer, or throws the error it says. */
export async function api(path, body) {
  const res = await fetch(path, body === undefined ? {} : {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  }).catch(() => {
    throw new Error('The server does not answer');
  });
  const answer = await res.json().catch(() => null);
  if (!res.ok) throw new Error(answer?.error ?? `${res.status} ${res.statusText}`);
  return answer;
}

const FIRST_RETRY_MS = 300;
const LAST_RETRY_MS = 4000;

/**
 * A WebSocket to the server that connects again by itself, until it is closed for good. Listeners:
 * 'message' gets each message, 'open' tells that it is up, and 'close' that it is down, or could
 * not be opened. A message sent before it is up waits for it, and is lost if that fails.
 */
export class Socket {
  constructor() {
    this.listeners = { open: [], message: [], close: [] };
    this.waiting = [];
    this.retryMs = FIRST_RETRY_MS;
    this.closed = false;
    this._connect();
  }

  _connect() {
    this.ws = new WebSocket(`ws://${location.host}/ws`);
    this.ws.onopen = () => {
      this.retryMs = FIRST_RETRY_MS;
      for (const text of this.waiting.splice(0)) this.ws.send(text);
      this._tell('open');
    };
    this.ws.onmessage = (e) => this._tell('message', JSON.parse(e.data));
    this.ws.onclose = () => {
      this.waiting.length = 0;
      this._tell('close');
      if (this.closed) return;
      setTimeout(() => this._connect(), this.retryMs);
      this.retryMs = Math.min(this.retryMs * 2, LAST_RETRY_MS);
    };
  }

  _tell(what, message) {
    for (const listener of this.listeners[what]) listener(message);
  }

  on(what, listener) {
    this.listeners[what].push(listener);
  }

  send(message) {
    const text = JSON.stringify(message);
    if (this.ws.readyState === WebSocket.OPEN) this.ws.send(text);
    else this.waiting.push(text);
  }

  /** Disconnects for good. */
  close() {
    this.closed = true;
    this.ws.close();
  }
}
