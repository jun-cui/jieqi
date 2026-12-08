// The page's line to its own server: a WebSocket that reconnects by itself.
// Messages sent while it is down wait and go out, in order, once it is back.

export class Socket extends EventTarget {
  constructor(path = '/ws') {
    super();
    this.url = `${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}${path}`;
    this.queue = [];
    this.ws = null;
    this.delay = 300;
    this.connected = false;
    this._connect();
  }

  _connect() {
    const ws = new WebSocket(this.url);
    this.ws = ws;
    ws.onopen = () => {
      this.connected = true;
      this.delay = 300;
      for (const m of this.queue.splice(0)) ws.send(m);
      this.dispatchEvent(new Event('open'));
    };
    ws.onmessage = (e) => {
      let msg;
      try {
        msg = JSON.parse(e.data);
      } catch {
        return;
      }
      this.dispatchEvent(new CustomEvent('message', { detail: msg }));
    };
    ws.onclose = () => {
      const was = this.connected;
      this.connected = false;
      if (was) this.dispatchEvent(new Event('close'));
      if (this.closed) return;
      setTimeout(() => this._connect(), this.delay);
      this.delay = Math.min(this.delay * 2, 4000);
    };
  }

  /** Disconnect for good: no more reconnecting. */
  close() {
    this.closed = true;
    this.queue.length = 0;
    this.ws?.close();
  }

  send(msg) {
    const text = JSON.stringify(msg);
    if (this.connected && this.ws.readyState === 1) this.ws.send(text);
    else this.queue.push(text);
  }

  on(type, fn) {
    const wrap = type === 'message' ? (e) => fn(e.detail) : fn;
    this.addEventListener(type, wrap);
    return () => this.removeEventListener(type, wrap);
  }
}
