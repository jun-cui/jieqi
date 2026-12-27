import { test, mock } from 'node:test';
import assert from 'node:assert/strict';
import { CalledOff, EngineLink, EngineSession } from '../web/session.js';

/** A socket to a server that starts engines and passes nothing on: `sent` has what the page sent. */
class FakeSocket {
  constructor() {
    this.sent = [];
    this.listeners = {};
  }

  on(what, listener) {
    this.listeners[what] = listener;
  }

  send(message) {
    this.sent.push(message);
  }

  /** What an engine was told since the last time. */
  told() {
    return this.sent.splice(0).map((m) => (m.op === 'send' ? m.msg : m));
  }

  says(handle, msg) {
    this.listeners.message({ op: 'engine', handle, kind: 'message', msg });
  }
}

const HELLO = {
  type: 'hello', protocol: 'jep', engine: { name: 'x' }, rules: ['jieqi'], views: ['red'],
  options: [{ name: 'threads', kind: 'integer', default: 1 }],
};
const position = { type: 'position', view: 'red', start: '…', moves: [] };

/** A session with an engine called X, and what its listener was told. */
function open(options = {}) {
  const socket = new FakeSocket();
  const heard = [];
  const listener = Object.fromEntries(['onSearch', 'onInfo', 'onDone', 'onError', 'onExit']
    .map((name) => [name, (what) => heard.push([name, what?.id ?? what?.code ?? what])]));
  const session = new EngineSession(new EngineLink(socket), { id: 'engines/x', name: 'X', network: null, options }, listener);
  const started = session.start();
  return { socket, session, started, heard };
}

/** The same once the engine has said hello. */
async function ready(options) {
  const it = open(options);
  it.socket.listeners.message({ op: 'engine', handle: 1, kind: 'started', files: { program: null, network: null } });
  it.socket.says(1, HELLO);
  await it.started;
  return it;
}

test('the engine is started, says hello, and gets the options that were set for it', async () => {
  const { socket, session, started } = open({ threads: 4, unknown: 1 });
  assert.deepEqual(socket.told(), [{ op: 'spawn', handle: 1, id: 'engines/x', network: null }]);
  socket.listeners.message({ op: 'engine', handle: 1, kind: 'started', files: { program: 'p', network: null } });
  assert.deepEqual(socket.told(), [{ type: 'hello', protocol: 'jep', host: { name: 'Jieqi GUI' } }]);
  socket.says(1, HELLO);
  await started;
  assert.equal(session.files.program, 'p');
  assert.deepEqual(socket.told(), [{ type: 'option', name: 'threads', value: 4 }]);
  session.setOption('threads', 2);
  assert.deepEqual(socket.told(), [{ type: 'option', name: 'threads', value: 2 }]);
});

test('a new search waits for the move of the one that runs, and options wait with it', async () => {
  const { socket, session, heard } = await ready();
  socket.told();
  const game = {};
  const first = session.search({ rules: 'jieqi', game, position, infinite: true, candidates: 2 });
  assert.deepEqual(socket.told(), [{ type: 'newgame', rules: 'jieqi' }, position, { type: 'go', id: 'a1', infinite: true, candidates: 2 }]);
  socket.says(1, { type: 'info', id: 'a1', depth: 1 });
  session.setOption('threads', 8);
  const clock = mock.fn(() => ({ red_ms: 1000 }));
  const second = session.search({ rules: 'jieqi', game, position, clock });
  assert.deepEqual(socket.told(), [{ type: 'stop' }]);
  const third = session.search({ rules: 'jieqi', game, position, clock });
  await assert.rejects(second, CalledOff, 'only the newest waits');
  assert.equal(clock.mock.callCount(), 0, 'the clocks are read when the search starts');

  socket.says(1, { type: 'move', id: 'a1', move: 'h2e2' });
  assert.equal((await first).move, 'h2e2');
  const go = { type: 'go', id: 'a2', clock: { red_ms: 1000 } };
  assert.deepEqual(socket.told(), [{ type: 'option', name: 'threads', value: 8 }, position, go]);
  socket.says(1, { type: 'info', id: 'a1', depth: 9 });
  socket.says(1, { type: 'resign', id: 'a2' });
  assert.equal((await third).type, 'resign');
  assert.ok(!session.searching);
  assert.deepEqual(heard, [['onSearch', 'a1'], ['onInfo', 'a1'], ['onDone', undefined], ['onSearch', 'a2'], ['onDone', undefined]]);
});

test('stop calls off what waits; move now stops a search that runs, or the next one at once', async () => {
  const { socket, session } = await ready();
  const request = { rules: 'jieqi', game: {}, position };
  const first = session.search(request);
  const waiting = session.search(request);
  session.stop();
  await assert.rejects(waiting, CalledOff);
  const hurried = session.search(request);
  session.moveNow();
  socket.told();
  socket.says(1, { type: 'move', id: 'a1', move: 'a0a1' });
  await first;
  assert.deepEqual(socket.told(), [position, { type: 'go', id: 'a2' }, { type: 'stop' }]);
  socket.says(1, { type: 'move', id: 'a2', move: 'a0a2' });
  assert.equal((await hurried).move, 'a0a2');
});

test('an error that leaves no answer ends the search', async () => {
  const { socket, session, heard } = await ready();
  const search = session.search({ rules: 'jieqi', game: {}, position });
  socket.says(1, { type: 'error', code: 'bad-option', message: 'no' });
  assert.ok(session.searching);
  socket.says(1, { type: 'error', code: 'bad-position', message: 'no General' });
  await assert.rejects(search, /bad-position: no General/);
  assert.ok(!session.searching);
  assert.deepEqual(heard.filter(([name]) => name === 'onError'), [['onError', 'bad-option'], ['onError', 'bad-position']]);
});

test('an engine that stops says why, and leaves nothing waiting', async () => {
  const { socket, session, heard } = await ready();
  const request = { rules: 'jieqi', game: {}, position };
  const [first, second] = [session.search(request), session.search(request)];
  const text = 'network loaded\n\nthread 0 panicked:\r\nout of memory\nnote: no backtrace\n';
  socket.listeners.message({ op: 'engine', handle: 1, kind: 'stderr', text });
  socket.listeners.message({ op: 'engine', handle: 1, kind: 'exit', code: 101, error: null });
  const message = 'X stopped: thread 0 panicked: out of memory note: no backtrace';
  await assert.rejects(first, { message });
  await assert.rejects(second, { message });
  assert.deepEqual(heard.at(-1), ['onExit', message]);
  await assert.rejects(session.search(request), /not running/);

  const other = await ready();
  other.socket.listeners.close();
  assert.deepEqual(other.heard, [['onExit', 'X stopped: the connection to the server was lost']]);
});

test('an engine that does not start: its error, its exit, no hello in time, or closed before it was there', async () => {
  const failed = open();
  failed.socket.listeners.message({ op: 'engine', handle: 1, kind: 'exit', code: null, error: 'no such file' });
  await assert.rejects(failed.started, /X stopped: no such file/);
  assert.deepEqual(failed.heard, [], 'said once');

  const crashed = open();
  crashed.socket.listeners.message({ op: 'engine', handle: 1, kind: 'exit', code: 0xc0000005, error: null });
  await assert.rejects(crashed.started, /X stopped: it crashed \(0xC0000005\)/);

  mock.timers.enable({ apis: ['setTimeout'] });
  const silent = open();
  silent.socket.told();
  mock.timers.tick(15000);
  await assert.rejects(silent.started, /X did not say hello within 15 s/);
  assert.deepEqual(silent.socket.told(), [{ op: 'kill', handle: 1 }]);
  mock.timers.reset();

  const closed = open();
  closed.session.close();
  closed.session.close();
  await assert.rejects(closed.started, CalledOff);
  assert.deepEqual(closed.socket.told().slice(1), [{ op: 'kill', handle: 1 }], 'once');
});
