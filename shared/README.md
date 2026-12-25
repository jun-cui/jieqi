# Shared

What the [GUI](../gui) and the [arena](../arena) have in common.

```
server/app-server.js     the local server: files, a JSON API and a WebSocket, on 127.0.0.1 only
                         (or the local network with a key); requests from other sites are refused
server/websocket.js      WebSocket (RFC 6455), so that the apps need nothing but Node
server/engine-process.js a JEP engine as a child process
server/engines.js        the engine list: engines/<folder>/, the baseline, added engines;
                         an engine that speaks UCI (engine.json, or added as UCI) runs behind ../bridge;
                         this repository's engine (Taida) runs from a copy per build
                         (%TEMP%\jieqi-engines), so the program itself can be replaced while it
                         runs, and is told its network (JIEQI_NET): the one beside the program,
                         a run's newest, or a file
server/files.js          JSON files written whole or not at all, and the arena's match records
server/launch.js         the command-line flags, and opening an app in a window of its own
web/board.js             the board
web/base.css             colors (light, or dark around the same board), controls, menus, dialogs
web/dom.js, icons.js, socket.js
```

`npm test -w jieqi-shared` runs the tests.
