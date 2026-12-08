# Jieqi GUI

Play and analyze Jieqi with any engine that speaks JEP ([spec 7](../standard/spec/07-engine-protocol.md)).

```powershell
gui.cmd          # or: npm run gui
```

It opens as a window of its own (Edge or Chrome in app mode) and stops when that window closes. The engines run on this computer; the page talks to them through a small local server that only answers on 127.0.0.1. With `--lan` it also serves the local network, so a phone can use the engines of the PC: it prints an address with a key, and only browsers that opened that address get in. One window runs engines at a time: opening another one (or a game sent from the arena) takes them over, and the older window says so.

## The toolbar

| | |
|---|---|
| Menu | Open (`.jgr`, `.jgrl`, a position), save, copy and paste, analyze the whole game, engines, settings, keys |
| New | A new game of Jieqi or of Xiangqi |
| Edit | The position editor: pieces, dark pieces on their starting points, side to move, hidden identities, ruleset |
| Flip | Turn the board |
| Engine plays Red / Black | The first engine takes that side; turn both on to watch it play itself |
| Analyze | Every engine panel analyzes the position on the board (Space) |
| Move now | The engine moves at once: its best move so far, or a search now (M) |

Under the board: start, back, play through, forward, end. Left of it, each side's expected score at its own end of the board; right of it, the pieces each side has captured, on its own side (a dashed ring: the piece was dark when taken). Over and under it, what each side's dark pieces can still be.

**Reveals and hidden captures** are chosen as they happen: when a move turns a dark piece over or takes one, a picker shows what it can be, with the odds, for the engine's moves as well as yours (or ? for a capture the side was not told). Settings → Reveals → Random lets them come out at random instead: new games are then dealt, and the picker keeps out of the way.

## The panel

- **Engine.** One panel per engine, up to four at once, each with its own arrow color: one entry per depth, newest first (depth, Red's score, time, speed, and the line), and the best lines when more than one is asked for. Click a move of a line to play the line up to it. One engine gets every core; several share them, unless threads are set in the panel's settings. The reveal breakdown (the best move by what its dark piece turns out to be) is off by default there, since it costs up to half again the work per depth; the engine's own moves never ask for it.
- **Moves.** The game with its variations, and Red's expected score over the game. Right-click a move to promote, copy or delete it.
- **Position.** Whose knowledge the engines use (the side to move, Red, Black, a spectator, or everything when the layout is known), the hidden pieces of both sides as that view knows them, the counters, and the position as JPS.

Every engine in `engines/<folder>/` is found by itself (the newest one is the default), and so are the development builds in `target/release/` and the standard's baseline engine. Others can be added under Menu → Engines, where Browse… finds the program.

## Networks and new builds

Under Jieqifish's name is the network it is running, as the engine itself reports it after loading: green when it is the file it was given, red with the reason when not (a file of the older format, say, which this engine cannot read, so it runs an untrained one). Click it to choose another:

- **With the engine**: the `jieqifish.jnn` beside the program, the default. Training replaces it with each new generation in `engines/<run>`.
- **Newest of a run**: the latest `runs/<run>/nets/gen-N.jnn` of a run that trains this engine, followed as training goes on. The default for a build in `target/release/`, which has no network of its own.
- **Choose a file…**: any network, picked in Windows' own Open dialog.

The GUI never runs an engine from where it is: each build is copied once to `%TEMP%\jieqi-engines` and runs from there, so training can install a new build and cargo can rebuild one while the GUI is open. Every few seconds each panel looks at its program and network; when either has changed (and held still for a moment), the engine starts again with it and the analysis carries on. A toast says what changed.

## Keys

← → back and forward, Home End, ↑ ↓ variations, Space analyze, M move now, F flip, E edit, N new, Delete delete, Ctrl O open, Ctrl S save, Ctrl C copy the position, Ctrl V paste a record or a position.

## Code

```
server.js        the local server: the page, the engine list, an engine process per panel
web/app.js       the toolbar, the board, the game and the engines' turns
web/engines.js   engine panels
web/panels.js    the Moves and Position tabs
web/dialogs.js   dialogs: settings, engines, saving a record, picking a game of a collection, keys
web/tree.js      the game tree: variations, knowledge views, known layouts, records
web/jieqi.js     helpers on top of the standard's reference: copies of games, the Xiangqi setup
web/session.js   the host side of JEP, over the page's WebSocket
web/editor.js    the position editor
web/picker.js    choosing a reveal
web/sound.js     the sounds of moves and captures
web/window.js    the window: fitted to the screen the first time, then as you left it
```

The board, the local server and the engine list are shared with the arena, in [`shared`](../shared). Settings are kept in `gui/settings.json`. `npm test -w jieqi-gui` runs the tests.
