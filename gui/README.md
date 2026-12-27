# Jieqi GUI

Play and analyze Jieqi with any engine that speaks JEP ([spec 7](../standard/spec/07-engine-protocol.md)).

```powershell
.\gui.cmd        # or: npm run gui
```

It opens as a window of its own (Edge or Chrome in app mode) and stops when that window closes. The engines run on this computer; the page talks to them through a small local server that only answers on 127.0.0.1. With `--lan` it also serves the local network, so a phone can use the engines of the PC: it prints an address with a key, and only browsers that opened that address get in. One window runs engines at a time: opening another one (or a game sent from the arena) takes them over, and the older window says so.

## The toolbar

| | |
|---|---|
| Menu | Open (`.jgr`, `.jgrl`, a position), save, copy and paste, analyze the whole game, engines, settings, keys |
| New | A new game |
| Edit | The position editor: pieces, dark pieces on their starting points, side to move, hidden identities, ruleset |
| Flip | Turn the board |
| Engine plays Red / Black | An engine takes that side: the first one, or with several open, the one you gave the side to in its panel. Turn both on to watch a game |
| Time | How long the engine may think: a limit for each move, or a game clock for both sides |
| Analyze | Every engine panel analyzes the position on the board (Space) |
| Move now | The engine moves at once: its best move so far, or a search now (M) |

Under the board: start, back, play through, forward, end. Left of it, each side's expected score at its own end of the board; right of it, the pieces each side has captured, on its own side (a dashed ring: the piece was dark when taken). Over and under it, what each side's dark pieces can still be.

**Reveals and hidden captures** are chosen as they happen: when a move turns a dark piece over or takes one, a picker shows what it can be, with the odds, for the engine's moves as well as yours (or ? for a capture the side was not told). Settings → Reveals → Random lets them come out at random instead: new games are then dealt, and the picker keeps out of the way.

**The game clock** (Time → Game clock) gives each side a total for the whole game and, if you like, an increment for every move, such as 10 min + 5 s. It runs while an engine plays one of the sides, and stands beside each side's name: yours runs from the first move on, the engine's while it thinks. The engine divides its time up itself. Choosing a reveal is on nobody's time. A side whose time runs out loses, though the position can still be analyzed. Stepping back in the game stops the clocks and shows what each side had left at that move, and another move from there goes on with that time; *Restart the clocks* gives both sides the full time from the position on the board. A saved record keeps the time control and the time left after every move.

## The panel

- **Engine.** One panel per engine, up to four at once: one entry per depth, newest first (depth, Red's score, time, speed, and the line), and the best lines when more than one is asked for. Click a move of a line to play the line up to it. Analysis stopped and started again on the same position goes on from what it had found. One engine gets every core; several share them, unless threads are set in the panel's settings. The reveal breakdown (the best move by what its dark piece turns out to be) is off by default there, since it costs up to half again the work per depth; the engine's own moves never ask for it.
- **Moves.** The game with its variations, and Red's expected score over the game. Right-click a move to promote, copy or delete it.
- **Position.** Whose knowledge the engines use (the side to move, Red, Black, a spectator, or everything when the layout is known), the hidden pieces of both sides as that view knows them, the counters, and the position as JPS.

**An engine for each side.** With two or more panels open, each has a red and a black button. Press one and that panel's engine plays the side, against you or against the engine that has the other; press it again and the side is yours. The buttons in the toolbar turn the same engines on and off, and who has which side is remembered. Only the engine on the move thinks, with its panel's share of the cores.

**Arrows** show the best move of each engine, in the color of its panel. Engines that agree on a move share its arrow, with a white edge and a stripe in each one's color. Settings turns them off.

Every engine in `engines/<folder>/` is found by itself (the newest one is the default), and so is the standard's baseline engine. Others can be added under Menu → Engines, where Browse… finds the program: a build of your own in `target/release/`, say.

The other Jieqi engines, AB-JChess, jqe and those of Pikafish's Jieqi branches, speak UCI rather than JEP. One in a folder of `engines/` with an `engine.json` is found too and runs through the [bridge](../bridge), and Menu → Engines → Add takes one with the protocol UCI. They analyze from the views of Red, Black and a spectator, not with everything known, give no reveal breakdown, and are never the default engine.

## Networks and new builds

Under Taida's name is the network it is running, as the engine itself reports it after loading: green when it is the file it was given, red with the reason when not (a file of the older format, say, which this engine cannot read, so it runs an untrained one). Click it to choose another:

- **With the engine**: the `taida.jnn` beside the program, the default. Training replaces it with each new generation in `engines/<run>`.
- **Newest of a run**: the latest `runs/<run>/nets/gen-N.jnn` of a run that trains this engine, followed as training goes on. Listed when it is another network than the one with the engine, and the default for a program with no network beside it.
- **Choose a file…**: any network, picked in Windows' own Open dialog.

The GUI never runs an engine from where it is: each build is copied once to `%TEMP%\jieqi-engines` and runs from there, so training can install a new build, and cargo can rebuild one you have added, while the GUI is open. Every few seconds each panel looks at its program and network; when either has changed (and held still for a moment), the engine starts again with it and the analysis carries on. A toast says what changed.

## Keys

← → back and forward, Home End, ↑ ↓ variations, Space analyze, M move now, F flip, E edit, N new, Delete delete, Ctrl O open, Ctrl S save, Ctrl C copy the position, Ctrl V paste a record or a position.

## Code

```
server.js              the local server: the page, the engine list, the settings, games from the arena
engine-host.js         the engines' processes, one per panel, and what goes over the page's WebSocket
browse.js              Windows' own Open dialog

web/app.js             the page: the game on the board, and the parts of the app together
web/stage.js           the board, and what stands around it: names, hidden pieces, clocks, scores, captures
web/toolbar.js         the toolbar, its menu and the status line
web/tabs.js            the panel beside the board: the engines, or a tab, or the editor
web/moves-tab.js       the Moves tab
web/position-tab.js    the Position tab
web/editor.js          the position editor
web/picker.js          choosing a reveal
web/dialogs.js         dialogs: the settings, the time, the keys
web/engines-dialog.js  the list of engines, and adding one
web/files.js           opening, pasting, copying and saving games and positions
web/keys.js            the keys

web/tree.js            the game tree: variations, knowledge views, known layouts, records
web/moves.js           making moves, by hand, by an engine or along a line, and going through the game
web/players.js         who plays each side: the engines' turns, and the clock that runs with them
web/clock.js           the game clock: the time control, and what each side has left at every move

web/engines.js         the engine panels together: analyzing, going through a game, new builds
web/slot.js            an engine panel; slot-view.js draws it, slot-options.js is its settings
web/session.js         the host side of JEP, over the page's WebSocket
web/output.js          what an engine has said of a position
web/networks.js        which network an engine is given, and whether it runs that one
web/arrows.js          the engines' arrows on the board

web/jieqi.js           helpers on top of the standard's reference: sides, views, captured pieces, notation
web/words.js           scores and results in words
web/settings.js        the settings and their defaults
web/sound.js           the sounds of moves and captures
web/window.js          the window: fitted to the screen the first time, then as you left it
```

The board, the local server and the engine list are shared with the arena, in [`shared`](../shared). Settings are kept in `gui/settings.json`. `npm test -w jieqi-gui` runs the tests.
