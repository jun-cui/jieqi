# Jieqi Arena

Matches between two engines, with the arena as the arbiter.

```powershell
arena.cmd        # or: npm run arena
```

A match keeps running when its window is closed; run `arena.cmd` again to see it. The server stops once no window is open and no match is running.

## A match

- **Engines.** Any two from the engine list (`engines/<folder>/`, the development build, the baseline, or engines added in the GUI). Threads default to 1 and hash to 64 MiB, since games run side by side; every option an engine offers can be set. Jieqifish runs from a copy of its build, with the network beside it, so a new build can be installed or compiled during a match, which keeps the build it started with.
- **Limit.** Nodes, depth or time per move, or a clock with increment. B can be given a limit of its own.
- **Openings.** *Paired*: every layout is played twice with the colors swapped, which takes most of the luck of the shuffle out of the result; a seed makes the layouts repeatable. *Random*: a fresh secret layout every game.
- **Stop early.** An SPRT of Elo0 against Elo1 (α = β = 0.05) ends the match as soon as it decides.

While it runs: the score, Elo with its 95% interval (from the pairs when the openings are paired), the likelihood of superiority, the pairs by points, the SPRT, each engine's depth, nodes and time per move, how the games ended, and every game, the ones in progress live. Pick one to see it on the board, or open it in the GUI.

## As the arbiter

For every game the arena draws the layout and seals it with a SHA-256 commitment before the first move (spec 6), sends each engine only its own view of the game (spec 7, section 4), applies the limits, and declares time, forfeit and the move cap. After the game it opens the shuffle and checks the commitment, every reveal and the record. An engine that does not start or cannot play stops the match instead of losing its games.

Each match is a folder in `arena/matches/`: `match.json` with the settings and every result, and `games.jgrl` with the arbiter's record of every game. A match that was stopped can be continued from History.

## Code

```
server.js      the local server: start, pause, stop and continue matches; live updates
arbiter.js     a match: the games, the engines, the records
web/stats.js   score, Elo, likelihood of superiority, pairs, SPRT, match states (used by the server and the page)
web/app.js     the page
```

`npm test -w jieqi-arena` runs the tests, with the standard's baseline engine.
