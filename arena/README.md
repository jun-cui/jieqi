# Jieqi Arena

Matches between two engines, with the arena as the arbiter.

```powershell
.\arena.cmd      # or: npm run arena
```

A match keeps running when its window is closed; run `arena.cmd` again to see it. The server stops once no window is open and no match is running.

## A match

- **Engines.** Any two from the engine list (`engines/<folder>/`, the baseline, or engines added in the GUI), the other Jieqi engines among them through the [bridge](../bridge). Threads default to 1 and hash to 64 MiB, since games run side by side; every option an engine offers can be set. Taida runs from a copy of its build, with the network beside it, so a new build can be installed or compiled during a match, which keeps the build it started with.
- **Limit.** Nodes, depth or time a move, or a game clock: a total for each side and an increment for every move, as in a real game. The engines divide it up themselves, and one that runs out of time loses. B can be given a limit of its own, of the same kind.
- **Openings.** *Paired*: every layout is played twice with the colors swapped, which takes most of the luck of the shuffle out of the result; a seed makes the layouts repeatable. *Random*: a fresh secret layout every game.
- **Stop early.** An SPRT of Elo0 against Elo1 (α = β = 0.05) ends the match as soon as it decides.

While it runs: the score, Elo with its 95% interval (from the pairs when the openings are paired), the likelihood of superiority, the pairs by points, the SPRT, each engine's depth, nodes and time per move, how the games ended, and every game, the ones in progress live. Pick one to see it on the board, with both clocks if it is played with them, or open it in the GUI.

## Against the other engines

AB-JChess, jqe and the engines of Pikafish's Jieqi branches play through the bridge, and the arena is their arbiter as it is for any engine: each is told only its own view, and a move that rule 9.8 forbids is ruled out before it searches rather than forfeited after, since none of them plays rule 9. Give both sides the same threads and limit them by time or by a clock: nodes and depth mean something different to every engine. Two of their own rules differ from the standard's, and games are played under the standard's: jqe and AB-JChess draw after 80 moves without a capture where rule 8.3 says 120, and the Pikafish engines have no such limit.

## As the arbiter

For every game the arena draws the layout and seals it with a SHA-256 commitment before the first move (spec 6), sends each engine only its own view of the game (spec 7, section 4), applies the limits, and declares time, forfeit and the move cap. After the game it opens the shuffle and checks the commitment, every reveal and the record. An engine that does not start or cannot play stops the match instead of losing its games.

Each match is a folder in `arena/matches/`: `match.json` with the settings and every result, and `games.jgrl` with the arbiter's record of every game. A match that was stopped can be continued from History.

## Code

```
server.js           the local server: starts, pauses, stops and continues matches; live updates
match.js            a match: which games are played and when, and its folder
arbiter.js          one game: the shuffle, the engines, the limits, the record
web/config.js       the settings of a match (used by the server and the page)
web/stats.js        score, Elo, likelihood of superiority, pairs, SPRT (used by the server and the page)
web/app.js          the page, and what the server tells it
web/setup.js        the form for a new match
web/match-info.js   a match as the page knows it
web/match-page.js   how a match stands, with its games and its board
web/games.js        the list of its games
web/viewer.js       one game on the board
web/history.js      the matches so far
web/words.js        results, limits and Elo differences in words
```

`npm test -w jieqi-arena` runs the tests, with the standard's baseline engine.
