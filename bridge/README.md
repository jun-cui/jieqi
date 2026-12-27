# Jieqi bridge

Runs Jieqi engines that speak UCI as JEP engines, so that the [GUI](../gui), the [arena](../arena) and anything else that speaks JEP ([spec 7](../standard/spec/07-engine-protocol.md)) runs them next to this repository's own. The engines this is for are the other strong Jieqi engines there are: AB-JChess, jqe, and the engines of Pikafish's Jieqi branches (PikaJieQi and its forks).

```
GUI / arena ──JEP──► bridge/uci.js ──UCI──► abjchess.exe
```

```powershell
node bridge/uci.js --config engines/abjchess/engine.json
node bridge/uci.js --program C:\engines\jqe.exe --set EvalFile=C:\engines\it014.jqn
node bridge/check.js --config engines/abjchess/engine.json     # does the engine read the dialect as written?
```

The apps never need the command line: a folder `engines/<name>/` with an `engine.json` is found by itself, and Menu → Engines → Add takes a program with the protocol UCI.

## The dialect

All of these engines write positions and moves the way Pikafish's Jieqi branch does. JieqiBox, the community GUI, speaks the same.

| | JEP | Pikafish Jieqi dialect |
|---|---|---|
| Messages | JSON, one per line | UCI text: `uci`, `position`, `go`, `info`, `bestmove` |
| Pieces | G A E H R C S, X dark | K A B N R C P, X dark |
| Position | JPS: `… r A2E2H2R2C2S5 a2e2h2r2c2s5 0 1` | FEN: `… w R2A2C2P5N2B2r2a2c2p5n2b2 0 1`, one pool field (Red's, then Black's, in the order R A C P N B; `-` when both are empty) |
| Reveal | `h2e2=C` | `h2e2C`, in the mover's case |
| Dark piece captured | `b7b0=C:H` (told), `b7b0=C:?` (not told) | `b7b0cN` (told, in the victim's case), `b7b0c` (not told) |
| View | named in `position` | implied by which identities the moves carry |
| Score | `ev` from 0 to 1, `kill` | `cp`, `mate` |

The pools mean the same in both: the identities whoever holds the position cannot yet account for, its own dark pieces captured unseen included. So the bridge loses nothing and leaks nothing: every move reaches the engine exactly as the host wrote it for that engine's view.

Two engines' parsers need care, both handled by `pad_reveals` in `engine.json` (by default on for an engine whose UCI name contains "Pika"):

- Pikafish's `jieqi_old` parser keeps the captured identity of the previous move when a token is a lone reveal, so a lone reveal has to be written with an `x` after it, `h2e2Cx`, as Pikafish's own hosts write it. Without the `x`, [the check](#checking-an-engine) finds the pools of PikaJieQi wrong in about one position in a hundred.
- AB-JChess refuses that `x`. jqe ignores it.

## What the bridge does

| JEP, from the host | UCI, to the engine |
|---|---|
| `hello` | `uci`, the options of `engine.json`, `isready`; then the engine's name, its options in JEP names (`Threads` as `threads`, `Hash` as `hash_mb`, `EvalFile` as `eval_file`, …) and `move_overhead_ms` |
| `option` | `setoption`, checked against the engine's own list first (`bad-option`) |
| `newgame` | `ucinewgame`, `isready` |
| `position`, `play` | kept as a game of the standard's reference implementation, which checks every move (`bad-position`, `illegal-move`) |
| `go` | `position fen <start> moves <the whole game>`, then `go` with `movetime`, `depth`, `nodes`, `wtime btime winc binc`, or `infinite`; `candidates` as `MultiPV` |
| `stop`, `ping`, `quit` | `stop`; `isready`; `quit` |
| `offer` | answered by the bridge: accepted when the engine's last score in this game was 0.4 or less, as the engine kit does |

| UCI, from the engine | JEP, to the host |
|---|---|
| `info depth … score cp … pv …` | `info` with `depth`, `nodes`, `time_ms`, `nps`, `score.ev`, and the line as outcome codes, each reveal its likeliest identity unless the engine wrote one; `x_cp` keeps the engine's own `cp` |
| `info … multipv k …` | `candidates` |
| `info string …` | `info` with `text` |
| `bestmove m` | `move`; `bestmove (none)` becomes `resign` |
| its exit | `error` with code `internal`; then the bridge exits too, and says why on standard error |

Scores: `ev` is the logistic of the engine's `cp`, `1 / (1 + e^(−cp / ev_scale))`. jqe and AB-JChess average their chance nodes in exactly this space with a scale of 430, which is therefore the default. Fitted to 40 games of each engine against itself at 100 ms a move (the scale that best predicts the result from moves 10 to 150), it comes out at 340 for jqe, 360 for Pikafish `jieqi_old`, 430 for pikajieqi-enhanced, 440 for AB-JChess and 510 for PikaJieQi: with 40 games, all of them within the noise of 430, which all five use. A `mate` score is an `ev` of 1 or 0, never a `kill`: it is not proven for every reveal.

It declares the rulesets `jieqi` and `jieqi+open-capture`, and the views `red`, `black` and `public`. Not `arbiter`: a FEN cannot hold a layout.

### Rules the engines play differently

The bridge cannot change what an engine believes, but it keeps an engine from being forfeited for it:

- **Repetition.** Each engine has its own rules for perpetual jiang and chase, and none is rule 9. Before every search the bridge asks the reference implementation, the same rules code the arena's arbiter uses, which moves rule 9.8 forbids; if any, the engine is told the moves it may choose from with `searchmoves`. An engine is never forfeited for a repetition its own rules allow.
- **Move limit.** jqe and AB-JChess draw after 80 moves without a capture, and the Pikafish family has no limit at all; rule 8.3 says 120. Games are played under the standard's rules, so these engines misjudge long stretches without a capture. Count such games when it matters.

## engine.json

The folder of a UCI engine in `engines/`, with its program, its network and this file:

```json
{
  "protocol": "uci",
  "program": "abjchess.exe",
  "name": "AB-JChess 20261215",
  "options": { "EvalFile": "abjchess-20261215.nnue" },
  "pad_reveals": false,
  "ev_scale": 430
}
```

| Member | |
|---|---|
| `protocol` | `"uci"`: the bridge runs it |
| `program`, `args` | the program, relative to the folder, and its arguments |
| `name` | the name the apps show (the three Pikafish builds all call themselves "Pikafish") |
| `options` | UCI options set when it starts, by their UCI names; a value naming a file in the folder is made absolute |
| `pad_reveals` | write lone reveals as `h2e2Cx` (above) |
| `ev_scale` | `cp` per unit of the logistic |
| `rules` | the rulesets it may play, if not both |

Anything else, such as where the engine came from, is kept and ignored.

## Checking an engine

```powershell
node bridge/check.js --config engines/pikajieqi/engine.json --games 20 --rules jieqi+open-capture
```

plays random games on seeded layouts with the reference implementation as the arbiter. After every move, and for every view, it sends the engine the game as the bridge would and reads back the position the engine holds (its `d` command): the board, the side to move and both pools must be exactly those of the view. Every tenth move the engine also searches, and its move must be legal. `--no-pad-reveals` and `--pad-reveals` override `pad_reveals`, to see what the padding is for.

## The engines

None of them is part of this repository. Each was fetched at the commit below into `%USERPROFILE%\jieqi-opponents`, built there with MSYS2's GCC (UCRT64, statically linked), and only its program and network copied to `engines/<name>/`, which git ignores.

| Folder | Engine | Source | Build | License |
|---|---|---|---|---|
| `abjchess` | AB-JChess 20261215 ("AB JChess 2.1") | [lxsgx23/AB-JChess](https://github.com/lxsgx23/AB-JChess) at `a231caae`, network `abjchess-20261215.nnue` from the release zip | its `isa/build_tier.sh x86-64-avx512icl` with `-include wincompat.h`, as its own Windows release is built | GPL-3.0; the network has no license: local use only |
| `jqe` | jqe 0.1, network `it014.jqn` | [devinokeefe/jieqi](https://github.com/devinokeefe/jieqi) at `331a6e61` | CMake, `-march=native`; Windows has no `aligned_alloc`, so the four aligned allocations go through `_aligned_malloc` and `_aligned_free` (a forced include and a word replaced, nothing else) | MIT |
| `pikajieqi` | PikaJieQi, Mistboard's build | [brianhliou/pikafish-jieqi-wasm](https://github.com/brianhliou/pikafish-jieqi-wasm) branch `jieqi_old-mistboard` at `bcc83f88` | `make all ARCH=x86-64-bmi2 COMP=mingw` | GPL-3.0 |
| `pikafish-jieqi-old` | Pikafish `jieqi_old` | [official-pikafish/Pikafish](https://github.com/official-pikafish/Pikafish) branch `jieqi_old` at `23b9466c` | the same | GPL-3.0 |
| `pikajieqi-enhanced` | pikajieqi-enhanced | [CoderYiXin/pikajieqi-enhanced](https://github.com/CoderYiXin/pikajieqi-enhanced) at `7d5ca267` | the same | GPL-3.0 |

The three Pikafish builds evaluate by hand (`USE_NNUEEVAL` is 0): `make all`, unlike `make build`, does not download a Pikafish network they would not use. Each `engine.json` records its source and build in `source`.

## Code

```
uci.js       the bridge: a JEP engine in front of a UCI engine
engine.js    the UCI engine: how to run it (engine.json), its process, its start and end
dialect.js   the dialect: FEN and JPS, moves and outcome codes, info lines, go
options.js   UCI options as JEP options
check.js     checks that an engine reads the dialect as the bridge writes it
```

`npm test -w jieqi-bridge` runs the tests: every conversion, random games read back in every view, and the bridge end to end against a small UCI engine (`test/fake-uci.js`).
