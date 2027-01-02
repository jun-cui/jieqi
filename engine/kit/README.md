# jieqi-engine-kit

What every Jieqi engine of this repository shares, so that a new engine writes its search and its network and nothing else.

An engine implements `jep::Engine`:

| Method | |
|---|---|
| `about` | its name, author, version and what it plays, for hello |
| `options`, `set_option` | its options; the protocol adds one of its own, `move_overhead_ms` |
| `new_game` | forgets what earlier games taught it |
| `control` | stops a running search and counts its nodes, from the protocol's thread |
| `search` | searches a game's position within its limits, reporting as it goes, and returns the move and its value |

and `jep::run(engine)` speaks the engine protocol of [jieqi-standard](https://github.com/jun-cui/jieqi-apps/tree/main/standard) (JEP, spec 7) for it on standard input and output. A search runs on a thread of its own while the protocol keeps answering `stop`, `ping` and `quit`; the host's clock, move time or limits reach it as `search::Limits`.

A host whose first line is `uci` gets UCI instead, in the dialect of Pikafish's Jieqi branch (FEN with `X` for dark pieces and one field of pools, moves such as `h2e2C` and `b7b0cN`; [the apps' bridge](https://github.com/jun-cui/jieqi-apps/tree/main/bridge#the-dialect) has the details). `uci` translates each command into the JEP message it means for the same session, and each message back, so the engine searches exactly as it does under JEP, from the view of the side to move. Scores are `cp`, 430 times the logit of the expected score, the scale jqe and AB-JChess use; a proven result is `mate`. `searchmoves` and Pikafish's `banmoves` say among which moves to search, and `d` shows the position as FEN and JPS.

| Module | |
|---|---|
| `jep` | the protocol around any engine |
| `uci` | UCI in Pikafish's Jieqi dialect, around the same session |
| `search` | when a search has to stop (its limits, a clock) and what it reports |
| `table` | a game held by an arbiter, each side seeing its own view; match tallies and game records |
| `arena` | paired games between any two programs that speak JEP, an engine's `arena` command |
| `threads` | work shared out between threads |
| `memory` | memory that several processes share, so that engines with the same network keep one copy of it (on Windows) |
| `rng`, `cli` | random numbers; the options of a program's commands |

`NETWORK_ENV` is `JIEQI_NET`, the variable through which the GUI, the arena and training tell an engine its network.

```bash
cargo test -p jieqi-engine-kit
```

## Adding an engine

An engine is a folder of its own beside this one, `engine/<name>`, and never uses another engine's code. It:

1. implements `jep::Engine` and calls `jep::run` when started with no arguments;
2. loads the network that `JIEQI_NET` names, else `<name>.jnn` next to its program;
3. if it needs more than the crates in the root `Cargo.toml`, is a Cargo workspace of its own (`[workspace]` in its `Cargo.toml`), so that its dependencies stay out of every other engine's build;
4. if it trains a network, has a folder in [`train`](../../train#the-code);
5. has a workflow of its own in `.github/workflows`, which also runs when `core` or the kit changes.
