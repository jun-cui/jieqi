# jieqi-engine-kit

What every Jieqi engine of this repository shares, so that a new engine writes its search and its network and nothing else.

An engine implements `jep::Engine`:

| Method | |
|---|---|
| `about` | its name, author, version and what it plays, for hello |
| `options`, `set_option` | its options; the protocol adds one of its own, `move_overhead_ms` |
| `new_game` | forgets what earlier games taught it |
| `control` | stops a running search and counts its nodes, from the protocol's thread |
| `search` | searches a root within its limits, reporting as it goes, and returns the move and its value |

and `jep::run(engine)` speaks the engine protocol of [jieqi-standard](../../standard) (JEP, spec 7) for it on standard input and output. A search runs on a thread of its own while the protocol keeps answering `stop`, `ping` and `quit`; the host's clock, move time or limits reach it as `search::Limits`.

| Module | |
|---|---|
| `jep` | the protocol around any engine |
| `search` | what a search is given (the root, the limits, the clock) and what it reports |
| `table` | a game held by an arbiter, each side seeing its own view; match tallies and game records |
| `arena` | paired games between any two programs that speak JEP, an engine's `arena` command |
| `rng`, `cli` | random numbers; the options of a program's commands |

`NETWORK_ENV` is `JIEQI_NET`, the variable through which the GUI, the arena and training tell an engine its network.

```bash
cargo test --release -p jieqi-engine-kit
```
