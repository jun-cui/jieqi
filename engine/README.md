# Engines

The Jieqi engines of jieqi.gg, and what they share.

| Folder | Package | |
|---|---|---|
| [`jieqifish`](jieqifish) | `jieqifish` | Jieqifish: alpha-beta search with exact chance nodes for every reveal, and an efficiently updatable neural network (NNUE) trained by self-play alone |
| [`jieqizero`](jieqizero) | `jieqizero` | JieqiZero: Monte Carlo tree search with exact chance nodes, guided by a transformer that values each identity a moving dark piece may have, trained by self-play from zero |
| [`kit`](kit) | `jieqi-engine-kit` | What every engine here shares: the engine protocol (JEP) around a search, limits and clocks, games held by an arbiter, matches against other engines |

The GUI, the arena and the training loop know an engine only through JEP, so they run any program that speaks it.

## Adding an engine

A new engine, `engine/<name>`, is a package of its own in the Cargo workspace (`members` in the root `Cargo.toml`). It:

1. implements `jep::Engine` from the [kit](kit) and calls `jep::run` when started with no arguments;
2. loads the network the `JIEQI_NET` environment variable names, else a file next to its program;
3. is listed in `OURS` in [`shared/server/engines.js`](../shared/server/engines.js), with its program and network file names, so that the GUI and the arena run it from a copy and offer it its runs' networks;
4. if it trains a network, has a folder in [`train`](../train) with its part of a generation.
