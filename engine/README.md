# Engine

The Jieqi engine of jieqi.gg, and the kit it is built on.

| Folder | Package | |
|---|---|---|
| [`taida`](taida) | `taida` | Taida: alpha-beta search with exact chance nodes for every reveal, and an efficiently updatable neural network (NNUE) trained by self-play alone |
| [`kit`](kit) | `jieqi-engine-kit` | What every engine here shares: the engine protocol (JEP) around a search, limits and clocks, games held by an arbiter, matches against other engines |
| [`profile-build`](profile-build) | `profile-build` | `cargo profile-build`: builds Taida with a profile of its own search, which makes it [about 2% faster](taida/README.md#speed) |

The GUI, the arena and the training loop know an engine only through JEP, so they run any program that speaks it.

Taida also speaks UCI, in the dialect of Pikafish's Jieqi branch, for the hosts written for it: JieqiBox, jqe's match harness, the bots built on PikaJieQi. A host whose first line is `uci` gets UCI instead of JEP ([the kit](kit)); point such a host at the program and set `EvalFile` to a network, or leave it empty for the one beside the program. Going the other way, the [bridge](../bridge) runs the engines that speak only UCI in this repository's GUI and arena.

## Adding an engine

A new engine, `engine/<name>`, is a package of its own in the Cargo workspace (`members` in the root `Cargo.toml`). It:

1. implements `jep::Engine` from the [kit](kit) and calls `jep::run` when started with no arguments;
2. loads the network the `JIEQI_NET` environment variable names, else a file next to its program;
3. is listed in `OURS` in [`shared/server/engine-files.js`](../shared/server/engine-files.js), with its program and network file names, so that the GUI and the arena run it from a copy and offer it its runs' networks;
4. if it trains a network, has a folder in [`train`](../train) with its part of a generation.
