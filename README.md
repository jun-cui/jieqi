# jieqi

Everything for playing and analyzing Jieqi (揭棋) by computer: a standard, a rules library, the engine Taida, a GUI and an arena. All of it is written for Jieqi itself. None of it is a fork of a chess or Xiangqi program.

| Module | Contents | Written in |
|---|---|---|
| [`standard`](standard) | jieqi-standard: the rules, the glossary, the formats for positions, moves and game records, shuffles, the engine protocol (JEP), test vectors and a reference implementation | Markdown, JavaScript |
| [`core`](core) | jieqi-core: bitboards and strictly legal move generation, positions, games, shuffles and records | Rust |
| [`engine`](engine) | Taida: alpha-beta search with exact chance nodes for every reveal and an efficiently updatable neural network; the kit it is built on (the engine protocol and UCI, limits, matches) | Rust |
| [`train`](train) | Training the engine's network by self-play alone, from zero, with a strength chart | Python, Rust |
| [`gui`](gui) | Jieqi GUI: play and analyze with any engine | JavaScript |
| [`arena`](arena) | Jieqi Arena: matches between two engines, with the arena as the arbiter | JavaScript |
| [`bridge`](bridge) | Jieqi bridge: the other Jieqi engines (AB-JChess, jqe, Pikafish's Jieqi branches), which speak UCI, run as JEP engines | JavaScript |
| [`shared`](shared) | What the GUI and the arena share: the local server, the engine list, the board | JavaScript |

## How the modules fit together

```
             ┌──► core ───► engine ◄──► train
standard ────┤                 │
             └──► gui, arena ◄─ JEP ◄── bridge ◄── UCI ── other engines
```

- `standard` depends on none of the others. Where a program and its documents disagree, the program is wrong.
- `core` implements the standard. Its tests run the vectors in [`standard/conformance`](standard/conformance).
- The engine in `engine` takes its rules from `core` and speaks JEP through the engine kit.
- `train` runs the engine's self-play and trains its network; the engine reads the networks it writes.
- `gui` and `arena` take their rules from the reference implementation in [`standard/reference`](standard/reference) and know engines only through JEP, so they run any engine that speaks it. Both find the engines in `engines/` by themselves.
- The other Jieqi engines speak UCI, in the dialect of Pikafish's Jieqi branch. `bridge` speaks JEP for them, with the reference implementation's rules, so the GUI and the arena run them as well. The engine here speaks that dialect too, so it also runs in hosts written for it, such as JieqiBox.

## Getting started

You need Node.js 22.12 or newer for the GUI, the arena and the bridge, and Rust 1.89 or newer for the core and the engine. The standard alone needs Node.js 20 and nothing to install.

```bash
npm install       # once: it links the packages here to each other, and downloads nothing
npm run gui       # the GUI, in a window of its own
npm run arena     # the arena
```

On Windows, `gui.cmd` and `arena.cmd` do all of that with a double click.

To play or test against AB-JChess, jqe or an engine of Pikafish's Jieqi branches, put it in `engines/<name>/` with an `engine.json`; [`bridge`](bridge) says how, and where each comes from.

```bash
npm run viewer    # the standard's record viewer, at http://localhost:8080/viewer/
npm run check     # the tests and checks of every module
```

To train the engine (on Windows with an AMD Radeon card; see [`train`](train) for others):

```powershell
powershell -ExecutionPolicy Bypass -File train\setup.ps1   # once
.\train.cmd 3                                              # three hours; run it again to continue
```

The Rust crates are one Cargo workspace and the JavaScript packages one npm workspace, so `cargo` and `npm` also work from here: `cargo test --workspace --all-features`, `npm test -w jieqi-arena`. Each module has a README of its own.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[MIT](LICENSE), except for the specifications, schemas and documentation of the standard, which are under [CC BY 4.0](standard/LICENSE-DOCS.md).
