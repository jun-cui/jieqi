# jieqi

Everything for playing and analyzing Jieqi (揭棋) by computer: a standard, a rules library, the engines Jieqifish and JieqiZero, a GUI and an arena. All of it is written for Jieqi itself. None of it is a fork of a chess or Xiangqi program.

| Module | Contents | Written in |
|---|---|---|
| [`standard`](standard) | jieqi-standard: the rules, the glossary, the formats for positions, moves and game records, shuffles, the engine protocol (JEP), test vectors and a reference implementation | Markdown, JavaScript |
| [`core`](core) | jieqi-core: bitboards and strictly legal move generation, positions, games, shuffles and records | Rust |
| [`engine`](engine) | Jieqifish: alpha-beta search with exact chance nodes for every reveal and an efficiently updatable neural network; JieqiZero: Monte Carlo tree search with exact chance nodes and a transformer; the kit every engine shares (the engine protocol, limits, matches) | Rust |
| [`train`](train) | Training the engines' networks by self-play alone, from zero, with a strength chart | Python, Rust |
| [`gui`](gui) | Jieqi GUI: play and analyze with any engine | JavaScript |
| [`arena`](arena) | Jieqi Arena: matches between two engines, with the arena as the arbiter | JavaScript |
| [`shared`](shared) | What the GUI and the arena share: the local server, the engine list, the board | JavaScript |

## How the modules fit together

```
             ┌──► core ───► engine ◄──► train
standard ────┤                 │
             └──► gui, arena ◄─ JEP
```

- `standard` depends on none of the others. Where a program and its documents disagree, the program is wrong.
- `core` implements the standard. Its tests run the vectors in [`standard/conformance`](standard/conformance).
- Each engine in `engine` takes its rules from `core` and speaks JEP through the engine kit.
- `train` runs the engine's self-play and trains its network; the engine reads the networks it writes.
- `gui` and `arena` take their rules from the reference implementation in [`standard/reference`](standard/reference) and know engines only through JEP, so they run any engine that speaks it. Both find the engines in `engines/` by themselves.

## Getting started

You need Node.js 22.12 or newer for the GUI and the arena, and Rust 1.89 or newer for the core. The standard alone needs Node.js 20 and nothing to install.

```powershell
gui.cmd           # the GUI, in a window of its own (or: npm run gui)
arena.cmd         # the arena (or: npm run arena)
```

```bash
npm install       # once, for the checks
npm run viewer    # the standard's record viewer, at http://localhost:8080/viewer/
npm run check     # the tests and checks of every module
```

To train an engine (on Windows with an AMD Radeon card; see [`train`](train) for others):

```powershell
powershell -ExecutionPolicy Bypass -File train\setup.ps1   # once
.\train.cmd 3                                              # Jieqifish, three hours; run it again to continue
.\train.cmd 24 jieqizero                                   # JieqiZero, a day; run it again to continue
```

The Rust crates are one Cargo workspace and the JavaScript packages one npm workspace, so `cargo` and `npm` also work from here: `cargo test --workspace --all-features`, `npm test -w jieqi-arena`. Each module has a README of its own.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[MIT](LICENSE), except for the specifications, schemas and documentation of the standard, which are under [CC BY 4.0](standard/LICENSE-DOCS.md).
