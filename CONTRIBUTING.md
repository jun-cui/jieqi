# Contributing

Bug reports, corrections and pull requests are welcome for every module.

## Where a change belongs

The documents in [`standard/spec`](standard/spec) say how the game is played, written down and analyzed, and the programs follow them. A change to the documents has [rules of its own](standard/CONTRIBUTING.md). It brings the vectors and the reference implementation with it, and `core`, `gui` and `arena` follow in the same pull request.

The modules depend on each other only as the [README](README.md#how-the-modules-fit-together) shows. The standard depends on none of them, and the GUI, the arena and an engine know nothing of each other except JEP. Nothing is copied from one module into another; what the GUI and the arena share is in `shared`.

## Checks

| Module | Before sending a change |
|---|---|
| `standard` | `npm run check:standard` |
| `core` | `npm run check:core`, and `cargo bench -p jieqi-core` before and after a change to `jieqi-board` |
| `engine`, `train` | `npm run check:core` (it covers the whole Cargo workspace), and `taida bench` before and after a change to the engine's search (the same nodes mean the same search); `python -m jieqi_train selftest` (in `train`) after a change to its training |
| `gui`, `arena`, `shared`, `bridge` | `npm run check:apps`, and a look at both apps in a browser; `node bridge/check.js` with each engine after a change to the bridge's dialect |
| Any Markdown file | `npm run check:docs` |

## Terminology

Please use the terms in the [glossary](standard/spec/02-glossary.md), in American English, in text, identifiers and messages alike. Section 2.8 of the glossary lists the terms from other board games that are not used and what to say instead.
