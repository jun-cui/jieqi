# Contributing

Bug reports, corrections and pull requests are welcome.

## Where a change belongs

- **`core`** has the rules of Jieqi and nothing else. They are those of [jieqi-standard](https://github.com/jun-cui/jieqi-apps/tree/main/standard): where the code and the standard disagree, the code is wrong.
- **`engine/kit`** has what every engine uses. Something moves here when a second engine needs it, not before.
- **`engine/<name>`** has everything else about an engine. Engines never use each other's code.
- **`train/jieqi_train`** is the training loop, and **`train/<name>`** an engine's part of it.

## Checks

```bash
cargo fmt --all --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-features
```

- After a change to `jieqi-board`: `cargo bench -p jieqi-core`, before and after.
- After a change to the search: `makojie-ab bench`, before and after. The same nodes mean the same search. A change that plays differently needs a match against the version before it (`makojie-ab match`).
- After a change to the training: `python -m jieqi_train selftest` in `train`.

Please use the terms of the [glossary](https://github.com/jun-cui/jieqi-apps/blob/main/standard/spec/02-glossary.md), in American English, in text, names and messages alike.
