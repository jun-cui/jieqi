# Conformance vectors

A copy of the test vectors of [jieqi-standard](https://github.com/jun-cui/jieqi-apps/tree/main/standard), which [`conformance.rs`](../conformance.rs) runs against these crates. They are made there and change only with the standard.

| File | Tests |
|---|---|
| `positions.json` | Position strings and their validity, legal moves, jiang, results, reveal odds |
| `moves.json` | Move codes, and traditional notation in Chinese and English |
| `tree-counts.json` | Tree counts |
| `shuffle.json` | Seed streams, seeded layouts, layout numbers, commitments |
| `games.json` | Scripted games and the results the rules give |
| `records.json`, `records/` | Valid and invalid game records |
