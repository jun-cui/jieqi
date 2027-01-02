# jieqi-core

The rules of Jieqi (揭棋) in Rust: a bitboard with strictly legal move generation, and on top of it the positions, games, shuffles and records defined by [jieqi-standard](https://github.com/jun-cui/jieqi-apps/tree/main/standard). There is no search and no evaluation. It is meant as the ground to build engines, arbiters and tools on.

## Crates

| Crate | Contents | Depends on |
|---|---|---|
| [`jieqi-board`](crates/board) | Points, pieces, bitboards, attack tables, jiang, legal moves (spec 1, rules 1 to 6) | |
| [`jieqi-game`](crates/game) | Pools, positions and position strings, move codes, games, results, repetition, tree counts, traditional notation (spec 1, 3, 4 and 8) | `jieqi-board` |
| [`jieqi-shuffle`](crates/shuffle) | Drawing layouts, seeds, commitments, layout numbers (spec 6) | `jieqi-game` |
| [`jieqi-record`](crates/record) | Reading, checking, redacting and writing game records (spec 5) | `jieqi-shuffle` |
| `jieqi-core` | All of the above in one place | |

The board holds only what everyone can see. What a party knows about the hidden pieces is in the pools of its position, and the arbiter's secret is in a layout of its own, so neither can be handed on by accident.

`jieqi-board` and `jieqi-game` have no dependencies. All `unsafe` code is in `jieqi-board`; the other crates forbid it.

## Using it

```toml
[dependencies]
jieqi-core = { git = "https://github.com/jun-cui/makojie" }
```

An engine that needs neither records nor shuffles can turn them off with `default-features = false`. Crates in this repository write `jieqi-core.workspace = true`, which has them off, and add the features they need.

| Feature | Default | Adds |
|---|---|---|
| `record` | yes | Game records |
| `secure` | yes | Shuffles from the operating system's secure random source |
| `shuffle` | yes | Seeded layouts, commitments and layout numbers |
| `serde` | no | Positions, move codes and the like as JSON strings |

```rust
use jieqi_core::*;

// A position string and the moves since, as an engine receives them.
let start: Position =
    "xxxxgxxxx/9/1x5x1/x1x1x1x1x/9/9/X1X1X1X1X/1X5X1/9/XXXXGXXXX r A2E2H2R2C2S5 a2e2h2r2c2s5 0 1"
        .parse()?;
let mut game = Game::new(start, Ruleset::JIEQI);
for code in ["h2e2=C", "b7b0=C:?"] {
    game.play(code.parse()?)?;
}

// A search works on a copy of the position, or of the board alone.
let mut position = game.position().clone();
let mut moves = MoveList::new();
position.board().generate(Moves::All, &mut moves);
for &mv in &moves {
    if position.board().is_dark(mv.from()) {
        // A reveal is a chance event, with odds that come from the pool.
        for odds in position.pool(position.turn()).odds() {
            let undo = position.make_move(mv, Some(odds.identity), None);
            // ... search, and weigh the result by odds.probability() ...
            position.unmake_move(undo);
        }
    } else {
        let undo = position.make_move(mv, None, None);
        // ... search ...
        position.unmake_move(undo);
    }
}
```

An arbiter draws a sealed shuffle, publishes the commitment, and gives each side its own view of every move:

```rust
let start = Position::start();
let shuffle = SealedShuffle::secure(&start);
println!("{}", shuffle.commitment());

let mut game = Game::with_layout(start, shuffle.layout().clone(), Ruleset::JIEQI)?;
let played = *game.play("h2h9".parse()?)?;
played.code_for(View::Red, game.rules());      // for example h2h9=S:A
played.code_for(View::Black, game.rules());    // for example h2h9=S:?

let record = Record::new(&game, View::Arbiter).with_shuffle(&shuffle);
let public = record.redacted(View::Public).expect("a narrower view");
```

More in [`examples`](examples):

```bash
cargo run --example tour
cargo run --example arbiter -- demo            # a random game, with what each player is told
cargo run --release --example tree_count -- 4  # tree counts split by the first move
```

## Conformance

Conforms to jieqi-standard: Rules, Positions, Moves, Traditional notation, Record reader, Record writer. For an Arbiter, the library provides everything but the program that runs the game. The Engine and Host classes are about programs that speak the engine protocol, which is not part of this library.

[`tests/conformance.rs`](tests/conformance.rs) runs all the vectors in [`tests/vectors`](tests/vectors).

## Speed

One thread of a Ryzen 7 7800X3D, from `cargo bench`:

| | |
|---|---|
| Tree counts in layout mode | 540 to 800 million per second |
| The same with the last move made as well | 81 to 95 million per second |
| Generate all legal moves | 44 to 67 ns |
| Count them | 33 to 55 ns |
| Find out whether there is one | 9 to 18 ns |
| Make and unmake a move | 11 ns |
| Find out whether a side is under jiang | 3 to 5 ns |
| Find out whether a move is legal | 9 to 11 ns |

Where the speed comes from:

- **Legality without trying moves.** One pass over the opposing pieces that bear on the General finds those that give jiang, the pieces that shield the General, and the empty points on which a piece would become a Cannon's screen. Every move that involves none of them is legal as it is, so whole sets of moves are written or counted at once. A shield may only move along its line, and what it can do there is mostly decided without a test as well.
- **Small tables.** A Chariot's or Cannon's lines are looked up one at a time, with the occupancy of a column gathered by one multiplication. The tables take 15 KiB, so they stay in the L1 cache. A Horse's legs and an Elephant's eyes are hashed into 4 bits by one multiplication.
- **One byte per point** says what a piece moves as, whose it is and whether it is dark. The same byte indexes the table of keys.
- **Move lists cost nothing to create.** With AVX-512 the moves of a Chariot or Cannon are written 32 points at a time.
- **Everything is built at compile time**: attack tables, keys, starting points.

The repository's [`.cargo/config.toml`](../.cargo/config.toml) builds for the CPU of the machine (`target-cpu=native`). That setting does not carry over to programs elsewhere that depend on this library. They should set it themselves, or at least enable `popcnt` and `bmi1`, to get these figures.

## Tests

```bash
cargo test --workspace --all-features
```

Besides the vectors and tests of single rules, the tests compare legal moves, attackers, jiang, chases and repetition verdicts with a deliberately naive implementation of the rules, on several hundred thousand positions from random games and random set-ups.

## Contributing

See [CONTRIBUTING.md](../CONTRIBUTING.md). Run `cargo bench` before and after a change that touches `jieqi-board`.

## License

GNU Affero General Public License, version 3: see [LICENSE](../LICENSE).
