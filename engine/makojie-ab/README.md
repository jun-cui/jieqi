# Makojie AB

Makojie AB plays and analyzes Jieqi (揭棋) with an alpha-beta search and an efficiently updatable neural network (NNUE). It was written for Jieqi from the start: every reveal is the chance event it is, with its exact odds, and the network judges a position by what its side knows and nothing more.

## Using it

```bash
cargo build --release -p makojie-ab     # target/release/makojie-ab(.exe)
cargo profile-build                     # the same program, about 2% faster
```

The second build needs Rust's LLVM tools (`rustup component add llvm-tools`). Put a network next to the program as `makojie-ab.jnn`; every [release](https://github.com/jun-cui/makojie/releases) has one. Without a network the engine knows nothing but the rules.

Started without arguments, the program is an engine for a GUI or another host, and speaks the protocol it is spoken to in:

- **JEP**, the engine protocol of [jieqi-standard](https://github.com/jun-cui/jieqi-apps/tree/main/standard), for the [Jieqi GUI and Arena](https://github.com/jun-cui/jieqi-apps).
- **UCI**, in the dialect of Pikafish's Jieqi branch, for hosts such as JieqiBox.

| Option | UCI | Default | |
|---|---|---|---|
| `threads` | `Threads` | all cores | Search threads |
| `hash_mb` | `Hash` | 256 | Transposition table, in MiB |
| `net` | `EvalFile` | | A network file; empty for the one next to the program |
| `move_overhead_ms` | `Move Overhead` | 30 | Time kept back from every move for the host |

The same program holds the tools that train and test it. `makojie-ab help` lists all of their options:

```bash
makojie-ab bench                              # fixed searches: nodes and speed
makojie-ab search "<position>" --depth 12     # one position, iteration by iteration
makojie-ab match --net-a new.jnn --net-b old.jnn --games 400
makojie-ab match --net-a n.jnn --net-b n.jnn --params-a "lmp_base=12" --games 8000
makojie-ab arena --a self --net-a n.jnn --b "other.exe" --limits-b nodes=5000
makojie-ab selfplay --net n.jnn --out games.jqd --games 1000
makojie-ab tune --net n.jnn --tune "rfp_margin=99:50:200:8" --iterations 12000
makojie-ab net info n.jnn
```

## How it plays Jieqi

Take Red's first move. 43 of the 44 legal moves turn a dark piece over, and whichever it is, it becomes a Soldier with probability 5/15 and anything else with 2/15.

**Reveals are chance nodes.** A move by a dark piece has up to six outcomes, and its value is their average, weighted by the odds. If the piece on `h2` captures on `h9` and turns out to be a Soldier, losing it there costs little; if it is a Chariot, the best piece is traded for an unknown one. The engine searches each outcome as a line of its own, so the risk is part of the price and no decision rests on an identity that it cannot know.

**It knows what its side knows.** When the opponent captures a dark piece, only the opponent is told what it was. The identity stays in the engine's pool, and the odds of its next reveals count it in. That is exact for what the side knows.

**Scores are expected scores.** An average needs a scale on which averages mean something, so a score stands for the expected result, a win counting 1 and a draw ½. Forced wins are kept apart as proofs: a reveal is a proven win only if every outcome is.

**Chance nodes are pruned.** Searching every outcome to the end would waste most of the nodes. The search keeps a lower and an upper bound on each outcome and stops as soon as the average is known to be good enough or not. All outcomes are looked at before any is searched, and the unlikely ones are searched less deeply.

**The rest is a modern alpha-beta search**: iterative deepening with aspiration windows, principal variation search, a lock-free transposition table shared by all threads, null moves, reverse futility and futility pruning, late-move pruning and reductions, singular extensions, a quiescence search that also tries quiet jiang and captures by dark pieces, and histories that correct the evaluation. Repetition follows the rules in full, with perpetual jiang and perpetual chase. Every number of it is a parameter that matches and tuning can change ([`params.rs`](src/search/params.rs)).

## The network

| | |
|---|---|
| Piece inputs | 6,942: every revealed or dark piece on every point, both pools, and the natural move limit, in six buckets by the General's point |
| Threat inputs | 112,560: every attack of one piece on another, and where the attacker stands |
| First layer | 512 sums for each side, updated from move to move |
| Output | One of eight small stacks (16 and 32 units), chosen by the pieces on the board and how many are dark |
| Arithmetic | Integers, with AVX-512 VNNI or AVX2 where the CPU has them |

The threat inputs are what a Jieqi network needs most. Whether a Chariot is attacked by a Cannon depends on three points at once, and no sum of weights for single pieces can say it; here it is one input.

[Training](../../train) makes the networks, by self-play alone.

## Tests

```bash
cargo test -p makojie-ab
```

The tests check the network's incremental updates against a full computation, the vector code against the portable code, and the chance-node search against plain expectimax. `tests/jep.rs` plays host to the real program. After a change that should not alter the search, `makojie-ab bench` has to count the same nodes as before.

## The code

```
src/main.rs         the program and its commands
src/protocol.rs     the engine as a host sees it: name, options, searches
src/pos.rs          the position the search works on
src/score.rs        scores, expected scores, proven results
src/nnue/           the network: inputs, accumulators, layers, file format
src/search/         threads, transposition table, histories, time, parameters
  searcher/         one thread: root, alpha-beta, chance nodes, quiescence, move ordering
src/games/          self-play, matches, tuning
src/data.rs         training records
```
