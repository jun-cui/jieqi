# Jieqifish

Jieqifish plays and analyzes Jieqi (揭棋) over the engine protocol of [jieqi-standard](../../standard) (JEP). It is written for Jieqi from the start: its search treats every reveal as the chance event it is, with the exact odds of its own side's pools, and it evaluates positions with a neural network that sees only what its side knows. The network learns from self-play alone, starting from all-zero weights; [`train`](../../train) is the pipeline that does that.

## Using it

```bash
cargo build --release -p jieqifish     # target/release/jieqifish(.exe)
```

Run with no arguments, it speaks JEP on standard input and output. The [GUI](../../gui) and the [arena](../../arena) find it by themselves in every folder of `engines/` and in `target/release`; training keeps `engines/jieqifish` up to date with its newest network.

It plays with the network the `net` option names, else the one the `JIEQI_NET` environment variable names, else `jieqifish.jnn` next to the program. Without one it uses the zero network, which knows nothing but the rules and plays by proven results alone.

| Option | Default | |
|---|---|---|
| `threads` | all cores | Search threads |
| `hash_mb` | 256 | Transposition table, in MiB |
| `net` | | A network file; empty for the one it started with |
| `move_overhead_ms` | 30 | Time kept back from every move for the host |

It accepts the rulesets `jieqi` and `jieqi+open-capture`, each also with `+confined` (rule 11: revealed Advisors stay in the palace and revealed Elephants on their side of the river, so that from the Xiangqi setup with every piece revealed it plays Xiangqi), all four views, and reports `candidates`, `reveal-breakdown`, `kill` and `line`. With a clock it manages its own time; `limits` (`time_ms`, `depth`, `nodes`) and `infinite` work as spec 7 says.

The same program holds the tools that train and test it:

```bash
jieqifish bench 9                        # fixed searches, nodes and speed
jieqifish search "<JPS>" --depth 12      # one position, iteration by iteration
jieqifish selfplay --out g.jqd --net n.jnn --games 1000
jieqifish match --net-a new.jnn --net-b old.jnn --games 400
jieqifish arena --a self --net-a n.jnn --b "node standard/reference/engine/baseline.js" --limits-b depth=2
jieqifish net info n.jnn
```

`match` plays two networks inside one process; `arena` hosts any two JEP programs as the arbiter, each on fresh processes, so the engine can be measured against other engines. `jieqifish help` lists every option.

## How it plays Jieqi

Take the first move of a game, as Red. Every Red piece but the General is dark, so 43 of my 44 legal moves move a dark piece, and each of those turns that piece over into one of six identities. My pool is `A2E2H2R2C2S5`: whichever dark piece I move is a Soldier with probability 5/15 and anything else with 2/15 (spec 8, theorem 2).

**Reveals are chance nodes.** When I consider capturing on `h9` with the dark piece on `h2`, I do not imagine one identity for it. The move has six outcomes, and its value is their average weighted by those odds: if the piece is a Soldier, losing it on `h9` costs little; if it is a Chariot, Black takes it back and I have traded my best piece for an unknown one. The engine searches each outcome as its own line, so a move by a dark piece is worth exactly what it is worth on average, the risk included, and nothing it decides depends on an identity it cannot know. This is expectimax, inside alpha-beta.

**What it knows is what its side knows.** Suppose Black has captured two of my dark pieces. Black was told what they were; I was not. My pool still holds their identities, so it has 2 more identities than I have dark pieces left, and the odds of my next reveal are computed over all of them. That is exact for what I know (theorem 2). Black's dark pieces are different: every one Black lost was captured by me, so I was told each identity, and my pool for Black is exactly what Black has left. The engine gets this from the host's move codes (`:?` for Black's captures, `:H` for mine) and never uses anything else. Inside the search, a capture of a dark piece is not branched on: the captured identity stays in the pool, as if neither side were told, which is exact for that state of knowledge and only leaves out what the capturer will learn.

**Scores are expected scores.** Averaging needs a scale on which averages mean something, so a score stands for the expected score of the side to move: `s` means `1 / (1 + e^(-s/400))`, a win counting 1 and a draw ½. Alpha-beta compares scores directly; a chance node converts its outcomes to expected scores, averages them and converts back. Kills (rule 8.1) are kept apart as proofs: a chance node is a proven win only when every outcome is, in as many moves as the slowest of them, which is what JEP's `kill` promises.

**Pruning chance nodes.** Plain expectimax searches every outcome fully; the engine does less. Alpha-beta only ever asks whether a value is below, inside or above a window, and most of the time the window has zero width ("is this move worth at least 0.62?"). A chance node keeps a lower and an upper bound on every outcome and stops as soon as the weighted bounds settle the question:

1. every outcome is searched once against the node's own window, most likely first, which cheaply says whether it lies above or below;
2. if that is not enough, the values those searches came back with are used as estimates: say they put the average at 0.64, above 0.62. Then the outcomes that came back low only have to be shown not to be much lower, each by its share of the 0.02 margin, again with zero-width windows;
3. only if the node is still open is an outcome searched again with the window that would decide the node given the bounds of the others (Ballard's Star1), which either decides it or pins that outcome down.

**Unlikely outcomes are searched less deeply.** In that first move, the Soldier outcome of each reveal is searched to the full depth and the five that are only 2/15 likely each a ply less. Nearly every move of the opening reveals a piece, and searching every outcome to the full depth spent most of the nodes on the outcomes that weigh least; without this the search is 37 Elo weaker at 5,000 nodes a move.

A test compares the search, with its heuristics switched off, against plain expectimax on positions from real games: the values agree to the last unit.

**The rest of the search** is a modern alpha-beta: iterative deepening with aspiration windows, principal variation search, a lock-free transposition table shared by all threads (lazy SMP), null-move pruning, reverse futility pruning, late-move reductions and pruning, futility pruning, history, continuation history, killers and counter moves, and an extension for moves that give jiang. Late-move pruning keeps many moves, since a Jieqi position has many: at depth 1 a node skips quiet moves only after its first 12 (25 while its evaluation improves). Neither kind of futility pruning is used once a kill is in sight, where it could hide a quicker one. Reverse futility pruning also stays off when the side to move stands to lose more than its lead to a trapped piece or to two pieces attacked at once, which is what an evaluation misjudges most. A capture that loses material by exchange (static exchange evaluation, with dark pieces at the average of their pool) is tried after the quiet moves. The quiescence search resolves captures by revealed pieces, leaving out those that lose material by exchange; it does not open chance nodes for captures by dark pieces (those are left to the main search), and when a dark piece is the only way out of jiang, its outcomes are scored by evaluation alone. Repetition follows rule 9 through the history the host sends. A move that rule 9.8 forbids is never played. In the search, a cycle without an offender is a draw, and a cycle that its offender has just gone round is lost for it, since it would have to break it; an offender to move is searched as usual, because it has to change its move and what that is worth is still to be found. The natural move limit and bare Generals are draws, and a side with no legal move has lost, in the order of rule 8.9. All of this holds in the quiescence search too, where a chain of jiang and evasions could otherwise go round in a circle until the move limit.

**How these were chosen.** Each was measured in games between two versions of the search with the same network, every layout played with both colors: 4,000 games at 5,000 nodes a move, good to about ±10 Elo. Against the search before them, the generous late-move pruning, the shallower unlikely outcomes, the two uses of exchange evaluation and a reverse futility margin of 80 a ply instead of 110 together score +128 Elo at 5,000 nodes a move (8,000 games) and +123 at 20,000; an earlier version of the combination scored +69 at 1,000 nodes and +118 at 50,000, so the gain is no artifact of short searches. Taken out one at a time: the old late-move pruning −54, every outcome to the full depth −37, losing captures back in the quiescence search −13, the old reverse futility margin −12, losing captures back among the good ones −4. The kill guards cost nothing measurable. The other margins (futility, null move, reductions, aspiration windows, the jiang extension) were already as good as any value tried; razoring, pruning by history and pruning exchange-losing moves in the main search gained nothing or lost, and are left out. Two later changes came from a game in which the search hid the best move at every depth from 7 on: the quiescence search no longer skips captures by a fixed margin (+5 Elo in 10,000 games), and reverse futility pruning looks for trapped and doubly attacked pieces (+5 in 6,000 games). Together they score even with the search before them at 20,000 nodes a move (4,000 games).

## The network

The evaluation is an efficiently updatable neural network (NNUE), computed in integers with AVX-512 VNNI or AVX2 where the CPU has them:

- **Piece inputs, from each side's view.** The board turned so that the side's own pieces start at the bottom and mirrored when its General stands right of the middle; the General's point picks one of six weight buckets. Within a bucket: every revealed piece on every point, every dark piece on its starting point, the side's pool and the opponent's pool as counts ("holds at least two Chariots"), and how far the natural move limit has run. About 60 of 6,942 are active at once.
- **Threat inputs.** Every attack of one piece on another (the General aside, as the attacked piece): whose the attacker is and how it moves, whose the attacked piece is, what it is or that it is dark, and where it stands, seen from the side's view as above. A piece attacks the points it could capture on, its own pieces' included, so the same inputs say what is attacked and what is defended. About 20 to 40 of 13,596 are active.
- **Layers.** 512 sums per side, the piece part and the threat part each updated move by move from the few inputs that change; added, clipped and multiplied pairwise into 256 per side; the side to move's and the opponent's joined; one of four small stacks (16, then 32 units), chosen by the number of pieces on the board; plus a linear term straight from the inputs, where material is learned first.
- **Output.** The logit of the expected score of the side to move.

The network sees the pools of the view it is asked about, so its value is the expected result *for someone who knows what that side knows*: a pool larger than the dark pieces on the board tells it that its side has lost pieces it could not identify, and that the opponent knows more.

**Why threat inputs.** Say my Chariot stands on e4, Black's Cannon on e9 and a Black Horse on e7 between them. Whether my Chariot is attacked depends on three points at once: the Cannon, exactly one piece between, and nothing else in the way. Piece inputs give the first layer one weight per piece and point, added up, and no sum of such weights can say "attacked over exactly one screen", or "this file is open", or "this Horse's leg is free". The network had to learn such things from the positions they lead to, and mostly could not. With threat inputs "Black's Cannon attacks my Chariot on e4" is one input and "my Horse defends it" another, so hanging pieces, forks and exchanges are visible in the evaluation itself, not only to the search. Trained on the same 46 million positions as a network without them, a network with them won 57.9% of 4,000 games against it at 5,000 nodes a move: +55 ± 11 Elo.

A move changes few attacks: those of the piece that moves and of the one it captures, those on its two points, and those of the Chariots, Cannons, Horses and Elephants whose lines, legs or eyes run through them. The engine finds exactly those (a test plays thousands of random games and checks every move's changes against the attacks counted afresh) and adds and subtracts only their rows. The threat part is summed afresh only when the view's mirroring changes. Its weights are bytes: trained ones stay far inside the ±0.5 a byte holds on the first layer's scale, and the table is half the size.

A network file (`.jnn`) holds a short header with the layer sizes and a description ("jieqifish gen 172"), the weights, and a checksum; `jieqifish net info` prints the id the engine reports in its hello (`x_net`), which the GUI checks against the file it chose.

## Speed

One thread of a Ryzen 7 7800X3D: about 2.3 million nodes per second in `bench 5` with a trained network, threat inputs included. Self-play runs 42 games a second at 5,000 nodes a move on 15 threads, 20 at 10,000. The search always works out the root's sums, so every evaluation updates from a position a ply or two back, even when the transposition table spared it the positions between; long searches, which find most evaluations in the table, gain the most from that.

## Tests and conformance

```bash
cargo test --release -p jieqifish
```

The unit tests check the score scale, every network input and its incremental updates against a full recomputation, the vector code against the portable code, network files, the transposition table, the chance-node search against plain expectimax, kill detection and training records. `tests/jep.rs` runs the engine checks of spec 9, section 3 against the real program. A game hosted by the standard's own arbiter (`node standard/reference/bin/jieqi.js match --red "target\release\jieqifish.exe" ...`) runs without a protocol error and its records validate.

`jieqifish bench` before and after a change to the search: the same nodes at every depth mean the search is unchanged, move for move.

Conforms to jieqi-standard: Engine.

## Layout of the code

```
src/main.rs         the program: the protocol, and the commands that train and test the engine
src/protocol.rs     the engine as the protocol drives it: its name, options and searches
src/score.rs        the score scale, expected scores, proven results
src/pos.rs          the position the search works on
src/nnue/           the network: inputs, accumulators, layers, file format
src/search/         threads and when to stop (mod.rs), the transposition table, histories, bench
  searcher.rs       one thread: iterative deepening, alpha-beta, quiescence, the rules in the tree
  searcher/         chance nodes, move ordering and exchanges, the search's tests
src/selfplay.rs     self-play games and matches between networks
src/data.rs         training records
tests/jep.rs        the protocol, against the program
```

The protocol loop, limits and clocks, games held by an arbiter, matches against other engines, random numbers and command-line options are shared by every engine here, in [`engine/kit`](../kit).
