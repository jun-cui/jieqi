# JieqiZero: design

JieqiZero will be the second engine of this repository: Monte Carlo tree search (MCTS) with explicit chance nodes, guided by a transformer network, and trained from zero by self-play in the manner of AlphaZero. It stands beside [Jieqifish](../jieqifish), the alpha-beta engine with an efficiently updatable network, and shares with it only what every engine here shares: the rules from [`core`](../../core), the engine protocol, limits, matches and arbitrated games from the [kit](../kit), and the training loop in [`train`](../../train).

This document is the design, written before any of it was implemented, so that it could be reviewed and changed while that was still cheap. It is kept as it was reviewed; [section 13](#13-as-implemented) says what the implementation changed and what was measured, and the engine's [README](README.md) describes the engine as it is.

## 1. Goals

1. **A conforming engine.** JieqiZero passes the engine checks of [spec 9](../../standard/spec/09-conformance.md#3-engines-and-hosts), plays the rulesets Jieqifish plays (`jieqi` and `jieqi+open-capture`, each also with `+confined`) from all four views, and reports `candidates`, `reveal-breakdown`, `capture-breakdown`, `wdl`, `kill` and `line`.
2. **From zero.** No human games, no games or evaluations of other engines, no opening library, no endgame database. Facts the rules decide (where a piece can move, what it attacks) may be inputs to the network; judgements about positions may not.
3. **Stronger than Jieqifish, measured.** At equal time per move on this machine (Ryzen 7 7800X3D, Radeon RX 7900 XTX, 32 GB), each engine on the hardware it is built for, on paired layouts (each layout played twice, colors swapped). Milestones on the way: the standard's baseline, then Jieqifish at fixed nodes, then Jieqifish at equal time.
4. **Invariants that never break.** No illegal or forbidden move is ever sent. Every reveal probability is the pool odds of the engine's view. `kill` is reported only when it holds for every outcome. A single-threaded search with a given seed and network is repeatable.
5. **The same loop.** `train.cmd 3 jieqizero` trains it as `train.cmd` trains Jieqifish: resumable at any moment, rated and charted, and installed where the GUI and the arena find it.

## 2. What Jieqi asks of an AlphaZero design

AlphaZero was designed for games of perfect information without chance. Jieqi has chance and a little private information, and each property below shapes one part of the design.

| Property of Jieqi | Consequence |
|---|---|
| 43 of the 44 first moves reveal a piece, and every reveal has exact odds ([spec 8, theorem 2](../../standard/spec/08-probability.md#2-the-exchangeability-theorem)) | Chance nodes with the exact odds; a network head that values each identity a moving dark piece could turn out to have, so that a chance node is worth the exact average of its outcomes from its first visit (sections 4.3, 5.3) |
| Players know different things only through capture disclosures: each side knows the opponent's remaining dark identities exactly, but its own only as a pool | The tree holds what the searching side knows and nothing more, and the network is told whose knowledge its input stands for (4.1, 5.1, 7.1) |
| The layout decides many games: in about half of Jieqifish's game pairs, each side won once with the same layout | Value targets lean on the search's value rather than the result; every match is played on paired layouts (7.2, 7.5) |
| Repetition has offenders and forbidden moves ([rule 9](../../standard/spec/01-rules.md#9-repetition)) | The rules are applied exactly at every node from the line's own history, and the network sees enough history to anticipate them (4.5, 5.1) |
| 120 moves without a capture draw | The limit count is an input, and a head predicts how many moves are left (5.1, 5.3) |
| Tactics are dense: screens, legs and eyes decide what attacks what | Attack inputs, a solver that carries proven results up the tree, and short kill probes at new nodes (4.6, 5.1) |
| Positions have dozens of legal moves, and a move by a dark piece up to 6 outcomes | Self-play searches its root with Gumbel sequential halving, which improves the policy even with few simulations (4.4, 6.2) |

## 3. Overview

```
                    engine/jieqizero (Rust): one program, as Jieqifish is
  host ◄── JEP ──► protocol ─► search ──────────────► evaluator ─► backend
                               decision, chance and    batches,     ONNX Runtime:
                               terminal nodes; solver; cache        DirectML, CUDA,
                               kill probes                          MIGraphX or CPU
                   selfplay ─► games (.jzg)              ▲
                                  │                      │ network (.jzn)
                                  ▼                      │
  train/jieqizero (Python): loader (Rust, the engine's own encoder) ─► PyTorch ─► export ─► verify
```

| Part | Where | Contents |
|---|---|---|
| Engine | `engine/jieqizero` | the program and its library: protocol, encoder, search, evaluator and backends, kill probes, self-play, matches, records, bench |
| Loader | `train/jieqizero/loader` | a small Rust library the trainer loads with `ctypes`; it reads games and renders training samples with the engine's own encoder, so that trainer and engine cannot disagree on what a position looks like |
| Trainer | `train/jieqizero` | `JieqiZeroRun`, the engine's part of a generation for `jieqi_train`; the model in PyTorch; training, export, verification, selftest |
| Shared changes | `engine/kit`, `shared`, `train/jieqi_train` | the game history in a search's root; WDL, visits and capture breakdowns in reports; a second network header and suffix; runtime libraries copied with the program (section 8) |

## 4. The search

### 4.1 The tree knows what its side knows

A search starts from a position in one view, the one JEP's `position` names. Every position in the tree is that position as the same party would know it after the moves leading there: the board, the pools as that party holds them, the limit count, and the moves since the last irreversible one. The search never looks at a layout it is not entitled to. In self-play each side searches its own view of the game, exactly as it would over JEP, and only the arbiter supplies outcomes.

A move whose outcome the party will see but cannot predict leads to a chance node:

| Event | Chance node in the tree | Odds |
|---|---|---|
| A dark piece moves and is revealed | yes, in every view but the arbiter's | the mover's pool, as the view holds it |
| The searching side captures a dark piece and is told its identity (rule 5.3; under `open-capture` either side is told) | yes, one outcome per identity: the disclosure | the captured side's pool |
| The opponent captures one of the searching side's dark pieces | no: the side will never be told, so the identity stays in its pool | |
| Any capture of a dark piece, in the public view | no | |
| Anything, in the arbiter's view | no: the layout gives every outcome | |

A dark piece that captures a dark piece the searcher will be told about has both kinds of outcome. They come from different pools and are independent, so the chance node has one outcome for each pair, with the product of the odds. This is exactly what `Position::make_move(mv, reveal, told)` in the core does, and the tree uses it as it is.

In a player's view, the pool held for the opponent is exactly the opponent's remaining dark identities: every opposing dark piece that left the board was captured by the searching side, which was told what it was. The pool for its own side may hold more identities than it has dark pieces, namely those of its pieces the opponent captured unseen. So the opponent knows more about the searching side's pieces than the searching side does, and plays accordingly. The tree does not pretend to know what the opponent knows. Instead the network is told whose knowledge each input stands for (section 5.1): at a node where the opponent is to move, it predicts the opponent's move *from the searching side's knowledge*, which is all the searching side can know about it, and it learned to do so from self-play games in which the opponent really did know more (section 7.1).

This is a choice. Information-set MCTS would draw, at every simulation, which identities of the own pool were captured unseen, and give the opponent's nodes the opponent's knowledge under that draw. That models the opponent's advantage directly, at the price of a tree that mixes different knowledge, and it can matter only in positions where the searching side has lost dark pieces unseen. It is left for later, to be measured against the simpler tree described here (section 11).

### 4.2 Nodes and values

There are three kinds of node:

- a **decision node**, where a side chooses a move: its legal moves, their priors, their action values and the network's value of the position;
- a **chance node**, for a move whose outcome is drawn: its outcomes with their exact probabilities;
- a **terminal node**, where the rules, or the repetition rules as the tree applies them, end the game (section 4.5), with an exact value.

Every value is a win-draw-loss triple (WDL) from the point of view of the node's owner: the side to move for a decision node, the side that made the move for a chance node. The expected score that JEP reports is win + ½ · draw, and the search compares moves by it.

A node's value is an average of its children's *current* values, not of the history of its simulations:

- a chance node's value is the probability-weighted average of its outcomes (section 4.3);
- a decision node's value is (v + Σ N(a) · Q(a)) / (1 + Σ N(a)), where v is the network's value, N(a) the visits to move a and Q(a) its current value.

When a simulation returns, each node on its line learns the old and the new visits and value of the one child that changed, so keeping the sum costs as little as the usual backup, and for a child that is not a chance node the result is exactly the usual running average. For a chance node it is better than the usual: when one outcome's value changes, the parent sees the corrected average at once, not a mixture of averages the chance node had at earlier visits.

### 4.3 Chance nodes

Take Red's first move. The root has 44 moves, and 43 of them reveal a piece, as a Soldier with probability 5/15 and as each other type with 2/15. Consider `h2h9`, the Cannon-role piece capturing the dark piece on `h9`. When the root is evaluated, the network gives this move not one value but seven: one for each identity the moving piece could turn out to have, and one for moves of revealed pieces (section 5.3). The chance node of `h2h9` is therefore worth Σ p(t) · Q̂(t) before it is ever visited: the average of the network's values for a Soldier, an Advisor and so on up to a Chariot, weighted by exactly 5/15, 2/15, …, 2/15.

Each visit to a chance node goes to the outcome that lags furthest behind its share: the outcome o with the largest p(o) · (N + 1) − N(o), where N counts the node's visits and N(o) the outcome's, visits still being evaluated included. The visits then follow the odds as closely as whole numbers allow (after 15 visits, 5 went to the Soldier and 2 to each other type), without the noise of drawing outcomes at random. The chance node's value is

  Q = Σ p(o) · Q̂(o), where Q̂(o) is the value of the outcome's node if it has been visited, and the network's value for that identity if not.

So a chance node is an exact average from its first visit, and each visit replaces the network's estimate of one outcome by a searched value. Without the identity values, an unvisited outcome would have to be guessed from those already visited, and a chance node visited once would be worth whatever its first outcome happened to be. A Chariot left where it can be taken and a Soldier left there are very different moves. For a capture of a dark piece the searcher will be told about, each unvisited outcome of the disclosure takes the value of its reveal.

This is the exact expectation that Jieqifish's alpha-beta search computes with bounds (Ballard's Star1); MCTS approaches it by visiting the outcomes in proportion to their odds. Stochastic MuZero learns a model of chance and values afterstates. Jieqi's chance is known exactly, so JieqiZero learns only the values.

### 4.4 Choosing moves at decision nodes

In play and analysis the search follows PUCT, as AlphaZero and Leela Chess Zero do:

  a = argmax Q(a) + c(N) · P(a) · √N / (1 + N(a)), with c(N) = c_init + c_factor · ln((N + c_base) / c_base)

where P(a) is the prior from the policy head with a softmax temperature, and visits still being evaluated count in N(a), so that parallel simulations spread out. A move not yet visited needs a value (first-play urgency). Most engines take the parent's value less a margin. JieqiZero has something better: the action-value head's value for that move, averaged over its outcomes with the pool odds, less a small margin that grows with the share of the prior already visited. The root is also evaluated mirrored left to right, and the two evaluations are averaged. The constants start from Leela Chess Zero's published defaults and are tuned in matches (section 10).

In self-play the root is searched with **Gumbel sequential halving** (Danihelka et al., *Policy improvement by planning with Gumbel*, 2022). The root draws Gumbel noise g(a) for every move, keeps the m moves with the largest g(a) + logit(a), and spends its simulations in rounds, halving the moves each round by g(a) + logit(a) + σ(Q̂(a)), where Q̂ is a move's value with unvisited moves *completed* by their action values. The policy target is softmax(logit + σ(Q̂)) over all legal moves. Below the root, a node visits the move whose share of visits lags furthest behind that improved policy. This search improves the policy even with a few dozen simulations a move, where PUCT with Dirichlet noise does not reliably, and that is what makes enough games affordable on one GPU. Both searches are implemented, so that self-play can be measured with each (phase 3).

### 4.5 The rules inside the tree

Every node knows the moves since the last capture or reveal along its own line, starting with the game's: JEP sends the whole game, and the root takes the moves since its last irreversible move from `Game::stretch`. With them:

- **Legal moves** are those of rules 3 to 6 (`Board::legal_moves`) less those rule 9.8 forbids (`forbidden`, which costs nothing until the stretch has 7 moves). A forbidden move never enters the tree, and the network is only asked about the moves that remain.
- **Terminal nodes** are found in the order of rule 8.9: no legal move (kill or trap, a loss); a repetition, the position's third occurrence, without an offender (a draw); every legal move forbidden (rule 9.9, a loss); the natural move limit; bare Generals.
- **Cycles inside the tree.** When a position returns for the first time within the stretch, the tree applies the verdict on that one cycle (`span_verdict`), as [Jieqifish](../jieqifish/README.md#how-it-plays-jieqi) does: a cycle without an offender is a draw; a cycle that its offender has just gone round is lost for the offender, which would have to break it; an offender to move is searched as usual, since it has to change its move and what that is worth is still to be found. The game's own rules decide at the third occurrence, and a move they forbid is never played.

Because the tree is a tree and not a graph, each node's moves and ending are worked out from its own line, and no transposition can carry a repetition from one line into another.

### 4.6 Proven results

A terminal node's value is exact, and exact values propagate up the tree (MCTS-Solver, Winands et al., 2008), with chance nodes as the new case:

- a decision node is proven when one of its moves is a proven win, or when all of its moves are proven, its value then being the best of them;
- a chance node is proven only when every outcome is, its value then being their exact average. It is a proven *win*, and can carry a `kill`, only when every outcome is a win, in as many moves as the slowest of them;
- a proven loss is never chosen while an unproven move remains, and a proven win ends the search below that node.

Kill distances are kept with the proofs: the shortest win for the winner, the longest defense for the loser. JEP's `kill` comes only from proven nodes, so it holds for every reveal, as spec 7 requires.

Short kills are found before the network is asked. When a decision node is created, a **kill probe** looks for a kill by the side to move with moves that give jiang, at most 3 of its own moves deep, within a budget of a few hundred nodes. It is an AND-OR search: the defender's moves are AND nodes, and so are the outcomes of every move by a dark piece, the attacker's and the defender's. A move by a dark piece counts as giving jiang only if it does so whatever the piece turns out to be, since once revealed it attacks by its identity, not its role. The probe applies the rules with the line's history, because a perpetual jiang can be forbidden in the middle of a kill, and a kill it finds is a proof. In analysis, a thread of its own can also run a longer proof-number search from the root (phase 4).

### 4.7 Batches and threads

The network runs on the GPU in batches; everything else runs on the CPU.

- **In play** there is one tree. A few search threads (2 by default) each gather a batch of new leaves (256 on a GPU, *estimate*, set from the backend's measured latency) by repeated selection with visits in flight; while one batch is on the GPU, another thread gathers the next. A leaf reached twice while gathering is evaluated once. Terminal nodes, proven nodes and positions found in the cache are backed up at once, without waiting for the GPU.
- **In self-play** one process plays about a thousand games at once. Each game advances one simulation at a time until it needs the network; its request joins a shared batch, and the game waits while the CPU threads advance others. Batches of a thousand positions keep the GPU busy with only one tree per side and game, and two batches in flight keep it busy while the CPU fills the next.

### 4.8 Memory, reuse and the evaluation cache

Nodes live in an arena, each decision node's moves stored together (move, prior, the seven action values, child), so that a tree of millions of nodes stays compact. After a move, the subtree of the move played, and within it of the outcome the view was told, is kept and the rest of the arena compacted. The engine keeps its tree from one `go` to the next within a game, and finds its place by matching the game's moves against those the tree was built on; anything else, a new `position` or another game, starts afresh.

The evaluation cache maps an input to the network's outputs. Its key is a hash of the *input itself*, every token and the move list, so two lookups share an entry exactly when the network would see the same thing, whatever history, view or repetition state lies behind them. In self-play it is shared by all games: every game starts from the same position, and to the network the first moves of thousands of games look alike. `hash_mb` sizes the cache and the tree together.

### 4.9 Time

The kit's limits give a soft and a hard time from the clock. Beyond them, a search stops at once with a single legal move or a proven result; after the soft limit it stops as soon as the most visited move can no longer be overtaken in the time left, and goes on toward the hard limit while the most visited move and the move with the best value disagree (among the moves with at least a quarter of its visits: a move searched a few times may look best by chance). A move's own time, which a clock would not save for later, is used to the hard limit, unless the most visited move can no longer be overtaken. `nodes` counts simulations. `depth` stops the search when the average depth of its simulations reaches it, since MCTS has no iterations.

### 4.10 What it reports

| JEP | From the search |
|---|---|
| `score.ev`, `score.wdl` | the root's value |
| `score.kill` | a proven result (4.6) |
| `line` | from the root, the most visited move; at a chance node, the most likely outcome, which the line's code states (`=S:?`) |
| `candidates` | the most visited moves, each with `ev`, `wdl` and `visits`. When more than one is asked for, each of the first k gets a minimum share of the visits, so that the values reported for them mean something |
| `reveals` | one entry per identity in the mover's pool: `p` the pool odds, `ev` the outcome's searched value, or the network's value for an outcome not visited. They average to the move's `ev` by construction |
| `captures` | the same for the identity of a captured dark piece, when the engine will be told it |
| `depth`, `seldepth` | the average and the greatest depth of the simulations, in moves |

## 5. The network

### 5.1 What it sees

The input describes the position for the side to move: the board is turned for Black, so that the side to move always starts at the bottom. It is not mirrored to a standard side; mirroring left to right is a symmetry of the rules and augments the training data instead (section 7.1).

There are 91 tokens, one for each point and one for the position as a whole.

Each **point token** is made of:

- what stands on the point now and in each of the 7 positions before (8 in all, as in AlphaZero), each one of 29 kinds: empty; an own or opposing revealed piece of each of the 7 types; an own or opposing dark piece; and, only in the arbiter's view, an own or opposing dark piece known to be each of the 6 identities. A dark piece's role needs no kind of its own, since it follows from the point;
- what the rules say about the point: how many own and how many opposing pieces attack it (0 to 3 or more, dark pieces by their role), whether the piece on it has a legal move, and whether an own legal move ends on it;
- whether either of the last two moves started or ended there.

The **position token** holds:

- the pools as the input's knowledge holds them, own and opposing, as counts of each identity, and how many of each side's captured dark pieces are unknown;
- whose knowledge that is: the side to move's, its opponent's, a spectator's or the arbiter's;
- the color of the side to move, the limit count, whether the side to move is under jiang, and the rule modifiers;
- the repetition state: how often the position has occurred before in the stretch, how long the stretch is, and for each side how many of its last moves in a row gave jiang, and how many gave jiang or chased (rule 9.5), so that the network sees a perpetual offence coming.

The **legal moves** are an input too, as pairs of points. No position has more than 259 of them (17 for each piece but the General, which has 4), and a batch is padded to its longest list, rounded up to a multiple of 32. The heads then work on exactly the moves the search will ask about.

The inputs are small integers: about 1.5 KB a position. The engine's encoder makes them in a few microseconds from the core's bitboards, and the loader makes them with the same code.

### 5.2 The trunk

A transformer encoder in the form that Leela Chess Zero's networks have shown to work for board games:

- an embedding of each token: the sum of the embeddings of its 8 occupants, of its point and of its rule features, and of a projection of the position token's features, which every point also receives;
- L blocks, each with pre-normalization (RMSNorm), multi-head self-attention with normalized queries and keys and a learned bias for each pair of points and each head, and a SwiGLU feed-forward layer;
- optionally *smolgen*, an attention bias computed from the position itself, which Leela Chess Zero found to add strength at small cost. Whether it is on is decided by measurement (phase 3).

The 91 tokens fit in one block of attention, and at batches of a thousand the matrix products are large enough to keep the GPU busy.

### 5.3 The heads

| Head | Output | Used for |
|---|---|---|
| Policy | one logit per legal move: the scaled product of a *from* projection of the starting point's token and a *to* projection of the finishing point's token, plus a learned bias for the pair of points | priors |
| Action values | 7 expected scores per legal move: one for each identity, Advisor to Soldier, that its piece could be revealed as, and one for a move of a revealed piece | chance nodes (4.3), first-play urgency and completed values (4.4), `reveals` |
| Value | win, draw and loss | the node's value |
| Moves left | the expected number of moves to the end of the game | preferring quicker wins and slower losses; the natural move limit |
| Opponent's policy (training only) | the opponent's next move | an auxiliary target that shapes the trunk, as in KataGo |
| Short-term values (training only) | the search's value 6 and 16 moves later | auxiliary targets with less noise than the result |

The action values come from the tokens of the two points and the position token, through a small network per move after projections made once per token; they cost about 2% of the trunk. The network never weighs the identities itself: the pool odds come from the rules, exactly, and the network supplies only the value *given* an identity. A Chariot revealed where it can be taken is a different position from a Soldier revealed there. The head says what each is worth, and the search averages them as the rules say.

### 5.4 Sizes

| Network | Blocks × width | Attention heads | Parameters | Work per position | Positions a second (*estimate*) |
|---|---|---|---|---|---|
| T8-256 | 8 × 256 | 8 | 6.3 million | 1.2 GFLOP | 20,000 to 30,000 |
| T12-384 | 12 × 384 | 12 | 21 million | 4 GFLOP | 6,000 to 9,000 |
| T16-512 | 16 × 512 | 16 | 50 million | 9.5 GFLOP | 2,500 to 4,000 |

A run starts with T8-256, which makes many games quickly while there is most to learn, and moves to a larger network when its curve flattens, as KataGo's runs did: the larger network is trained on the run's window of games until it beats the smaller one at equal time, and self-play then continues with it. Phase 0 replaces the throughputs by measurements.

### 5.5 Network files and runtimes

A network file (`.jzn`) is built like Jieqifish's: a header with a magic number (`JZNN`), a format number and a description ("jieqizero gen 37 T8-256"); a JSON block with the architecture and the version of the input encoding; the model in ONNX with 16-bit weights; and an FNV-1a checksum at the end, from which the network's id is made as Jieqifish makes its own (`x_net` in hello). The engine refuses a network whose input encoding it does not know rather than feed it the wrong inputs.

The engine runs networks with ONNX Runtime through the `ort` crate, choosing the execution provider at start: DirectML on Windows, which serves any GPU there, the Radeon included; CUDA or TensorRT on NVIDIA; MIGraphX on Linux with ROCm; the CPU otherwise. The `backend` option overrides the choice, and `gpu` picks the device, by default the one with the most memory, which on this machine is the RX 7900 XTX rather than the processor's graphics. Batch sizes and move counts are rounded up to a few fixed values, so that DirectML compiles each shape once.

If no network can be loaded, the engine says so in an `error` message and plays with a uniform evaluator, every move equally likely and every position even, so by proven results alone, as Jieqifish does with its zero network. It never stops answering.

## 6. Self-play

### 6.1 The driver

`jieqizero selfplay --out games.jzg --net net.jzn --games N` plays games as the kit's `Table` holds them: the arbiter holds a layout drawn at random or from a seed, and each side searches its own view with a tree of its own, kept from move to move. About a thousand games run at once on all cores but one, their requests batched as in section 4.7. A game's seed fixes its layout and its noise, so any game can be played again exactly. Self-play plays `jieqi`; the modifiers are inputs to the network, and games under them can be added later if its play under them needs it.

Should DirectML turn out much slower than PyTorch on this machine (phase 0), self-play keeps the same Rust search but has PyTorch evaluate its batches: the search is then built as a library that the trainer's Python process loads, hands batches to and takes results from, so that the GPU runs the very model the trainer trains. Play in the GUI and the arena always uses the engine's own runtime.

### 6.2 How much each move is searched

As in KataGo's playout cap randomization, a quarter of the moves, chosen at random, get a full search (128 simulations, *to be tuned*) and become policy targets; the others get a fast search (24 simulations) that only chooses the move. Every position gets a value target. The root is searched with Gumbel sequential halving over the 16 most promising moves. For each side's first 30 moves the move played is the one sequential halving picks, Gumbel noise included, as policy improvement needs; after that it is the best move by the improved policy, so that the games' values are those of good play. The random layout already makes every game different from the first reveal on.

### 6.3 How games end

By the rules, as the arbiter's `Game` decides. Beyond that:

- a proven result found by the side to move ends the game with that result;
- a side resigns after 3 of its own moves in a row with an expected score below 0.03, except in 10% of games, which are played out to count how often resigning would have been wrong; the threshold is lowered whenever that count passes 5%;
- a game still going after 600 moves is adjudicated a draw and marked, and its result is not used as a target.

### 6.4 Game records

A self-play file (`.jzg`) is a sequence of games, each written whole with its length in front and a checksum behind, so that files can be appended to and cut short without damage: an incomplete or damaged game is skipped. A game holds:

- the rules, the layout (4 bits per dark piece), the seed, the result and its reason, the network's id, and flags (resigned, adjudicated, resignation disabled);
- for each move, the arbiter's outcome code (the move, the reveal and the disclosure, in 4 bytes), and what the side that moved found in its own view: whether its search was full or fast, its visits, its root WDL and the network's WDL before searching, the network's moves left, the policy target as moves with probabilities, and for each move the root visited, the value and visits of each of its outcomes.

Moves are stored as points rather than as indexes into a list of moves, so that records stay readable whatever order a later move generator lists its moves in. A game of about 85 moves takes about 9 KB (*estimate*). Each generation also writes some of its games as arbiter records (`games/gen-N.jgrl`) to open in the GUI.

## 7. Training

### 7.1 Seeing each position with different knowledge

A record holds the arbiter's game, so the loader can render any position from any view: it replays the game and writes each move as that view was told it (`Played::code_for`). Each sample is a position rendered with one of four kinds of knowledge, drawn at random, and mirrored left to right half of the time:

| Knowledge | Share | Policy target | Value target | Action-value targets |
|---|---|---|---|---|
| the side to move's | 55% | its search's policy | λ · its root value + (1 − λ) · the result | its root's outcome values |
| its opponent's | 25% | the side to move's search policy | λ · the opponent's root value at its next move + (1 − λ) · the result | none |
| a spectator's | 15% | the side to move's search policy | λ · the average of the two root values + (1 − λ) · the result | its root's outcome values |
| the arbiter's | 5% | the side to move's search policy | the result | none |

The rows follow from what each party knows. The side to move's search estimated the expected score from its own knowledge, so its value is a target for that knowledge and for a spectator's, which is less. The opponent knows something the side to move did not, namely which of the side's pieces it captured unseen; for the opponent's knowledge the target is therefore the opponent's own search one move later, an estimate of the same expectation one outcome on. The arbiter knows the layout and nobody searched with it, so the result is its only value target. The policy target is always what the side to move searched; seen with the opponent's knowledge, it teaches the network to predict the moves of a side that knows more than it shows, which is the question the search asks at the opponent's nodes (section 4.1).

### 7.2 Targets and losses

- **Policy:** cross-entropy against the improved policy of a full search (6.2).
- **Value:** cross-entropy against the blended WDL of 7.1. λ is 0 in the first two generations, whose searches know nothing, and 0.8 after that (*to be tuned*). Jieqifish gained 142 Elo going from 0.6 to 0.9, and [its reasons](../../train/README.md#why-these-settings) hold here too: the layout decides many games, so results are noisy.
- **Action values:** squared error on the expected score for each outcome the root visited, weighted by its visits as n / (n + 4), so that an outcome searched once counts less than one searched fifty times.
- **Moves left, the opponent's policy, short-term values:** with small weights.
- Positions whose policy target differs most from the network's prior are sampled more often, within limits (KataGo's policy surprise weighting).
- To be measured in phase 3: outcome nodes of the root that received many visits as extra samples, which would teach the network about the reveals that did not happen as well as the one that did.

### 7.3 Optimization

Jieqifish's networks are cheap enough to train afresh every generation; a transformer is not, so JieqiZero's network keeps training from one generation to the next. The trainer samples from a window of the most recent games that grows with the run, as KataGo's does (as a power of the positions played so far, from 500,000 positions to tens of millions), and trains on each new position about four times on average before it leaves the window. AdamW, bfloat16 arithmetic with 32-bit master weights, warmup and gradient clipping. The network installed is an exponential moving average of the weights, steadier than the weights of any single step. Checkpoints hold the model, its average, the optimizer, the random state and the loader's position, so that stopping and continuing changes nothing.

### 7.4 Export and verification

The averaged network is exported to ONNX with 16-bit weights and wrapped in a `.jzn`. Before it is used, the engine itself evaluates 3,000 validation positions with it and compares them with PyTorch: policy logits, values and action values must agree within set tolerances, and the most likely move must almost always be the same. A network that fails is not installed, and the loop stops with a message: a silent numerical error in the export would otherwise spoil every game played with it.

### 7.5 A generation

JieqiZero takes part in `jieqi_train` as Jieqifish does, through a subclass of `Run` ([`runs.py`](../../train/jieqi_train/runs.py)):

1. **Self-play:** the generation's games with the newest network (5,000 games while the run is young, 20,000 later; *to be tuned*).
2. **Training:** as many steps as keep the reuse ratio, then the export and its verification.
3. **Rating:** the new network against the last on 200 seeded layouts, each played twice with colors swapped, at 400 simulations a move without noise; every fifth generation a longer match against the one five back; every few generations the outside engines: the baseline at depth 2 while the run is young, and Jieqifish at fixed nodes and at equal time. A new network that scores below 40% against the last does not replace it in self-play, and the log says so.
4. **Install:** the program, the network and the runtime's libraries to `engines/jieqizero`.

Self-play and training share the GPU, so they take turns rather than overlap. With T8-256 self-play takes about three quarters of the time and training a quarter (appendix A).

## 8. Changes to the rest of the repository

None of them changes how Jieqifish plays, and its `bench` stays the same.

- **Kit.** `search::Root` gains the game (`&Game`), so that an engine can see the moves before the stretch. `Eval` gains an optional WDL, and `Candidate` optional visits and capture breakdowns, which `jep` writes when they are there. The line a search reports can state the outcomes it assumed, so that a main line and its codes always agree.
- **Workspace.** `engine/jieqizero` and `train/jieqizero/loader` become members, and `ort` a dependency of the engine.
- **GUI and arena** ([`engines.js`](../../shared/server/engines.js)). An `OURS` entry for `jieqizero` with its network's name and the runtime libraries it needs (`onnxruntime.dll`, `DirectML.dll`), which are copied with the program; network files recognized by their header, `JZNN` as well as `JQNN`; each run's networks listed with its engine's suffix.
- **Training loop** (`train/jieqi_train`). The network's suffix becomes a class attribute, installing copies the runtime libraries, and `jieqizero` joins `ENGINES`.
- **CI.** The engine's tests run with the uniform evaluator and with a tiny network on ONNX Runtime's CPU provider; the pipeline job runs JieqiZero's selftest as it runs Jieqifish's.
- **Documents.** A README for the engine in the manner of Jieqifish's, and the module tables of the top-level and `engine` READMEs.

## 9. Tests

1. **Encoder:** every input against a slow, separate computation from `jieqi-core`; mirrored and turned positions give mirrored and turned inputs; the four views of positions from random arbitrated games agree with `Game::position_for`.
2. **Chance nodes:** with an exact evaluator on small endings, the search's value converges to plain expectimax; probabilities are exactly the pool odds and sum to 1; outcome visits never drift more than one visit from their share.
3. **Rules in the tree:** the scripted games of [`games.json`](../../standard/conformance/games.json) (perpetual jiang and chase, escapes, repetition without offence, the move limit) give the same forbidden moves and results inside the tree as `Game` gives; the engine never plays a forbidden move in thousands of random games.
4. **Proofs:** every kill the probe or the solver reports is confirmed by a brute-force AND-OR search, and a chance node with one losing outcome is never reported as a kill.
5. **Network files and runtimes:** PyTorch and ONNX Runtime on the CPU and on the GPU agree within tolerance on validation positions; damaged files and unknown encodings are refused.
6. **Protocol:** `tests/jep.rs` runs the engine checks of spec 9 against the real program, and a game hosted by the standard's own arbiter runs without a protocol error, its records valid.
7. **Records and loader:** written games read back to the same moves, targets and inputs, and damaged games are skipped.
8. **Determinism:** `jieqizero bench` searches fixed positions on one thread with a deterministic stand-in for the network. The same simulations mean the same search, and their total is the signature that marks a new search on the training charts.
9. **Pipeline:** `python -m jieqi_train selftest --engine jieqizero` plays a few games on the CPU, trains a tiny network, exports and verifies it, and plays a short match.

## 10. Phases

Each phase ends in a state that can be measured, and the next starts only when it is reached.

| Phase | Work | Done when |
|---|---|---|
| 0. Measurements | Throwaway T8-256 and T12-384 networks in PyTorch, exported to ONNX; batches of 64 to 2,048 with DirectML through `ort`, with PyTorch on ROCm and with ONNX Runtime's CPU provider; the runtime libraries loaded from a copy of the program | positions a second for each, and the choice of self-play backend written down |
| 1. Engine | Encoder, network files, evaluator and backends, the tree with its decision, chance and terminal nodes, the rules in the tree, the solver, JEP; the kit's changes | conformance passes with the uniform evaluator and with a random network; tests 1 to 6 pass |
| 2. Pipeline | Self-play, records, loader, model, training, export, verification, `JieqiZeroRun`; the GUI's and the loop's changes | the selftest passes on the CPU; an hour's run on the GPU clearly beats generation 0 and the baseline |
| 3. Measured improvements | Action values for first-play urgency and chance nodes; Gumbel against PUCT in self-play; playout cap randomization; the cache; tree reuse; kill probes; smolgen; attack inputs | each is kept only if it gains in paired matches (±10 Elo) |
| 4. The long run | T8-256 from zero, then growth to T12-384; tuning of play (constants, time); the root's proof-number search | ahead of Jieqifish at equal time on this machine |
| 5. Finish | READMEs, CI, the GUI showing WDL and visits | `npm run check` passes |

## 11. Risks

| Risk | What is done about it |
|---|---|
| DirectML too slow for self-play on this GPU | Phase 0 measures it before anything depends on it. Self-play can have PyTorch on ROCm evaluate its batches instead (6.1); play keeps DirectML or the CPU |
| ONNX Runtime's libraries missing next to a copy of the program | They are listed with the engine and copied with it (section 8); without them the engine says so and plays by proven results |
| 16-bit overflow in the exported network | Normalization before every layer, normalized queries and keys, and the verification of 7.4, which refuses a network before it plays |
| The transformer's training diverging | Warmup, gradient clipping, normalized queries and keys, the moving average, and the gate of 7.5 |
| The opponent's private knowledge mattering more than expected | Measured on positions where the searching side has lost dark pieces unseen, against the information-set variant of 4.1 |
| Tactics missed at low simulation counts | Attack inputs, the solver and kill probes; matches against Jieqifish at short time controls show what remains |
| Results drowned in the layout's noise | Search values in the targets, and paired layouts in every match |

## 12. Decisions to make now

1. **Zero, or a head start.** As designed, JieqiZero learns from zero. Training it first on Jieqifish's self-play positions, with their search scores and best moves, would make it strong much sooner, but it would no longer be zero and would inherit Jieqifish's blind spots. The recommendation is zero, with any head start as a separate run for comparison.
2. **ONNX Runtime as a dependency.** It is the one way for the engine to reach a GPU on Windows, of any vendor, without writing a GPU runtime of its own. It brings the `ort` crate and two libraries shipped beside the program.
3. **Facts of the rules as inputs.** Attack counts and mobility are facts of the rules, as KataGo's liberties are of Go. The recommendation is to use them in the small network and measure them again in the larger ones.
4. **The yardstick.** One second a move, JieqiZero with the GPU and 2 threads against Jieqifish with 14 threads, on paired layouts; besides the charts at fixed nodes that the loop draws anyway.

## Appendix A: throughput estimates

All of these are estimates for T8-256 on the RX 7900 XTX, to be replaced by phase 0's measurements.

| | |
|---|---|
| Network | about 25,000 positions a second in batches of 1,024 |
| Simulations a move | 0.25 × 128 + 0.75 × 24 = 50 on average |
| Evaluations a game | about 85 moves × 50 simulations, less about 15% found in the cache: 3,600 |
| Self-play | about 7 games a second: 600,000 games and 50 million positions a day |
| Training | about three times the work of evaluation, so 8,000 samples a second; four uses of a day's 50 million positions take about 7 hours |
| Search on the CPU | under 10 µs a simulation, encoding included: 15 threads can do many times what the GPU can use, so kill probes can afford a few hundred nodes each |

## Appendix B: defaults

| Setting | Default | Settled in |
|---|---|---|
| Search threads and batch, in play | 2 and 256 on a GPU | phase 0, then 4 |
| PUCT constants and policy temperature | Leela Chess Zero's published defaults | phase 4 |
| First-play urgency | the action value less a margin growing with the visited prior | phase 3 |
| Games at once, in self-play | 1,024 | phase 0 |
| Full and fast simulations, share of full searches | 128 and 24, 25% | phase 3 |
| Moves considered at the root (Gumbel) | 16 | phase 3 |
| Noise in the move played | each side's first 30 moves | phase 3 |
| Resignation | below 0.03 for 3 own moves; never in 10% of games | during the run |
| Network | T8-256 | phases 0 and 4 |
| Batch, learning rate, weight average | 2,048, 3 · 10⁻⁴ after warmup, 0.999 per step | phase 2 |
| Uses of each position | about 4 | phase 3 |
| λ | 0 for two generations, then 0.8 | phase 3 |
| Knowledge shares | 55, 25, 15 and 5% | phase 3 |
| Rating match | 400 games at 400 simulations | |

## 13. As implemented

The decisions of section 12 were taken as recommended: JieqiZero learns from zero, with nothing of Jieqifish's; ONNX Runtime is a dependency of the engine; facts of the rules are inputs; and Jieqifish at equal time is the yardstick. What changed on the way:

| Part | Design | As implemented, and why |
|---|---|---|
| Self-play backend | Decided by phase 0 | Phase 0 measured the 8 × 256 network at about 21,000 positions a second in PyTorch on ROCm and 9,300 with ONNX Runtime and DirectML, for the same graph. Self-play and matches between networks therefore run the Rust search as a library that the trainer's Python process drives (section 6.1), with the network in PyTorch; the engine plays with ONNX Runtime, statically linked, so that it is one file |
| Attack inputs | Counts of attackers per point | Kept, and the attack graph itself added: who attacks, screens and blocks whom, as a bias on the attention between the two points, weighed per head and layer, both ways round |
| Dark pieces | A kind of occupant, and the pools on the position's token | A dark piece's token also receives its pool's odds times an embedding of each identity |
| Action values | A small network per move | Each legal move is a query that reads all 91 tokens through a small attention layer |
| History | 8 positions | 3 earlier positions. A test with Jieqifish told of the identities of its own captured pieces gained only 13 ± 34 Elo, so the engine does not guess what the opponent took, and the network needs no long history to read the opponent's play |
| Repetition | Exact rules, and the tree's verdict on cycles | As designed; and a proven root goes on looking for a quicker kill among its unproven moves, since kill probes follow only moves that give jiang |
| Self-play | Generations of games | Games go on from one generation to the next, as KataGo's do, so that a generation never ends with a few long games alone on the GPU; every 32nd game goes to the validation file |
| ONNX graph | Exported | Written operation by operation from the weights by the trainer, the same computation as the model; checked against PyTorch by the engine's own runtime before every install. The trainer's model computes the attack graph's bias by scattering each edge's weights rather than from dense indicators, and reads its tables as products with one-hot inputs: the same functions, but far faster to train on ROCm |
| Matches between generations | 400 simulations | 128 simulations a move, every game of a match at once, with resignation; each game has up to 8 simulations waiting for the network at once, Gumbel's rounds ending only when all are back, so that a match of a few hundred games still makes batches of hundreds: 200 games take about 4 minutes instead of 36 |
| Smolgen | Decided by measurement (phase 3) | Implemented, and off: trained from scratch for 3,000 steps on the same 1.4 million positions of the first tuning run, the network with smolgen reached the same validation losses as the one without (policy 2.623 against 2.628, value 0.884 against 0.883), with 10.2 million parameters instead of 7.6, 11% slower training, and inference 17.5% slower, which self-play would pay in games. A model's configuration turns it on |
| Opponent's policy, policy surprise, harvested outcomes | A training-only head and surprise weighting (sections 5 and 7.2); harvesting to be measured (phase 3) | All three are in. The opponent's next policy is a target of a head of its own in training, over its moves as the side to move sees the board. A full search's surprise (the Kullback-Leibler divergence of its improved policy from the prior) is in the game records, and half of a full search's sampling weight follows it. The outcomes of the move played that did not happen and that the search visited at least 8 times are in the records too, each with the improved policy and the value the search found there, and are sampled at half a position's weight, seen with the knowledge of the side that searched them |
| Proof-number search | A thread of its own in analysis (phase 4) | In play and analysis alike, beside every search: a proof-number search for a kill with jiang at every move, deepening one move at a time so that the first kill proven is the quickest, within 2 million nodes. A kill it proves is played, unless the tree has proven one as quick |
| Constants of the search | Leela Chess Zero's, tuned in phase 4 | Leela Chess Zero's, and engine options (`policy_temperature`, `cpuct`, `fpu_reduction`) for tuning in matches. A first match, `zero-check`'s generation 3 against itself at 400 simulations a move, found no difference between a policy temperature of 1.0 and Leela's 1.36 (25 wins, 145 draws and 30 losses in 200 games, −9 ± 30 Elo), so 1.36 stays until a stronger network says otherwise |
| Depth | The average depth of the simulations, as Leela Chess Zero reports it | The length of the main line. The average stayed at 2 or 3 for long searches of the openings, where every move is a reveal with six outcomes, and read as a search that went nowhere |
| Resignation | Below 0.03 for 3 own moves; never in 10% of games | As designed, with AlphaGo Zero's rule for the threshold: each generation, if more than 5% of the sides that would have resigned in the games played out did not lose, the next resigns only below three quarters of it; under 2.5%, it rises again by a tenth, up to the configured 0.03. In the first tuning run those shares were 0%, 5% and 10% at generations 1 to 3, as the value head grew more confident than accurate; at 0.022, generation 4's was 2% |
| The root's value in self-play | The root's value (section 4.2), the average over its visits, as the search's share of the value target (section 7.2) and for resignation | The value of the improved policy: each move's searched value, or its action value if it was not visited, weighted by the improved policy. At the root of a Gumbel search the average over the visits is no estimate of the position: sequential halving spends visits on moves only to drop them, and a fast search of 24 simulations visits each of 16 moves once. Run `jieqizero` recorded that average until generation 44. It lay 0.024 below the network's own value on average, and in fast searches up to 0.066 below the searched value of the move played; with λ 0.8 the network learned the pessimism, and its searches added to it, generation after generation. At generation 43 the side to move scored 0.503 on average but the network expected 0.427 and the search 0.403: both sides thought they were losing, so both took a repetition, an exact draw in the tree, and 29% of the games were drawn by repetition (3% at generation 1). Games now say which value they hold; for older games the loader takes the searched value of the move played, and the run trains with λ 0.5 from generation 44 to 59, while their games leave the window |
| Evaluation caches in self-play | One per network | The same, but cleared when the next network takes over the games under way. The first tuning run kept them, so that the positions seen most often, the openings, could keep the evaluation of an older network for a whole session; its many restarts, each with fresh caches, limited the harm |
| Self-play on the GPU | Two batches in flight, so that the GPU is never idle | Two groups of games take turns; a thread of its own runs the network for each batch and waits for its outputs, while the main thread advances the other group's games. Waiting in the main thread had left the GPU idle while the CPU worked: self-play evaluated 11,300 positions a second that way, and about 14,000 this way, as many as the network manages alone. Copies that return at once, through pinned memory, were tried first: on ROCm under Windows such a copy could finish after the synchronization that should have waited for it, so every copy waits |
| Batches on DirectML | Batch sizes rounded to a few | One ONNX Runtime session for each batch size (8, 64 and multiples of 256), each made and run once when the network is loaded: DirectML runs a session about 1.5 times faster at the batch size it first ran than at any other, so a single session, first run with a root alone, played at two thirds of its speed |
| Threads, in play | 2 search threads, each gathering batches | One search thread and one for the network: while the network evaluates a batch, the search gathers the next and completes the visits of the one before. A simulation costs the CPU about a sixth of what it costs the GPU, so a second search thread would mostly wait |

The early generations of the first tuning run showed the value head learning the results of its first two thousand games by heart, which is why λ starts at 0.5 rather than 0 (the searches' values are less noisy targets) and why a generation reuses each position three times rather than four.

That run, `zero-tune`, trained the 8 × 256 network from zero for five generations of 2,000 to 3,000 games:

| Generation | Against the one before | Validation losses: policy, value | Its self-play games |
|---|---|---|---|
| 0 | | | 128 moves on average; 57% drawn by repetition |
| 1 | +470 ± 100 Elo (184 wins, 7 draws, 9 losses) | 3.42, 1.23 | 120 moves; 9% drawn |
| 2 | +407 ± 80 | 3.34, 1.07 | 77 moves; 4% drawn |
| 3 | +125 ± 51 | 3.18, 1.03 | 118 moves; 7% drawn |
| 4 | +123 ± 51 (trained with λ 0.8) | 2.98, 1.00 | 77 moves; 5% drawn |
| 5 | −9 ± 45 | 2.73, 0.91 | |

Generation 4 is even with the standard's baseline engine at depth 2 (−7 ± 65 Elo in 100 games, at 400 simulations a move), and generation 5 beat generation 0 by 395 wins, 2 draws and 3 losses in 400 games. Fitted together, the matches put generations 1 to 5 at 432, 810, 924, 1,036 and 1,017 Elo above generation 0. Generation 5's stall is within the noise of a 200-game match but is the first; whether λ 0.8 is too much of the searches' own values once data is plentiful is the first question for a longer run.

A second run, `zero-check`, trained from zero with everything above in (the opponent's policy, surprise weighting, harvesting, the caches cleared between networks, the resignation rule, faster self-play and matches) and 3,000 games from the first generation:

| Generation | Against the one before | Validation losses: policy, value | Elo above generation 0, fitted | `zero-tune`'s |
|---|---|---|---|---|
| 1 | +676 ± 367 (196 wins, 0 draws, 4 losses) | 3.34, 0.99 | 676 | 432 |
| 2 | +436 ± 99 | 3.20, 1.02 | 1,113 | 810 |
| 3 | +143 ± 52 | 3.10, 1.00 | 1,256 | 924 |

Both runs' generation 0 is the same network, all of whose outputs start even, so the scales compare, if roughly. The second run harvested about 2.5 outcomes a game, and its threshold for resignation settled at 0.025, where a side that would have resigned did not lose in 1 to 4% of the games played out.
