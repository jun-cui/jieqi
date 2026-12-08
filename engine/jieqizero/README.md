# JieqiZero

JieqiZero plays and analyzes Jieqi (揭棋) over the engine protocol of [jieqi-standard](../../standard) (JEP). It is a Monte Carlo tree search with explicit chance nodes for every reveal, guided by a transformer that learns from self-play alone, starting from nothing: no human games, no other engine's games or evaluations, no opening library, no endgame database. [`train`](../../train) is the pipeline that trains it, and [DESIGN.md](DESIGN.md) the design it was built from, with the reasons for each choice.

## Using it

```bash
cargo build --release -p jieqizero     # target/release/jieqizero(.exe)
```

Run with no arguments, it speaks JEP on standard input and output. The [GUI](../../gui) and the [arena](../../arena) find it by themselves in every folder of `engines/` and in `target/release`; training keeps `engines/<run>` up to date with its newest network.

It plays with the network the `net` option names, else the one the `JIEQI_NET` environment variable names, else `jieqizero.jzn` next to the program. Without one it uses the uniform evaluator, which sees every move as equally likely and every position as even, and plays by proven results alone. The network runs with ONNX Runtime, built into the program: on Windows through DirectML, which serves any GPU there, and on the CPU everywhere. The program is a single file; it needs nothing beside it but its network.

| Option | Default | |
|---|---|---|
| `threads` | 1 | Accepted for hosts that set it; the search runs on one thread, and the network on another that evaluates each batch while the search gathers the next |
| `hash_mb` | 512 | The evaluation cache, in MiB |
| `batch` | 0 | Positions the network evaluates at once; 0 for what suits the backend (256 on a GPU, 16 on the CPU) |
| `net` | | A network file; empty for the one it started with |
| `backend` | auto | Where the network runs: `auto` (DirectML where there is one), `directml` or `cpu` |
| `proof_nodes` | 2,000,000 | Nodes the proof search for kills may use beside the tree (about 35 bytes each); 0 for none |
| `policy_temperature`, `cpuct`, `fpu_reduction` | 1.36, 1.745, 0.33 | The search's constants, Leela Chess Zero's to begin with, for tuning in matches |
| `move_overhead_ms` | 30 | Time kept back from every move for the host |

It accepts the rulesets `jieqi` and `jieqi+open-capture`, each also with `+confined`, all four views, and reports `candidates`, `reveal-breakdown`, `capture-breakdown`, `wdl`, `kill` and `line`, with `visits` for every candidate. With a clock it manages its own time, and stops early once its most visited move is also its best valued, to save time for later moves; a move's own time (`time_ms`), which cannot be saved, it uses to the end unless the move can no longer change. `limits` work as spec 7 says, with `nodes` counting the simulations of this search (those a tree kept from earlier moves already had are a bonus) and `depth` the length of the main line. The reported depth is that length too, in plies: the most visited move, the most visited reply and so on, through the likeliest outcome of each reveal, as far as the tree has searched. A tree search has no iterations to count, and the average depth of its simulations, which other engines report, stays low in Jieqi, where every reveal has up to six outcomes to search each on its own. The tree holds at most 1.5 million nodes, about 2 GB and a little over a million simulations from an empty tree: a search that fills it stops there. An analysis (`infinite`) waits for `stop` even when nothing is left to search, because its tree is full or its result is proven.

The same program holds the tools that train and test it:

```bash
jieqizero bench 2000                      # fixed searches with a stand-in network: speed and signature
jieqizero search "<JPS>" --visits 20000   # one position, with candidates and reveal breakdowns
jieqizero selfplay --out g.jzg --net n.jzn --games 1000
jieqizero match --net-a new.jzn --net-b old.jzn --games 200 --visits 400
jieqizero arena --a self --net-a n.jzn --b "node standard/reference/engine/baseline.js" --limits-b depth=2
jieqizero arena --a self --net-a n.jzn --options-a policy_temperature=1.0 --b self --net-b n.jzn     --limits-a nodes=400 --limits-b nodes=400 --games 200   # tuning the search's constants
jieqizero net info n.jzn
jieqizero eval --net n.jzn --in inputs.bin --out outputs.bin
```

`selfplay` and `match` here run the network with ONNX Runtime; training runs the same games with the network in PyTorch, which is faster on this machine's GPU (see [Speed](#speed)). Each game of a match searches 8 simulations at once (`--leaves`), so that a match's few hundred games still make large batches; self-play's thousands of games search one each. `eval` is what the trainer uses to check that the engine and PyTorch compute the same outputs.

## How it plays Jieqi

Take Red's first move. 43 of the 44 legal moves reveal a piece, as a Soldier with probability 5/15 and as anything else with 2/15 (spec 8, theorem 2).

**Reveals are chance nodes, valued by identity.** When the network looks at the position, it gives each move a prior and seven values: what the move is worth if the moving piece turns out to be an Advisor, an Elephant, a Horse, a Chariot, a Cannon or a Soldier, and what it is worth for a revealed piece. The odds always come from the pool, exactly; the network never weighs the identities. So the chance node of `h2h9` (the Cannon-role piece capturing on `h9`) is worth the exact average of its outcomes from the start: whether the piece is a Chariot that will be taken back or a Soldier that costs little to lose is priced in before a single outcome is searched.

**Outcomes are visited in proportion to their odds, not drawn.** Each visit to a chance node goes to the outcome furthest behind its share: after 15 visits, 5 went to the Soldier and 2 to each other identity. The node's value is Σ p · Q̂, with each outcome's searched value once it has one and the network's value for that identity until then. A capture of a dark piece whose identity the searching side will be told is a chance node too, over the identities the captured piece may have had.

**The tree knows what its side knows.** A search starts from the position in the view the host names and holds only what that view knows. When the opponent captures one of its dark pieces, it will never be told what the piece was, so the identity stays in its pool and nothing branches. The odds of every later reveal are then still exact: branching on the captured identity and averaging gives the same numbers. The opponent does know what it took. The network is told whose knowledge each input stands for, so at the opponent's turns it predicts the moves of a side that knows more than the searcher, which it learned from self-play in which the opponent really did.

**Values are averages of current values.** A decision node is worth (v + Σ N(a) · Q(a)) / (1 + Σ N(a)), with each child's current value, kept up to date in constant time a node; when one outcome of a chance node is searched better, everything above it sees the corrected average at once.

**Choosing moves.** In play the search follows PUCT, with Leela Chess Zero's published constants as a start. A move not yet visited starts from its action value, averaged over its outcomes with the pool odds. In self-play the root is searched with Gumbel sequential halving, which improves the policy even with a few dozen simulations a move, and nodes below it visit the move whose share lags furthest behind the improved policy. The value self-play records for the root, and resigns by, is the improved policy's: its moves' values weighted by it. The average over the root's visits would count the visits sequential halving spends on moves only to drop them, and lie far below what the position is worth.

**The rules in the tree.** Moves that rule 9.8 forbids never enter the tree; positions end in the order of rule 8.9; a position that returns within the moves since the last capture or reveal is judged as Jieqifish judges it: a cycle without an offender is a draw, a cycle its offender has just gone round is lost for it, and an offender to move is searched on. The network sees the last three positions, how often the position has occurred, and how many of each side's last moves gave jiang or chased.

**Proofs.** Terminal values are exact and travel up the tree: a decision node is proven when one of its moves is a proven win or all are proven, a chance node only when every outcome is, and a kill only when every outcome is one. Before the network is asked about a new position, a kill probe looks for a forced kill with moves that give jiang, three moves deep in play, where every outcome of every dark piece's move is an AND node. A proven root goes on looking for a quicker kill among its moves that are not proven yet.

**The proof search.** Beside the tree, in a thread of its own, a proof-number search asks the probes' question from the root without their depth limit: a kill with jiang at every move, where the defender's every reply and every outcome of every reveal are AND nodes. It deepens as the probes do, kills within one move first, then two, so that the first kill it proves is the quickest; a kill it proves is played at once, unless the tree has proven one as quick, and an analysis shows it with its line. It costs nothing the GPU waits for: the search is the GPU's to pace, and the CPU has cores to spare. JEP's `kill` comes only from proofs, the tree's or this one's.

## The network

A transformer encoder over 91 tokens, one for each point and one for the position as a whole, seen from the side to move (the board is turned for Black):

- **Points.** What stands there now (29 kinds: empty, each revealed type of each side, an own or opposing dark piece, and in the arbiter's view a dark piece of known identity) and in each of the three positions before; how many own and opposing pieces attack it; whether a legal move starts or ends there, and whether the last two moves did. A dark piece also receives its pool's odds times an embedding of each identity, so that it looks like what the rules say it may be.
- **The position.** The pools, as counts of each identity, and how many of each side's captured dark pieces are unknown; whose knowledge they are; the side to move, the limit count, jiang, the rule modifiers, and the repetition state. These are added to every point and form the position's own token.
- **Who attacks, screens and blocks whom.** Every attack of a piece on a point, every Cannon's screen and every Horse's leg or Elephant's eye that blocks a move is an edge between two points, of one of six kinds. Each attention head of each layer weighs each kind, both ways round, as a bias on the attention between the two points: what Jieqifish's threat inputs give its NNUE, in a transformer's terms.
- **Layers.** Pre-normalization (RMSNorm), multi-head attention with a learned bias for every pair of tokens, and SwiGLU. The first runs use 8 blocks of 256 (7.6 million parameters).
- **Heads.** The policy: for each legal move the scaled product of a *from* projection and a *to* projection of its two points' tokens, plus a bias for the pair. The action values: each legal move is a query that reads all 91 tokens through a small attention layer before giving its seven values. Win, draw and loss, and the moves left; in training also two short-term values, the search's value 6 and 16 moves later.

A network file (`.jzn`) holds a header (`JZNN`, a format and a description), the configuration in JSON (including the version of the input encoding, which the engine checks), the model as an ONNX graph with 16-bit weights, and an FNV-1a checksum, from which the network's id is made (`x_net` in hello). The graph is written operation by operation by the trainer, the same computation as the PyTorch model, and every network is checked against PyTorch by the engine itself before it is used.

## Speed

On a Ryzen 7 7800X3D with a Radeon RX 7900 XTX, for the 8 × 256 network:

| | |
|---|---|
| The network, PyTorch on ROCm (self-play, matches between networks) | about 14,000 positions a second in batches of 1,024, which self-play keeps up |
| The network, ONNX Runtime with DirectML (play) | about 6,700 positions a second in batches of 256 |
| The engine, searching with the network on DirectML | about 6,400 simulations a second from the starting position |
| The search on the CPU, with a stand-in for the network | about 55,000 simulations a second on one thread (`bench`) |
| Self-play | about 1.9 games a second at generation 2, whose games last about 77 moves, with full searches of 128 simulations on a quarter of the moves and fast ones of 24 on the rest |
| Training | about 2,800 positions a second in batches of 1,024 |

The GPU is what limits self-play and play alike; the CPU side keeps well ahead of it. DirectML runs a session fastest at the batch size it first ran, and other sizes about half as slowly again, so the engine keeps a session for each of the few batch sizes it uses (8 for a root alone, 64, and multiples of 256), and prepares them when it loads a network, before the host's first `go`.

## Tests and conformance

```bash
cargo test --release -p jieqizero
```

The unit tests check the encoder (the start looks the same to both sides, moves and global inputs included; mirroring mirrors every input), network files and their damage, game records and their damage, kill probes (a kill in one, a kill in two that the probe finds and none shorter, a dark piece that gives jiang only for some identities), the proof search (the quickest kill, one beyond the probes' reach, none where there is none), the chance nodes' proofs, the root's value by the improved policy (the moves the search would play, where the average over the visits sinks with the poor moves sequential halving visited once), and the trees of searches from 28 positions: nothing left under way, the visits and priors adding up, and every value the average its children make, in the tree and in the part kept for the next move. Self-play is checked to play the same games each time, with one simulation or several waiting at a time. `tests/jep.rs` runs the engine checks of spec 9, section 3 against the real program, and checks that reveal breakdowns average to the move's value, that win, draw and loss add up, that the quickest proven kill is found, that a kill only the proof search can find is played at once, and that an analysis waits for `stop`. A game hosted by the standard's own arbiter (`node standard/reference/bin/jieqi.js match --red target/release/jieqizero.exe ...`) runs without a protocol error. The training pipeline's selftest (`python -m jieqi_train selftest --engine jieqizero`) runs a tiny generation of the real loop on the CPU, export and verification included.

`jieqizero bench` before and after a change to the search: the same signature means the same search, simulation for simulation.

Conforms to jieqi-standard: Engine.

## Layout of the code

```
src/main.rs          the program: the protocol, and the commands that train and test the engine
src/protocol.rs      the engine as the protocol drives it: options, searches, the tree kept between moves
src/encode.rs        what a position looks like to the network, shared with the trainer's loader
src/net/             network files, and the evaluators: ONNX Runtime, the uniform one, a stand-in
src/cache.rs         the evaluation cache
src/search/          the search
  tree.rs            decision, chance and terminal nodes, their values and proofs
  line.rs            the root as its view knows it, and the line a simulation follows
  mod.rs             simulations: selection, chance nodes, the rules, expansion, reports
  gumbel.rs          Gumbel sequential halving at the root
  play.rs            batches and time for the protocol
src/kill.rs          kill probes
src/proof.rs         the proof search for kills from the root
src/selfplay.rs      many games at once, for self-play and matches
src/data.rs          self-play game records (.jzg)
src/bench.rs         the fixed searches of the bench
tests/jep.rs         the protocol, against the program
```

The trainer's side is in [`train/jieqizero`](../../train/jieqizero): the model in PyTorch, its ONNX export, training, and a small Rust library ([`native`](../../train/jieqizero/native)) through which Python drives self-play and reads training samples with this crate's encoder.
