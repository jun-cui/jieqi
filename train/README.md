# Training

Jieqifish's network learns Jieqi from nothing but games against itself: no human games, no other engine's games, no hand-made evaluation. Generation 0 is a network whose weights are all zero; each generation plays thousands of games with the newest network, a new network is trained on them, and the new one is rated against the old.

**Runs.** A run is one line of generations, kept in `runs/<run>/`. Run `jieqifish` trains Jieqifish from zero, with threat inputs (every attack of one piece on another, see [the engine](../engine/jieqifish/README.md#the-network)). Most of the settings below were measured on an earlier run, whose network saw only where the pieces stand.

**Engines.** [`jieqi_train`](jieqi_train) is the loop that every engine of this repository trains with: generations, matches, ratings, the report, the install. Each engine adds its own part in a folder of its own, [`jieqifish`](jieqifish) for Jieqifish and [`jieqizero`](jieqizero) for JieqiZero, and a run's `config.json` names the engine it trains. Most of this document is about Jieqifish; [JieqiZero](#jieqizero) has a section of its own at the end.

## Setting up (once)

On Windows with an AMD Radeon card:

```powershell
powershell -ExecutionPolicy Bypass -File train\setup.ps1
```

This creates `train\.venv` with AMD's ROCm build of PyTorch (`-Backend cuda` for an NVIDIA card, `-Backend cpu` for none), installs NumPy and ONNX, builds both engines and their training libraries, and lists the GPUs it found. You also need Rust (for the engine) and, for the outside yardstick below, Node.js.

## Training

```powershell
.\train.cmd 3
```

trains for three hours on run `jieqifish` (`.\train.cmd 3 other` for another run). The first start of a run creates `runs/<run>` with the default settings. Stop it whenever you like with Ctrl+C; `train.cmd` again carries on exactly where it stopped, with the same network, optimizer state, games and ratings. The same from any shell:

```bash
cd train
python -m jieqi_train loop --hours 3          # --run NAME for another run, --engine for a new run's engine
python -m jieqi_train status
python -m jieqi_train report                  # write progress.html again
python -m jieqi_train selftest                # a few games, a network and its export, on the CPU
```

## What a generation does

1. **Self-play.** The newest network plays `games_per_generation` games (12,000 by default) on all cores but one, at a number of nodes a move that doubles as the run grows (run `jieqifish`: 5,000, then 10,000 from generation 50, 20,000 from 124 and 40,000 from 150), each from a fresh random layout. Every position is written down with the search's score and, once the game is over, its result: about 100 positions a game. The first few moves of each side are sometimes chosen at random among moves that a short search finds almost as good, so that openings vary. A few hundred more games go to a separate validation file that training never sees.
2. **Training.** On the GPU, the next network is trained from new weights on the last 48 generations' positions, three passes over them (while the run is young, on half the generations so far, at least four), its learning rate falling from 0.001 to 0.00001. The target for each position is a mix of the search's expected score and the game's result: results only for generation 1, whose searches knew nothing, and from then on 0.9 search and 0.1 result. Each position is seen with the knowledge of the side to move, of its opponent or of a spectator, so the network learns what each kind of knowledge is worth, and half the positions are mirrored left to right. Meanwhile the CPU, which training leaves mostly idle, already plays the next generation's first games with the current network, at a low priority (from generation 8 on, when networks change slowly enough that a generation-old network's games are as good as the rest of the window); the self-play step then plays only the rest.
3. **Export.** The network is turned into the engine's integer format. Rounding can shift a layer stack's output on average (by a sixth of a logit in one stack of an earlier network, which cost it 10 to 20 Elo), so each stack's shift is measured on validation positions and taken off its output bias. Then the engine's output is compared with the trainer's on other validation positions (the difference in logits is in the log and the report).
4. **Rating.** The new network plays the previous one on 200 seeded layouts, each played twice with colors swapped, and every fifth generation also the one five back, in 1,000 games. All results are fitted together into Elo ratings (generation 0 = 0). Outside engines, if the run has any, are played every few generations (below).
5. **Install.** The newest network goes to `engines/jieqifish/jieqifish.jnn` (`engines/<run>` for any run), next to a copy of the engine, where the GUI and the arena find it. They run a copy of the program, so training can replace both while they run: the network every generation, the program when it has been rebuilt.

On a Ryzen 7 7800X3D with a Radeon RX 7900 XTX, a young run's generation takes about six minutes, nearly all of it self-play: about 42 games a second at 5,000 nodes a move, 21 at 10,000, 9.7 at 20,000 and 4.7 at 40,000. Training grows with the window: once it holds 48 generations (46 million positions), three passes take about five minutes, as the GPU trains on about 460,000 positions a second, and the CPU meanwhile plays the next generation's first games at a low priority. A generation then takes about 8 minutes at 5,000 nodes, 13 at 10,000, 25 at 20,000 and 45 at 40,000. More games are what make the network stronger, and the CPU makes them.

On a GPU the first layer is computed as one matrix product in bfloat16 (a row of feature counts times the weights), which runs several times faster there than gathering rows; on the CPU it gathers rows. Both give the same network up to rounding. With the threat inputs that matrix has 20,538 rows instead of 6,942, which is why training runs at 460,000 positions a second rather than a million without them; the data loader, at 2.5 million a second on six threads, keeps well ahead of it.

## Watching it get stronger

Open `runs/jieqifish/progress.html`: the Elo of every generation, the games and positions so far, each generation's result against its predecessor, its validation loss, and how closely the engine reproduces the trainer. The chart draws each generation's rating as a faint dot and their trend as a line; a dashed line marks every change in how training runs, and the trend starts afresh after it, so that a step a change made stays a step. The loop marks changes itself when a session starts: any tracked setting changed in `config.json` (nodes, games, window, passes, learning rate, λ schedule…), and any change to the engine's search, which it tells by the nodes of a short fixed search. `runs/jieqifish/log.txt` has everything the loop printed, and `runs/jieqifish/games/gen-N.jgrl` holds some of each generation's games as arbiter records: open one in the GUI to watch them.

To play a generation, open the GUI: it finds `engines/jieqifish` by itself. Click the network under the engine's name to follow the run's newest network or to open any `runs/jieqifish/nets/gen-N.jnn`. While training runs, give it 1 or 2 threads, since self-play keeps every thread but one busy.

Ratings from self-play drift upward: a network is measured against its own ancestors, which share its blind spots. They also compare networks only, each searching with the engine as it is now, so a better search lifts every generation at once without showing there. Charts against fixed outside engines cannot drift, one chart for each engine. A new run plays `jieqi-baseline`, the standard's engine, searching to depth 2: 100 games every fourth generation until generation 60, by which time a run has outgrown it. Run `jieqifish` was also measured against two engines of the earlier run until generation 172, and its report keeps those charts.

Any program that speaks JEP can stand in the list in `config.json`, with `options` for its engine options and `from` and `until` for the generations to play it:

```json
"outside": [
  {
    "name": "my engine, 1,000 nodes",
    "command": "C:/engines/other.exe",
    "limits": "nodes=1000",
    "options": "threads=1,hash_mb=16",
    "nodes": 5000, "games": 80, "every": 4, "from": 10, "threads": 8
  }
]
```

## Settings

`runs/<run>/config.json` is written with the defaults on the first start and read at every start, so it can be changed between sessions.

| Setting | Default | |
|---|---|---|
| `engine` | jieqifish | The engine the run trains |
| `games_per_generation` | 12000 | Self-play games per generation |
| `selfplay_nodes` | 5,000, doubling to 40,000 | Nodes per move in self-play, by generation: `[[0, 5000], [50, 10000], [100, 20000], [150, 40000]]`, or one number. Move a rung up once the curve flattens: the games of the current depth have then taught what they can |
| `selfplay_threads` | cores − 1 | Games played at once |
| `explore` | 12 moves, ½, 0.06 | Random good moves early in the game: how many moves of each side, how often, how much worse (in expected score) than the best |
| `gen0_explore` | 400, 0.35, 1.0 | The same for generation 0, which plays at random a third of the time |
| `window`, `window_min` | 48, 4 | Generations of games to train on: at most half the generations so far, and at least `window_min` |
| `passes` | 3.0 | Passes over them per generation (between `min_steps` and `max_steps` steps) |
| `batch_size` | 16384 | Positions per step |
| `fresh`, `lr`, `lr_final` | true, 0.001, 0.00001 | Every generation trains from new weights, the learning rate falling along a cosine from `lr` to `lr_final` |
| `lr_decay`, `lr_min` | 0.92, 0.0002 | Only with `fresh` false, when a generation continues from the last one's weights: its learning rate starts at `lr · lr_decay^(n−1)`, at least `lr_min`, and falls to a tenth of that |
| `lambda` | 0, then 0.9 | Share of the search's score in the target, by generation |
| `knowledge` | 0.6, 0.25, 0.15, 0 | How often positions are seen as the mover, the opponent, a spectator, the arbiter |
| `overlap`, `overlap_from` | true, 8 | Play the next generation's first games during training, from that generation on |
| `device` | auto | `auto` takes the GPU with the most memory |
| `match_games`, `match_nodes` | 400, 5000 | The match against the previous generation |
| `anchor_every`, `anchor_games` | 5, 1000 | The longer match against the generation that many back |
| `outside` | the baseline, until generation 60 | The fixed outside engines (`"every": 0` turns one off) |
| `compare_with` | none | A run whose charts against the same outside engines are drawn faintly behind this one's |
| `install`, `install_to` | true, `engines/{run}` | Where the newest network goes, next to a copy of the engine |

## Why these settings

They were measured on the earlier run's own games. Each candidate was trained from one generation's network on the games there were at that point, as the loop trains the next one, and then played 2,000 games (1,000 deals, colors swapped) against the network the loop trained there. Each result is good to about ±15 Elo.

| Changed from how the loop trained generation 29 | Elo |
|---|---|
| Nothing (another random seed) | −3 |
| 8 or 16 generations of games instead of 4 | −12, +1 |
| Three times the learning rate | −9 |
| λ 0.4, 0.8, 0.9 or 1.0 instead of 0.6 (16 generations) | −100, +97, +142, +146 |
| λ 0.8 with 4 generations | +78 |
| λ 0.9 with 16 generations against λ 0.9 with 4, head to head | +20 |

The higher λ also won early in a run: +123 at generation 2 (0.9 instead of 0.3) and +113 at generation 4 (0.9 instead of 0.5). Its gains held at ten times the nodes (λ 0.8: +107 ± 35 in 400 games at 50,000 nodes) and against an outside engine (79% against 71% for generation 29 on the same 120 deals).

The reason is noise. All seventy-odd positions of a game share its one result, and the deal decides many Jieqi games: in about half of all game pairs, each side won once with the same deal. The search's score is a separate and far less noisy judgement of every position.

With λ 0.9 the run gained 160 Elo in five generations and then stalled again: the 1,000-game matches from generation 40 to 85 added up to +45. The same kind of test at generation 85, against the network the loop trained there:

| Changed from how the loop trained generation 85 | Elo |
|---|---|
| Nothing (another random seed) | +8 |
| New weights instead of continuing from generation 84 | +16 |
| Ten passes instead of three, continuing or from new weights | −19, +2 |
| Part of the target from the side's own next 1 to 10 searches (five mixes) | 0 to +18 |
| New weights on 40, 49 or 64 generations of games instead of 16 | +43, +57, +58 |
| The same on 49 generations with another seed; with two passes | +50, +50 |
| The same with twice the learning rate (0.002) | +33 |
| Continuing from generation 84 on 40 generations; on 49 with the full learning rate | +8, +25 |
| New weights on 40 generations, five passes | +28 |

A network twice as wide (1,024 sums per side) fitted held-out games no better than this one, and the search at four times the nodes scored 70.8% against itself (+154 Elo).

The network had learnt everything it could from the last 16 generations' 14 million positions, and nothing about how it was trained could change that: only more positions could. They were there all along, in the generations before the window, played by networks no weaker, since none had been stronger since generation 40. A network that continues from the last one cannot make use of them, though: its small learning rate keeps it where it is.

That gained 50 Elo by generation 95, and then the curve was flat again: the 1,000-game matches from generation 95 to 115 add up to +11. This time more positions did not help. Against generation 117, in 4,000 games each (±10): the loop's recipe with another seed +19, new weights on 77 generations instead of 48 +21, and the same with two passes +24. A network twice as wide fitted the newest games no better. Once the window is full, each generation trains on the same games as the last but one generation's worth, played by an equally strong network. The 5,000-node searches have taught the network what they can.

Better games had to come from a better search, and before generation 118 the engine's search gained 128 Elo at 5,000 nodes a move (see [the engine](../engine/jieqifish/README.md#how-it-plays-jieqi)). Its games teach the network more. Which node count is best was measured with it: generation 117 played ten minutes' worth of self-play (16 threads) at each node count, was trained further on each set from its own weights (four passes, learning rate 0.0002 to 0.00002), and played 4,000 games against itself as it was; twice, with two training seeds.

| Nodes per move | Games in ten minutes | Elo against generation 117 |
|---|---|---|
| 2,500 | 48,000 | +17, +26 |
| 5,000 | 24,000 | +18, +11 |
| 10,000 | 12,000 | +12, +21 |
| 20,000 | 6,000 | +9, −3 |
| 40,000 | 3,000, in 18 minutes | +12, −3 |

From 2,500 to 10,000 nodes they are as good as each other; deeper searches make better games, but too few of them, and at 40,000 nodes the search also ran 40% slower per node. Depth still sets the ceiling, though: each doubling of nodes sees about one ply further (a median depth of 5 at 5,000 nodes, 6 at 10,000, 7 at 20,000), and a loop cannot teach what its searches do not see. So a young run starts at 5,000, where many cheap games teach most, and a run moves up a rung when its curve flattens.

## How it fits together

```
jieqifish selfplay ──► data/gen-N.jqd ──► jieqifish-loader (Rust, features) ──► PyTorch ──► nets/gen-N+1.jnn
        ▲                                                                                      │
        └──────────────────────────── the next generation plays with it ◄─────────────────────┘
```

- `jieqi_train/` is what every engine's training shares: `runs.py` runs the generations and keeps `state.json`, `rating.py` fits the ratings, `report.py` draws `progress.html`, and `__main__.py` holds the commands and the list of engines.
- `jieqifish/run.py` is Jieqifish's part of a generation: self-play, matches between networks, training and export.
- `jieqifish/loader/` is a small Rust library the trainer loads with `ctypes`. It reads the records and computes the network's inputs with the engine's own code, so trainer and engine cannot disagree on what a position looks like.
- `jieqifish/model.py` is the network in floating point, layer for layer the engine's integer network ([`engine/jieqifish/src/nnue`](../engine/jieqifish/src/nnue)); `quantize` writes it in the engine's format. `trainer.py` trains and checkpoints, `verify.py` compares the engine's output with the trainer's, and `selftest.py` is the selftest.

A run's folder (`runs/<run>/`) holds everything: `config.json`, `state.json`, the self-play records (`data/`), sample games (`games/`), every network (`nets/`), the trainer's checkpoints, the match results, the report and the log. Records are 64 bytes a position ([`engine/jieqifish/src/data.rs`](../engine/jieqifish/src/data.rs)); a generation of 12,000 games is about 75 MB.

A new engine trains with the same loop by adding a folder here with a subclass of `Run` (`jieqi_train/runs.py` says what it must provide) and listing it in `ENGINES` in `jieqi_train/__main__.py`.

## JieqiZero

[JieqiZero](../engine/jieqizero) learns from zero as Jieqifish does, but differently: its network is a transformer that keeps training from one generation to the next, its games are searched with Monte Carlo tree search, and its training targets include the search's improved policy and the value of each outcome of every reveal. Its design, with the reasons for each choice, is in [DESIGN.md](../engine/jieqizero/DESIGN.md).

```powershell
.\train.cmd 24 jieqizero
```

trains run `jieqizero` for a day: a new run named after an engine trains that engine (for any other name, `--engine jieqizero` on the loop's command line). It stops and continues like any run, and the GUI finds its newest network in `engines/jieqizero`.

### What a generation does

1. **Self-play.** About two thousand games are under way at once, advanced by the Rust search through a small library ([`native`](jieqizero/native)) and evaluated in PyTorch on the GPU, in two groups that take turns: while a thread of its own runs the network on one group's batch, the main thread advances the other group's games, so that the GPU and the CPU wait for each other as little as possible. Each side searches its own view with Gumbel search at the root: a quarter of the moves, chosen at random, get a full search (128 simulations) whose improved policy is a training target, the others a fast one (24) that only chooses the move (KataGo's playout cap randomization). Every position is recorded with what its search found it worth, the value target's share of the search: the moves' searched values weighted by the improved policy, not the average over the root's visits, which sequential halving spends on moves only to drop them (see [DESIGN.md](../engine/jieqizero/DESIGN.md#13-as-implemented)). Each side's first 30 moves are chosen with Gumbel noise, which varies the games; after that the best move is played. A side resigns after 3 moves in a row below an expected score of 0.03, except in a tenth of the games, which count how often that would have been wrong: when more than 5% of the sides that would have resigned there did not lose, the next generation resigns only below three quarters of the threshold, and when fewer than 2.5% did, it rises again by a tenth, up to 0.03 (AlphaGo Zero's rule). Games go on from one generation to the next: when a generation has its games, those under way wait, and the next network finishes them. Every 32nd game goes to a validation file instead. A full search also keeps the outcomes of the move played that did not happen but that it searched at least 8 times: the positions after the reveals that could have been, with what the search found there, to learn from as well.
2. **Training.** The network trains on with AdamW from where it was, on a window of the most recent games that grows with the run (KataGo's way: a power of the positions played so far, from 250,000 positions to 20 million), so that each new position is used about three times. Each sample is a position seen with the knowledge of the side to move, its opponent, a spectator or the arbiter, mirrored half of the time, with the targets each knowledge allows (the [loader](jieqizero/native/src/loader.rs) says which), the opponent's next policy among them (KataGo's auxiliary target). Positions are drawn half alike and half by how much their search changed the network's policy (KataGo's policy surprise weighting), and the harvested outcomes at half a position's weight. What is exported is a moving average of the weights.
3. **Export and verification.** The network is written as an ONNX graph, operation by operation ([`export.py`](jieqizero/export.py)), and the engine itself evaluates validation positions with it: its outputs must agree with PyTorch's, or the loop stops.
4. **Rating and install.** The new network plays the last on 100 paired layouts at 128 simulations a move, all games at once and each with 8 simulations waiting for the GPU at a time, and the outside engines when they are due; then it is installed.

### Settings

`runs/<run>/config.json`, as for any run. The settings particular to JieqiZero:

| Setting | Default | |
|---|---|---|
| `model` | 8 blocks of 256, 8 heads, 3 earlier positions, the opponent's policy as a target | The network. A new run's choice: a change needs a new run. `"smolgen": true` adds smolgen, off by default (see [DESIGN.md](../engine/jieqizero/DESIGN.md), section 13) |
| `games_per_generation` | 3,000; 4,000 from generation 10; 8,000 from 40 | Games finished per generation |
| `concurrent` | 2,048 | Games under way at once |
| `full_visits`, `fast_visits`, `full_share` | 128, 24, 0.25 | The searches of self-play |
| `considered`, `noise_moves` | 16, 30 | Gumbel search's moves at the root; moves of each side chosen with noise |
| `harvest_visits` | 8 | The visits an outcome of the move played that did not happen needs to be kept; 0 for none |
| `resign_below`, `resign_moves`, `resign_off_share` | 0.03, 3, 0.1 | Resignation: the highest threshold (the run lowers it while resigning proves wrong too often), the moves in a row below it, and the share of games played out |
| `search` | kill probes 2 moves deep | The search: `kill_depth`, `kill_budget`, `c_visit`, `c_scale`, and the PUCT constants |
| `batch_size`, `lr`, `warmup`, `weight_decay`, `ema` | 1,024; 0.0003, halved at generations 150 and 300; 500, 0.01, 0.999 | Training |
| `reuse` | 3 | How often each new position is trained on |
| `window_min`, `window_max` | 250,000, 20,000,000 | The window, in positions |
| `lambda` | 0.5; 0.8 from generation 3 | The searches' share of the value target |
| `knowledge`, `mirror` | 0.55, 0.25, 0.15, 0.05; 0.5 | How samples are seen |
| `surprise_weight`, `harvest_weight` | 0.5, 0.5 | The share of a full search's sampling weight that follows its surprise; a harvested outcome's weight against a game's position (0 for none) |
| `match_visits`, `match_max_moves`, `match_leaves` | 128, 400, 8 | Matches between generations; `match_leaves` simulations of each game wait for the network at once, so that a match's few hundred games still fill the GPU's batches |

### How it fits together

```
SelfPlay (Python) ──► native library (Rust: the engine's search, encoder, records) ──► data/gen-N.jzg
      ▲  PyTorch evaluates its batches                                                       │
      │                                                                                       ▼
nets/gen-N.pt ◄── Trainer (PyTorch, ROCm) ◄── loader (Rust, the engine's encoder) ◄── window of games
      │
      └──► export.py ──► nets/gen-N.jzn ──► verify.py (the engine's own runtime) ──► engines/<run>
```

- [`jieqizero/run.py`](jieqizero/run.py) is JieqiZero's part of a generation: [`selfplay.py`](jieqizero/selfplay.py) the games, [`trainer.py`](jieqizero/trainer.py) training, [`model.py`](jieqizero/model.py) the network, [`export.py`](jieqizero/export.py) and [`verify.py`](jieqizero/verify.py) the engine's networks, and [`selftest.py`](jieqizero/selftest.py) a generation of a tiny run on the CPU (`python -m jieqi_train selftest --engine jieqizero`).
- A run's folder holds, besides the shared files, `data/` (the games, `gen-N.jzg`, and the validation games, `gen-N-val.jzg`), `nets/` (`gen-N.pt` for PyTorch and `gen-N.jzn` for the engine) and `checkpoints/trainer.pt` (the network, its moving average, the optimizer and the steps).
