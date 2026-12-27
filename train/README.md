# Training

Taida's network learns Jieqi from nothing but games against itself: no human games, no other engine's games, no hand-made evaluation. Generation 0 is a network whose weights are all zero; each generation plays thousands of games with the newest network, a new network is trained on them, and the new one is rated against the old.

**Runs.** A run is one line of generations, kept in `runs/<run>/`. Run `taida` trains Taida from zero, with threat inputs (every attack of one piece on another, see [the engine](../engine/taida/README.md#the-network)). Most of the settings below were measured on an earlier run, whose network saw only where the pieces stand.

**Code.** [`jieqi_train`](jieqi_train) is the loop: generations, matches, ratings, the report, the install. [`taida`](taida) is the engine's own part of it, and a run's `config.json` names the engine it trains.

## Setting up (once)

On Windows with an AMD Radeon card:

```powershell
powershell -ExecutionPolicy Bypass -File train\setup.ps1
```

This creates `train\.venv` with AMD's ROCm build of PyTorch (`-Backend cuda` for an NVIDIA card, `-Backend cpu` for none), installs NumPy and Rust's LLVM tools, builds the engine and its training library, and lists the GPUs it found. You also need Rust (for the engine) and, for the outside yardstick below, Node.js.

## Training

```powershell
.\train.cmd 3
```

trains for three hours on run `taida` (`.\train.cmd 3 other` for another run). The first start of a run creates `runs/<run>` with the default settings. Stop it whenever you like with Ctrl+C; `train.cmd` again carries on exactly where it stopped, with the same network, optimizer state, games and ratings. Every start first builds the engine, if its source has changed, with a [profile of its own search](../engine/taida/README.md#speed), which makes it about 2% faster; where Rust's LLVM tools (`rustup component add llvm-tools`) are missing, it says so and builds without. The same from any shell:

```bash
cd train
python -m jieqi_train loop --hours 3          # --run NAME for another run, --engine for a new run's engine
python -m jieqi_train status
python -m jieqi_train report                  # write progress.html again
python -m jieqi_train selftest                # a few games, a network and its export, on the CPU
```

## What a generation does

1. **Self-play.** The newest network plays `games_per_generation` games (12,000 by default) on all cores but one, at a number of nodes a move that doubles as the run grows (run `taida`: 5,000, then 10,000 from generation 50, 20,000 from 124 and 40,000 from 150), each from a fresh random layout. Every position is written down with the search's score and, once the game is over, its result: about 100 positions a game. The first few moves of each side are sometimes chosen at random among moves that a short search finds almost as good, so that openings vary. From generation 100 on, every other move also adds a position from inside its search (`samples`), with the score of a small search of its own. A few hundred more games go to a separate validation file that training never sees.
2. **Training.** On the GPU, the next network is trained from new weights on the last 144 generations' positions, three passes over them but at most 18,000 steps, about two passes once the window is full (run `taida` takes more from generation 229 on, as it has [many times the positions](#the-teacher); while the run is young, on half the generations so far by default, at least four), its learning rate falling from 0.001 to 0.00001. The target for each position is a mix of the search's expected score and the game's result: results only for generation 1, whose searches knew nothing, and from then on 0.9 search and 0.1 result. Each position is seen with the knowledge of the side to move, of its opponent or of a spectator, so the network learns what each kind of knowledge is worth, and half the positions are mirrored left to right. From generation 100 on, the network learns from a teacher's opinions of the positions instead ([below](#the-teacher)), and carries on from the last network's weights if that had a teacher too ([why](#steps-that-add-up)); every 24 generations a new teacher is trained first. When there are more positions than fit into memory, their files take turns there. Meanwhile the CPU, which training leaves mostly idle, already plays the next generation's first games with the current network, at a low priority (from generation 8 on, when networks change slowly enough that a generation-old network's games are as good as the rest of the window); the self-play step then plays only the rest.
3. **Export.** The network is turned into the engine's integer format. Rounding can shift a layer stack's output on average (by a sixth of a logit in one stack of an earlier network, which cost it 10 to 20 Elo), so each stack's shift is measured on validation positions and taken off its output bias. Then the engine's output is compared with the trainer's on other validation positions (the difference in logits is in the log and the report). The file states its format, which changes with the network's design, and the engine reads only its own: a run cannot go on with an engine of another design.
4. **Rating.** The new network plays the previous one on 200 seeded layouts, each played twice with colors swapped, and every fifth generation also the one five back, in 1,000 games. All results are fitted together into Elo ratings (generation 0 = 0). Outside engines, if the run has any, are played every few generations (below).
5. **Install.** The newest network goes to `engines/taida/taida.jnn` (`engines/<run>` for any run), next to a copy of the engine, where the GUI and the arena find it. They run a copy of the program, so training can replace both while they run: the network every generation, the program when it has been rebuilt.

On a Ryzen 7 7800X3D with a Radeon RX 7900 XTX, a young run's generation takes about six minutes, nearly all of it self-play: about 42 games a second at 5,000 nodes a move, 22 at 10,000, 10 at 20,000 and 5.2 at 40,000. Training grows with the window: once it holds 48 generations (46 million positions), three passes take two and a half minutes, as the GPU trains on about 940,000 positions a second, and the CPU meanwhile plays the next generation's first games at a low priority. With the network design before, which trained at half that speed, a generation then took about 8 minutes at 5,000 nodes, 13 at 10,000, 24 at 20,000 and 41 at 40,000. More games are what make the network stronger, and the CPU makes them.

The first layer gathers the rows of a position's active inputs, some 53 for each side, and adds them up (PyTorch's `embedding_bag`). That trains on 940,000 positions a second, and the data loader makes four million a second on six threads. (Until generation 244 the first layer was one matrix product in bfloat16, a row of input counts times the weights, at 460,000 positions a second with 20,538 inputs. With today's 119,502 nearly all of that matrix would be zeros.)

## Watching it get stronger

Open `runs/taida/progress.html`: the Elo of every generation, the games and positions so far, each generation's result against its predecessor, its validation loss, and how closely the engine reproduces the trainer. The chart draws each generation's rating as a faint dot and their trend as a line; a dashed line marks every change in how training runs, and the trend starts afresh after it, so that a step a change made stays a step. The loop marks changes itself when a session starts: any tracked setting changed in `config.json` (nodes, games, window, passes, learning rate, λ schedule…), and any change to the engine's search, which it tells by the nodes of a short fixed search. `runs/taida/log.txt` has everything the loop printed, and `runs/taida/games/gen-N.jgrl` holds some of each generation's games as arbiter records: open one in the GUI to watch them.

To play a generation, open the GUI: it finds `engines/taida` by itself. Click the network under the engine's name to follow the run's newest network or to open any `runs/taida/nets/gen-N.jnn`. While training runs, give it 1 or 2 threads, since self-play keeps every thread but one busy.

Ratings from self-play drift upward: a network is measured against its own ancestors, which share its blind spots. They also compare networks only, each searching with the engine as it is now, so a better search lifts every generation at once without showing there. Charts against fixed outside engines cannot drift, one chart for each engine. A new run plays `jieqi-baseline`, the standard's engine, searching to depth 2: 100 games every fourth generation until generation 60, by which time a run has outgrown it. Run `taida` was also measured against two engines of the earlier run until generation 172, and its report keeps those charts.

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
| `engine` | taida | The engine the run trains |
| `games_per_generation` | 12000 | Self-play games per generation |
| `selfplay_nodes` | 5,000, doubling to 40,000 | Nodes per move in self-play, by generation: `[[0, 5000], [50, 10000], [100, 20000], [150, 40000]]`, or one number. Move a rung up once the curve flattens: the games of the current depth have then taught what they can |
| `selfplay_threads` | cores − 1 | Games played at once |
| `explore` | 12 moves, ½, 0.06 | Random good moves early in the game: how many moves of each side, how often, how much worse (in expected score) than the best |
| `gen0_explore` | 400, 0.35, 1.0 | The same for generation 0, which plays at random a third of the time |
| `window`, `window_share`, `window_min` | 144, 0.5, 4 | Generations of games to train on: at most that share of the generations so far, and at least `window_min` |
| `passes` | 3.0 | Passes over them per generation (between `min_steps` and `max_steps` steps: 300 and 18,000) |
| `batch_size` | 16384 | Positions per step |
| `fresh`, `lr`, `lr_final` | true, 0.001, 0.00001 | Every generation trains from new weights, the learning rate falling along a cosine from `lr` to `lr_final` |
| `carry_on`, `carry_on_lr` | true, 0.0002 | With a teacher, though, a network carries on from the last one's weights if that had a teacher too, the learning rate falling from `carry_on_lr` to `lr_final` ([why](#steps-that-add-up)) |
| `weight_decay` | 0.4 | Weight decay of the first layer's rows, against learning rare positions by heart |
| `lr_decay`, `lr_min` | 0.92, 0.0002 | Only with `fresh` false, when a generation continues from the last one's weights: its learning rate starts at `lr · lr_decay^(n−1)`, at least `lr_min`, and falls to a tenth of that |
| `lambda` | 0, then 0.9 | Share of the search's score in the target, by generation |
| `knowledge` | 0.6, 0.25, 0.15, 0 | How often positions are seen as the mover, the opponent, a spectator, the arbiter |
| `samples`, `sample_nodes` | 0, then ½ from generation 100; 1,000 | Positions from inside its search that every move adds, on average, by generation, and the nodes of the search each of them gets |
| `teacher_from`, `teacher_every`, `teacher_steps` | 100, 24, 12,000 | From which generation on networks learn from a [teacher](#the-teacher), how many generations each teacher serves, and how many steps each round of its training takes (two for the run's first teacher, one for those after it) |
| `lesson_knowledge` | 0.5, 0.4, 0.1 | How often the teacher judges a position, and the network sees it, as the mover, the opponent, a spectator |
| `varied` | 0 | [Positions nobody played](#steps-that-add-up) for the teacher to judge as well: how many are made from each recorded one (`taida vary`), on average |
| `in_memory`, `rounds` | 190,000,000, 3 | The most positions in memory at once, 64 bytes each. If there are more, their files take turns, each of them once in every round |
| `overlap`, `overlap_from` | true, 8 | Play the next generation's first games during training, from that generation on |
| `device` | auto | `auto` takes the GPU with the most memory |
| `match_games`, `match_nodes` | 400, 5000 | The match against the previous generation |
| `anchor_every`, `anchor_games` | 5, 1000 | The longer match against the generation that many back (`0` for none) |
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

The reason is noise. All seventy-odd positions of a game share its one result, and the deal decides many Jieqi games: in about half of all game pairs, each side won once with the same deal. The search's score is a separate and far less noisy judgment of every position.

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

The network had learned everything it could from the last 16 generations' 14 million positions, and nothing about how it was trained could change that: only more positions could. They were there all along, in the generations before the window, played by networks no weaker, since none had been stronger since generation 40. A network that continues from the last one cannot make use of them, though: its small learning rate keeps it where it is.

That gained 50 Elo by generation 95, and then the curve was flat again: the 1,000-game matches from generation 95 to 115 add up to +11. This time more positions did not help. Against generation 117, in 4,000 games each (±10): the loop's recipe with another seed +19, new weights on 77 generations instead of 48 +21, and the same with two passes +24. A network twice as wide fitted the newest games no better. Once the window is full, each generation trains on the same games as the last but one generation's worth, played by an equally strong network. The 5,000-node searches have taught the network what they can.

Better games had to come from a better search, and before generation 118 the engine's search gained 128 Elo at 5,000 nodes a move (see [the engine](../engine/taida/README.md#how-it-plays-jieqi)). Its games teach the network more. Which node count is best was measured with it: generation 117 played ten minutes' worth of self-play (16 threads) at each node count, was trained further on each set from its own weights (four passes, learning rate 0.0002 to 0.00002), and played 4,000 games against itself as it was; twice, with two training seeds.

| Nodes per move | Games in ten minutes | Elo against generation 117 |
|---|---|---|
| 2,500 | 48,000 | +17, +26 |
| 5,000 | 24,000 | +18, +11 |
| 10,000 | 12,000 | +12, +21 |
| 20,000 | 6,000 | +9, −3 |
| 40,000 | 3,000, in 18 minutes | +12, −3 |

From 2,500 to 10,000 nodes they are as good as each other; deeper searches make better games, but too few of them, and at 40,000 nodes the search also ran 40% slower per node. Depth still sets the ceiling, though: each doubling of nodes sees about one ply further (a median depth of 5 at 5,000 nodes, 6 at 10,000, 7 at 20,000), and a loop cannot teach what its searches do not see. So a young run starts at 5,000, where many cheap games teach most, and a run moves up a rung when its curve flattens. At generation 202 an hour of self-play at each count, played side by side on seven threads each with a network trained on 144 generations, gave 65,700 games at 5,000 nodes a move and 8,200 at 40,000, eight times fewer. A network that strong no longer learns from an hour's games alone (fine-tuned on either set, as above, it lost 13 ± 8 and 15 ± 8 Elo), but the two sets taught it equally: +6 ± 8 for 5,000 against 40,000 at 5,000 nodes a move and +5 ± 11 at 20,000 (4,000 and 2,000 games, luck-corrected). An hour of either is worth the same, and depth still sets the ceiling, so the run stays at 40,000.

At generation 202 the window had become the limit again. Networks trained on more generations' games against one on the 48 the loop used, from the same seed (4,000 games each at 5,000 nodes a move, luck-corrected):

| Generations (positions, steps) | Elo |
|---|---|
| 96 (95 million, 12,000) | +27 ± 8, another seed +36 ± 8; +16 ± 11 at 20,000 nodes (2,000 games) |
| 144 (140 million, 18,000) | +47 ± 8 |
| 192 (190 million, 24,000) | +38 ± 8 |

Older games were played by weaker networks at fewer nodes, and those of the first fifty generations no longer help. Against AB-JChess at 50,000 nodes a move each, on the same 400 layouts, the network on 144 generations scored −98 ± 24 where generation 202 scored −133 ± 24 (800 games each). The window is now 144 generations with at most 18,000 steps; their records take about 9 GB of memory while a network trains. A run started before keeps what its `config.json` holds; run `taida` trains this way from generation 203, with `window_share` 0.75 so that its window may span 144 of its generations.

Why the best window moves is a matter of noise against staleness. A network trained on several generations' games learns, roughly, the average of their labels, plus the noise that a finite number of games leaves. Older games add games, which lowers the noise, but their labels came from weaker networks searching fewer nodes, which makes the average stale. How stale each generation's labels are can be measured: 1,920 positions (ten from the held-out games of each of generations 10 to 201), searched by every generation's network at its own self-play nodes, show how far each generation's labels lie from the newest's. They drift slowly with age and jump where self-play moved to more nodes. Against generation 201's labels, the average of the last 48 generations lies 0.00046 away (mean squared difference of expected scores), of the last 96 0.00061, of 144 0.00087 and of 192 0.00137.

With staleness measured, one number remains: how much one more generation's games lowers the noise. The theory reproduces each window experiment, but not with the same number. At generation 117, 77 generations doing no better than 48 needs about 0.01, and 48 beating 16 needs more than 0.003. At generation 202, 96 beating 48, 144 beating 96 and 192 losing to 144 need between 0.075 and 0.28: ten to thirty times as much. The labels had gone stale at much the same pace both times. What had changed is how much the network still had to learn from them. At generation 117 it had learned what 10,000-node searches could teach (above); at 202 it had 52 generations of 40,000-node searches, and more of them were still worth a lot.

So staleness alone cannot set the window. The value of more games peaks after self-play moves to more nodes and falls as the network absorbs what searches of that depth can teach. Grow the window, or the games per generation, after raising the nodes; once a larger window stops helping, raise the nodes. At generation 202's value, the theory's best mix weights each generation's games from 1 for the newest down to about 0.4 for those 140 generations back, and to almost nothing for the 5,000-node games, and expects it 3 to 6 Elo better than 144 generations. Trained on 188 generations so weighted (18,000 steps, seed 202), it scored +3 ± 8 against the network on 144 (4,000 games at 5,000 nodes a move, luck-corrected) and predicted results alike (0.3571 against 0.3569). The window stays a plain 144 generations.

It is games the network lacks, not size. On the same 144 generations, networks of other widths predict the results of 2,400 held-out games almost alike (cross-entropy, where 48 generations at 512 gave 0.3621), and the engine's speed changes far more:

| Sums per side | Cross-entropy | Nodes a second (bench) | At equal nodes | With the nodes its speed buys |
|---|---|---|---|---|
| 128 | 0.3592 | 1.51 times | −26 ± 14 | +11 ± 14 |
| 256 | 0.3575 | 1.29 times | −2 ± 14 | +17 ± 8 (6,000 games); at 100 ms a move −4 ± 14 |
| 384 | 0.3571 | 1.13 times | −4 ± 14 | +10 ± 14 |
| 512 | 0.3569 | 1 | | |
| 1,024 | 0.3567 | 0.63 times | | |

(Games against 512 at 20,000 nodes a move, 2,000 each unless said otherwise.) Half the width loses almost nothing at equal nodes, and its speed counts twice: in play, and in the loop. With it, self-play runs 1.24 times as fast (6.69 games a second against 5.41, on 15 threads at 40,000 nodes) and training 1.34 times, about 34 minutes a generation instead of 43. In the same hours a 256-wide loop has the games of 1.2 generations for every one of a 512-wide loop. Trained on all of the 144 generations' games, 256 scored +5 ± 7 against 512 trained on the 83% of them its loop would have had (8,000 games at 100 ms a move), and predicted results better (0.3575 against 0.3581). Those extra games were worth +8 ± 8 to the 512 network itself (4,000 games at 20,000 nodes, luck-corrected). So 256 trains as strong a network in about four fifths of the time. A narrower network gains less from more games, though: on half the games 256 trailed 512 by 0.0004 in cross-entropy, on all of them by 0.0006. Wider networks win once games are plentiful; Stockfish and Pikafish train 1,024 on billions of positions. The width stayed 512 while the games grew, and it stayed again when the network got its present inputs: learning from a teacher, which has many times the positions to teach, 512 sums beat 384 and 256 at equal time ([the engine](../engine/taida/README.md#the-network)).

### Where the network fell short

Until networks learned from a [teacher](#the-teacher), the network was where Taida lost to AB-JChess. Around generation 200, searching one ply each (the evaluation and the quiescence search), it scored −145 ± 35 Elo against AB-JChess, and −110 ± 32 at 50,000 nodes a move each (400 games each), close to its −103 at 100 ms a move: it lost per node, not per second. On 133,000 quiet positions of 2,400 held-out self-play games (generations 190 to 201), AB-JChess's static evaluation predicted *Taida's own* game results far better than Taida's evaluation did, and nearly as well as Taida's 40,000-node searches of them (binary cross-entropy against the results, each with its best scale; lower is better):

| Dark pieces | Positions | Taida, static | AB-JChess, static | Taida, 40,000 nodes | Taida's static evaluation's best scale |
|---|---|---|---|---|---|
| 0–3 | 40,538 | 0.234 | 0.215 | 0.208 | 0.75 |
| 4–9 | 38,288 | 0.310 | 0.295 | 0.288 | 0.95 |
| 10–15 | 21,266 | 0.451 | 0.444 | 0.441 | 1.07 |
| 16–30 | 33,241 | 0.617 | 0.613 | 0.615 | 1.09 |

The openings, where the deal decides most, were about even; the difference was in the middlegames and above all the endgames. There Taida's evaluation was also overconfident (its logits were best shrunk to three quarters), and not evenly: in endgames with equal minor pieces and one more Advisor or Elephant it gave the side 0.69 where its games scored 0.55, and a Chariot against a Chariot, Advisor or Elephant and Soldier 0.03 where the weaker side scored 0.15. Small material edges in endgames are mostly drawn, but a network that learns 90% from its own searches keeps treating them as wins: the searches agree with the evaluation that taught them, and the result, the one judge outside the loop, has a tenth of the say.

More say for the result did not help. With 0.7 of the search's score instead of 0.9 the network predicted results no better and played 66 ± 10 Elo weaker (4,000 games at 5,000 nodes a move). Luck is not why: corrected for every reveal (below), 0.9 scored −2 ± 10 and 0.7 −57 ± 10. Nor did it help in the endgames alone, where luck is gone: 0.6 with no dark piece, rising to 0.9 with 16, scored −44 ± 10. All positions of a game share its result, so it teaches the network about whole games and blurs what tells one move from the next, which is what the search needs. Shrinking the engine's evaluation in endgames instead changed nothing in play (see [the engine](../engine/taida/README.md#how-it-plays-jieqi)).

The teacher closed most of this gap. On 84,000 validation positions of generations 190 to 228, each evaluation at its best scale again, AB-JChess's scores 0.3626, generation 228's 0.3726 and generation 229's 0.3631; with at most 3 dark pieces 0.1915, 0.2078 and 0.1936. The rest of AB-JChess's lead lay in the search, which overlooked quiet moves that give jiang ([the engine](../engine/taida/README.md#how-it-plays-jieqi)). With the taught network and a search that sees them, −92 ± 33 Elo against AB-JChess at 100 ms a move (generation 228, 400 games) became −17 ± 16 (generation 229, 1,372 games; luck-corrected −17 ± 12).

**Luck-corrected results.** A reveal's luck is what its outcome is worth less the average of all outcomes over the true pool, both judged by the same evaluation (the network's, or a short search). Whatever that evaluation, its average is zero, so a game's result less the luck of the reveals after a position is an unbiased estimate of that position's expected result, and a far less noisy one: against the search's scores, 22% less squared error overall and a third less in positions with 16 or more dark pieces. As a target it did not help (above). Used on matches, though, it takes a quarter to a half of the variance out of each pair of games, which is worth up to twice the games: `taida match` reports it as `luck_corrected` (see [the engine](../engine/taida/README.md)). The luck-corrected figures here judged reveals by 300-node searches rather than by the evaluation, which takes out a little more.

### Distillation, measured and left out

Several networks trained alike from different random weights disagree here and there, and their average judges positions better than any of them; a network that learns from that average keeps much of it at the cost of one network. On generation 202's window of 48 generations, against a network trained alone (seed 202), at 5,000 nodes a move (4,000 games each, luck-corrected):

| Network | Elo |
|---|---|
| Another seed of the same network | +1 ± 8 |
| Half its target from the average of four seeds | +15 ± 8, again +20 ± 8; +7 ± 11 at 20,000 nodes (2,000 games) |
| The same with 0.8 of its target from them | +18 ± 8 |
| Half from the last four generations' networks, which cost nothing more to have | +4 ± 8, again +11 ± 8 |
| Half from the four seeds and the last four generations together | +18 ± 8 |
| A moving average of the weights instead (0.999 over the second half) | 0 ± 9 |

More games did more, though, and left distillation less to add: on a window of 96 generations four seeds' average added only +6 ± 8 and +9 ± 8 (against two seeds trained alone on the same window), while costing four more trainings of the larger window and a student that trains about three times slower, an hour of the GPU each generation. So the window grew instead (above). A teacher of another kind, much larger than the engine's network, gives it far more:

### The teacher

The two targets above each have a flaw that more games do not cure. A search's score is precise, but it repeats what the network behind it believes. A result is free of that, but it is one coin toss for a hundred positions. From generation 229 on, the network learns from neither. Between the games and the network now stands [`teacher.py`](taida/teacher.py): a transformer of eight million weights, with a token for every piece, that learns both from the same games and gets far more out of them. For every pair of pieces, its attention is told the offset from one to the other, how many pieces stand between them on a common line, and whether either attacks the other, so what it learns about a Chariot behind a Cannon holds on every column. It judges about 50,000 positions a second on the GPU, which is hopeless for a search, but it only has to judge every training position once. The engine's network then learns its opinions, and can follow them far more closely than targets that jump from one position to the next.

How well each judges positions that none of them trained on, without searching: cross-entropy with the results of 84,000 positions of the validation games of generations 190 to 228 (less the luck of later reveals; lower is better), and the distance to deep searches of 82,000 positions from inside searches (mean squared difference of expected scores, in units of 0.0001):

| Cross-entropy by dark pieces | 0–3 | 4–9 | 10–15 | 16–30 | All | Distance to deep searches |
|---|---|---|---|---|---|---|
| Generation 228 | 0.2088 | 0.2860 | 0.4342 | 0.6157 | 0.3728 | 92.2 |
| The first network taught by a teacher | 0.1951 | 0.2767 | 0.4272 | 0.6121 | 0.3641 | 63.2 |
| Generation 229 | 0.1944 | 0.2768 | 0.4273 | 0.6116 | 0.3638 | 52.8 |
| The teacher after its first round | 0.1895 | 0.2703 | 0.4236 | 0.6113 | 0.3598 | 49.3 |
| after its second | 0.1883 | 0.2694 | 0.4228 | 0.6112 | 0.3590 | 43.1 |
| after a third (below) | 0.1881 | 0.2695 | 0.4228 | 0.6113 | 0.3590 | 37.4 |
| Generation 228's searches of 40,000 nodes | 0.1847 | 0.2673 | 0.4238 | 0.6144 | 0.3584 | |

Without searching at all, the teacher judges a game about as well as 40,000 nodes of search with generation 228, and better in the opening. (The deep searches: the mean of two of 20,000 nodes, one with generation 228, corrected as in the second round below, and one with the first network a teacher had taught.)

**Two rounds.** In the first round the teacher learns to guess two things about every position: what the search said of it, and how the game ended, with the luck of the reveals taken out. Where the two guesses differ, searches with that network are wrong on average, and by how much is now known for every position. That turns every search into a target without the network's habits: its score, corrected by the difference. In the second round a copy of the teacher learns the results from those, at half the learning rate, and comes 13% closer to deep searches than the first (43.1 against 49.3). A round takes about three quarters of an hour on the RX 7900 XTX, and a teacher serves 24 generations.

**A third round, for generation 229's teacher.** The first network taught by a teacher, on 63 million lessons, scored +46 ± 8 Elo against generation 228 at 5,000 nodes a move and +39 ± 11 at 20,000, so its searches were better witnesses than any before them. It played games of its own (2,000 nodes a move, with 1,000-node searches of positions inside its searches), and on 25 million positions of these and 36 million of the earlier ones the teacher went on for another 12,000 steps. For the new ones its target was 0.7 of the search's score and 0.3 of its own opinion after the second round, with no correction. That brought it from 43.1 to 37.4 of deep searches. The loop's later teachers go on in the same way, as [below](#the-next-teacher).

**Whose knowledge.** A search looks at every position with the knowledge of the side it searches for, whoever is to move there, so at half of its nodes the network sees a position as the side *not* to move knows it. The older targets say what a position is worth as its mover knows it, and showing the network other knowledge with the same target only blurs both. The teacher can be asked about any knowledge, so every position is judged, and shown to the network, with one side's or a spectator's, and the target always fits what the network sees. The first network that learned this way came from 48.6 to 16.2 of the teacher's opinions on positions as their mover knows them, and from 58.8 to 16.5 as the opponent does.

**Positions from inside the search.** In a game both sides play good moves, but the search asks the network about everything else too: hanging pieces, jiang that leads nowhere, exchanges halfway through. Generation 228 was more than twice as far from deep searches there as on the positions of games. So every other move of self-play also writes down a position from inside its search, with the score of a 1,000-node search of its own ([`selfplay --samples`](../engine/taida/README.md)).

**What the search found.** A lesson of the run's first teacher (a later one's are [plain](#the-next-teacher)) is its opinion of the result, plus half of what the position's own search found beyond the teacher's guess of it, wherever that search saw the position with the same knowledge. Most of what a search finds is out of a static evaluation's reach, whatever it learns from: this half brings the labels a third closer to deep searches, but a network trained on them only from 65.8 to 64.2, and with all of what the search found instead of half to 65.3 (the same 78 million positions, 6,000 steps and seed). A search with a taught network needs no such care, as it no longer repeats the older networks' habits: mixing the teacher's opinion with 0.45 of the score of a 250-node search by the first taught network brings the labels from 37.4 to 32.5 of deep searches (0.3 and 0.7: 33.0 and 33.9; the search alone: 39.7). Two thirds of generation 229's lessons are such mixtures; for the others, no search with that network was at hand.

**More positions, not more weights.** Trained on 63 million lessons, a network was 11.1 from the teacher on positions it had trained on and 16.2 on others: it learns part of them by heart. More weights make that worse. In short runs on the same lessons, a first layer with weights of its own for positions with few dark pieces came to 20.8 of the teacher where the plain one came to 19.6, and 16 layer stacks with squared and skipped inputs to 18.3 where the plain 8 came to 18.2. Learning rates of 0.003 and 0.0004 did worse than 0.001 (21.1 and 23.1 against 18.2), and parts of the attacks' weights shared by all attacks of one kind of piece on another did nothing (19.8 against 19.6). Weight decay of the first layer's rows is what helps (`weight_decay`; 18.5 with 0.3 and 18.4 with 1.0, against 19.6), at no cost to the engine, and so do more positions, which the teacher can judge whatever game they come from. So the run's `positions/` folder holds quick games played for this alone, since a game's result and its searches matter little once a teacher judges it: 77 files of whole games at 200 to 5,000 nodes a move, and 32 of games that start from positions of earlier ones with at most 10 dark pieces (`selfplay --from`), where the network has the most to learn. With them generation 229 learned from 199 million lessons, 47 million of them from the window's own games, in 48,000 steps (`max_steps` in the run's `config.json`). That is as much as this network takes in: another 24,000 steps from there, the learning rate falling from 0.0004 again, brought it from 52.8 to 52.7 of deep searches.

**In games**, at 5,000 nodes a move and with the same search on both sides, generation 229 scored +63 ± 8 Elo against generation 228, which had learned from the games themselves, and +13 ± 8 against the first network taught by a teacher (4,000 games each, luck-corrected). At 20,000 nodes it scored +57 ± 11 against generation 228 (2,000 games).

#### The next teacher

Every game from generation 229 on is played by a network that a teacher has taught, and a search with such a network sees further than the teacher does: there are no older habits left to correct. So a later teacher does not start again from nothing. It begins as a copy of the last one and learns for one more round of 12,000 steps, at half the first round's learning rate, from the games played since that one began to teach. Its target is 0.8 of a search's score and 0.2 of the last teacher's opinion, which is steadier. Tried on the 43 million quiet positions that generations 229 to 244 had played by then, with a few more files of quick games, that brought the teacher from 26.8 to 23.8 of the searches (of 40,000 nodes) in games it had not learned from, and from 27.8 to 24.1 of searches of positions from inside searches. On another scale, the distance to searches of 100,000 nodes, by dark pieces:

| Distance to searches of 100,000 nodes | 0–3 | 4–9 | 10–15 | 16–30 | All |
|---|---|---|---|---|---|
| Generation 229's teacher | 102.5 | 64.7 | 27.8 | 8.5 | 56.0 |
| The next teacher | 94.4 | 57.7 | 25.8 | 6.4 | 50.7 |
| Generation 244, which learned from generation 229's teacher | 131.1 | 88.4 | 36.9 | 10.6 | 73.6 |
| A network after 48,000 steps on the next teacher's lessons, made like the first one's | 126.4 | 91.8 | 40.9 | 12.7 | 74.6 |

**Plain lessons.** The last row says that a better teacher did not make a better network by itself. One reason was how its lessons were made: like the first one's, with half of what a position's own search had found beyond the teacher's guess of it. The first teacher had learned to guess what just those searches say. The next one guesses what the newest networks find with 40,000 nodes, and what an older or a shallow search finds beyond that is to a good part its own mistake. The distance of the lessons themselves to searches of 100,000 nodes, on 1,400 positions of each kind:

| Lessons about | The teacher's opinion | With half of what the search found |
|---|---|---|
| quick games, 200 to 5,000 nodes a move: half of all lessons | 58.3 | 70.2 |
| quick games from positions with few dark pieces | 143.0 | 135.8 |
| generations 100 to 149 | 30.3 | 25.6 |
| generations 150 to 228 | 28.1 | 18.7 |
| generations 230 to 243 | 36.6 | 19.9 |

And where the half does bring the lessons closer, it is with what a network cannot learn. The network with the longest training below went on from there for 24,000 more steps, the learning rate falling from 0.0004: on lessons with that half it got worse, from 16.6 to 18.3 of its teacher and from 70.0 to 72.7 of deep searches; on the teacher's plain opinions, of these positions and of the added ones below, it came to 15.3 and 68.5, closer in nearly every phase. So the lessons of every teacher but the run's first are its plain opinions.

#### Steps that add up

Two kinds of positions that the window's games lack were added for the longest trainings: 119 million from quick games that start from positions with few dark pieces, and 166 million that nobody played. Once a teacher judges a position, it does not matter where it comes from, and `taida vary` makes new ones from recorded ones, each by one to three random changes: a revealed piece is taken off the board or turned into one of another type, or a random move is played, and what a dark piece turns out to be is drawn from its pool. Positions with a side under jiang, or where a capture wins something, are left out, as they are among the recorded ones. What comes out looks much like what a search wades through: material that no game would give away for nothing, and moves that no player would choose. (`varied` makes them during a run; it is off by default, as the teacher takes three quarters of an hour to judge as many as this.)

| Training from new weights | To its teacher, on games it learned from | On others | To searches of 100,000 nodes |
|---|---|---|---|
| 48,000 steps, about a generation's | 17.5 | 18.6 | 74.6 |
| 72,000 steps, with the late positions | 16.8 | 17.6 | 72.2 |
| 150,000 steps, with the late positions and those nobody played | 15.6 | 16.6 | 70.0 |
| the last one, after 24,000 more on plain lessons | 14.3 | 15.3 | 68.5 |
| that one, after another 28,000 on plain lessons | 14.5 | 15.2 | 67.6 |
| the average of the last two networks' weights | 14.1 | 14.9 | 67.9 |

In games (whole ones, at 10,000 nodes a move, luck-corrected) the network of 150,000 steps, with more than half of its lessons still made the old way, scored +1 ± 4 Elo against generation 244 (12,000 games), and after 24,000 steps on plain lessons +8 ± 5 (10,400 games). The average in the last row, closer by nearly every distance, scored only −4 ± 8 (4,000 games): differences this small in the table do not decide games, so games decide which network a run gets.

Still, steps on plain lessons add up from one training to the next, if ever more slowly, and 48,000 steps from new weights, a generation's worth, do not reach what the last network knew already. So a network with a teacher does not start from new weights any more: it carries on from the last one's, from a gentler learning rate (`carry_on_lr`), and the steps of all generations count. The further it has come, the gentler that has to be: after the 174,000 steps below, 48,000 more from 0.0005 took a network from 13.2 of the teacher and 66.0 of deep searches back to 13.5 and 66.3, while from 0.0002, the default since, it held its place (13.2 and 65.9). (Continuing had been worth little with the searches' scores as targets, [above](#why-these-settings). And from the full rate of 0.001, for 48,000 steps on the run's own lessons, still made the old way, the network of 150,000 steps went back to 73.3.)

**What did not help.** Training for 30,000 more steps on positions with at most 4 dark pieces alone: the network came no closer to deep searches even there (118.9 against 119.1), so it is not the other phases that crowd its weights. And a file of two networks, the one of 150,000 steps for positions with at most 9 dark pieces and generation 244 for the others: +4 ± 6 Elo against generation 244 alone (6,000 whole games at 10,000 nodes a move), too little for a second network to train every generation.

**Where run `taida` stands.** From generation 230 to 244 it did not get stronger. The networks had the same teacher, 48,000 steps each from new weights and nearly the same games, so each learned again what the one before it had known: their 15 matches against the one before add up to +2907 =142 −2951, and against the same outside engine generations 232, 236, 240 and 244 scored +121, +136, +110 and +124 Elo (± 25, 800 games each). So the run got the network with the first 24,000 steps on plain lessons as generation 245, the one that did best in games, and with it the next teacher, its plain lessons and both kinds of added positions (in `positions/`). The generations after it carry on from there.

Before the next one, the network got its present design ([the engine](../engine/taida/README.md#the-network)). It started from that network's weights, cut to fit, and learned for 174,000 steps, most of them on all 614 million lessons. On the same positions it came to 13.2 of the teacher and 66.0 of deep searches, where the one before it had stood at 15.0 and 68.1. It took that one's place as generation 245. The networks up to generation 244 are of the old design: the engine that reads them, and all that was replaced, are in the run's `anchors/before-new-network-design/`.

## How it fits together

```
taida selfplay ──► data/gen-N.jqd ──► taida-loader (Rust, features) ──► PyTorch ──► nets/gen-N+1.jnn
        ▲                                                                                      │
        └──────────────────────────── the next generation plays with it ◄─────────────────────┘
```

- `jieqi_train/` is what every engine's training shares: `runs.py` runs the generations and keeps `state.json`, `rating.py` fits the ratings, `report.py` draws `progress.html`, `files.py` replaces files whole, and `__main__.py` holds the commands and the list of engines.
- `taida/run.py` is Taida's part of a generation: self-play, matches between networks, training and export. `settings.py` has the settings and what speaks for each.
- `taida/teacher.py` is the [teacher](#the-teacher): what it is, how it trains and the lessons it writes. `positions.py` decodes records on the GPU into what it sees, and `records.py` knows what is where in a record.
- `taida/loader/` is a small Rust library the trainer loads with `ctypes`. It reads the records and computes the network's inputs with the engine's own code, so trainer and engine cannot disagree on what a position looks like.
- `taida/model.py` is the network in floating point, layer for layer the engine's integer network ([`engine/taida/src/nnue`](../engine/taida/src/nnue)); `quantize` writes it in the engine's format. `trainer.py` trains and checkpoints, `verify.py` compares the engine's output with the trainer's, and `selftest.py` is the selftest.

A run's folder (`runs/<run>/`) holds everything: `config.json`, `state.json`, the self-play records (`data/`), other records to learn from (`positions/`), the teachers (`teachers/`) and their opinions (`lessons/`), sample games (`games/`), every network (`nets/`), the trainer's checkpoints, the match results, the report and the log. Records are 64 bytes a position ([`engine/taida/src/data.rs`](../engine/taida/src/data.rs)); a generation of 12,000 games is about 75 MB.

A new engine trains with the same loop by adding a folder here with a subclass of `Run` (`jieqi_train/runs.py` says what it must provide) and listing it in `ENGINES` in `jieqi_train/__main__.py`.
