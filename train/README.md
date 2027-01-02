# Training

Makojie AB's network learns Jieqi from nothing but games against itself: no human games, no other engine's games, no hand-made evaluation. Generation 0 is a network whose weights are all zero. Every generation plays thousands of games with the newest network, learns from how they went, and is rated against the last one. The recipe is the same from the first generation to the last.

[`jieqi_train`](jieqi_train) is the loop that every engine here trains with. [`makojie_ab`](makojie_ab) is Makojie AB's own part of it.

## Setting up

On Windows with an AMD Radeon card:

```powershell
powershell -ExecutionPolicy Bypass -File train\setup.ps1
```

This makes `train\.venv` with AMD's ROCm build of PyTorch (`-Backend cuda` for an NVIDIA card, `-Backend cpu` for none) and builds the engine. Rust has to be installed.

## Training

```powershell
.\train.cmd 3                 # three hours; run it again to continue
```

Stop it whenever you like with Ctrl+C: the next start carries on exactly where it stopped. The same from any shell:

```bash
cd train
python -m jieqi_train loop --hours 3          # --run NAME for another run
python -m jieqi_train loop --generations 10
python -m jieqi_train status
python -m jieqi_train report                  # draws the charts again
python -m jieqi_train selftest                # a few games, a network and its export, on the CPU
```

`runs/<run>/progress.html` shows the Elo of every generation, and `chart.svg` is its chart as a picture. The newest network is installed in `engines/<run>`, next to a copy of the engine, for a GUI to run.

On a Ryzen 7 7800X3D with a Radeon RX 7900 XTX, a generation takes seven to eight minutes, and 256 generations about 33 hours. A run takes about half a gigabyte a generation.

## What a generation does

1. **Self-play.** The newest network plays 14,000 games at 5,000 nodes a move. Six in ten start from a fresh random deal, the others from late positions of the generation before, where there is the most left to learn. Every second move also adds a position from inside its search, and every move two more that only the teacher will judge.
2. **The teacher learns.** The teacher is a transformer of eight million weights, far too slow to play with. It learns from all recent games how each went on and ended, with the luck of the reveals taken out.
3. **It writes lessons.** The teacher judges eight million positions: the newest ones, and older ones anew, as it knows more by now.
4. **The network learns** the teacher's opinions, in at most 6,000 steps.
5. **Export.** The network is turned into the engine's integers, and the engine's output is compared with the trainer's.
6. **Rating.** The new network plays 400 games against the last one, and every fifth generation 1,000 against the one five back.

While the GPU is busy, the CPU already plays the next generation's first games.

**Why a teacher?** A game's eighty positions share one result, and the deal decides many games, so results are honest but very noisy. A network that learns from them directly learns mostly noise, and one that learns from its own searches repeats what it already believes. The teacher sees millions of games and is slow to be fooled by one; the engine's network can follow its steady opinions closely.

## Settings

`runs/<run>/config.json` is written with the defaults at the first start and read at every start. The ones that matter most:

| Setting | Default | |
|---|---|---|
| `games_per_generation`, `selfplay_nodes` | 14,000, 5,000 | Self-play games a generation, and nodes a move |
| `selfplay_threads` | cores − 1 | Games played at once |
| `late_share`, `late_dark` | 0.4, 9 | The share of games that start from late positions, and the most dark pieces these have |
| `window`, `window_share` | 256, 0.5 | Generations of games to learn from, and the most of all so far |
| `lessons_per_generation` | 8,000,000 | Positions the teacher judges every generation |
| `max_steps`, `batch_size` | 6,000, 16,384 | Training steps a generation, and positions a step |
| `match_games`, `match_nodes` | 400, 5,000 | The match against the last generation |
| `outside` | none | Engines to play every few generations, as a yardstick that self-play cannot inflate |
| `install`, `install_to` | true, `engines/{run}` | Where the newest network goes |

All of them, with what speaks for each, are in [`settings.py`](makojie_ab/settings.py) and [`runs.py`](jieqi_train/runs.py).

An engine to play as a yardstick is any program that speaks JEP:

```json
"outside": [
  { "name": "other engine, 1,000 nodes", "command": "C:/engines/other.exe", "limits": "nodes=1000",
    "options": "threads=1,hash_mb=16", "nodes": 5000, "games": 200, "every": 4, "threads": 8 }
]
```

## The code

- `jieqi_train/`: `runs.py` runs the generations, `rating.py` fits the ratings, `report.py` draws the charts.
- `makojie_ab/run.py`: self-play, matches, training and export. `settings.py` has the settings.
- `makojie_ab/teacher.py`: the teacher, and the lessons it writes.
- `makojie_ab/model.py`, `trainer.py`, `verify.py`: the network in PyTorch, its training, and the comparison with the engine.
- `makojie_ab/loader/`: a Rust library that turns records into the network's inputs with the engine's own code, so that trainer and engine cannot disagree on what a position looks like.

Another engine trains with the same loop by adding a folder with a subclass of `Run` and its name to `ENGINES` in `jieqi_train/__main__.py`.
