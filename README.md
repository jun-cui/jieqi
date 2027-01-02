<div align="center">

<img src="assets/logo.svg" alt="" width="132">

# Makojie

**Strong engines for Jieqi (揭棋), the Xiangqi variant with hidden pieces.**

[![Tests](https://github.com/jun-cui/makojie/actions/workflows/makojie-ab.yml/badge.svg)](https://github.com/jun-cui/makojie/actions/workflows/makojie-ab.yml)
[![Release](https://img.shields.io/github/v/release/jun-cui/makojie)](https://github.com/jun-cui/makojie/releases)
[![License](https://img.shields.io/badge/license-AGPL--3.0-blue)](LICENSE)

</div>

In Jieqi every piece but the General starts face down, shuffled, and is turned over when it first moves. So every game is a game of calculation and of odds. Makojie was written for exactly that, from scratch and in Rust. It is no fork of a chess or Xiangqi program, and its network learned from nothing but games against itself.

| Engine | | |
|---|---|---|
| [**Makojie&nbsp;AB**](engine/makojie-ab) | Alpha-beta search with exact chance nodes for every reveal, and an efficiently updatable neural network (NNUE) | [Download](https://github.com/jun-cui/makojie/releases) |
| **Makojie&nbsp;MCTS** | Monte Carlo tree search with a transformer | Planned |

## Strength

Makojie AB came out ahead of all five Jieqi engines it was tested against.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/strength-dark.svg">
  <img src="assets/strength-light.svg" alt="Elo difference between Makojie AB and five other Jieqi engines" width="880">
</picture>

| Opponent | Games | Won | Drawn | Lost | Points | Elo |
|---|---:|---:|---:|---:|---:|---:|
| [AB-JChess](https://github.com/lxsgx23/AB-JChess) (15 December 2026) | 1,000 | 517 | 26 | 457 | 53.0% | **+21** ± 19 |
| [jqe](https://github.com/devinokeefe/jieqi) (network it014) | 400 | 269 | 8 | 123 | 68.3% | **+133** ± 30 |
| [pikajieqi-enhanced](https://github.com/CoderYiXin/pikajieqi-enhanced) (7d5ca26) | 200 | 183 | 0 | 17 | 91.5% | **+413** ± 101 |
| [PikaJieQi (Mistboard)](https://github.com/brianhliou/pikafish-jieqi-wasm) (bcc83f8) | 200 | 185 | 2 | 13 | 93.0% | **+449** ± 110 |
| [Pikafish, branch jieqi_old](https://github.com/official-pikafish/Pikafish/tree/jieqi_old) (23b9466) | 200 | 186 | 1 | 13 | 93.3% | **+456** ± 110 |

2,000 games at 100 ms a move, one thread and 64 MB of hash for each engine, on an AMD Ryzen 7 7800X3D. Every random deal was played twice with the colors swapped, which takes most of the luck out of the result. The [Jieqi Arena](https://github.com/jun-cui/jieqi-apps) was the arbiter and told each engine only what its side may know. The intervals are 95%.

## Training

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/training-dark.svg">
  <img src="assets/training-light.svg" alt="Elo by generation of training" width="880">
</picture>

Generation 0 knows the rules and nothing else. 256 generations later the network had learned from **3.6 million games** against itself, 382 million positions, in **33 hours on a single PC** (a Ryzen 7 7800X3D and a Radeon RX 7900 XTX). No human game, no opening book and no other engine had any part in it.

Nearly all of the strength was there after 64 generations, in eight and a half hours: the last generation beats that one by 18 ± 11 Elo. The ratings come from matches between the generations, so they show the progress of the training and not the distance to other engines.

How it works, and how to train a network yourself: [train](train).

## Using it

Download Makojie AB from the [releases](https://github.com/jun-cui/makojie/releases) and unzip it. The program is an engine, so it needs a GUI or another host to talk to:

- **[Jieqi GUI and Arena](https://github.com/jun-cui/jieqi-apps)**: put the folder into `engines/`, and both find it.
- **Any host for Pikafish's Jieqi branch**, such as JieqiBox: it speaks that dialect of UCI.

To build it yourself you need [Rust](https://rustup.rs) 1.89 or newer. The network, `makojie-ab.jnn`, is in every release and belongs next to the program.

```bash
cargo build --release -p makojie-ab     # target/release/makojie-ab(.exe)
```

## What is where

| | |
|---|---|
| [`engine/makojie-ab`](engine/makojie-ab) | Makojie AB: how it plays, its options and its tools |
| [`engine/kit`](engine/kit) | What every engine here shares: the protocols, clocks, matches |
| [`core`](core) | The rules of Jieqi as a library: fast, strictly legal move generation, positions, games and records |
| [`train`](train) | The training, from zero to a network |

Corrections and ideas are welcome: see [CONTRIBUTING](CONTRIBUTING.md).

## License

Copyright © 2026 Makojie contributors. Makojie is free software under the [GNU Affero General Public License, version 3](LICENSE). If you share it, or run a changed version as an online service, you must offer its users the source under the same license.
