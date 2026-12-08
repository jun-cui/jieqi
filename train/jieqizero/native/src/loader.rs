//! Training samples from self-play records, written with the engine's own encoder.
//!
//! A sample is one position of a game, seen with the knowledge of the side to move, of its
//! opponent, of a spectator or of the arbiter, and mirrored left to right half of the time. The
//! loader replays the game for it, telling each move as that knowledge was told it, and writes
//! the network's inputs and the targets:
//!
//! | target         | the side to move's knowledge | the opponent's | a spectator's | the arbiter's |
//! |----------------|------------------------------|----------------|---------------|---------------|
//! | policy         | its search's improved policy (full searches only), whatever the knowledge  ||||
//! | win-draw-loss  | λ · its root value + (1 − λ) · result | λ · the opponent's next root value + (1 − λ) · result | λ · the average of both + (1 − λ) · result | the result |
//! | action values  | its root's values of each move and outcome | none | the same as the side to move's | none |
//! | opponent's policy | the improved policy of the opponent's next search, if a full one, whatever the knowledge ||||
//!
//! A game cut off by adjudication has no result to learn from, nor a length: its targets are the
//! searches'.
//!
//! A search's value of its position, its "root value" above, is the root's value by its improved
//! policy, as games record it now. Older games recorded the average over the root's visits, which
//! a Gumbel search spreads over moves it then drops, so that it lies far below what the position
//! is worth; for them the searched value of the move played stands in for it (see `search_value`).
//!
//! A sample can also be a harvested outcome: the position after a reveal that did not happen,
//! which the side that moved searched enough to learn from (see the engine's data.rs). It is seen
//! with that side's knowledge, as its search saw it, and its targets are what the search found
//! there: the improved policy, and the value, with no result.
//!
//! Samples are drawn in proportion to their weights: part of a full search's follows its
//! surprise, how far its policy was from the network's (KataGo's policy surprise weighting), and
//! harvested outcomes have a weight of their own.

use std::sync::atomic::{AtomicU64, Ordering};

use jieqi_core::{Board, Disclosure, Game, Move, MoveCode, Outcome, Ruleset, Side, View};
use jieqi_engine_kit::rng::Rng;
use jieqizero::data::{GameRecord, MoveRecord};
use jieqizero::encode::{
    Inputs, Knowledge, MAX_MOVES, Occupancy, PAD_POINT, Snapshot, VALUES, encode, occupancy,
    relative,
};
use jieqizero::search::line::{move_kind, repetition_of};

/// How samples are drawn.
#[derive(Clone, Debug)]
pub struct Config {
    /// The shares of the side to move's knowledge, its opponent's, a spectator's and the
    /// arbiter's.
    pub knowledge: [f64; 4],
    /// The share of samples mirrored left to right.
    pub mirror: f64,
    /// The share of the searches' values in the value target.
    pub lambda: f64,
    /// Earlier positions the network reads.
    pub history: usize,
    /// Threads that write samples.
    pub threads: usize,
    /// The seed.
    pub seed: u64,
    /// The share of a full search's weight that follows its surprise, the rest being the same
    /// for every position: 0 draws all positions alike.
    pub surprise_weight: f64,
    /// A harvested outcome's weight, against a position of a game's; 0 for none.
    pub harvest_weight: f64,
}

/// The targets of a batch.
pub struct Targets {
    /// The policy over the legal moves.
    pub policy: Vec<f32>,
    /// 1 where there is a policy target.
    pub policy_weight: Vec<f32>,
    /// Win, draw, loss.
    pub wdl: Vec<f32>,
    /// Action values per move and outcome.
    pub values: Vec<f32>,
    /// Their weights, 0 where there is none.
    pub values_weight: Vec<f32>,
    /// Moves left in the game.
    pub moves_left: Vec<f32>,
    /// 1 where the moves left are known: not in games cut off, nor after a harvested outcome.
    pub moves_left_weight: Vec<f32>,
    /// The search's expected score 6 and 16 moves later.
    pub short: Vec<f32>,
    /// 1 where there is one.
    pub short_weight: Vec<f32>,
    /// The moves of the opponent's next search, where each starts as the side to move sees the
    /// board, `PAD_POINT` past the last.
    pub opp_from: Vec<u8>,
    /// Where each ends.
    pub opp_to: Vec<u8>,
    /// That search's improved policy over them.
    pub opp_policy: Vec<f32>,
    /// 1 where there is one.
    pub opp_weight: Vec<f32>,
    /// The knowledge each sample was seen with.
    pub knowledge: Vec<u8>,
}

impl Targets {
    /// Targets for `capacity` samples.
    pub fn new(capacity: usize) -> Targets {
        Targets {
            policy: vec![0.0; capacity * MAX_MOVES],
            policy_weight: vec![0.0; capacity],
            wdl: vec![0.0; capacity * 3],
            values: vec![0.0; capacity * MAX_MOVES * VALUES],
            values_weight: vec![0.0; capacity * MAX_MOVES * VALUES],
            moves_left: vec![0.0; capacity],
            moves_left_weight: vec![0.0; capacity],
            short: vec![0.0; capacity * 2],
            short_weight: vec![0.0; capacity * 2],
            opp_from: vec![PAD_POINT; capacity * MAX_MOVES],
            opp_to: vec![PAD_POINT; capacity * MAX_MOVES],
            opp_policy: vec![0.0; capacity * MAX_MOVES],
            opp_weight: vec![0.0; capacity],
            knowledge: vec![0; capacity],
        }
    }

    fn copy_row(&mut self, to: usize, other: &Targets, from: usize) {
        fn copy<T: Copy>(dst: &mut [T], src: &[T], to: usize, from: usize, n: usize) {
            dst[to * n..(to + 1) * n].copy_from_slice(&src[from * n..(from + 1) * n]);
        }
        copy(&mut self.policy, &other.policy, to, from, MAX_MOVES);
        copy(&mut self.policy_weight, &other.policy_weight, to, from, 1);
        copy(&mut self.wdl, &other.wdl, to, from, 3);
        copy(&mut self.values, &other.values, to, from, MAX_MOVES * VALUES);
        copy(&mut self.values_weight, &other.values_weight, to, from, MAX_MOVES * VALUES);
        copy(&mut self.moves_left, &other.moves_left, to, from, 1);
        copy(&mut self.moves_left_weight, &other.moves_left_weight, to, from, 1);
        copy(&mut self.short, &other.short, to, from, 2);
        copy(&mut self.short_weight, &other.short_weight, to, from, 2);
        copy(&mut self.opp_from, &other.opp_from, to, from, MAX_MOVES);
        copy(&mut self.opp_to, &other.opp_to, to, from, MAX_MOVES);
        copy(&mut self.opp_policy, &other.opp_policy, to, from, MAX_MOVES);
        copy(&mut self.opp_weight, &other.opp_weight, to, from, 1);
        copy(&mut self.knowledge, &other.knowledge, to, from, 1);
    }
}

/// A sample: the position before move `t` of game `game` (`k` 0), or the `k`-th outcome
/// harvested from that move.
#[derive(Clone, Copy, Debug)]
struct Entry {
    game: u32,
    t: u16,
    k: u8,
}

/// The games of a window of self-play files, and the batch the latest samples were written to.
pub struct Loader {
    data: Vec<u8>,
    games: Vec<std::ops::Range<usize>>,
    entries: Vec<Entry>,
    /// The running sum of the entries' weights; empty when they are all alike.
    cumulative: Vec<f64>,
    positions: usize,
    config: Config,
    calls: AtomicU64,
    /// Samples that could not be written, and were drawn again.
    failures: AtomicU64,
    /// The inputs of the latest batch.
    pub inputs: Inputs,
    /// Its targets.
    pub targets: Targets,
}

/// Win, draw and loss from an expected score and a draw probability. The expected score is kept:
/// a draw probability it does not allow (one from another estimate than the score's) is lowered
/// to the most it allows.
fn wdl_of(ev: f32, draw: f32) -> [f32; 3] {
    let ev = ev.clamp(0.0, 1.0);
    let draw = draw.clamp(0.0, 2.0 * ev.min(1.0 - ev));
    let win = ev - draw / 2.0;
    [win, draw, (1.0 - win - draw).max(0.0)]
}

/// What the side that moved found its position worth, for the value targets: its expected score
/// and draw probability. Games that record the root's value by its improved policy give it as it
/// is. Older games recorded the average over the root's visits, which Gumbel search spreads over
/// moves it then drops (in a fast search, one visit to each of 16 moves), so that it lay well
/// below the value of the moves played; for them the searched value of the move played stands in
/// for it, over the identities it was searched with, with the root's draw probability.
fn search_value(game: &GameRecord, record: &MoveRecord) -> (f32, f32) {
    if game.improved_value {
        return (record.root_ev, record.root_draw);
    }
    let (mut sum, mut visits) = (0.0f64, 0u64);
    for &(mv, _, value, n) in &record.values {
        if mv == record.code.mv {
            sum += f64::from(value) * f64::from(n);
            visits += u64::from(n);
        }
    }
    if visits == 0 {
        return (record.root_ev, record.root_draw);
    }
    ((sum / visits as f64) as f32, record.root_draw)
}

/// What an entry's weight depends on: its search's surprise, none for a fast search's position,
/// and whether it is a harvested outcome.
#[derive(Clone, Copy)]
struct Kind {
    surprise: Option<f32>,
    harvested: bool,
}

/// The running sum of the entries' weights, or nothing when they are all alike.
fn running_weights(kinds: &[Kind], config: &Config) -> Vec<f64> {
    let (sum, count) = kinds
        .iter()
        .filter_map(|k| k.surprise)
        .fold((0.0f64, 0usize), |(s, n), x| (s + f64::from(x), n + 1));
    let mean = if count > 0 { sum / count as f64 } else { 0.0 };
    let share = if mean > 0.0 { config.surprise_weight.clamp(0.0, 1.0) } else { 0.0 };
    let harvested = kinds.iter().any(|k| k.harvested);
    if share == 0.0 && (!harvested || config.harvest_weight == 1.0) {
        return Vec::new();
    }
    let mut total = 0.0;
    kinds
        .iter()
        .map(|k| {
            let mut weight = match k.surprise {
                Some(s) => (1.0 - share) + share * f64::from(s) / mean.max(1e-12),
                None => 1.0,
            };
            if k.harvested {
                weight *= config.harvest_weight;
            }
            total += weight;
            total
        })
        .collect()
}

impl Loader {
    /// The games of `files`, for batches of up to `capacity` samples.
    pub fn new(files: &[String], config: Config, capacity: usize) -> Result<Loader, String> {
        let mut data = Vec::new();
        let mut games = Vec::new();
        let mut entries = Vec::new();
        let mut kinds = Vec::new();
        for file in files {
            let bytes = std::fs::read(file).map_err(|e| format!("{file}: {e}"))?;
            for frame in GameRecord::frames(&bytes) {
                let payload = &bytes[frame];
                let Some(moves) = GameRecord::scan(payload) else { continue };
                let start = data.len();
                data.extend_from_slice(payload);
                let game = games.len() as u32;
                games.push(start..data.len());
                for (t, scanned) in moves.iter().enumerate().take(usize::from(u16::MAX)) {
                    let t = t as u16;
                    entries.push(Entry { game, t, k: 0 });
                    kinds.push(Kind {
                        surprise: scanned.full.then_some(scanned.surprise),
                        harvested: false,
                    });
                    if config.harvest_weight > 0.0 {
                        for (k, &surprise) in scanned.harvested.iter().enumerate().take(255) {
                            entries.push(Entry { game, t, k: k as u8 + 1 });
                            kinds.push(Kind { surprise: Some(surprise), harvested: true });
                        }
                    }
                }
            }
        }
        let positions = entries.iter().filter(|e| e.k == 0).count();
        let cumulative = running_weights(&kinds, &config);
        Ok(Loader {
            data,
            games,
            entries,
            cumulative,
            positions,
            config,
            calls: AtomicU64::new(0),
            failures: AtomicU64::new(0),
            inputs: Inputs::new(capacity),
            targets: Targets::new(capacity),
        })
    }

    /// Positions of games in the window.
    pub fn positions(&self) -> usize {
        self.positions
    }

    /// Harvested outcomes in the window, to be sampled with them.
    pub fn harvested(&self) -> usize {
        self.entries.len() - self.positions
    }

    /// Games in the window.
    pub fn games(&self) -> usize {
        self.games.len()
    }

    /// Samples that could not be written (a damaged game, say) and were drawn again.
    pub fn failures(&self) -> u64 {
        self.failures.load(Ordering::Relaxed)
    }

    /// An entry drawn in proportion to its weight.
    fn draw(&self, rng: &mut Rng) -> Entry {
        let i = match self.cumulative.last() {
            None => rng.below(self.entries.len()),
            Some(&total) => {
                let u = rng.next_f64() * total;
                self.cumulative.partition_point(|&c| c <= u).min(self.entries.len() - 1)
            }
        };
        self.entries[i]
    }

    /// Writes `n` random samples into the batch.
    pub fn sample(&mut self, n: usize) -> Result<(), String> {
        let n = n.min(self.inputs.capacity);
        if self.entries.is_empty() {
            return Err("no positions to sample".into());
        }
        let call = self.calls.fetch_add(1, Ordering::Relaxed);
        let mut rng = Rng::new(self.config.seed ^ call.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let picks: Vec<(Entry, u64)> =
            (0..n).map(|_| (self.draw(&mut rng), rng.next_u64())).collect();
        let threads = self.config.threads.max(1).min(n.max(1));
        let chunk = n.div_ceil(threads);
        let loader = &*self;
        let parts: Vec<Result<(Inputs, Targets), String>> = std::thread::scope(|scope| {
            let handles: Vec<_> = picks
                .chunks(chunk)
                .map(|picks| {
                    scope.spawn(move || {
                        let mut inputs = Inputs::new(picks.len());
                        let mut targets = Targets::new(picks.len());
                        for (i, &(entry, seed)) in picks.iter().enumerate() {
                            // A sample that cannot be written is drawn again, a few times, rather
                            // than ending the training of a whole run.
                            let mut rng = Rng::new(seed);
                            let mut entry = entry;
                            let mut tries = 0;
                            loop {
                                let sample =
                                    Sample { inputs: &mut inputs, targets: &mut targets, i };
                                match loader.write(entry, rng.next_u64(), sample) {
                                    Ok(()) => break,
                                    Err(error) => {
                                        loader.failures.fetch_add(1, Ordering::Relaxed);
                                        tries += 1;
                                        if tries >= 16 {
                                            return Err(error);
                                        }
                                        entry = loader.draw(&mut rng);
                                    }
                                }
                            }
                        }
                        inputs.len = picks.len();
                        Ok((inputs, targets))
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap_or_else(|_| Err("a sampling thread failed".into())))
                .collect()
        });
        let mut row = 0;
        for part in parts {
            let (inputs, targets) = part?;
            for i in 0..inputs.len {
                self.inputs.copy_row(row, &inputs, i);
                self.targets.copy_row(row, &targets, i);
                row += 1;
            }
        }
        self.inputs.len = row;
        Ok(())
    }
}

impl Loader {
    /// Writes the sample of `entry`.
    fn write(&self, entry: Entry, seed: u64, sample: Sample) -> Result<(), String> {
        let payload = &self.data[self.games[entry.game as usize].clone()];
        let game = GameRecord::parse(payload)?;
        let t = usize::from(entry.t);
        if entry.k == 0 {
            render(&game, t, seed, &self.config, sample)
        } else {
            render_harvested(&game, t, usize::from(entry.k) - 1, seed, &self.config, sample)
        }
    }
}

/// Where a sample is written: row `i` of a batch's inputs and targets.
struct Sample<'a> {
    inputs: &'a mut Inputs,
    targets: &'a mut Targets,
    i: usize,
}

/// The game up to a move, as the arbiter and as a view knew it, with the positions passed and
/// the kinds of the moves since the last capture or reveal.
struct Replay {
    arbiter: Game,
    seen: Option<Game>,
    passed: Vec<Occupancy>,
    kinds: Vec<u8>,
}

impl Replay {
    /// The game before move `t`, as `view` knew it.
    fn to(game: &GameRecord, t: usize, view: View) -> Result<Replay, String> {
        let rules = game.rules;
        let arbiter = Game::with_layout(game.start.clone(), game.layout.clone(), rules)
            .map_err(|e| e.to_string())?;
        let seen = (view != View::Arbiter).then(|| Game::new(game.start.clone(), rules));
        let mut replay =
            Replay { arbiter, seen, passed: Vec::with_capacity(t + 1), kinds: Vec::new() };
        for record in &game.moves[..t] {
            let side = replay.arbiter.turn();
            let before = replay.arbiter.position().board().clone();
            replay.passed.push(occupancy(&before));
            let code = record.code;
            replay.arbiter.play(code).map_err(|e| format!("move {code}: {e}"))?;
            if let Some(seen) = replay.seen.as_mut() {
                let told = told_as(code, view, side, rules);
                seen.play(told).map_err(|e| format!("move {told}: {e}"))?;
            }
            keep_kind(&before, replay.arbiter.position().board(), code.mv, &mut replay.kinds);
        }
        Ok(replay)
    }

    /// The game as the view knows it.
    fn known(&self) -> &Game {
        self.seen.as_ref().unwrap_or(&self.arbiter)
    }
}

/// A move's code as `view` was told it.
fn told_as(code: MoveCode, view: View, side: Side, rules: Ruleset) -> MoveCode {
    let mut told = code;
    if told.disclosure.is_some() && !view.is_told(side, rules) {
        told.disclosure = Some(Disclosure::Unknown);
    }
    told
}

/// Keeps the kinds of the moves since the last capture or reveal, for the repetition rules.
fn keep_kind(before: &Board, after: &Board, mv: Move, kinds: &mut Vec<u8>) {
    if before.is_dark(mv.from()) || before.piece(mv.to()).is_some() {
        kinds.clear();
    } else {
        kinds.push(move_kind(before, after, false));
    }
}

/// How a sample sees its position.
struct Seeing {
    /// Whose knowledge.
    knowledge: Knowledge,
    /// Whether with the layout (the arbiter's).
    layout: bool,
    /// The moves that led to the position, the latest first.
    last_moves: [Option<Move>; 2],
    /// Mirrored left to right.
    mirror: bool,
}

/// Writes the inputs of the position the known game is in, seen as `seeing` says. Returns its
/// legal moves.
fn write_inputs(
    replay: &Replay,
    game: &GameRecord,
    seeing: &Seeing,
    config: &Config,
    sample: &mut Sample,
) -> Vec<Move> {
    let known = replay.known();
    let position = known.position();
    let moves: Vec<Move> = known.legal_moves().iter().copied().collect();
    let history: Vec<Occupancy> =
        replay.passed.iter().rev().take(config.history).copied().collect();
    let snapshot = Snapshot {
        board: position.board(),
        pools: position.pools(),
        limit: position.limit_count(),
        knowledge: seeing.knowledge,
        rules: game.rules,
        layout: if seeing.layout { replay.arbiter.layout() } else { None },
        history: &history,
        last_moves: seeing.last_moves,
        repetition: repetition_of(position.board(), known.stretch(), &replay.kinds),
        moves: &moves,
    };
    encode(&snapshot, config.history, seeing.mirror, sample.inputs.row(sample.i));
    moves
}

/// Writes a policy target over `moves`, from a search's policy; returns whether there is one.
fn write_policy(policy: &[(Move, f32)], moves: &[Move], row: &mut [f32]) -> bool {
    row.fill(0.0);
    let mut sum = 0.0;
    for &(mv, p) in policy {
        if let Some(k) = moves.iter().position(|&m| m == mv) {
            row[k] = p;
            sum += p;
        }
    }
    if sum <= 0.0 {
        return false;
    }
    for p in row.iter_mut() {
        *p /= sum;
    }
    true
}

/// The side to move before move `t`.
fn mover_at(game: &GameRecord, t: usize) -> Side {
    if t.is_multiple_of(2) { game.start.turn() } else { game.start.turn().opponent() }
}

/// Clears the targets a sample does not have.
fn clear_row(targets: &mut Targets, i: usize) {
    targets.policy[i * MAX_MOVES..(i + 1) * MAX_MOVES].fill(0.0);
    targets.values[i * MAX_MOVES * VALUES..(i + 1) * MAX_MOVES * VALUES].fill(0.0);
    targets.values_weight[i * MAX_MOVES * VALUES..(i + 1) * MAX_MOVES * VALUES].fill(0.0);
    targets.opp_from[i * MAX_MOVES..(i + 1) * MAX_MOVES].fill(PAD_POINT);
    targets.opp_to[i * MAX_MOVES..(i + 1) * MAX_MOVES].fill(PAD_POINT);
    targets.opp_policy[i * MAX_MOVES..(i + 1) * MAX_MOVES].fill(0.0);
    targets.opp_weight[i] = 0.0;
    targets.policy_weight[i] = 0.0;
    targets.moves_left[i] = 0.0;
    targets.moves_left_weight[i] = 0.0;
    targets.short[i * 2..i * 2 + 2].fill(0.0);
    targets.short_weight[i * 2..i * 2 + 2].fill(0.0);
}

/// Draws the knowledge a sample is seen with.
fn knowledge_of(rng: &mut Rng, config: &Config) -> Knowledge {
    let draw = rng.next_f64() * config.knowledge.iter().sum::<f64>();
    let mut acc = 0.0;
    for (k, &share) in config.knowledge.iter().enumerate() {
        acc += share;
        if draw < acc {
            return [Knowledge::Mover, Knowledge::Opponent, Knowledge::Public, Knowledge::Arbiter]
                [k];
        }
    }
    Knowledge::Arbiter
}

/// Writes the position before move `t` of `game`.
fn render(
    game: &GameRecord,
    t: usize,
    seed: u64,
    config: &Config,
    mut sample: Sample,
) -> Result<(), String> {
    let mut rng = Rng::new(seed);
    let knowledge = knowledge_of(&mut rng, config);
    let mirror = rng.next_f64() < config.mirror;
    let mover = mover_at(game, t);
    let view = match knowledge {
        Knowledge::Mover => View::of(mover),
        Knowledge::Opponent => View::of(mover.opponent()),
        Knowledge::Public => View::Public,
        Knowledge::Arbiter => View::Arbiter,
    };
    let replay = Replay::to(game, t, view)?;
    let last_moves = [
        t.checked_sub(1).map(|k| game.moves[k].code.mv),
        t.checked_sub(2).map(|k| game.moves[k].code.mv),
    ];
    let seeing = Seeing { knowledge, layout: view == View::Arbiter, last_moves, mirror };
    let moves = write_inputs(&replay, game, &seeing, config, &mut sample);

    // The targets.
    let (targets, i) = (&mut *sample.targets, sample.i);
    clear_row(targets, i);
    let record: &MoveRecord = &game.moves[t];
    if record.full {
        let row = &mut targets.policy[i * MAX_MOVES..(i + 1) * MAX_MOVES];
        targets.policy_weight[i] = f32::from(u8::from(write_policy(&record.policy, &moves, row)));
    }
    if matches!(knowledge, Knowledge::Mover | Knowledge::Public) {
        let values = &mut targets.values[i * MAX_MOVES * VALUES..(i + 1) * MAX_MOVES * VALUES];
        let weights =
            &mut targets.values_weight[i * MAX_MOVES * VALUES..(i + 1) * MAX_MOVES * VALUES];
        for &(mv, identity, value, visits) in &record.values {
            if let Some(k) = moves.iter().position(|&m| m == mv) {
                let channel = identity.map_or(0, |identity| identity.index());
                values[k * VALUES + channel] = value;
                weights[k * VALUES + channel] = visits as f32 / (visits as f32 + 4.0);
            }
        }
    }

    let result = (!game.adjudicated).then(|| match game.outcome {
        Outcome::Draw => [0.0, 1.0, 0.0],
        outcome if outcome.winner() == Some(mover) => [1.0, 0.0, 0.0],
        _ => [0.0, 0.0, 1.0],
    });
    let own = {
        let (ev, draw) = search_value(game, record);
        wdl_of(ev, draw)
    };
    let next = game.moves.get(t + 1).map(|r| {
        let (ev, draw) = search_value(game, r);
        let [w, d, l] = wdl_of(ev, draw);
        [l, d, w]
    });
    let searched = match knowledge {
        Knowledge::Mover => Some(own),
        Knowledge::Opponent => next,
        Knowledge::Public => Some(next.map_or(own, |n| [0, 1, 2].map(|k| (own[k] + n[k]) / 2.0))),
        Knowledge::Arbiter => None,
    };
    let lambda = config.lambda as f32;
    let wdl = match (searched, result) {
        (Some(s), Some(r)) => [0, 1, 2].map(|k| lambda * s[k] + (1.0 - lambda) * r[k]),
        (Some(s), None) => s,
        (None, Some(r)) => r,
        (None, None) => own,
    };
    targets.wdl[i * 3..i * 3 + 3].copy_from_slice(&wdl);
    targets.moves_left[i] = (game.moves.len() - t) as f32;
    targets.moves_left_weight[i] = if game.adjudicated { 0.0 } else { 1.0 };
    for (k, ahead) in [6usize, 16].into_iter().enumerate() {
        let later = game.moves.get(t + ahead);
        targets.short[i * 2 + k] = later.map_or(0.5, |r| search_value(game, r).0);
        targets.short_weight[i * 2 + k] = if later.is_some() { 1.0 } else { 0.0 };
    }
    // The opponent's next search, if a full one, as the side to move sees the board.
    if let Some(next) = game.moves.get(t + 1).filter(|r| r.full && !r.policy.is_empty()) {
        let sum: f32 = next.policy.iter().map(|&(_, p)| p).sum();
        if sum > 0.0 {
            for (j, &(mv, p)) in next.policy.iter().take(MAX_MOVES).enumerate() {
                targets.opp_from[i * MAX_MOVES + j] = relative(mv.from(), mover, mirror) as u8;
                targets.opp_to[i * MAX_MOVES + j] = relative(mv.to(), mover, mirror) as u8;
                targets.opp_policy[i * MAX_MOVES + j] = p / sum;
            }
            targets.opp_weight[i] = 1.0;
        }
    }
    targets.knowledge[i] = knowledge as u8;
    Ok(())
}

/// Writes the `k`-th outcome harvested from move `t` of `game`: the position after that move had
/// its piece turned out otherwise, seen with the knowledge of the side that moved.
fn render_harvested(
    game: &GameRecord,
    t: usize,
    k: usize,
    seed: u64,
    config: &Config,
    mut sample: Sample,
) -> Result<(), String> {
    let mut rng = Rng::new(seed);
    let mirror = rng.next_f64() < config.mirror;
    let record = &game.moves[t];
    let harvested = record.harvested.get(k).ok_or("no such harvested outcome")?;
    let searcher = mover_at(game, t);
    let view = View::of(searcher);
    let mut replay = Replay::to(game, t, view)?;
    // The move, with the outcome that did not happen, as the side that moved would be told it.
    let mv = record.code.mv;
    let disclosure = record.code.disclosure.map(|_| match harvested.told {
        Some(identity) => Disclosure::Told(identity),
        None => Disclosure::Unknown,
    });
    let code = MoveCode { mv, reveal: harvested.reveal, disclosure };
    let seen = replay.seen.as_mut().expect("a player's view");
    let before = seen.position().board().clone();
    seen.play(code).map_err(|e| format!("harvested {code}: {e}"))?;
    let after = seen.position().board().clone();
    replay.passed.push(occupancy(&before));
    keep_kind(&before, &after, mv, &mut replay.kinds);
    let last_moves = [Some(mv), t.checked_sub(1).map(|j| game.moves[j].code.mv)];
    // The side to move is the searcher's opponent; the knowledge is the searcher's.
    let knowledge = Knowledge::Opponent;
    let seeing = Seeing { knowledge, layout: false, last_moves, mirror };
    let moves = write_inputs(&replay, game, &seeing, config, &mut sample);

    let (targets, i) = (&mut *sample.targets, sample.i);
    clear_row(targets, i);
    let row = &mut targets.policy[i * MAX_MOVES..(i + 1) * MAX_MOVES];
    targets.policy_weight[i] = f32::from(u8::from(write_policy(&harvested.policy, &moves, row)));
    targets.wdl[i * 3..i * 3 + 3].copy_from_slice(&wdl_of(harvested.ev, harvested.draw));
    targets.knowledge[i] = knowledge as u8;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use jieqizero::selfplay::{Config as PlayConfig, Driver, play_out};

    /// A few games of self-play with the stand-in network, half of their moves searched fully,
    /// written to a file named after `name`: their records, and the file.
    fn games(name: &str) -> (Vec<GameRecord>, String) {
        let config = PlayConfig {
            games: 4,
            concurrent: 4,
            threads: 2,
            full_visits: 48,
            fast_visits: 8,
            full_share: 0.5,
            max_moves: 40,
            cache_mb: 16,
            harvest_visits: 2,
            ..PlayConfig::default()
        };
        let mut driver = Driver::new(config, [1, 1], [3, 3]);
        let net = jieqizero::net::stub::Hashed;
        let mut bytes = Vec::new();
        play_out(&mut driver, [&net, &net], |b| {
            bytes.extend_from_slice(b);
            Ok(())
        })
        .expect("games");
        let path = std::env::temp_dir()
            .join(format!("jieqizero-loader-{name}-{}.jzg", std::process::id()));
        std::fs::write(&path, &bytes).expect("a file");
        (GameRecord::read_all(&bytes), path.to_string_lossy().into_owned())
    }

    fn config(surprise_weight: f64, harvest_weight: f64) -> Config {
        Config {
            knowledge: [0.55, 0.25, 0.15, 0.05],
            mirror: 0.5,
            lambda: 0.8,
            history: 3,
            threads: 2,
            seed: 7,
            surprise_weight,
            harvest_weight,
        }
    }

    #[test]
    fn harvested_outcomes_are_recorded_and_rendered_as_the_searcher_saw_them() {
        let (records, file) = games("harvest");
        let harvested =
            records.iter().flat_map(|r| &r.moves).map(|m| m.harvested.len()).sum::<usize>();
        assert!(harvested > 0, "full searches of reveals harvest their other outcomes");
        // Every harvested outcome is one that did not happen.
        for record in &records {
            for m in &record.moves {
                for h in &m.harvested {
                    assert!(h.reveal.is_some() || h.told.is_some());
                    assert!(h.reveal != m.code.reveal || h.told.is_some());
                    assert!(h.visits >= 2 && !h.policy.is_empty());
                }
            }
        }
        let mut loader =
            Loader::new(std::slice::from_ref(&file), config(0.5, 1.0), 256).expect("a loader");
        assert!(loader.harvested() > 0);
        assert!(!loader.cumulative.is_empty());
        // Render every harvested outcome directly, and a batch of draws.
        for (g, record) in records.iter().enumerate() {
            for (t, m) in record.moves.iter().enumerate() {
                for k in 0..m.harvested.len() {
                    let mut inputs = Inputs::new(1);
                    let mut targets = Targets::new(1);
                    let sample = Sample { inputs: &mut inputs, targets: &mut targets, i: 0 };
                    render_harvested(record, t, k, g as u64, &loader.config, sample)
                        .expect("a harvested outcome replays");
                    assert_eq!(targets.policy_weight[0], 1.0);
                    assert_eq!(targets.moves_left_weight[0], 0.0);
                    assert_eq!(targets.knowledge[0], Knowledge::Opponent as u8);
                    let wdl: f32 = targets.wdl[..3].iter().sum();
                    assert!((wdl - 1.0).abs() < 1e-3);
                }
            }
        }
        loader.sample(256).expect("a batch");
        assert_eq!(loader.inputs.len, 256);
        let _ = std::fs::remove_file(file);
    }

    #[test]
    fn the_opponents_next_policy_is_a_target_where_there_is_one() {
        let (records, file) = games("opponent");
        let loader =
            Loader::new(std::slice::from_ref(&file), config(0.0, 0.0), 8).expect("a loader");
        assert_eq!(loader.harvested(), 0);
        assert!(loader.cumulative.is_empty(), "no weighting: every position alike");
        let mut seen = 0;
        for (g, record) in records.iter().enumerate() {
            for t in 0..record.moves.len() {
                let mut inputs = Inputs::new(1);
                let mut targets = Targets::new(1);
                let sample = Sample { inputs: &mut inputs, targets: &mut targets, i: 0 };
                render(record, t, (g * 1000 + t) as u64, &loader.config, sample)
                    .expect("a position");
                let next_full = record.moves.get(t + 1).is_some_and(|r| r.full);
                assert_eq!(targets.opp_weight[0] == 1.0, next_full, "game {g} move {t}");
                if next_full {
                    seen += 1;
                    let n = record.moves[t + 1].policy.len().min(MAX_MOVES);
                    let total: f32 = targets.opp_policy[..n].iter().sum();
                    assert!((total - 1.0).abs() < 1e-3);
                    assert!(targets.opp_from[..n].iter().all(|&p| p < PAD_POINT));
                    assert!(n == MAX_MOVES || targets.opp_from[n] == PAD_POINT);
                }
                assert_eq!(
                    targets.moves_left_weight[0],
                    if record.adjudicated { 0.0 } else { 1.0 }
                );
            }
        }
        assert!(seen > 0);
        let _ = std::fs::remove_file(file);
    }

    #[test]
    fn a_game_that_cannot_be_read_is_drawn_around() {
        let (records, file) = games("damaged");
        let mut bytes = std::fs::read(&file).expect("the games");
        // Damage the first game's layout, keeping its frame valid: it scans, but does not parse.
        let frames = GameRecord::frames(&bytes);
        let payload = frames[0].clone();
        let layout_at = {
            let b = &bytes[payload.clone()];
            let reason = usize::from(b[3]);
            let start = usize::from(u16::from_le_bytes([b[4 + reason], b[5 + reason]]));
            4 + reason + 2 + start + 1
        };
        bytes[payload.start + layout_at] = b'?';
        let checksum = jieqizero::net::fnv1a(&bytes[payload.clone()]) as u32;
        bytes[payload.end..payload.end + 4].copy_from_slice(&checksum.to_le_bytes());
        std::fs::write(&file, &bytes).expect("the damaged file");
        assert!(GameRecord::parse(&bytes[payload]).is_err());
        let mut loader =
            Loader::new(std::slice::from_ref(&file), config(0.0, 0.0), 512).expect("a loader");
        assert_eq!(loader.games(), records.len(), "the damaged game is still scanned");
        loader.sample(512).expect("a batch, the damaged game drawn around");
        assert!(loader.failures() > 0);
        let _ = std::fs::remove_file(file);
    }

    #[test]
    fn value_targets_keep_the_expected_score() {
        // Expected scores with draw probabilities they allow, and some they do not.
        let pairs = [(0.5, 0.3), (0.9, 0.3), (0.05, 0.6), (1.0, 0.2), (0.0, 0.0), (0.7, 0.0)];
        for (ev, draw) in pairs {
            let [w, d, l] = wdl_of(ev, draw);
            assert!(w >= 0.0 && d >= 0.0 && l >= 0.0, "{ev} {draw}: {w} {d} {l}");
            assert!((w + d + l - 1.0).abs() < 1e-6, "{ev} {draw}: {w} {d} {l}");
            assert!((w + d / 2.0 - ev).abs() < 1e-6, "{ev} {draw}: {w} {d} {l}");
            assert!(d <= draw + 1e-6);
        }
        // A consistent pair is taken as it is.
        let [w, d, l] = wdl_of(0.5, 0.3);
        assert!((w - 0.35).abs() < 1e-6 && (d - 0.3).abs() < 1e-6 && (l - 0.35).abs() < 1e-6);
    }

    #[test]
    fn older_games_take_their_values_from_the_moves_played() {
        let (records, file) = games("values");
        let _ = std::fs::remove_file(file);
        let config = Config { knowledge: [1.0, 0.0, 0.0, 0.0], lambda: 1.0, ..config(0.0, 0.0) };
        let mut checked = 0;
        for (g, record) in records.iter().enumerate() {
            assert!(record.improved_value, "games played now record the improved policy's value");
            let older = GameRecord { improved_value: false, ..record.clone() };
            for (t, m) in record.moves.iter().enumerate() {
                let played: Vec<_> = m.values.iter().filter(|v| v.0 == m.code.mv).collect();
                let visits: u32 = played.iter().map(|v| v.3).sum();
                if visits == 0 {
                    continue;
                }
                let value = played.iter().map(|v| v.2 * v.3 as f32).sum::<f32>() / visits as f32;
                assert_eq!(search_value(record, m), (m.root_ev, m.root_draw));
                assert!((search_value(&older, m).0 - value).abs() < 1e-5);
                // The value target of the side to move, with only the search's share.
                for (game, ev) in [(record, m.root_ev), (&older, value)] {
                    let mut inputs = Inputs::new(1);
                    let mut targets = Targets::new(1);
                    let sample = Sample { inputs: &mut inputs, targets: &mut targets, i: 0 };
                    render(game, t, (g * 1000 + t) as u64, &config, sample).expect("a position");
                    let target = targets.wdl[0] + targets.wdl[1] / 2.0;
                    assert!((target - ev).abs() < 1e-5, "game {g} move {t}: {target} for {ev}");
                }
                checked += 1;
            }
        }
        assert!(checked > 0);
    }

    #[test]
    fn surprising_positions_are_drawn_more_often() {
        let kinds = [
            Kind { surprise: Some(0.1), harvested: false },
            Kind { surprise: Some(1.9), harvested: false },
            Kind { surprise: None, harvested: false },
            Kind { surprise: Some(1.0), harvested: true },
        ];
        let running = running_weights(&kinds, &config(0.5, 0.5));
        let weights: Vec<f64> =
            running.iter().scan(0.0, |last, &c| Some(c - std::mem::replace(last, c))).collect();
        // The mean surprise is 1: half of each full search's weight is alike, half follows it.
        assert!((weights[0] - 0.55).abs() < 1e-6);
        assert!((weights[1] - 1.45).abs() < 1e-6);
        assert!((weights[2] - 1.0).abs() < 1e-6);
        assert!((weights[3] - 0.5).abs() < 1e-6);
        assert!(running_weights(&kinds[..3], &config(0.0, 1.0)).is_empty());
    }
}
