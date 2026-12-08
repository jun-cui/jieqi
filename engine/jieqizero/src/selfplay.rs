//! Many games at once: self-play, and matches between two networks.
//!
//! A [`Driver`] keeps hundreds of games going. In each step every game advances until its search
//! needs the network ([`Driver::collect`]); the positions are evaluated in one batch per network;
//! and the outputs finish the searches ([`Driver::apply`]). Each side of a game searches its own
//! view, as it would over the engine protocol, with Gumbel search at the root: a quarter of the
//! moves get a full search, whose improved policy is a training target, the rest a fast one
//! (KataGo's playout cap randomization). The engine's `selfplay` and `match` commands evaluate
//! with ONNX Runtime; the trainer evaluates in PyTorch, through the training library, with this
//! same driver.

use std::collections::HashMap;
use std::sync::Arc;

use jieqi_core::{Disclosure, GameResult, Layout, Outcome, Reason, Ruleset, Side, View};
use jieqi_engine_kit::rng::Rng;
use jieqi_engine_kit::search::Root;
use jieqi_engine_kit::table::{MatchResult, Table};

use crate::cache::Cache;
use crate::data::{GameRecord, Harvested, MoveRecord};
use crate::encode::Inputs;
use crate::net::{Evaluation, Outputs};
use crate::search::gumbel::{GumbelRoot, Step};
use crate::search::line::Context;
use crate::search::tree::{Kind, NONE, Tree, for_parent};
use crate::search::{Leaf, Search, Settings, Visit};

/// How games are played.
#[derive(Clone, Debug)]
pub struct Config {
    /// Games to finish; 0 for as many as the caller wants.
    pub games: u64,
    /// Games played at once.
    pub concurrent: usize,
    /// Threads that advance them.
    pub threads: usize,
    /// Simulations of a full search.
    pub full_visits: u32,
    /// Simulations of a fast search.
    pub fast_visits: u32,
    /// The share of moves that get a full search.
    pub full_share: f32,
    /// Moves Gumbel search considers at the root.
    pub considered: usize,
    /// Moves of each side chosen with Gumbel noise, from the start of the game.
    pub noise_moves: u32,
    /// A side resigns once its expected score stays below this ...
    pub resign_below: f32,
    /// ... for this many of its moves in a row.
    pub resign_moves: u32,
    /// The share of games played out without resigning, to count how often it would be wrong.
    pub resign_off_share: f32,
    /// Games longer than this many moves are adjudicated a draw.
    pub max_moves: u32,
    /// The seed: the same seed plays the same games.
    pub seed: u64,
    /// How the searches choose.
    pub search: Settings,
    /// A match: game 2k and 2k + 1 share a layout, with the first network playing Red in the
    /// first and Black in the second.
    pub matched: bool,
    /// The evaluation cache of each network, in MiB.
    pub cache_mb: usize,
    /// The simulations of a game that may wait for the network at once. 1 in self-play, whose
    /// thousands of games fill the batches; more in a match, whose few games would not.
    pub leaves: usize,
    /// The visits an outcome of the move played that did not happen needs, in a full search, to
    /// be recorded as a position to learn from; 0 for none.
    pub harvest_visits: u32,
}

impl Default for Config {
    fn default() -> Config {
        Config {
            games: 0,
            concurrent: 512,
            threads: std::thread::available_parallelism()
                .map_or(4, |n| n.get())
                .saturating_sub(1)
                .max(1),
            full_visits: 128,
            fast_visits: 24,
            full_share: 0.25,
            considered: 16,
            noise_moves: 30,
            resign_below: 0.03,
            resign_moves: 3,
            resign_off_share: 0.1,
            max_moves: 600,
            seed: 1,
            search: Settings::selfplay(),
            matched: false,
            cache_mb: 512,
            leaves: 1,
            harvest_visits: 8,
        }
    }
}

/// A game being played.
struct Running {
    index: u64,
    table: Table,
    layout: Layout,
    seed: u64,
    /// The network that plays Red: 0 or 1.
    red: usize,
    search: Option<Search>,
    gumbel: Option<GumbelRoot>,
    full: bool,
    noise: bool,
    records: Vec<MoveRecord>,
    low: [u32; 2],
    resignation_off: bool,
    would_resign: Option<Side>,
    ended: Option<(Outcome, Reason, bool)>,
}

impl Running {
    fn net_of(&self, side: Side) -> usize {
        if side == Side::Red { self.red } else { 1 - self.red }
    }
}

/// A place for one game.
struct Slot {
    game: Option<Running>,
    /// The inputs of its leaves.
    rows: Inputs,
    /// Its simulations waiting for the network.
    leaves: Vec<Leaf>,
    /// Which network's batch the leaves were put in, and the row of each.
    batch: Option<(usize, Vec<usize>)>,
    rng: Rng,
}

/// Counts over the games finished.
#[derive(Clone, Debug, Default)]
pub struct Stats {
    /// Games finished.
    pub games: u64,
    /// Moves played in them.
    pub moves: u64,
    /// Red wins, draws, Black wins.
    pub results: [u64; 3],
    /// Games adjudicated.
    pub adjudicated: u64,
    /// Games resigned.
    pub resigned: u64,
    /// Games played out in which a side would have resigned, and how many of those it did not
    /// lose.
    pub resign_checks: [u64; 2],
    /// Positions evaluated by a network.
    pub evaluated: u64,
    /// Over the positions of the games finished that the rules or a resignation decided: the sum
    /// of the side to move's expected score by its search, and the sum of what it scored. Their
    /// means agree when the searches' values are calibrated, and a gap is a bias that the value
    /// targets pass on to the network.
    pub values: [f64; 2],
    /// The positions counted in `values`.
    pub valued: u64,
}

/// The driver.
pub struct Driver {
    /// How games are played.
    pub config: Config,
    slots: Vec<Slot>,
    next_game: u64,
    histories: [usize; 2],
    nets: [u32; 2],
    caches: [Arc<Cache>; 2],
    /// The match so far, from the first network's side.
    pub result: MatchResult,
    pairs: HashMap<u64, [Option<Outcome>; 2]>,
    records: Vec<u8>,
    /// Counts over the games finished.
    pub stats: Stats,
}

/// The moves of a node with their improved policy, as a policy target.
fn policy_target(search: &Search, node: u32, improved: &[f32]) -> Vec<(jieqi_core::Move, f32)> {
    let edges = search.tree.edges(node);
    edges.iter().zip(improved).filter(|(_, p)| **p >= 1e-4).map(|(e, p)| (e.mv, *p)).collect()
}

/// How far a node's improved policy is from the network's: their Kullback-Leibler divergence, in
/// nats.
fn surprise_of(search: &Search, node: u32, improved: &[f32]) -> f32 {
    let mut divergence = 0.0f64;
    for (edge, &p) in search.tree.edges(node).iter().zip(improved) {
        if p > 1e-9 {
            divergence += f64::from(p) * (f64::from(p) / f64::from(edge.prior.max(1e-9))).ln();
        }
    }
    divergence.max(0.0) as f32
}

/// The outcomes of the root's move at edge `chosen` that the search visited at least
/// `min_visits` times, with what it found after each.
fn harvest(search: &Search, chosen: usize, min_visits: u32) -> Vec<Harvested> {
    let edge = search.tree.edges(Tree::ROOT)[chosen];
    if min_visits == 0 || edge.child == NONE || search.tree.node(edge.child).kind != Kind::Chance {
        return Vec::new();
    }
    let mut harvested = Vec::new();
    for outcome in search.tree.outcomes(edge.child) {
        if outcome.child == NONE {
            continue;
        }
        let node = search.tree.node(outcome.child);
        if node.n < min_visits || node.kind != Kind::Decision || node.count == 0 {
            continue;
        }
        let improved = search.improved_policy(outcome.child);
        harvested.push(Harvested {
            reveal: outcome.reveal,
            told: outcome.told,
            ev: node.ev,
            draw: node.draw,
            visits: node.n,
            surprise: surprise_of(search, outcome.child, &improved),
            policy: policy_target(search, outcome.child, &improved),
        });
    }
    harvested
}

/// What a finished search found, for the record; `chosen` is the root edge it plays, and `value`
/// the root's expected score and draw probability by its improved policy
/// ([`Search::improved_value`]).
fn record_of(
    search: &Search,
    full: bool,
    noise: bool,
    chosen: usize,
    harvest_visits: u32,
    value: (f32, f32),
) -> MoveRecord {
    let root = search.tree.node(Tree::ROOT);
    let edges = search.tree.edges(Tree::ROOT);
    let improved = full.then(|| search.improved_policy(Tree::ROOT));
    let policy = improved
        .as_ref()
        .map(|improved| policy_target(search, Tree::ROOT, improved))
        .unwrap_or_default();
    let surprise =
        improved.as_ref().map_or(0.0, |improved| surprise_of(search, Tree::ROOT, improved));
    let harvested = if full { harvest(search, chosen, harvest_visits) } else { Vec::new() };
    let mut values = Vec::new();
    for edge in edges {
        if edge.child == NONE {
            continue;
        }
        let child = search.tree.node(edge.child);
        if child.kind == Kind::Chance {
            let net_draw = child.net_draw;
            // Per identity of the moving piece, over the disclosures.
            let mut by: Vec<(Option<jieqi_core::PieceType>, f32, f32, u32)> = Vec::new();
            for outcome in search.tree.outcomes(edge.child) {
                if outcome.child == NONE || search.tree.node(outcome.child).n == 0 {
                    continue;
                }
                let (value, _) = search.tree.outcome_value(outcome, net_draw);
                let visits = search.tree.node(outcome.child).n;
                match by.iter_mut().find(|(r, ..)| *r == outcome.reveal) {
                    Some(entry) => {
                        entry.1 += outcome.p * value;
                        entry.2 += outcome.p;
                        entry.3 += visits;
                    }
                    None => by.push((outcome.reveal, outcome.p * value, outcome.p, visits)),
                }
            }
            for (reveal, sum, weight, visits) in by {
                values.push((edge.mv, reveal, sum / weight.max(1e-9), visits));
            }
        } else if child.n > 0 {
            values.push((edge.mv, None, for_parent(child).0, child.n));
        }
    }
    MoveRecord {
        code: jieqi_core::MoveCode::decision(edges[0].mv),
        full,
        noise,
        visits: root.n,
        root_ev: value.0,
        root_draw: value.1,
        net_ev: root.net_ev,
        net_draw: root.net_draw,
        moves_left: root.moves_left,
        policy,
        values,
        surprise,
        harvested,
    }
}

/// Advances one game until it needs the network, or ends.
fn advance(slot: &mut Slot, config: &Config, caches: &[Arc<Cache>; 2], histories: [usize; 2]) {
    let Some(game) = slot.game.as_mut() else { return };
    loop {
        if game.ended.is_some() {
            return;
        }
        if let Some(result) = game.table.arbiter.result() {
            game.ended = Some((result.outcome(), result.reason(), false));
            return;
        }
        if game.table.arbiter.moves().len() >= config.max_moves as usize {
            game.ended = Some((Outcome::Draw, Reason::Adjudication, true));
            return;
        }
        let side = game.table.arbiter.turn();
        let net = game.net_of(side);
        if game.search.is_none() {
            let view = game.table.view(side);
            let root = Root {
                view: View::of(side),
                position: view.position(),
                layout: None,
                stretch: view.stretch(),
                game: Some(view),
            };
            let context = Context::new(&root, view.rules());
            game.search = Some(Search::new(context, config.search.clone(), histories[net]));
            game.gumbel = None;
            game.full = slot.rng.next_f64() < f64::from(config.full_share);
        }
        let search = game.search.as_mut().expect("a search");
        let cache = &caches[net];
        if search.tree.node(Tree::ROOT).kind != Kind::Decision {
            if !slot.leaves.is_empty() {
                return;
            }
            match search.visit(None, slot.rows.row(0), Some(cache)) {
                Visit::Wait(leaf) => {
                    slot.leaves.push(leaf);
                    return;
                }
                Visit::Done(_) if search.tree.node(Tree::ROOT).kind == Kind::Decision => continue,
                // The rules end the game here: the arbiter will say so.
                _ => {
                    game.ended = Some((Outcome::Draw, Reason::Adjudication, true));
                    return;
                }
            }
        }
        if game.gumbel.is_none() {
            let legal = search.tree.node(Tree::ROOT).count;
            let budget = match (legal, game.full) {
                (1, _) => config.fast_visits.min(8),
                (_, true) => config.full_visits,
                (_, false) => config.fast_visits,
            };
            game.full &= legal > 1;
            let played = game.table.arbiter.moves().len() as u32;
            game.noise = played < config.noise_moves * 2;
            game.gumbel =
                Some(GumbelRoot::new(search, budget, config.considered, game.noise, &mut slot.rng));
        }
        let gumbel = game.gumbel.as_mut().expect("a schedule");
        match gumbel.next(search) {
            Step::Visit(edge) => {
                let row = slot.rows.row(slot.leaves.len());
                match search.visit(Some(edge), row, Some(cache)) {
                    Visit::Wait(leaf) => {
                        slot.leaves.push(leaf);
                        if slot.leaves.len() >= slot.rows.capacity {
                            return;
                        }
                    }
                    Visit::Done(_) => {}
                    // A simulation under way is in the way: this one waits for it.
                    Visit::Blocked if !slot.leaves.is_empty() => {
                        gumbel.unspend();
                        return;
                    }
                    // The tree is full: the budget runs out without it.
                    Visit::Blocked => {}
                }
                continue;
            }
            Step::Wait => return,
            Step::Done => {}
        }
        // The search is over: resign, or play its move. Both go by the root's value under its
        // improved policy, which the record keeps as the value target: the average over the
        // root's visits would count those that sequential halving spent on moves it dropped.
        let value = search.improved_value(Tree::ROOT);
        let low = &mut game.low[side.index()];
        *low = if value.0 < config.resign_below { *low + 1 } else { 0 };
        if *low >= config.resign_moves {
            if game.resignation_off {
                game.would_resign.get_or_insert(side);
            } else {
                game.ended = Some((Outcome::win(side.opponent()), Reason::Resignation, false));
                return;
            }
        }
        let chosen = gumbel.chosen(search);
        let mut record =
            record_of(search, game.full, game.noise, chosen, config.harvest_visits, value);
        let mv = search.tree.edges(Tree::ROOT)[chosen].mv;
        game.table.play(mv);
        record.code = game.table.arbiter.moves().last().expect("the move").code;
        // What happened is the game's next position, searched on its own: only what did not
        // happen is kept as a harvest.
        let told = match record.code.disclosure {
            Some(Disclosure::Told(identity)) => Some(identity),
            _ => None,
        };
        let reveal = record.code.reveal;
        record.harvested.retain(|h| h.reveal != reveal || (h.told.is_some() && h.told != told));
        game.records.push(record);
        game.search = None;
        game.gumbel = None;
    }
}

impl Driver {
    /// A driver for networks whose ids are `nets` and that read `histories` earlier positions:
    /// the second is the same as the first in self-play.
    pub fn new(config: Config, nets: [u32; 2], histories: [usize; 2]) -> Driver {
        let cache = || Arc::new(Cache::with_mb(config.cache_mb.max(16)));
        let caches = [cache(), cache()];
        let slots = (0..config.concurrent.max(1))
            .map(|i| Slot {
                game: None,
                rows: Inputs::new(config.leaves.max(1)),
                leaves: Vec::new(),
                batch: None,
                rng: Rng::new(config.seed ^ (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
            })
            .collect();
        Driver {
            config,
            slots,
            next_game: 0,
            histories,
            nets,
            caches,
            result: MatchResult::default(),
            pairs: HashMap::new(),
            records: Vec::new(),
            stats: Stats::default(),
        }
    }

    /// Sets the expected score below which a side resigns, for the moves still to be played.
    pub fn set_resign_below(&mut self, below: f32) {
        self.config.resign_below = below;
    }

    /// Plays on with new networks, whose ids are `nets`: the games under way go on, and every
    /// evaluation the old networks left in the caches is forgotten, lest the positions seen most
    /// often, the openings above all, keep the first network's evaluation for good.
    pub fn new_networks(&mut self, nets: [u32; 2]) {
        self.nets = nets;
        for cache in &self.caches {
            cache.clear();
        }
    }

    /// The most positions a batch of [`Driver::collect`] can hold: every leaf of every game.
    pub fn capacity(&self) -> usize {
        self.config.concurrent.max(1) * self.config.leaves.max(1)
    }

    /// Whether every game asked for is finished.
    pub fn done(&self) -> bool {
        self.config.games > 0
            && self.stats.games >= self.config.games
            && self.slots.iter().all(|s| s.game.is_none())
    }

    /// The bytes of the records of the games finished since the last call to [`Driver::take_records`].
    pub fn pending_records(&self) -> usize {
        self.records.len()
    }

    /// The records of the games finished since the last call.
    pub fn take_records(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.records)
    }

    /// Starts game number `index` in a slot.
    fn start(&mut self, slot: usize, index: u64) {
        let config = &self.config;
        let (pair, red) =
            if config.matched { (index / 2, (index % 2) as usize) } else { (index, 0) };
        let seed = config.seed.wrapping_mul(0x2545_F491_4F6C_DD1D) ^ pair;
        let layout_seed = format!("jieqizero-{}-{pair}", config.seed);
        let slot = &mut self.slots[slot];
        let table = Table::new(&mut slot.rng, Some(&layout_seed));
        let layout = table.arbiter.layout().expect("an arbiter's game").clone();
        let resignation_off = slot.rng.next_f64() < f64::from(config.resign_off_share);
        slot.game = Some(Running {
            index,
            table,
            layout,
            seed,
            red,
            search: None,
            gumbel: None,
            full: false,
            noise: false,
            records: Vec::new(),
            low: [0; 2],
            resignation_off,
            would_resign: None,
            ended: None,
        });
        slot.leaves.clear();
        slot.batch = None;
    }

    /// Writes down a finished game and frees its slot.
    fn finish(&mut self, slot: usize) {
        let Some(game) = self.slots[slot].game.take() else { return };
        let (outcome, reason, adjudicated) = game.ended.expect("an ended game");
        let mut arbiter = game.table.arbiter;
        if arbiter.result().is_none() {
            let result = GameResult::new(outcome, reason)
                .or_else(|| GameResult::new(Outcome::Draw, Reason::Adjudication));
            if let Some(result) = result {
                let _ = arbiter.end(result);
            }
        }
        let nets = [self.nets[game.red], self.nets[1 - game.red]];
        let record = GameRecord {
            rules: Ruleset::JIEQI,
            start: arbiter.start().clone(),
            layout: game.layout,
            seed: game.seed,
            outcome,
            reason,
            adjudicated,
            resignation_off: game.resignation_off,
            improved_value: true,
            nets,
            moves: game.records,
        };
        self.records.extend_from_slice(&record.to_bytes());
        let stats = &mut self.stats;
        stats.games += 1;
        stats.moves += record.moves.len() as u64;
        stats.results[match outcome {
            Outcome::RedWin => 0,
            Outcome::Draw => 1,
            Outcome::BlackWin => 2,
        }] += 1;
        stats.adjudicated += u64::from(adjudicated);
        stats.resigned += u64::from(reason == Reason::Resignation);
        if !adjudicated {
            let first = record.start.turn();
            for (t, m) in record.moves.iter().enumerate() {
                let mover = if t % 2 == 0 { first } else { first.opponent() };
                stats.values[0] += f64::from(m.root_ev);
                stats.values[1] += match outcome.winner() {
                    None => 0.5,
                    Some(winner) => f64::from(u8::from(winner == mover)),
                };
            }
            stats.valued += record.moves.len() as u64;
        }
        if let Some(side) = game.would_resign {
            stats.resign_checks[0] += 1;
            stats.resign_checks[1] += u64::from(outcome.winner() != Some(side.opponent()));
        }
        if self.config.matched {
            // The first network's outcomes, as Red and as Black, once both games of a layout end.
            let pair = game.index / 2;
            let entry = self.pairs.entry(pair).or_insert([None, None]);
            entry[game.red] = Some(outcome);
            if let [Some(as_red), Some(as_black)] = *entry {
                self.result.add_pair([as_red, as_black]);
                self.pairs.remove(&pair);
            }
        }
    }

    /// Advances every game until it needs the network, and puts the positions to evaluate in
    /// `inputs`, one batch per network. Returns how many each batch holds.
    pub fn collect(&mut self, inputs: &mut [Inputs; 2]) -> [usize; 2] {
        for i in 0..self.slots.len() {
            if self.slots[i].game.as_ref().is_some_and(|g| g.ended.is_some()) {
                self.finish(i);
            }
            if self.slots[i].game.is_none()
                && (self.config.games == 0 || self.next_game < self.config.games)
            {
                let index = self.next_game;
                self.next_game += 1;
                self.start(i, index);
            }
        }
        let (config, caches, histories) = (&self.config, &self.caches, self.histories);
        let threads = config.threads.max(1);
        let chunk = self.slots.len().div_ceil(threads);
        std::thread::scope(|scope| {
            for slots in self.slots.chunks_mut(chunk) {
                scope.spawn(move || {
                    for slot in slots {
                        if slot.leaves.is_empty() {
                            advance(slot, config, caches, histories);
                        }
                    }
                });
            }
        });
        for batch in inputs.iter_mut() {
            batch.len = 0;
        }
        let mut rows: [HashMap<u64, usize>; 2] = [HashMap::new(), HashMap::new()];
        for slot in &mut self.slots {
            slot.batch = None;
            let Some(game) = &slot.game else { continue };
            if slot.leaves.is_empty() {
                continue;
            }
            let net = game.net_of(game.table.arbiter.turn());
            let batch = &mut inputs[net];
            // A game's leaves go to the network together, or wait for the next batch.
            if batch.len + slot.leaves.len() > batch.capacity {
                continue;
            }
            let placed = slot
                .leaves
                .iter()
                .enumerate()
                .map(|(j, leaf)| {
                    *rows[net].entry(leaf.hash).or_insert_with(|| {
                        let row = batch.len;
                        batch.copy_row(row, &slot.rows, j);
                        batch.len += 1;
                        row
                    })
                })
                .collect();
            slot.batch = Some((net, placed));
        }
        self.stats.evaluated += (inputs[0].len + inputs[1].len) as u64;
        [inputs[0].len, inputs[1].len]
    }

    /// Finishes the searches waiting for the network with its outputs for the batches
    /// [`Driver::collect`] made.
    pub fn apply(&mut self, outputs: &[Outputs; 2]) {
        let caches = &self.caches;
        let threads = self.config.threads.max(1);
        let chunk = self.slots.len().div_ceil(threads);
        std::thread::scope(|scope| {
            for slots in self.slots.chunks_mut(chunk) {
                scope.spawn(move || {
                    for slot in slots {
                        let (Some((net, rows)), Some(game)) =
                            (slot.batch.take(), slot.game.as_mut())
                        else {
                            continue;
                        };
                        for (leaf, row) in slot.leaves.drain(..).zip(rows) {
                            let output = outputs[net].row(row, leaf.moves.len());
                            caches[net].put(leaf.hash, Arc::new(Evaluation::of(output)));
                            if let Some(search) = game.search.as_mut() {
                                search.finish(&leaf, output);
                            }
                        }
                    }
                });
            }
        });
    }
}

/// Plays games with `evaluators` until the driver is done, writing records with `write` as games
/// finish; the engine's own `selfplay` and `match` commands.
pub fn play_out(
    driver: &mut Driver,
    evaluators: [&dyn crate::net::Evaluator; 2],
    mut write: impl FnMut(&[u8]) -> Result<(), String>,
) -> Result<(), String> {
    let capacity = driver.capacity();
    let mut inputs = [Inputs::new(capacity), Inputs::new(capacity)];
    let mut outputs = [Outputs::new(capacity), Outputs::new(capacity)];
    while !driver.done() {
        let counts = driver.collect(&mut inputs);
        for net in 0..2 {
            if counts[net] > 0 {
                evaluators[net].evaluate(&inputs[net], &mut outputs[net])?;
            }
        }
        driver.apply(&outputs);
        let records = driver.take_records();
        if !records.is_empty() {
            write(&records)?;
        }
    }
    let records = driver.take_records();
    if !records.is_empty() {
        write(&records)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::net::Evaluator;
    use crate::net::stub::Hashed;

    /// Plays `config` with the stand-in network: the records written, and the counts.
    fn play(config: Config) -> (Vec<u8>, Stats) {
        let mut driver = Driver::new(config, [1, 2], [3, 3]);
        let mut records = Vec::new();
        play_out(&mut driver, [&Hashed, &Hashed], |bytes| {
            records.extend_from_slice(bytes);
            Ok(())
        })
        .expect("the games are played");
        (records, driver.stats.clone())
    }

    fn small(leaves: usize, matched: bool) -> Config {
        Config {
            games: 4,
            concurrent: 4,
            threads: 2,
            full_visits: 32,
            fast_visits: 8,
            max_moves: 60,
            matched,
            cache_mb: 16,
            leaves,
            ..Config::default()
        }
    }

    #[test]
    fn new_networks_forget_the_old_ones_evaluations() {
        let mut driver = Driver::new(Config { games: 0, ..small(1, false) }, [1, 1], [3, 3]);
        let capacity = driver.capacity();
        let mut inputs = [Inputs::new(capacity), Inputs::new(capacity)];
        let mut outputs = [Outputs::new(capacity), Outputs::new(capacity)];
        let mut step = |driver: &mut Driver| {
            let counts = driver.collect(&mut inputs);
            for net in 0..2 {
                if counts[net] > 0 {
                    Hashed.evaluate(&inputs[net], &mut outputs[net]).expect("the stand-in");
                }
            }
            driver.apply(&outputs);
        };
        while driver.stats.games < 4 {
            step(&mut driver);
        }
        assert!(!driver.caches[0].is_empty());
        driver.new_networks([2, 2]);
        assert!(driver.caches.iter().all(|cache| cache.is_empty()));
        let finished = driver.stats.games;
        while driver.stats.games < finished + 4 {
            step(&mut driver);
        }
        let records = GameRecord::read_all(&driver.take_records());
        assert_eq!(records.last().expect("games").nets, [2, 2]);
    }

    #[test]
    fn games_with_several_leaves_each_are_played_to_the_end_the_same_way_each_time() {
        for (leaves, matched) in [(1, false), (8, true), (8, false)] {
            let (records, stats) = play(small(leaves, matched));
            assert_eq!(stats.games, 4, "{leaves} leaves");
            assert_eq!(stats.results.iter().sum::<u64>(), 4);
            assert_eq!(GameRecord::frames(&records).len(), 4);
            assert_eq!(
                play(small(leaves, matched)).0,
                records,
                "{leaves} leaves: not the same games"
            );
        }
    }
}
