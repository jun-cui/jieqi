//! Self-play games that make training records, and matches between two networks.
//!
//! Every game starts from a fresh random layout on a [`Table`], which holds it as the arbiter and
//! gives each side only its own view, exactly as the engine protocol would.
//!
//! A game only shows the network good moves by both sides. The searches behind the moves ask it
//! about everything else: pieces left hanging, attacks that lead nowhere, reveals that turn out
//! badly. So self-play can also record positions from inside its searches (`--samples`), each with
//! the score of a small search of its own.

use std::collections::HashSet;
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use jieqi_core::{Game, GameResult, MOVE_LIMIT, Move, Outcome, Position, Reason, Side, View};
use jieqi_engine_kit::cli::{option, parse};
use jieqi_engine_kit::lock;
use jieqi_engine_kit::rng::Rng;
use jieqi_engine_kit::search::{Clock, Limits};
use jieqi_engine_kit::table::{MatchResult, Table, game_record};
use serde_json::{Value, json};

use crate::data::{
    FLAG_CAPTURE, FLAG_DARK_MOVE, FLAG_EXPLORED, FLAG_JIANG, FLAG_PROVEN, FLAG_SAMPLE, Knowledge,
    RECORD_SIZE, Record, records,
};
use crate::nnue::accumulator::evaluate_afresh;
use crate::nnue::{Network, fnv1a, output_to_score};
use crate::pos::Pos;
use crate::protocol::NAME;
use crate::score::{Score, ev, is_proven};
use crate::search::{Params, Pool, Searcher, Shared, available_threads};

/// The most nodes the shallow search for a random good move may take, as a safeguard: a
/// position that would need more is played without one. In self-play it takes a few thousand.
const EXPLORE_NODES: u64 = 1_000_000;

/// Samples are drawn from one in this many of a search's nodes.
const SAMPLE_EVERY: u64 = 8;

/// Starts are drawn from this many neighboring records at a time: about the length of a game.
const START_BLOCK: u64 = 64;

/// How many blocks may hold no start, one after another, before the records are taken to have none.
const START_MISSES: u32 = 100_000;

/// How self-play games are played.
#[derive(Clone, Debug)]
pub struct Settings {
    /// Nodes per move.
    pub nodes: u64,
    /// The first moves of each side in which a random good move may be played.
    pub explore_plies: u32,
    /// How often a random good move is played then.
    pub explore_prob: f64,
    /// How much worse than the best, in expected score, a random move may be.
    pub explore_margin: f64,
    /// Games longer than this are adjudicated a draw.
    pub max_plies: u32,
    /// A side whose expected score falls below this resigns; 0 plays every game out.
    pub resign: f64,
    /// Table size per thread.
    pub hash_mb: usize,
    /// Positions recorded from inside the search of each move, on average.
    pub samples: f64,
    /// Nodes for the search of each of them.
    pub sample_nodes: u64,
}

impl Default for Settings {
    fn default() -> Settings {
        Settings {
            nodes: 6000,
            explore_plies: 12,
            explore_prob: 0.5,
            explore_margin: 0.06,
            max_plies: 600,
            resign: 0.0,
            hash_mb: 16,
            samples: 0.0,
            sample_nodes: 250,
        }
    }
}

/// One side of a game: a search thread with its own table, or several threads with theirs.
pub struct Player {
    searcher: Searcher,
    shared: Arc<Shared>,
    /// Several threads, when the player has them.
    pool: Option<Pool>,
}

impl Player {
    /// A player with this network.
    pub fn new(net: Arc<Network>, hash_mb: usize) -> Player {
        let shared = Arc::new(Shared::new(1, hash_mb));
        Player { searcher: Searcher::new(net, shared.clone()), shared, pool: None }
    }

    /// A player that searches on `threads` threads, as the engine does when the protocol drives
    /// it.
    pub fn with_threads(net: Arc<Network>, hash_mb: usize, threads: usize) -> Player {
        if threads <= 1 {
            return Player::new(net, hash_mb);
        }
        // The pool searches; the player's own thread, with the smallest table, is left idle.
        let mut player = Player::new(net.clone(), 1);
        player.pool = Some(Pool::new(net, threads, hash_mb));
        player
    }

    /// Searches with these parameters from now on.
    pub fn set_params(&mut self, params: Params) {
        self.searcher.set_params(params);
        if let Some(pool) = &mut self.pool {
            pool.set_params(params);
        }
    }

    /// Counts the time of its searches in nodes, or in milliseconds.
    pub fn set_node_time(&mut self, on: bool) {
        self.searcher.set_node_time(on);
        if let Some(pool) = &mut self.pool {
            pool.set_node_time(on);
        }
    }

    /// The nodes of the last search.
    pub fn nodes(&self) -> u64 {
        match &self.pool {
            Some(pool) => pool.stop_flag().nodes.load(Ordering::Relaxed),
            None => self.searcher.nodes(),
        }
    }

    /// Forgets the last game.
    pub fn new_game(&mut self) {
        if let Some(pool) = &mut self.pool {
            pool.clear();
        }
        self.shared.tt.clear();
        self.searcher.clear();
    }

    /// Searches the position of `view`, the game as this side knows it.
    pub fn search(&mut self, view: &Game, nodes: u64) -> Option<(Move, Score, i32)> {
        self.search_within(view, Limits { nodes: Some(nodes), ..Limits::default() })
    }

    /// The same within any limits.
    pub fn search_within(&mut self, view: &Game, limits: Limits) -> Option<(Move, Score, i32)> {
        if let Some(pool) = &mut self.pool {
            let root = jieqi_engine_kit::search::Root {
                view: jieqi_core::View::of(view.turn()),
                position: view.position(),
                layout: None,
                stretch: view.stretch(),
                game: Some(view),
            };
            pool.reset_stop();
            let found = pool.search(&root, limits, &mut |_, _, _| {});
            let it = found.iteration?;
            let best = &it.moves[0];
            return Some((best.mv, best.score, it.depth));
        }
        self.searcher.set_root(view.position(), None, view.stretch());
        self.think(limits)
    }

    /// Searches the root the searcher has been given.
    fn think(&mut self, limits: Limits) -> Option<(Move, Score, i32)> {
        self.shared.tt.new_search();
        self.shared.stop.store(false, Ordering::Relaxed);
        self.shared.nodes.store(0, Ordering::Relaxed);
        let it = self.searcher.think(limits, true, &mut |_, _, _| {})?;
        let best = &it.moves[0];
        Some((best.mv, best.score, it.depth))
    }

    /// The records of up to `count` of the positions the last search went through, each with the
    /// score of a search of `nodes` nodes, for a search made after
    /// [`keep_samples`](Searcher::keep_samples) from the position after `ply` moves of the game.
    /// They are spread over the search's tree as its nodes are.
    fn samples(&mut self, count: usize, nodes: u64, ply: u32, rng: &mut Rng) -> Vec<Record> {
        let mut kept = self.searcher.take_samples();
        // The same position is visited again in later iterations and by other move orders.
        let mut seen = HashSet::new();
        kept.retain(|(pos, _)| seen.insert(pos.key()));
        let mut records = Vec::with_capacity(count);
        while records.len() < count && !kept.is_empty() {
            let (pos, distance) = kept.swap_remove(rng.below(kept.len()));
            records.extend(self.sample(pos, ply + distance, nodes));
        }
        records
    }

    /// The record of a position from inside a search, with the score of a search of its own;
    /// `None` for one that training would leave out: over, under jiang, decided, or with a capture
    /// as its best move.
    fn sample(&mut self, pos: Pos, ply: u32, nodes: u64) -> Option<Record> {
        let over = pos.limit() >= MOVE_LIMIT || pos.piece_count() == 2;
        if over || pos.board().is_under_jiang(pos.turn()) {
            return None;
        }
        self.searcher.set_root_pos(pos.clone(), None, &[]);
        if self.searcher.wins_by_capture() {
            return None;
        }
        let limits = Limits { nodes: Some(nodes), ..Limits::default() };
        let (best, score, depth) = self.think(limits)?;
        let board = pos.board();
        if is_proven(score) || board.piece(best.to()).is_some() {
            return None;
        }
        let dark = if board.is_dark(best.from()) { FLAG_DARK_MOVE } else { 0 };
        let [red, black] = pos.pools();
        let pools = [red, red, black, black];
        Some(Record::new(board, pools, pos.limit(), ply, score, depth, best, FLAG_SAMPLE | dark))
    }

    /// A random move among those whose shallow value is within `margin` of the best.
    pub fn explore(&mut self, view: &Game, margin: f64, rng: &mut Rng) -> Option<Move> {
        self.shared.stop.store(false, Ordering::Relaxed);
        self.searcher.set_root(view.position(), None, view.stretch());
        let values = self.searcher.shallow_values(EXPLORE_NODES)?;
        let best = values.iter().map(|&(_, s)| ev(s)).fold(f64::MIN, f64::max);
        let good: Vec<Move> =
            values.iter().filter(|&&(_, s)| ev(s) >= best - margin).map(|&(m, _)| m).collect();
        (!good.is_empty()).then(|| good[rng.below(good.len())])
    }
}

/// Where a game starts, when not from the beginning: a position, and the ply it was reached at.
pub type Start = (Position, u32);

/// Plays one self-play game and returns its training records, with those from inside its searches
/// after its own, its result (`None` if it reached the move cap and was adjudicated a draw) and the
/// arbiter's game.
pub fn play_game(
    player: &mut Player,
    settings: &Settings,
    start: Option<Start>,
    rng: &mut Rng,
) -> (Vec<Record>, Option<GameResult>, Game) {
    player.new_game();
    let (mut table, first) = match start {
        Some((position, ply)) => (Table::from_position(position, rng), ply),
        None => (Table::new(rng, None), 0),
    };
    let mut records = Vec::with_capacity(200);
    let mut samples = Vec::new();
    let mut ply = first;
    while table.arbiter.result().is_none() && ply < settings.max_plies {
        let us = table.arbiter.turn();
        let view = table.view(us);
        let (whole, part) = (settings.samples as usize, settings.samples.fract());
        let count = whole + usize::from(part > 0.0 && rng.next_f64() < part);
        if count > 0 {
            player.searcher.keep_samples(SAMPLE_EVERY);
        }
        let Some((best, score, depth)) = player.search(view, settings.nodes) else { break };
        if count > 0 {
            samples.extend(player.samples(count, settings.sample_nodes, ply, rng));
        }
        let board = table.arbiter.position().board();
        let mut flags = 0;
        if board.is_under_jiang(us) {
            flags |= FLAG_JIANG;
        }
        if board.piece(best.to()).is_some() {
            flags |= FLAG_CAPTURE;
        }
        if is_proven(score) {
            flags |= FLAG_PROVEN;
        }
        if board.is_dark(best.from()) {
            flags |= FLAG_DARK_MOVE;
        }
        let mut chosen = best;
        if (ply - first) / 2 < settings.explore_plies
            && rng.next_f64() < settings.explore_prob
            && let Some(mv) = player.explore(view, settings.explore_margin, rng)
        {
            if mv != best {
                flags |= FLAG_EXPLORED;
            }
            chosen = mv;
        }
        let limit = table.arbiter.position().limit_count();
        records.push(Record::new(board, table.pools(), limit, ply, score, depth, best, flags));
        ply += 1;
        if ev(score) < settings.resign {
            let lost = GameResult::new(Outcome::win(us.opponent()), Reason::Resignation);
            table.arbiter.end(lost.expect("a resignation wins")).expect("a game in progress");
        } else {
            table.play(chosen);
        }
    }
    let result = table.arbiter.result();
    let adjudicated = result.is_none();
    let outcome = table.outcome();
    // Backwards, as the luck of each position's future adds up.
    let lucks = reveal_luck(&table.arbiter, player.searcher.net());
    let mut luck = 0.0;
    for (i, record) in records.iter_mut().enumerate().rev() {
        // A game resigned ends with a record without a move.
        luck += lucks.get(i).unwrap_or(&0.0);
        let turn = record.turn();
        let ours = if turn == Side::Red { luck } else { -luck };
        record.set_result(outcome.score(turn), ours, ply, adjudicated);
    }
    records.append(&mut samples);
    (records, result, table.arbiter)
}

/// The records of earlier games, for new ones to start from their positions.
#[derive(Debug)]
pub struct Starts {
    /// Each file, with where its records end in the count of them all.
    files: Vec<(Mutex<File>, u64)>,
    /// The most dark pieces a start may have.
    max_dark: u32,
}

impl Starts {
    /// The positions that `--from FILE,FILE,...` names, with `--from-dark` dark pieces or fewer;
    /// none without the option.
    pub fn from_args(args: &[String]) -> Result<Option<Starts>, String> {
        option(args, "--from")
            .map(|paths| Starts::open(paths, parse(args, "--from-dark", 30)?))
            .transpose()
    }

    fn open(paths: &str, max_dark: u32) -> Result<Starts, String> {
        let mut files = Vec::new();
        let mut total = 0;
        for path in paths.split(',') {
            let error = |e| format!("{path}: {e}");
            let file = File::open(path).map_err(error)?;
            total += file.metadata().map_err(error)?.len() / RECORD_SIZE as u64;
            files.push((Mutex::new(file), total));
        }
        Ok(Starts { files, max_dark })
    }

    /// Draws a start. A position whose expected score is `e` is taken with a chance of
    /// `4e(1 - e)`: a decided one leads to nothing new.
    fn draw(&self, rng: &mut Rng) -> Result<Start, String> {
        for _ in 0..START_MISSES {
            let block = self.block(rng).map_err(|e| format!("--from: {e}"))?;
            let mut open: Vec<Start> = records(&block)
                .filter(|r| {
                    let e = ev(r.score());
                    rng.next_f64() < 4.0 * e * (1.0 - e)
                })
                .filter_map(|r| {
                    let (board, pools) = (r.board()?, r.pools(Knowledge::Arbiter));
                    let round = u64::from(r.ply()) / 2 + 1;
                    Some((Position::new(board, pools, r.limit(), round).ok()?, r.ply()))
                })
                .filter(|(p, _)| p.board().dark().count() <= self.max_dark && can_be_dealt(p))
                .collect();
            if !open.is_empty() {
                return Ok(open.swap_remove(rng.below(open.len())));
            }
        }
        Err(format!("--from: no open positions with {} dark pieces or fewer", self.max_dark))
    }

    /// The game that `seed` stands for: from the beginning without `starts`, else from one of
    /// their positions, its dark pieces dealt anew.
    pub fn table(starts: Option<&Starts>, seed: &str) -> Result<Table, String> {
        let mut rng = Rng::new(fnv1a(seed.as_bytes()));
        match starts {
            Some(starts) => Ok(Table::from_position(starts.draw(&mut rng)?.0, &mut rng)),
            None => Ok(Table::new(&mut rng, Some(seed))),
        }
    }

    /// The bytes of a stretch of records, each stretch with the same chance.
    fn block(&self, rng: &mut Rng) -> std::io::Result<Vec<u8>> {
        let total = self.files.last().map_or(0, |&(_, end)| end);
        let index = rng.below(total.max(1) as usize) as u64;
        let which = self.files.partition_point(|&(_, end)| end <= index);
        let start = if which == 0 { 0 } else { self.files[which - 1].1 };
        let first = (index - start) / START_BLOCK * START_BLOCK;
        let mut bytes = Vec::with_capacity(START_BLOCK as usize * RECORD_SIZE);
        if let Some((file, _)) = self.files.get(which) {
            let mut file = lock(file);
            file.seek(SeekFrom::Start(first * RECORD_SIZE as u64))?;
            (&mut *file).take(START_BLOCK * RECORD_SIZE as u64).read_to_end(&mut bytes)?;
        }
        Ok(bytes)
    }
}

/// Whether each pool holds the dark pieces its side has on the board and no more, so that they can
/// be dealt from it. The record of a position from inside a search has the pools as the searching
/// side knew them: with the pieces that side had lost without learning what they were.
fn can_be_dealt(position: &Position) -> bool {
    let (board, pools) = (position.board(), position.pools());
    Side::ALL
        .iter()
        .all(|&side| pools[side.index()].size() == (board.dark() & board.side(side)).count())
}

/// The network a command's option names; the zero network when it names none, or "zero".
fn net_or_zero(args: &[String], name: &str) -> Result<Arc<Network>, String> {
    match option(args, name) {
        Some("zero") | None => Ok(Arc::new(Network::zero())),
        Some(path) => Network::load(path).map(Arc::new).map_err(|e| format!("{path}: {e}")),
    }
}

/// Opens a file to append to, creating it if it is not there.
fn append_to(path: &Path) -> Result<File, String> {
    OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| format!("{}: {e}", path.display()))
}

/// A seed for a command that is given none.
fn random_seed() -> u64 {
    let clock = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH);
    clock.map_or(0, |d| d.as_nanos() as u64) ^ u64::from(std::process::id())
}

/// Self-play games shared out between threads, and what they have played so far.
struct SelfPlay {
    net: Arc<Network>,
    name: String,
    settings: Settings,
    games: u64,
    seed: u64,
    /// Where games start, when not from the beginning.
    starts: Option<Starts>,
    /// The training records, a whole game at a time.
    out: Mutex<BufWriter<File>>,
    /// Arbiter's records of every `sample_every`-th game, if asked for.
    samples: Option<Mutex<File>>,
    sample_every: u64,
    next: AtomicU64,
    finished: AtomicU64,
    positions: AtomicU64,
    /// Red wins, draws, Black wins, and games cut off at the move cap.
    tallies: Mutex<[u64; 4]>,
    start: Instant,
}

impl SelfPlay {
    /// Plays games on this thread until all of them are taken.
    fn worker(&self, thread: usize) -> Result<(), String> {
        let mut player = Player::new(self.net.clone(), self.settings.hash_mb);
        loop {
            let index = self.next.fetch_add(1, Ordering::Relaxed);
            if index >= self.games {
                return Ok(());
            }
            let mut rng =
                Rng::new(self.seed ^ index.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ thread as u64);
            let start = self.starts.as_ref().map(|s| s.draw(&mut rng)).transpose()?;
            let (records, result, game) = play_game(&mut player, &self.settings, start, &mut rng);
            let mut bytes = Vec::with_capacity(records.len() * RECORD_SIZE);
            for r in &records {
                bytes.extend_from_slice(&r.0);
            }
            {
                // Whole games at a time, flushed at once: a run stopped at any moment loses at
                // most the games still being played.
                let mut out = lock(&self.out);
                let _ = out.write_all(&bytes);
                let _ = out.flush();
            }
            if let Some(samples) = &self.samples
                && self.sample_every > 0
                && index.is_multiple_of(self.sample_every)
            {
                let line = game_record(&game, &self.name, &self.name, "Taida self-play", NAME);
                let _ = lock(samples).write_all(line.as_bytes());
            }
            self.positions.fetch_add(records.len() as u64, Ordering::Relaxed);
            let done = self.finished.fetch_add(1, Ordering::Relaxed) + 1;
            lock(&self.tallies)[match result.map(|r| r.outcome()) {
                Some(Outcome::RedWin) => 0,
                Some(Outcome::Draw) => 1,
                Some(Outcome::BlackWin) => 2,
                None => 3,
            }] += 1;
            if done.is_multiple_of(100) {
                eprintln!(
                    "selfplay: {done} games, {} positions, {:.1} games/s",
                    self.positions.load(Ordering::Relaxed),
                    done as f64 / self.start.elapsed().as_secs_f64()
                );
            }
        }
    }
}

/// The `selfplay` command: plays games on several threads and appends their records to a file.
pub fn selfplay_command(args: &[String]) -> Result<(), String> {
    let out = PathBuf::from(option(args, "--out").ok_or("selfplay needs --out FILE")?);
    let net = net_or_zero(args, "--net")?;
    let threads: usize = parse(args, "--threads", available_threads())?;
    let defaults = Settings::default();
    let settings = Settings {
        nodes: parse(args, "--nodes", defaults.nodes)?,
        explore_plies: parse(args, "--explore-plies", defaults.explore_plies)?,
        explore_prob: parse(args, "--explore-prob", defaults.explore_prob)?,
        explore_margin: parse(args, "--explore-margin", defaults.explore_margin)?,
        max_plies: parse(args, "--max-plies", defaults.max_plies)?,
        resign: parse(args, "--resign", defaults.resign)?,
        hash_mb: parse(args, "--hash", defaults.hash_mb)?,
        samples: parse(args, "--samples", defaults.samples)?,
        sample_nodes: parse(args, "--sample-nodes", defaults.sample_nodes)?,
    };
    // A run that was killed while writing can leave part of a record at the end; cut it off, or
    // every record appended now would be read out of step.
    if let Ok(meta) = std::fs::metadata(&out)
        && meta.len() % RECORD_SIZE as u64 != 0
    {
        let file = OpenOptions::new().write(true).open(&out).map_err(|e| e.to_string())?;
        file.set_len(meta.len() - meta.len() % RECORD_SIZE as u64).map_err(|e| e.to_string())?;
    }
    let job = SelfPlay {
        name: format!("Taida {}", net.id()),
        net,
        settings,
        games: parse(args, "--games", 1000)?,
        seed: parse(args, "--seed", random_seed())?,
        starts: Starts::from_args(args)?,
        out: Mutex::new(BufWriter::with_capacity(1 << 20, append_to(&out)?)),
        samples: option(args, "--records")
            .map(|path| append_to(Path::new(path)))
            .transpose()?
            .map(Mutex::new),
        sample_every: parse(args, "--records-every", 0)?,
        next: AtomicU64::new(0),
        finished: AtomicU64::new(0),
        positions: AtomicU64::new(0),
        tallies: Mutex::new([0; 4]),
        start: Instant::now(),
    };
    std::thread::scope(|scope| {
        let job = &job;
        let workers: Vec<_> =
            (0..threads.max(1)).map(|t| scope.spawn(move || job.worker(t))).collect();
        workers.into_iter().try_for_each(|w| w.join().expect("a self-play thread panicked"))
    })?;
    job.out.into_inner().unwrap_or_else(|e| e.into_inner()).flush().map_err(|e| e.to_string())?;
    let t = job.tallies.into_inner().unwrap_or_else(|e| e.into_inner());
    let summary = json!({
        "games": job.finished.load(Ordering::Relaxed),
        "positions": job.positions.load(Ordering::Relaxed),
        "red_wins": t[0],
        "draws": t[1],
        "black_wins": t[2],
        "adjudicated": t[3],
        "seconds": job.start.elapsed().as_secs_f64(),
        "net": job.net.id(),
    });
    println!("{summary}");
    Ok(())
}

/// How long one side of a match may search a move.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Budget {
    /// This many nodes.
    Nodes(u64),
    /// This many milliseconds.
    Time(u64),
    /// A clock: milliseconds at the start, and added after every move. A side whose time runs
    /// out loses.
    Clock(u64, u64),
    /// The same counted in nodes: what a match shows does not depend on how busy the machine is.
    NodeClock(u64, u64),
}

impl Budget {
    /// Reads `5000` (nodes), `200ms` (a fixed time), `10000+100` (a clock, in milliseconds) or
    /// `1000000+10000n` (a clock counted in nodes).
    pub fn parse(text: &str) -> Result<Budget, String> {
        let bad = || format!("cannot read the limit \"{text}\"");
        if let Some(ms) = text.strip_suffix("ms") {
            return ms.parse().map(Budget::Time).map_err(|_| bad());
        }
        if let Some((base, inc)) = text.split_once('+') {
            let (inc, nodes) = inc.strip_suffix('n').map_or((inc, false), |inc| (inc, true));
            let (base, inc) = (base.parse().map_err(|_| bad())?, inc.parse().map_err(|_| bad())?);
            return Ok(if nodes { Budget::NodeClock(base, inc) } else { Budget::Clock(base, inc) });
        }
        text.parse().map(Budget::Nodes).map_err(|_| bad())
    }

    /// What the budget makes of a move, with `left` milliseconds, or nodes, on a clock.
    pub fn limits(self, left: u64, side: Side) -> Limits {
        match self {
            Budget::Nodes(n) => Limits { nodes: Some(n), ..Limits::default() },
            Budget::Time(ms) => Limits::default().with_move_time(ms, 0),
            Budget::Clock(_, inc) | Budget::NodeClock(_, inc) => {
                let clock = Clock { left_ms: [left; 2], inc_ms: [inc; 2], moves_to_go: None };
                Limits::default().with_clock(clock, side, 5)
            }
        }
    }
}

/// How a match between two networks is played.
#[derive(Debug)]
pub struct MatchSettings {
    /// Layouts, each played twice with the colors reversed.
    pub pairs: u64,
    /// Games played at once.
    pub threads: usize,
    /// How long the first player and the second may search each move.
    pub budgets: [Budget; 2],
    /// The search parameters of the first player and the second.
    pub params: [Params; 2],
    /// Layouts come from this seed and the pair's number.
    pub seed: String,
    /// Where the games start, when not from the beginning.
    pub starts: Option<Starts>,
    /// Games longer than this are draws.
    pub max_plies: u32,
    /// Table size per player.
    pub hash_mb: usize,
    /// Search threads per player.
    pub search_threads: [usize; 2],
}

/// Plays the game at `table` out between two players, the first of them as `first_side`. Returns
/// the outcome, and the first player's points less the luck of the reveals on its side, as
/// `judge` sees it.
pub fn play_out(
    players: &mut [Player; 2],
    first_side: Side,
    table: &mut Table,
    budgets: [Budget; 2],
    max_plies: u32,
    judge: &Network,
) -> (Outcome, f64) {
    for (player, budget) in players.iter_mut().zip(budgets) {
        player.new_game();
        player.set_node_time(matches!(budget, Budget::NodeClock(..)));
    }
    let mut left = budgets.map(|b| match b {
        Budget::Clock(base, _) | Budget::NodeClock(base, _) => base as i64,
        _ => 0,
    });
    let mut flagged = None;
    for _ in 0..max_plies {
        if table.arbiter.result().is_some() {
            break;
        }
        let us = table.arbiter.turn();
        let who = usize::from(us != first_side);
        let limits = budgets[who].limits(left[who].max(0) as u64, us);
        let began = Instant::now();
        let Some((mv, _, _)) = players[who].search_within(table.view(us), limits) else { break };
        if let Budget::Clock(_, inc) | Budget::NodeClock(_, inc) = budgets[who] {
            left[who] -= match budgets[who] {
                Budget::NodeClock(..) => players[who].nodes() as i64,
                _ => began.elapsed().as_millis() as i64,
            };
            if left[who] < 0 {
                flagged = Some(us);
                break;
            }
            left[who] += inc as i64;
        }
        table.play(mv);
    }
    let outcome = flagged.map_or_else(|| table.outcome(), |side| Outcome::win(side.opponent()));
    let luck: f64 = reveal_luck(&table.arbiter, judge).iter().sum();
    let luck = if first_side == Side::Red { luck } else { -luck };
    (outcome, outcome.score(first_side) - luck)
}

/// Plays a match between two networks; writes the arbiter's record of each game to `records`.
/// Returns the result and the first player's luck-corrected score.
pub fn play_match(
    a: Arc<Network>,
    b: Arc<Network>,
    settings: &MatchSettings,
    records: Option<&Mutex<File>>,
) -> Result<(MatchResult, LuckCorrected), String> {
    let next = AtomicU64::new(0);
    let result = Mutex::new(MatchResult::default());
    let corrected = Mutex::new(LuckCorrected::default());
    let names = [format!("net {}", a.id()), format!("net {}", b.id())];
    let worker = || -> Result<(), String> {
        let mut players = [
            Player::with_threads(a.clone(), settings.hash_mb, settings.search_threads[0]),
            Player::with_threads(b.clone(), settings.hash_mb, settings.search_threads[1]),
        ];
        for (player, params) in players.iter_mut().zip(settings.params) {
            player.set_params(params);
        }
        loop {
            let pair = next.fetch_add(1, Ordering::Relaxed);
            if pair >= settings.pairs {
                return Ok(());
            }
            let seed = format!("{}-{pair}", settings.seed);
            let mut outcomes = [Outcome::Draw; 2];
            let mut points = 0.0;
            for (a_side, outcome) in Side::ALL.into_iter().zip(&mut outcomes) {
                let mut table = Starts::table(settings.starts.as_ref(), &seed)?;
                let (budgets, most) = (settings.budgets, settings.max_plies);
                let played = play_out(&mut players, a_side, &mut table, budgets, most, &a);
                *outcome = played.0;
                points += played.1;
                if let Some(file) = records {
                    let (red, black) = if a_side == Side::Red { (0, 1) } else { (1, 0) };
                    let (red, black) = (&names[red], &names[black]);
                    let line = game_record(&table.arbiter, red, black, "Taida match", NAME);
                    let _ = lock(file).write_all(line.as_bytes());
                }
            }
            lock(&result).add_pair(outcomes);
            lock(&corrected).add_pair(points);
        }
    };
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..settings.threads.max(1)).map(|_| scope.spawn(worker)).collect();
        workers.into_iter().try_for_each(|w| w.join().expect("a match thread panicked"))
    })?;
    let corrected = corrected.into_inner().unwrap_or_else(|e| e.into_inner());
    Ok((result.into_inner().unwrap_or_else(|e| e.into_inner()), corrected))
}

/// The luck of each move's reveal for Red, from the arbiter's game: for a move of a dark piece,
/// what the identity it turned out to have is worth less the average over all it could have had,
/// weighted by their odds in its true pool, as `net` judges the position after the move (from the
/// view of the side then to move); for any other move, 0. Whatever the judge, a reveal's luck
/// averages zero, so a game's result less its luck is still an unbiased estimate of its expected
/// result, with much of the deal's noise taken out.
pub fn reveal_luck(game: &Game, net: &Network) -> Vec<f64> {
    let Some(layout) = game.layout() else { return Vec::new() };
    let Ok(mut replay) = Game::with_layout(game.start().clone(), layout.clone(), game.rules())
    else {
        return Vec::new();
    };
    // Red's expected score.
    let value = |pos: &Pos| {
        let ours = if pos.board().has_legal_move() {
            ev(output_to_score(evaluate_afresh(net, pos)))
        } else {
            0.0
        };
        if pos.turn() == Side::Red { ours } else { 1.0 - ours }
    };
    let mut lucks = Vec::with_capacity(game.moves().len());
    for played in game.moves() {
        let mut luck = 0.0;
        let code = played.code;
        let position = replay.position();
        let board = position.board();
        if board.is_dark(code.mv.from())
            && let Some(identity) = code.reveal
        {
            let us = board.turn();
            let truth = position.pool(us);
            let view = replay.position_for(View::of(us.opponent()));
            let after = Pos::from_parts(board.clone(), view.pools(), view.limit_count());
            let total = f64::from(truth.size());
            let (mut average, mut came) = (0.0, 0.0);
            for (possible, count) in truth.iter() {
                let mut pos = after.clone();
                pos.make(code.mv, Some(possible), None);
                let v = value(&pos);
                average += f64::from(count) / total * v;
                if possible == identity {
                    came = v;
                }
            }
            luck = came - average;
        }
        lucks.push(luck);
        if replay.play(code).is_err() {
            break;
        }
    }
    lucks
}

/// The first player's luck-corrected points in each pair of games.
#[derive(Clone, Debug, Default)]
pub struct LuckCorrected {
    pairs: u64,
    sum: f64,
    sum_sq: f64,
}

impl LuckCorrected {
    /// Counts a pair whose two games gave the first player `points` (0 to 2), corrected.
    pub fn add_pair(&mut self, points: f64) {
        self.pairs += 1;
        self.sum += points;
        self.sum_sq += points * points;
    }

    /// The corrected score with its Elo and the half-width of a 95% interval.
    pub fn summary(&self) -> Value {
        let n = self.pairs.max(1) as f64;
        let mean = self.sum / n / 2.0;
        let variance = (self.sum_sq / n / 4.0 - mean * mean).max(0.0);
        let error = 1.96 * (variance / n).sqrt();
        let elo = |score: f64| -400.0 * (1.0 / score.clamp(1e-6, 1.0 - 1e-6) - 1.0).log10();
        json!({
            "score": mean,
            "elo": elo(mean),
            "elo_error": (elo(mean + error) - elo(mean - error)) / 2.0,
        })
    }
}

fn parse_nodes(args: &[String], name: &str) -> Result<Option<u64>, String> {
    jieqi_engine_kit::cli::parse_optional(args, name)
}

/// The `match` command.
pub fn match_command(args: &[String]) -> Result<(), String> {
    let a = net_or_zero(args, "--net-a")?;
    let b = net_or_zero(args, "--net-b")?;
    let games: u64 = parse(args, "--games", 200)?;
    // The limit of both sides: --nodes N, or --limit with nodes, "200ms", "10000+100" or
    // "1000000+10000n"; each side's own with --nodes-a, --limit-a and so on.
    let both = match option(args, "--limit") {
        Some(text) => Budget::parse(text)?,
        None => Budget::Nodes(parse(args, "--nodes", 6000)?),
    };
    let budget = |side: &str| -> Result<Budget, String> {
        if let Some(text) = option(args, &format!("--limit-{side}")) {
            return Budget::parse(text);
        }
        Ok(match parse_nodes(args, &format!("--nodes-{side}"))? {
            Some(n) => Budget::Nodes(n),
            None => both,
        })
    };
    let params =
        |side: &str| Params::parse(option(args, &format!("--params-{side}")).unwrap_or(""));
    let settings = MatchSettings {
        pairs: games.div_ceil(2),
        threads: parse(args, "--threads", available_threads())?,
        budgets: [budget("a")?, budget("b")?],
        params: [params("a")?, params("b")?],
        seed: option(args, "--seed").unwrap_or("match").to_string(),
        starts: Starts::from_args(args)?,
        max_plies: parse(args, "--max-plies", 600)?,
        hash_mb: parse(args, "--hash", 16)?,
        search_threads: {
            let both = parse(args, "--search-threads", 1)?;
            [parse(args, "--search-threads-a", both)?, parse(args, "--search-threads-b", both)?]
        },
    };
    let records = match option(args, "--records") {
        Some(path) => Some(Mutex::new(File::create(path).map_err(|e| format!("{path}: {e}"))?)),
        None => None,
    };
    let start = Instant::now();
    let (result, corrected) = play_match(a.clone(), b.clone(), &settings, records.as_ref())?;
    let mut summary = result.summary(&a.id(), &b.id(), start.elapsed().as_secs_f64());
    summary["luck_corrected"] = corrected.summary();
    println!("{summary}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budgets_are_read() {
        assert_eq!(Budget::parse("5000"), Ok(Budget::Nodes(5000)));
        assert_eq!(Budget::parse("200ms"), Ok(Budget::Time(200)));
        assert_eq!(Budget::parse("10000+100"), Ok(Budget::Clock(10000, 100)));
        assert_eq!(Budget::parse("10000+100n"), Ok(Budget::NodeClock(10000, 100)));
        assert!(Budget::parse("fast").is_err());
        assert!(Budget::parse("10000n").is_err());
        assert!(Budget::parse("10s+1").is_err());
        let limits = Budget::Time(200).limits(0, Side::Red);
        assert!(limits.fixed_time && limits.hard_ms == Some(200));
        let limits = Budget::Clock(10000, 100).limits(7000, Side::Black);
        assert!(!limits.fixed_time && limits.hard_ms.is_some_and(|h| h < 7000));
    }

    /// A short match between two searches of different parameters and limits.
    fn match_settings() -> MatchSettings {
        MatchSettings {
            pairs: 2,
            threads: 2,
            budgets: [Budget::Nodes(300), Budget::Time(5)],
            params: [Params::default(), Params::parse("partial=0,qs_dark=0").unwrap()],
            seed: "test".into(),
            starts: None,
            max_plies: 40,
            hash_mb: 1,
            search_threads: [1, 2],
        }
    }

    #[test]
    fn a_match_plays_out_with_different_parameters_and_limits() {
        let net = Arc::new(Network::zero());
        let play = |settings| play_match(net.clone(), net.clone(), &settings, None).unwrap();
        let (result, corrected) = play(match_settings());
        assert_eq!(result.wdl.iter().sum::<u64>(), 4);
        assert_eq!(result.pentanomial.iter().sum::<u64>(), 2);
        assert_eq!(corrected.pairs, 2);
        // The zero network judges every position even, so there is no luck to take out until a
        // reveal could mate. In the first two moves none can.
        let (result, corrected) = play(MatchSettings { max_plies: 2, ..match_settings() });
        let score = corrected.summary()["score"].as_f64().unwrap();
        assert!((score - result.score()).abs() < 1e-9, "{score} against {}", result.score());
    }

    #[test]
    fn games_on_a_clock_counted_in_nodes_come_out_the_same_again() {
        let net = Arc::new(Network::zero());
        let settings = MatchSettings {
            budgets: [Budget::NodeClock(30_000, 300), Budget::NodeClock(20_000, 200)],
            max_plies: 600,
            // Several threads in one search never run quite alike.
            search_threads: [1, 1],
            ..match_settings()
        };
        let play = || {
            let (result, corrected) =
                play_match(net.clone(), net.clone(), &settings, None).unwrap();
            (result.wdl, result.pentanomial, corrected.summary().to_string())
        };
        assert_eq!(play(), play());
    }

    /// The records of a short game by the zero network with random moves, as `settings` says.
    fn short_game(settings: Settings) -> (Vec<Record>, Option<GameResult>) {
        let mut player = Player::new(Arc::new(Network::zero()), 1);
        let settings = Settings { nodes: 200, hash_mb: 1, max_plies: 60, ..settings };
        let (records, result, _) = play_game(&mut player, &settings, None, &mut Rng::new(3));
        (records, result)
    }

    #[test]
    fn a_game_can_record_positions_from_inside_its_searches() {
        let settings = Settings { samples: 1.5, sample_nodes: 50, ..Settings::default() };
        let (records, _) = short_game(settings);
        let (samples, game): (Vec<&Record>, Vec<&Record>) =
            records.iter().partition(|r| r.flags() & FLAG_SAMPLE != 0);
        assert!(samples.len() > game.len() / 2, "{} of {}", samples.len(), game.len());
        assert!(game.iter().enumerate().all(|(i, r)| r.ply() == i as u32 && r.result().is_some()));
        for sample in samples {
            let board = sample.board().expect("a valid board");
            let best = sample.best().expect("a best move");
            assert!(sample.result().is_none() && sample.ply() > 0);
            assert!(!board.is_under_jiang(board.turn()) && board.piece(best.to()).is_none());
            assert!(board.legal_moves().contains(&best));
            // Whoever's knowledge is asked for, a sample is seen as its search saw it.
            assert_eq!(sample.pools(Knowledge::Mover), sample.pools(Knowledge::Opponent));
        }
    }

    #[test]
    fn records_hold_the_luck_of_the_reveals_after_them() {
        let net = Arc::new(Network::randomized(5));
        let mut player = Player::new(net.clone(), 1);
        let settings = Settings { nodes: 100, max_plies: 40, ..Settings::default() };
        let (records, _, game) = play_game(&mut player, &settings, None, &mut Rng::new(3));
        let lucks = reveal_luck(&game, &net);
        assert_eq!(lucks.len(), records.len());
        for (i, (record, played)) in records.iter().zip(game.moves()).enumerate() {
            assert!(played.code.reveal.is_some() || lucks[i] == 0.0);
            let ahead: f64 = lucks[i..].iter().sum();
            let ours = if record.turn() == Side::Red { ahead } else { -ahead };
            assert!((record.luck() - ours).abs() < 1e-4, "{} against {ours}", record.luck());
        }
        assert!(records[0].luck() != 0.0);
    }

    #[test]
    fn a_side_without_hope_resigns() {
        // The zero network gives every position an expected score of a half.
        let (records, result) = short_game(Settings { resign: 0.6, ..Settings::default() });
        let result = result.expect("the game has a result");
        assert_eq!((result.outcome(), result.reason()), (Outcome::BlackWin, Reason::Resignation));
        assert_eq!((records.len(), records[0].result()), (1, Some(0.0)));
    }

    #[test]
    fn games_start_only_from_positions_that_can_be_dealt() {
        let settings = Settings { samples: 2.0, sample_nodes: 50, ..Settings::default() };
        let (records, _) = short_game(settings);
        let position = |r: &Record| {
            let board = r.board().expect("a valid board");
            Position::new(board, r.pools(Knowledge::Arbiter), r.limit(), 1).expect("valid pools")
        };
        // Pieces lost unseen leave the pools of some samples larger than what is on the board.
        let (whole, short): (Vec<&Record>, Vec<&Record>) =
            records.iter().partition(|r| can_be_dealt(&position(r)));
        assert!(short.len() > 3 && short.iter().all(|r| r.flags() & FLAG_SAMPLE != 0));
        assert!(whole.iter().any(|r| r.flags() & FLAG_SAMPLE != 0));

        let path = std::env::temp_dir().join(format!("taida-dealt-{}", std::process::id()));
        let bytes: Vec<u8> = records.iter().flat_map(|r| r.0).collect();
        std::fs::write(&path, bytes).unwrap();
        let starts = Starts::open(path.to_str().expect("a plain path"), 30).unwrap();
        for seed in 0..100 {
            Starts::table(Some(&starts), &format!("start {seed}")).expect("a start");
        }
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn games_start_from_the_positions_of_earlier_ones() {
        let (records, _) = short_game(Settings::default());
        let least = records.iter().map(|r| r.board().expect("valid").dark().count()).min().unwrap();
        let path = std::env::temp_dir().join(format!("taida-starts-{}", std::process::id()));
        let bytes: Vec<u8> = records.iter().flat_map(|r| r.0).collect();
        std::fs::write(&path, bytes).unwrap();
        let name = path.to_str().expect("a plain path");
        let mut rng = Rng::new(1);
        let starts = Starts::open(name, least).unwrap();
        let (position, ply) = starts.draw(&mut rng).expect("the last positions qualify");
        assert_eq!(position.board().dark().count(), least);
        assert!(Starts::open(name, least - 1).unwrap().draw(&mut rng).is_err());

        let mut player = Player::new(Arc::new(Network::zero()), 1);
        let settings = Settings { nodes: 100, max_plies: ply + 5, ..Settings::default() };
        let (played, ..) =
            play_game(&mut player, &settings, Some((position.clone(), ply)), &mut rng);
        assert_eq!(played[0].ply(), ply);
        assert_eq!(played[0].board().as_ref(), Some(position.board()));
        assert_eq!(played[0].pools(Knowledge::Arbiter), position.pools());

        // Both games of a match's pair have the same start.
        let [one, other] = ["pair"; 2].map(|seed| Starts::table(Some(&starts), seed).unwrap());
        assert_eq!(one.arbiter.position(), other.arbiter.position());
        assert_eq!(one.arbiter.position().board().dark().count(), least);
        let settings = MatchSettings { starts: Some(starts), ..match_settings() };
        let net = Arc::new(Network::zero());
        let (result, _) = play_match(net.clone(), net, &settings, None).unwrap();
        assert_eq!(result.wdl.iter().sum::<u64>(), 2 * settings.pairs);
        std::fs::remove_file(&path).unwrap();
    }
}
