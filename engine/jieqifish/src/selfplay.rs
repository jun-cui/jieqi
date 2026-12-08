//! Self-play games that make training records, and matches between two networks.
//!
//! Every game starts from a fresh random layout on a [`Table`], which holds it as the arbiter and
//! gives each side only its own view, exactly as the engine protocol would.

use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use jieqi_core::{Game, GameResult, Move, Outcome, Side};
use jieqi_engine_kit::cli::{option, parse};
use jieqi_engine_kit::lock;
use jieqi_engine_kit::rng::Rng;
use jieqi_engine_kit::search::Limits;
use jieqi_engine_kit::table::{MatchResult, Table, game_record};
use serde_json::json;

use crate::data::{
    FLAG_CAPTURE, FLAG_DARK_MOVE, FLAG_EXPLORED, FLAG_JIANG, FLAG_PROVEN, RECORD_SIZE, Record,
};
use crate::nnue::Network;
use crate::protocol::NAME;
use crate::score::{Score, ev, is_proven};
use crate::search::{Searcher, Shared, available_threads};

/// The most nodes the shallow search for a random good move may take, as a safeguard: a
/// position that would need more is played without one. In self-play it takes a few thousand.
const EXPLORE_NODES: u64 = 1_000_000;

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
    /// Table size per thread.
    pub hash_mb: usize,
}

impl Default for Settings {
    fn default() -> Settings {
        Settings {
            nodes: 6000,
            explore_plies: 12,
            explore_prob: 0.5,
            explore_margin: 0.06,
            max_plies: 600,
            hash_mb: 16,
        }
    }
}

/// One side of a game: a search thread with its own table.
pub struct Player {
    searcher: Searcher,
    shared: Arc<Shared>,
}

impl Player {
    /// A player with this network.
    pub fn new(net: Arc<Network>, hash_mb: usize) -> Player {
        let shared = Arc::new(Shared::new(1, hash_mb));
        Player { searcher: Searcher::new(net, shared.clone()), shared }
    }

    /// Forgets the last game.
    pub fn new_game(&mut self) {
        self.shared.tt.clear();
        self.searcher.clear();
    }

    /// Searches the position of `view`, the game as this side knows it.
    pub fn search(&mut self, view: &Game, nodes: u64) -> Option<(Move, Score, i32)> {
        self.shared.tt.new_search();
        self.shared.stop.store(false, Ordering::Relaxed);
        self.shared.nodes.store(0, Ordering::Relaxed);
        self.searcher.set_root(view.position(), None, view.stretch());
        let limits = Limits { nodes: Some(nodes), ..Limits::default() };
        let it = self.searcher.think(limits, true, &mut |_, _, _| {})?;
        let best = &it.moves[0];
        Some((best.mv, best.score, it.depth))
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

/// Plays one self-play game and returns its training records, its result (`None` if it reached
/// the move cap and was adjudicated a draw) and the arbiter's game.
pub fn play_game(
    player: &mut Player,
    settings: &Settings,
    rng: &mut Rng,
) -> (Vec<Record>, Option<GameResult>, Game) {
    player.new_game();
    let mut table = Table::new(rng, None);
    let mut records = Vec::with_capacity(200);
    let mut ply = 0;
    while table.arbiter.result().is_none() && ply < settings.max_plies {
        let us = table.arbiter.turn();
        let view = table.view(us);
        let Some((best, score, depth)) = player.search(view, settings.nodes) else { break };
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
        if ply / 2 < settings.explore_plies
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
        table.play(chosen);
        ply += 1;
    }
    let result = table.arbiter.result();
    let adjudicated = result.is_none();
    let outcome = table.outcome();
    for record in &mut records {
        record.set_result(outcome.score(record.turn()), ply, adjudicated);
    }
    (records, result, table.arbiter)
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

/// Self-play games shared out between threads, and what they have played so far.
struct SelfPlay {
    net: Arc<Network>,
    name: String,
    settings: Settings,
    games: u64,
    seed: u64,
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
    fn worker(&self, thread: usize) {
        let mut player = Player::new(self.net.clone(), self.settings.hash_mb);
        loop {
            let index = self.next.fetch_add(1, Ordering::Relaxed);
            if index >= self.games {
                break;
            }
            let mut rng =
                Rng::new(self.seed ^ index.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ thread as u64);
            let (records, result, game) = play_game(&mut player, &self.settings, &mut rng);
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
                let line = game_record(&game, &self.name, &self.name, "Jieqifish self-play", NAME);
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
    let clock = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH);
    let fallback = clock.map_or(0, |d| d.as_nanos() as u64) ^ u64::from(std::process::id());
    let defaults = Settings::default();
    let settings = Settings {
        nodes: parse(args, "--nodes", defaults.nodes)?,
        explore_plies: parse(args, "--explore-plies", defaults.explore_plies)?,
        explore_prob: parse(args, "--explore-prob", defaults.explore_prob)?,
        explore_margin: parse(args, "--explore-margin", defaults.explore_margin)?,
        max_plies: parse(args, "--max-plies", defaults.max_plies)?,
        hash_mb: parse(args, "--hash", defaults.hash_mb)?,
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
        name: format!("Jieqifish {}", net.id()),
        net,
        settings,
        games: parse(args, "--games", 1000)?,
        seed: parse(args, "--seed", fallback)?,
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
        for thread in 0..threads.max(1) {
            let job = &job;
            scope.spawn(move || job.worker(thread));
        }
    });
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

/// How a match between two networks is played.
#[derive(Clone, Debug)]
pub struct MatchSettings {
    /// Layouts, each played twice with the colors reversed.
    pub pairs: u64,
    /// Games played at once.
    pub threads: usize,
    /// Nodes per move of the first network and of the second.
    pub nodes: [u64; 2],
    /// Layouts come from this seed and the pair's number.
    pub seed: String,
    /// Games longer than this are draws.
    pub max_plies: u32,
}

/// Plays a match between two networks; writes the arbiter's record of each game to `records`.
pub fn play_match(
    a: Arc<Network>,
    b: Arc<Network>,
    settings: &MatchSettings,
    records: Option<&Mutex<File>>,
) -> MatchResult {
    let next = AtomicU64::new(0);
    let result = Mutex::new(MatchResult::default());
    let names = [format!("net {}", a.id()), format!("net {}", b.id())];
    std::thread::scope(|scope| {
        for _ in 0..settings.threads.max(1) {
            let (a, b, next, result, names) = (a.clone(), b.clone(), &next, &result, &names);
            scope.spawn(move || {
                let mut players = [Player::new(a, 16), Player::new(b, 16)];
                loop {
                    let pair = next.fetch_add(1, Ordering::Relaxed);
                    if pair >= settings.pairs {
                        break;
                    }
                    let layout_seed = format!("{}-{pair}", settings.seed);
                    let outcomes = Side::ALL.map(|a_side| {
                        for p in players.iter_mut() {
                            p.new_game();
                        }
                        let mut rng = Rng::new(pair);
                        let mut table = Table::new(&mut rng, Some(&layout_seed));
                        let mut ply = 0;
                        while table.arbiter.result().is_none() && ply < settings.max_plies {
                            let us = table.arbiter.turn();
                            let who = if us == a_side { 0 } else { 1 };
                            let Some((mv, _, _)) =
                                players[who].search(table.view(us), settings.nodes[who])
                            else {
                                break;
                            };
                            table.play(mv);
                            ply += 1;
                        }
                        if let Some(file) = records {
                            let (red, black) = if a_side == Side::Red { (0, 1) } else { (1, 0) };
                            let line = game_record(
                                &table.arbiter,
                                &names[red],
                                &names[black],
                                "Jieqifish match",
                                NAME,
                            );
                            let _ = lock(file).write_all(line.as_bytes());
                        }
                        table.outcome()
                    });
                    lock(result).add_pair(outcomes);
                }
            });
        }
    });
    result.into_inner().unwrap_or_else(|e| e.into_inner())
}

/// The `match` command.
pub fn match_command(args: &[String]) -> Result<(), String> {
    let a = net_or_zero(args, "--net-a")?;
    let b = net_or_zero(args, "--net-b")?;
    let games: u64 = parse(args, "--games", 200)?;
    let nodes: u64 = parse(args, "--nodes", 6000)?;
    let settings = MatchSettings {
        pairs: games.div_ceil(2),
        threads: parse(args, "--threads", available_threads())?,
        nodes: [parse(args, "--nodes-a", nodes)?, parse(args, "--nodes-b", nodes)?],
        seed: option(args, "--seed").unwrap_or("match").to_string(),
        max_plies: parse(args, "--max-plies", 600)?,
    };
    let records = match option(args, "--records") {
        Some(path) => Some(Mutex::new(File::create(path).map_err(|e| format!("{path}: {e}"))?)),
        None => None,
    };
    let start = Instant::now();
    let result = play_match(a.clone(), b.clone(), &settings, records.as_ref());
    println!("{}", result.summary(&a.id(), &b.id(), start.elapsed().as_secs_f64()));
    Ok(())
}
