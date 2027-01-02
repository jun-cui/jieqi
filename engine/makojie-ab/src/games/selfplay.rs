//! Self-play games, which make training records.
//!
//! A game only shows the network good moves by both sides. The searches behind the moves ask it
//! about everything else: pieces left hanging, attacks that lead nowhere, reveals that turn out
//! badly. So self-play can also record positions from inside its searches (`--samples`), each with
//! the score of a small search of its own, and more of them without one, in a file of their own,
//! for a teacher to judge (`--asked`).

use std::fs::{File, OpenOptions};
use std::io::{self, Write};
use std::process;
use std::sync::Mutex;
use std::time::{Instant, UNIX_EPOCH};

use jieqi_core::{Game, GameResult, MOVE_LIMIT, Move, Outcome, Reason, Side};
use jieqi_engine_kit::cli::{option, parse};
use jieqi_engine_kit::rng::Rng;
use jieqi_engine_kit::search::Limits;
use jieqi_engine_kit::table::{Table, game_record};
use jieqi_engine_kit::threads::{available_threads, lock, run_jobs};
use serde_json::json;

use super::luck::reveal_luck;
use super::net_or_zero;
use super::starts::{Start, Starts};
use crate::data::{
    FLAG_CAPTURE, FLAG_DARK_MOVE, FLAG_EXPLORED, FLAG_JIANG, FLAG_PROVEN, FLAG_SAMPLE, Judgment,
    RECORD_SIZE, Record,
};
use crate::pos::Pos;
use crate::protocol::NAME;
use crate::score::{ev, is_proven};
use crate::search::{Found, Threads};

/// The most nodes the shallow search for a random good move may take, as a safeguard: a
/// position that would need more is played without one. In self-play it takes a few thousand.
const EXPLORE_NODES: u64 = 1_000_000;

/// Samples are drawn from one in this many of the positions a search asks the network about.
const SAMPLE_EVERY: u64 = 4;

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
    /// Positions recorded from inside the search of each move, on average.
    pub samples: f64,
    /// Nodes for the search of each of them.
    pub sample_nodes: u64,
    /// And so many more, on average, that get no search and no score.
    pub asked: f64,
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
            samples: 0.0,
            sample_nodes: 250,
            asked: 0.0,
        }
    }
}

impl Settings {
    /// As the options of the `selfplay` command have it.
    fn from_args(args: &[String]) -> Result<Settings, String> {
        let defaults = Settings::default();
        Ok(Settings {
            nodes: parse(args, "--nodes", defaults.nodes)?,
            explore_plies: parse(args, "--explore-plies", defaults.explore_plies)?,
            explore_prob: parse(args, "--explore-prob", defaults.explore_prob)?,
            explore_margin: parse(args, "--explore-margin", defaults.explore_margin)?,
            max_plies: parse(args, "--max-plies", defaults.max_plies)?,
            resign: parse(args, "--resign", defaults.resign)?,
            samples: parse(args, "--samples", defaults.samples)?,
            sample_nodes: parse(args, "--sample-nodes", defaults.sample_nodes)?,
            asked: parse(args, "--asked", defaults.asked)?,
        })
    }
}

/// A self-play game, and the training records it leaves behind.
pub struct Played {
    /// The arbiter's game, which has no result if it was cut off at the move cap.
    pub game: Game,
    /// The records of its positions, and after them those from inside its searches.
    pub records: Vec<Record>,
    /// More from inside its searches, which nothing judged.
    pub asked: Vec<Record>,
}

/// Plays a self-play game.
pub fn play_game(
    player: &mut Threads,
    settings: &Settings,
    (position, first): Start,
    rng: &mut Rng,
) -> Played {
    player.clear();
    let limits = Limits { nodes: Some(settings.nodes), ..Limits::default() };
    let mut table = Table::dealt(position, rng);
    let mut records = Vec::with_capacity(200);
    let (mut samples, mut asked) = (Vec::new(), Vec::new());
    let mut ply = first;
    while table.arbiter.result().is_none() && ply < settings.max_plies {
        let us = table.arbiter.turn();
        let view = table.view(us);
        let [samples_due, asked_due] = [settings.samples, settings.asked].map(|mean| {
            let (whole, part) = (mean as usize, mean.fract());
            whole + usize::from(part > 0.0 && rng.next_f64() < part)
        });
        if samples_due + asked_due > 0 {
            player.main().keep_asked(SAMPLE_EVERY);
        }
        let judged = judgment(player.search(view, &limits, &mut |_, _, _| {}));
        let judged = judged.expect("a legal move, as the game is not over");
        let (mut kept, nodes) = (player.main().take_asked(), settings.sample_nodes);
        samples.extend(draw_samples(player, &mut kept, samples_due, nodes, ply, rng));
        asked.extend(draw_samples(player, &mut kept, asked_due, 0, ply, rng));

        let position = table.arbiter.position();
        let (board, best) = (position.board(), judged.best);
        let mut chosen = best;
        if (ply - first) / 2 < settings.explore_plies
            && rng.next_f64() < settings.explore_prob
            && let Some(mv) = explore(player, view, settings.explore_margin, rng)
        {
            chosen = mv;
        }
        let flags = [
            (FLAG_JIANG, board.is_under_jiang(us)),
            (FLAG_CAPTURE, board.piece(best.to()).is_some()),
            (FLAG_PROVEN, is_proven(judged.score)),
            (FLAG_DARK_MOVE, board.is_dark(best.from())),
            (FLAG_EXPLORED, chosen != best),
        ];
        let flags = flags.into_iter().filter(|&(_, holds)| holds).map(|(flag, _)| flag).sum();
        records.push(Record::new(board, table.pools(), position.limit_count(), ply, judged, flags));
        ply += 1;
        if ev(judged.score) < settings.resign {
            let lost = GameResult::new(Outcome::win(us.opponent()), Reason::Resignation);
            table.arbiter.end(lost.expect("a resignation wins")).expect("a game in progress");
        } else {
            table.play(chosen);
        }
    }
    let adjudicated = table.arbiter.result().is_none();
    let outcome = table.outcome();
    // Backwards, as the luck of each position's future adds up.
    let lucks = reveal_luck(&table.arbiter, player.net());
    let mut luck = 0.0;
    for (i, record) in records.iter_mut().enumerate().rev() {
        // A game resigned ends with a record without a move.
        luck += lucks.get(i).unwrap_or(&0.0);
        let turn = record.turn();
        let ours = if turn == Side::Red { luck } else { -luck };
        record.set_result(outcome.score(turn), ours, ply, adjudicated);
    }
    records.append(&mut samples);
    Played { game: table.arbiter, records, asked }
}

/// What a search said of its position, `None` if there was no legal move.
fn judgment(found: Found) -> Option<Judgment> {
    let iteration = found.iteration?;
    let best = &iteration.moves[0];
    Some(Judgment { best: best.mv, score: best.score, depth: iteration.depth })
}

/// A random move among those whose shallow value is within `margin` of the best, for the position
/// of `view`; `None` if working out the values would take too long.
fn explore(player: &mut Threads, view: &Game, margin: f64, rng: &mut Rng) -> Option<Move> {
    let main = player.main();
    main.set_root(view);
    let values = main.shallow_values(EXPLORE_NODES)?;
    let best = values.iter().map(|&(_, score)| ev(score)).fold(f64::MIN, f64::max);
    let good = values.iter().filter(|&&(_, score)| ev(score) >= best - margin);
    let good: Vec<Move> = good.map(|&(mv, _)| mv).collect();
    good.get(rng.below(good.len())).copied()
}

/// The records of up to `count` of the positions that the search after `ply` moves of the game kept,
/// each with the score of a search of `nodes` nodes, if any. They are drawn from `kept`, and out of
/// it.
fn draw_samples(
    player: &mut Threads,
    kept: &mut Vec<(Pos, u32)>,
    count: usize,
    nodes: u64,
    ply: u32,
    rng: &mut Rng,
) -> Vec<Record> {
    let mut records = Vec::with_capacity(count);
    while records.len() < count && !kept.is_empty() {
        let (pos, distance) = kept.swap_remove(rng.below(kept.len()));
        records.extend(sample(player, &pos, ply + distance, nodes));
    }
    records
}

/// The record of a position from inside a search, with the score of a search of its own if that is
/// to have any nodes; `None` for one that training would leave out: over, under jiang, decided, or
/// with a capture as its best move.
fn sample(player: &mut Threads, pos: &Pos, ply: u32, nodes: u64) -> Option<Record> {
    let board = pos.board();
    let over = pos.limit() >= MOVE_LIMIT || pos.piece_count() == 2;
    if over || board.is_under_jiang(pos.turn()) || pos.wins_by_capture() {
        return None;
    }
    let judged = if nodes > 0 {
        let limits = Limits { nodes: Some(nodes), ..Limits::default() };
        let judged = judgment(player.search_position(pos, &limits))?;
        if is_proven(judged.score) || board.piece(judged.best.to()).is_some() {
            return None;
        }
        judged
    } else {
        // Any move will do where a record has its best.
        Judgment { best: *board.legal_moves().first()?, score: 0, depth: 0 }
    };
    let dark = if board.is_dark(judged.best.from()) { FLAG_DARK_MOVE } else { 0 };
    let [red, black] = pos.pools();
    let pools = [red, red, black, black];
    Some(Record::new(board, pools, pos.limit(), ply, judged, FLAG_SAMPLE | dark))
}

/// Where the games go, and what has been played so far.
struct Output {
    /// The training records, a whole game at a time.
    records: File,
    /// Those of positions that nothing judged.
    asked: Option<File>,
    /// The arbiter's records of some of the games, to look at them.
    games: Option<File>,
    played: u64,
    positions: u64,
    /// Red wins, draws, Black wins, and games cut off at the move cap.
    tally: [u64; 4],
    start: Instant,
}

impl Output {
    /// Takes in a finished game and, if it is one to look at, the arbiter's record of it.
    fn add(&mut self, played: &Played, line: Option<String>) -> io::Result<()> {
        // Whole games at a time: a run stopped at any moment loses at most the games still being
        // played.
        self.records.write_all(&Record::bytes(&played.records))?;
        if let Some(file) = &mut self.asked {
            file.write_all(&Record::bytes(&played.asked))?;
        }
        if let (Some(games), Some(line)) = (&mut self.games, line) {
            games.write_all(line.as_bytes())?;
        }
        self.positions += played.records.len() as u64;
        self.tally[match played.game.result().map(|result| result.outcome()) {
            Some(Outcome::RedWin) => 0,
            Some(Outcome::Draw) => 1,
            Some(Outcome::BlackWin) => 2,
            None => 3,
        }] += 1;
        self.played += 1;
        if self.played.is_multiple_of(100) {
            eprintln!(
                "selfplay: {} games, {} positions, {:.1} games/s",
                self.played,
                self.positions,
                self.played as f64 / self.start.elapsed().as_secs_f64()
            );
        }
        Ok(())
    }
}

/// Opens a file to write more to its end, creating it if it is not there.
fn append_to(path: &str) -> io::Result<File> {
    OpenOptions::new().create(true).append(true).open(path)
}

/// The same for a file of records. A run that was killed while writing can have left part of one at
/// its end: that is cut off, or every record after it would be read out of step.
fn append_records_to(path: &str) -> io::Result<File> {
    let file = OpenOptions::new().create(true).write(true).truncate(false).open(path)?;
    let length = file.metadata()?.len();
    file.set_len(length - length % RECORD_SIZE as u64)?;
    append_to(path)
}

/// A seed for a command that is given none.
fn random_seed() -> u64 {
    let clock = UNIX_EPOCH.elapsed().map_or(0, |time| time.as_nanos() as u64);
    clock ^ u64::from(process::id())
}

/// The `selfplay` command: plays games on several threads and appends their records to a file.
pub fn command(args: &[String]) -> Result<(), String> {
    let out = option(args, "--out").ok_or("selfplay needs --out FILE")?;
    let net = net_or_zero(args, "--net")?;
    let settings = Settings::from_args(args)?;
    let asked = option(args, "--asked-out");
    if asked.is_none() && settings.asked > 0.0 {
        return Err("--asked needs --asked-out FILE".to_string());
    }
    let games: u64 = parse(args, "--games", 1000)?;
    let threads = parse(args, "--threads", available_threads())?;
    let hash_mb = parse(args, "--hash", 16)?;
    let seed: u64 = parse(args, "--seed", random_seed())?;
    let starts = Starts::from_args(args)?;
    // Of every how many games to keep the arbiter's record; 0 for none.
    let every: u64 = parse(args, "--records-every", 0)?;
    let records = option(args, "--records");
    let games_file = records.map(|path| append_to(path).map_err(|e| format!("{path}: {e}")));

    let name = format!("{NAME} {}", net.id());
    let output = Mutex::new(Output {
        records: append_records_to(out).map_err(|e| format!("{out}: {e}"))?,
        asked: asked
            .map(|path| append_records_to(path).map_err(|e| format!("{path}: {e}")))
            .transpose()?,
        games: games_file.transpose()?,
        played: 0,
        positions: 0,
        tally: [0; 4],
        start: Instant::now(),
    });
    let player = |_| Threads::new(net.clone(), 1, hash_mb);
    run_jobs(games, threads, player, |player, index| {
        // The same games from the same seed, on however many threads.
        let mut rng = Rng::new(seed ^ index.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let start = starts.draw(&mut rng)?;
        let played = play_game(player, &settings, start, &mut rng);
        let line = (every > 0 && index.is_multiple_of(every))
            .then(|| game_record(&played.game, &name, &name, "Makojie AB self-play", NAME));
        lock(&output).add(&played, line).map_err(|e| format!("cannot write: {e}"))
    })?;

    let output = lock(&output);
    let [red_wins, draws, black_wins, adjudicated] = output.tally;
    let summary = json!({
        "games": output.played,
        "positions": output.positions,
        "red_wins": red_wins,
        "draws": draws,
        "black_wins": black_wins,
        "adjudicated": adjudicated,
        "seconds": output.start.elapsed().as_secs_f64(),
        "net": net.id(),
    });
    println!("{summary}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use jieqi_core::Position;

    use super::*;
    use crate::data::Knowledge;
    use crate::games::testing::short_game;
    use crate::nnue::Network;

    #[test]
    fn a_game_can_record_positions_from_inside_its_searches() {
        let settings = Settings { samples: 1.5, sample_nodes: 50, ..Settings::default() };
        let Played { records, asked, .. } = short_game(settings);
        assert!(asked.is_empty());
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
    fn a_game_can_record_positions_that_nothing_judged() {
        let settings = Settings { asked: 2.5, ..Settings::default() };
        let Played { records, asked, .. } = short_game(settings);
        assert!(records.iter().all(|r| r.flags() & FLAG_SAMPLE == 0));
        assert!(asked.len() > records.len(), "{} and {}", asked.len(), records.len());
        for record in asked {
            let board = record.board().expect("a valid board");
            assert!(record.flags() & FLAG_SAMPLE != 0 && !board.is_under_jiang(board.turn()));
            assert_eq!((record.depth(), record.score(), record.result()), (0, 0, None));
        }
    }

    #[test]
    fn records_hold_the_luck_of_the_reveals_after_them() {
        let net = Arc::new(Network::randomized(5));
        let mut player = Threads::new(net.clone(), 1, 1);
        let settings = Settings { nodes: 100, max_plies: 40, ..Settings::default() };
        let start = (Position::start(), 0);
        let Played { game, records, .. } =
            play_game(&mut player, &settings, start, &mut Rng::new(3));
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
        let Played { game, records, .. } =
            short_game(Settings { resign: 0.6, ..Settings::default() });
        let result = game.result().expect("the game has a result");
        assert_eq!((result.outcome(), result.reason()), (Outcome::BlackWin, Reason::Resignation));
        assert_eq!((records.len(), records[0].result()), (1, Some(0.0)));
    }
}
