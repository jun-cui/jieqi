//! Matches between two contenders: networks, or limits, parameters and threads of the search.
//!
//! The games come in pairs from the same start, each contender once as Red. The points are also
//! counted less the luck of the reveals ([`super::luck`]), which takes far fewer games to tell two
//! contenders apart.

use std::fs::File;
use std::io::Write;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use jieqi_core::{Game, Outcome, Side};
use jieqi_engine_kit::cli::{option, parse, parse_optional};
use jieqi_engine_kit::search::{Clock, Limits};
use jieqi_engine_kit::table::{MatchResult, Table, game_record};
use jieqi_engine_kit::threads::{available_threads, lock, run_jobs};

use super::luck::{LuckCorrected, reveal_luck};
use super::net_or_zero;
use super::starts::Starts;
use crate::nnue::Network;
use crate::protocol::NAME;
use crate::search::{Params, Threads};

/// How long a contender may search a move.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Budget {
    /// This many nodes.
    Nodes(u64),
    /// This many milliseconds.
    Time(u64),
    /// A clock, on which a side whose time runs out loses.
    Clock {
        /// The milliseconds at the start.
        base: u64,
        /// Those added after every move.
        increment: u64,
        /// It counts nodes, not milliseconds: what a match shows then does not depend on how
        /// busy the machine is.
        in_nodes: bool,
    },
}

impl Budget {
    /// Reads `5000` (nodes), `200ms` (a fixed time), `10000+100` (a clock, in milliseconds) or
    /// `1000000+10000n` (a clock counted in nodes).
    pub fn parse(text: &str) -> Result<Budget, String> {
        let number =
            |digits: &str| digits.parse().map_err(|_| format!("cannot read the limit \"{text}\""));
        if let Some(ms) = text.strip_suffix("ms") {
            return Ok(Budget::Time(number(ms)?));
        }
        let Some((base, increment)) = text.split_once('+') else {
            return Ok(Budget::Nodes(number(text)?));
        };
        let nodes = increment.strip_suffix('n');
        Ok(Budget::Clock {
            base: number(base)?,
            increment: number(nodes.unwrap_or(increment))?,
            in_nodes: nodes.is_some(),
        })
    }

    /// The limit that `--limit` or `--nodes` sets, each with `side` (`-a`, or nothing for both
    /// sides) after it.
    pub(super) fn from_args(args: &[String], side: &str) -> Result<Option<Budget>, String> {
        match option(args, &format!("--limit{side}")) {
            Some(text) => Budget::parse(text).map(Some),
            None => Ok(parse_optional(args, &format!("--nodes{side}"))?.map(Budget::Nodes)),
        }
    }

    /// What it makes of a move by `side` with this much left on its clock, if it has one.
    fn limits(self, left: u64, side: Side) -> Limits {
        match self {
            Budget::Nodes(nodes) => Limits { nodes: Some(nodes), ..Limits::default() },
            Budget::Time(ms) => Limits::default().with_move_time(ms, 0),
            Budget::Clock { increment, .. } => {
                let clock = Clock { left_ms: [left; 2], inc_ms: [increment; 2], moves_to_go: None };
                Limits::default().with_clock(clock, side, 5)
            }
        }
    }
}

/// One side of a match.
#[derive(Clone, Debug)]
pub struct Contender {
    /// Its network.
    pub net: Arc<Network>,
    /// Its search's parameters.
    pub params: Params,
    /// How long it may search a move.
    pub budget: Budget,
    /// Its search threads.
    pub threads: usize,
    /// The size of its table in mebibytes.
    pub hash_mb: usize,
}

impl Contender {
    fn player(&self) -> Threads {
        let mut player = Threads::new(self.net.clone(), self.threads, self.hash_mb);
        player.set_params(self.params);
        player.set_node_time(matches!(self.budget, Budget::Clock { in_nodes: true, .. }));
        player
    }
}

/// What the games of a match have in common.
#[derive(Debug)]
pub struct Match {
    /// Who plays.
    pub contenders: [Contender; 2],
    /// Where the games start.
    pub starts: Starts,
    /// This and a pair's number say which start and layout it has.
    pub seed: String,
    /// Games longer than this are draws.
    pub max_plies: u32,
}

/// Two games from the same start, the first contender as Red in one and as Black in the other.
pub struct Pair {
    /// The arbiter's games.
    pub games: [Game; 2],
    /// How they ended.
    pub outcomes: [Outcome; 2],
    /// The first contender's points in both, less the luck of the reveals on its side as its
    /// network sees it.
    pub points: f64,
}

impl Match {
    /// The players of the two contenders, for games one after another.
    pub fn players(&self) -> [Threads; 2] {
        self.contenders.each_ref().map(Contender::player)
    }

    /// Plays the pair with this number.
    pub fn play_pair(&self, players: &mut [Threads; 2], number: u64) -> Result<Pair, String> {
        let seed = format!("{}-{number}", self.seed);
        let mut points = 0.0;
        let mut play = |side| {
            let mut table = self.starts.table(&seed)?;
            let outcome = self.play_out(players, side, &mut table);
            let luck: f64 = reveal_luck(&table.arbiter, players[0].net()).iter().sum();
            points += outcome.score(side) - if side == Side::Red { luck } else { -luck };
            Ok::<_, String>((table.arbiter, outcome))
        };
        let (red, black) = (play(Side::Red)?, play(Side::Black)?);
        Ok(Pair { games: [red.0, black.0], outcomes: [red.1, black.1], points })
    }

    /// Plays the game at `table` out, the first player as `first_side`.
    fn play_out(&self, players: &mut [Threads; 2], first_side: Side, table: &mut Table) -> Outcome {
        players.iter_mut().for_each(Threads::clear);
        let budgets = self.contenders.each_ref().map(|contender| contender.budget);
        let mut left = budgets.map(|budget| match budget {
            Budget::Clock { base, .. } => base,
            _ => 0,
        });
        for _ in 0..self.max_plies {
            if table.arbiter.result().is_some() {
                break;
            }
            let us = table.arbiter.turn();
            let who = usize::from(us != first_side);
            let limits = budgets[who].limits(left[who], us);
            let began = Instant::now();
            let found = players[who].search(table.view(us), &limits, &mut |_, _, _| {});
            if let Budget::Clock { increment, in_nodes, .. } = budgets[who] {
                let took = if in_nodes { found.nodes } else { began.elapsed().as_millis() as u64 };
                let Some(rest) = left[who].checked_sub(took) else {
                    return Outcome::win(us.opponent());
                };
                left[who] = rest + increment;
            }
            let iteration = found.iteration.expect("a legal move, as the game is not over");
            table.play(iteration.moves[0].mv);
        }
        table.outcome()
    }

    /// Plays so many pairs, as many at once as there are `threads`, and writes the arbiter's
    /// record of each game to `records`. Returns the result and the first contender's score less
    /// the luck in it.
    fn play(
        &self,
        pairs: u64,
        threads: usize,
        records: Option<&Mutex<File>>,
    ) -> Result<(MatchResult, LuckCorrected), String> {
        let [a, b] = self.contenders.each_ref().map(|side| format!("net {}", side.net.id()));
        let played = run_jobs(
            pairs,
            threads,
            |_| self.players(),
            |players, number| {
                let pair = self.play_pair(players, number)?;
                if let Some(file) = records {
                    let lines = [(&a, &b), (&b, &a)].into_iter().zip(&pair.games).map(
                        |((red, black), game)| {
                            game_record(game, red, black, "Makojie AB match", NAME)
                        },
                    );
                    let written = lock(file).write_all(lines.collect::<String>().as_bytes());
                    written.map_err(|e| format!("cannot write the records: {e}"))?;
                }
                Ok::<_, String>((pair.outcomes, pair.points))
            },
        )?;
        let (mut result, mut corrected) = (MatchResult::default(), LuckCorrected::default());
        for (outcomes, points) in played {
            result.add_pair(outcomes);
            corrected.add_pair(points);
        }
        Ok((result, corrected))
    }
}

/// The `match` command: plays a match and prints its result as JSON.
pub fn command(args: &[String]) -> Result<(), String> {
    let both = Budget::from_args(args, "")?.unwrap_or(Budget::Nodes(6000));
    let threads = parse(args, "--search-threads", 1)?;
    let hash_mb = parse(args, "--hash", 16)?;
    let contender = |side: &str| -> Result<Contender, String> {
        Ok(Contender {
            net: net_or_zero(args, &format!("--net{side}"))?,
            params: Params::parse(option(args, &format!("--params{side}")).unwrap_or(""))?,
            budget: Budget::from_args(args, side)?.unwrap_or(both),
            threads: parse(args, &format!("--search-threads{side}"), threads)?,
            hash_mb,
        })
    };
    let this = Match {
        contenders: [contender("-a")?, contender("-b")?],
        starts: Starts::from_args(args)?,
        seed: option(args, "--seed").unwrap_or("match").to_string(),
        max_plies: parse(args, "--max-plies", 600)?,
    };
    let games: u64 = parse(args, "--games", 200)?;
    let at_once = parse(args, "--threads", available_threads())?;
    let records = option(args, "--records")
        .map(|path| File::create(path).map(Mutex::new).map_err(|e| format!("{path}: {e}")))
        .transpose()?;

    let start = Instant::now();
    let (result, corrected) = this.play(games.div_ceil(2), at_once, records.as_ref())?;
    let [a, b] = this.contenders.each_ref().map(|side| side.net.id());
    let mut summary = result.summary(&a, &b, start.elapsed().as_secs_f64());
    summary["luck_corrected"] = corrected.summary();
    println!("{summary}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::games::selfplay::Settings;
    use crate::games::testing::{RecordFile, short_game};

    #[test]
    fn budgets_are_read() {
        let clock = |in_nodes| Budget::Clock { base: 10_000, increment: 100, in_nodes };
        assert_eq!(Budget::parse("5000"), Ok(Budget::Nodes(5000)));
        assert_eq!(Budget::parse("200ms"), Ok(Budget::Time(200)));
        assert_eq!(Budget::parse("10000+100"), Ok(clock(false)));
        assert_eq!(Budget::parse("10000+100n"), Ok(clock(true)));
        for bad in ["fast", "10000n", "10s+1", "10+", ""] {
            assert!(Budget::parse(bad).is_err(), "{bad}");
        }
        let limits = Budget::Time(200).limits(0, Side::Red);
        assert!(limits.fixed_time && limits.hard_ms == Some(200));
        let limits = clock(false).limits(7000, Side::Black);
        assert!(!limits.fixed_time && limits.hard_ms.is_some_and(|h| h < 7000));
    }

    /// A match of short games between two searches of different parameters and limits.
    fn short_match() -> Match {
        let net = Arc::new(Network::zero());
        let first = Contender {
            net,
            params: Params::default(),
            budget: Budget::Nodes(300),
            threads: 1,
            hash_mb: 1,
        };
        let second = Contender {
            params: Params::parse("partial=0,qs_dark=0").unwrap(),
            budget: Budget::Time(5),
            threads: 2,
            ..first.clone()
        };
        Match {
            contenders: [first, second],
            starts: Starts::default(),
            seed: "test".into(),
            max_plies: 40,
        }
    }

    #[test]
    fn a_match_plays_out_with_different_parameters_and_limits() {
        let (result, corrected) = short_match().play(2, 2, None).unwrap();
        assert_eq!(result.wdl.iter().sum::<u64>(), 4);
        assert_eq!(result.pentanomial.iter().sum::<u64>(), 2);
        assert!(corrected.summary()["elo"].is_number());
        // The zero network judges every position even, so there is no luck to take out until a
        // reveal could mate. In the first two moves none can.
        let (result, corrected) = Match { max_plies: 2, ..short_match() }.play(2, 2, None).unwrap();
        let score = corrected.summary()["score"].as_f64().unwrap();
        assert!((score - result.score()).abs() < 1e-9, "{score} against {}", result.score());
    }

    #[test]
    fn games_on_a_clock_counted_in_nodes_come_out_the_same_again() {
        let mut this = Match { max_plies: 600, ..short_match() };
        for (contender, (base, increment)) in
            this.contenders.iter_mut().zip([(30_000, 300), (20_000, 200)])
        {
            contender.budget = Budget::Clock { base, increment, in_nodes: true };
            // Several threads in one search never run quite alike.
            contender.threads = 1;
        }
        // Nor does it matter how many games are played at once.
        let play = |threads| {
            let (result, corrected) = this.play(2, threads, None).unwrap();
            (result.wdl, result.pentanomial, corrected.summary().to_string())
        };
        assert_eq!(play(1), play(2));
    }

    #[test]
    fn a_match_can_start_from_recorded_positions() {
        let records = short_game(Settings::default()).records;
        let file = RecordFile::new("match", &records);
        let starts = Starts::open(file.path(), 30).unwrap();
        let this = Match { starts, ..short_match() };
        let (result, _) = this.play(2, 2, None).unwrap();
        assert_eq!(result.wdl.iter().sum::<u64>(), 4);
    }
}
