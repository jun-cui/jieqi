//! How long a search with a clock goes on.
//!
//! The clock gives every move a share of the time left (`Limits::with_clock`). What a move takes
//! of its share depends on what the search finds: less once the best move has settled, where all
//! but a few nodes go into it, or where the game is decided and nothing found would matter much;
//! more while the best move still changes. The longer searches are, the more often they have
//! settled, so after the opening a long one takes more of its share: otherwise the clock of a slow
//! game would never be used.

use jieqi_core::Move;

use super::params::Params;

/// After this many iterations with the same best move, more of them say nothing new.
const SETTLED: i32 = 6;

/// The parameters were chosen in games with searches of about this many nodes.
const USUAL_NODES: f64 = 35_000.0;

/// After this many doublings of them, longer searches settle no more often.
const MOST_DOUBLINGS: f64 = 5.0;

/// What the iterations so far say about the time a move deserves.
#[derive(Clone, Debug, Default)]
pub struct Pace {
    /// There is nothing to choose from.
    only_move: bool,
    /// The game is in its opening, where more search is worth little.
    opening: bool,
    best: Option<Move>,
    /// For how many iterations in a row the best move has been the same.
    settled: i32,
    /// How often the best move has changed, each change counting half as much after every
    /// iteration.
    changes: f64,
    /// The part of the search's nodes that went into the best move.
    effort: f64,
    /// The best move's expected score.
    ev: f64,
}

impl Pace {
    /// For a search among so many moves, in the opening or after it.
    pub fn new(moves: usize, opening: bool) -> Pace {
        Pace { only_move: moves == 1, opening, ..Pace::default() }
    }

    /// Takes in a completed iteration: its best move, that move's expected score, and the part of
    /// all nodes searched so far that went into it.
    pub fn iteration(&mut self, best: Move, ev: f64, effort: f64) {
        self.changes /= 2.0;
        if self.best == Some(best) {
            self.settled += 1;
        } else {
            self.changes += f64::from(self.best.is_some());
            self.settled = 0;
            self.best = Some(best);
        }
        self.effort = effort;
        self.ev = ev;
    }

    /// How much of its share the move should take, as things stand after so many nodes: 1 for all
    /// of it.
    pub fn factor(&self, nodes: u64, p: &Params) -> f64 {
        let settled = f64::from(self.settled.min(SETTLED)) / f64::from(SETTLED);
        let doublings = (nodes as f64 / USUAL_NODES).log2().clamp(0.0, MOST_DOUBLINGS);
        let factor: f64 = [
            (p.clock_change, self.changes),
            (p.clock_settle, 0.5 - settled),
            (p.clock_effort, 0.5 - self.effort),
            // 1 in an even game, 0 in one that is won or lost.
            (p.clock_decided, 4.0 * self.ev * (1.0 - self.ev) - 1.0),
            (p.clock_long, if self.opening { 0.0 } else { doublings }),
        ]
        .into_iter()
        .map(|(percent, x)| (1.0 + f64::from(percent) / 100.0 * x).max(0.1))
        .product();
        // The only move is searched a little all the same, to have a value and a line to show.
        (if self.only_move { factor / 10.0 } else { factor }).clamp(0.05, 5.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_move_takes_more_time_while_the_search_is_undecided() {
        let p = Params::default();
        let [a, b] = ["h2h9", "a3a4"].map(|m| Move::parse(m).unwrap());
        let mut pace = Pace::new(40, false);
        for _ in 0..7 {
            pace.iteration(a, 0.5, 0.5);
        }
        let settled = pace.factor(1000, &p);
        let mut changed = pace.clone();
        changed.iteration(b, 0.5, 0.5);
        assert!(changed.factor(1000, &p) > 1.5 * settled, "another move is best now");
        let mut again = changed.clone();
        for _ in 0..7 {
            again.iteration(b, 0.5, 0.5);
        }
        assert!((again.factor(1000, &p) - settled).abs() < 0.02, "and has settled in its turn");

        let after = |ev, effort| {
            let mut pace = pace.clone();
            pace.iteration(a, ev, effort);
            pace.factor(1000, &p)
        };
        assert!(after(0.5, 0.9) < after(0.5, 0.2), "the other moves were quickly refuted");
        assert!(after(0.98, 0.5) < after(0.5, 0.5), "the game is won");
        assert!((after(0.98, 0.5) - after(0.02, 0.5)).abs() < 1e-9, "or lost");
    }

    #[test]
    fn the_only_move_takes_little_time() {
        let p = Params::default();
        let [mut only, mut one] = [Pace::new(1, false), Pace::new(2, false)];
        for pace in [&mut only, &mut one] {
            pace.iteration(Move::parse("h2h9").unwrap(), 0.5, 1.0);
        }
        assert!(only.factor(1000, &p) < 0.2 * one.factor(1000, &p));
    }

    #[test]
    fn a_long_search_takes_more_of_its_share_after_the_opening() {
        let p = Params::default();
        let [opening, later] = [true, false].map(|opening| {
            let mut pace = Pace::new(40, opening);
            pace.iteration(Move::parse("h2h9").unwrap(), 0.5, 0.5);
            [0, 35_000, 70_000, 5_000_000, 50_000_000].map(|nodes| pace.factor(nodes, &p))
        });
        assert!(opening.iter().all(|&factor| factor == opening[0]));
        assert_eq!(later[..2], opening[..2], "searches as long as usual");
        assert!(later[1] < later[2] && 1.2 * later[2] < later[3], "longer ones");
        assert_eq!(later[3], later[4], "but not without end");
    }
}
