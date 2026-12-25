//! What a search is given, and what it reports, in the engine protocol's terms: an engine keeps
//! its own scores and lines internally and converts them to these.

use jieqi_core::{Game, Layout, Move, PieceType, Position, Side, Undo, View};

/// The root of a search.
pub struct Root<'a> {
    /// The view the position is known in: whose knowledge the pools are, and who will be told
    /// the identities of dark pieces captured from here on.
    pub view: View,
    /// The position, as the searching side knows it.
    pub position: &'a Position,
    /// The layout, when the search takes the arbiter's view.
    pub layout: Option<&'a Layout>,
    /// The moves since the last capture or reveal, for the repetition rules.
    pub stretch: &'a [Undo],
    /// The whole game as the searching side knows it, when the root belongs to one: its start
    /// and every move since, for engines that look further back than the stretch.
    pub game: Option<&'a Game>,
}

/// When a search has to stop.
#[derive(Clone, Copy, Debug, Default)]
pub struct Limits {
    /// The deepest iteration.
    pub depth: Option<i32>,
    /// The most nodes, over all threads.
    pub nodes: Option<u64>,
    /// No new iteration is started after this many milliseconds.
    pub soft_ms: Option<u64>,
    /// The search stops after this many milliseconds.
    pub hard_ms: Option<u64>,
    /// Search until told to stop, whatever else is set.
    pub infinite: bool,
    /// How many root moves to score exactly, with reveal breakdowns.
    pub candidates: usize,
    /// The time is the move's own, not a clock's: what is left of it is not saved for later
    /// moves, so a search that can still change its mind may as well use all of it.
    pub fixed_time: bool,
}

/// A clock as the engine protocol gives it.
#[derive(Clone, Copy, Debug, Default)]
pub struct Clock {
    /// Time left for Red and Black, in milliseconds.
    pub left_ms: [u64; 2],
    /// Increments for Red and Black.
    pub inc_ms: [u64; 2],
    /// How many moves the side to move still has to make with the time it has left, when more
    /// time comes after them.
    pub moves_to_go: Option<u32>,
}

impl Limits {
    /// Sets the time limits for a move by `side` with this clock: a share of the time left that
    /// grows with the increment, and a hard limit that keeps a reserve. The next move's limits
    /// come from what is left then, so in a long game the moves get faster but the time lasts.
    #[must_use]
    pub fn with_clock(mut self, clock: Clock, side: Side, overhead_ms: u64) -> Limits {
        let left = clock.left_ms[side.index()];
        let inc = clock.inc_ms[side.index()];
        // As if 25 more moves had to be made with what is left, or as many as really have to be.
        let moves = clock.moves_to_go.map_or(25, |n| u64::from(n).clamp(1, 25));
        // Where the increment does not make up for it, those moves lose the overhead too.
        let lost = overhead_ms.saturating_sub(inc) * moves;
        let usable = left.saturating_sub(overhead_ms + lost.min(left / 2));
        let share = usable / moves + inc * 3 / 4;
        // A reserve for the moves after this one, a small one if new time comes before them.
        let most = if moves == 1 { usable * 4 / 5 } else { usable * 2 / 5 };
        let hard = (share * 6).min(most).max(1);
        let soft = (share * 3 / 5).min(hard).max(1);
        self.soft_ms = Some(soft);
        self.hard_ms = Some(hard);
        self
    }

    /// Sets a fixed time for the move: everything but the overhead.
    #[must_use]
    pub fn with_move_time(mut self, ms: u64, overhead_ms: u64) -> Limits {
        let hard = ms.saturating_sub(overhead_ms).max(1);
        self.hard_ms = Some(hard);
        self.soft_ms = Some(hard * 55 / 100);
        self.fixed_time = true;
        self
    }
}

/// A value as the engine protocol reports it (spec 7, section 6).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Eval {
    /// The expected score of the side to move: a win counts 1, a draw ½.
    pub ev: f64,
    /// A proven result: `n > 0` when the side to move wins within `n` of its own moves whatever
    /// is revealed, `-n` when it loses within `n` of the opponent's.
    pub kill: Option<i32>,
    /// The probabilities of a win, a draw and a loss, for engines that estimate them; `ev` is
    /// then win + ½ · draw.
    pub wdl: Option<[f64; 3]>,
}

impl Eval {
    /// An expected score, without a proof or win-draw-loss probabilities.
    pub const fn ev(ev: f64) -> Eval {
        Eval { ev, kill: None, wdl: None }
    }
}

/// The value of one outcome of a move by a dark piece: what the piece turns out to be.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RevealEval {
    /// The identity.
    pub identity: PieceType,
    /// How likely it is.
    pub p: f64,
    /// The move's value if the piece turns out to be this.
    pub eval: Eval,
}

/// A move worth showing, with its value and its line.
#[derive(Clone, Debug, PartialEq)]
pub struct Candidate {
    /// The move.
    pub mv: Move,
    /// Its value; for a move by a dark piece with `reveals`, their average.
    pub eval: Eval,
    /// The values of its outcomes, for a move by a dark piece, when the search worked them out.
    pub reveals: Vec<RevealEval>,
    /// The values of the identities a captured dark piece may turn out to have, for a capture
    /// whose disclosure the searching side will be told.
    pub captures: Vec<RevealEval>,
    /// How often an engine that samples explored the move.
    pub visits: Option<u64>,
    /// The line it leads to, the move itself first.
    pub line: Vec<Move>,
}

/// What a search reports as it goes, as often as it has something new: after each iteration of an
/// alpha-beta search, say.
#[derive(Clone, Debug, PartialEq)]
pub struct Report {
    /// The depth completed, as the engine counts depth.
    pub depth: i32,
    /// The deepest ply reached.
    pub seldepth: usize,
    /// Nodes searched so far, over all threads.
    pub nodes: u64,
    /// Time taken so far, in milliseconds.
    pub time_ms: u64,
    /// The value of the best move.
    pub eval: Eval,
    /// The main line, the best move first.
    pub line: Vec<Move>,
    /// The best moves, best first, when the host asked for candidates.
    pub candidates: Vec<Candidate>,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The soft and the hard limit of Red's move with this clock.
    fn limits(left: u64, inc: u64, moves_to_go: Option<u32>) -> (u64, u64) {
        let clock = Clock { left_ms: [left, 1], inc_ms: [inc, 0], moves_to_go };
        let limits = Limits::default().with_clock(clock, Side::Red, 30);
        assert!(!limits.fixed_time);
        (limits.soft_ms.unwrap(), limits.hard_ms.unwrap())
    }

    #[test]
    fn a_move_leaves_time_for_the_next() {
        for left in [0, 1, 30, 31, 100, 1_000, 60_000, 36_000_000] {
            for inc in [0, 10, 1_000, 60_000] {
                for moves_to_go in [None, Some(1), Some(2), Some(40)] {
                    let (soft, hard) = limits(left, inc, moves_to_go);
                    let most = if moves_to_go == Some(1) { left * 4 / 5 } else { left * 2 / 5 };
                    assert!(1 <= soft && soft <= hard, "{soft} and {hard} of {left}");
                    assert!(hard <= most.saturating_sub(12).max(1), "{hard} of {left}");
                }
            }
        }
    }

    #[test]
    fn the_time_lasts_for_a_long_game() {
        // Moves that go on for twice as long as they should and lose another 5 ms on the way.
        for (base, inc) in [(60_000, 0), (10_000, 0), (10_000, 100), (1_000, 10)] {
            let mut left = base;
            for made in 0..150 {
                let (soft, hard) = limits(left, inc, None);
                let took = (2 * soft).min(hard) + 5;
                assert!(took <= left, "out of time after {made} moves of {base}+{inc}");
                left += inc;
                left -= took;
            }
        }
    }

    #[test]
    fn the_moves_before_new_time_share_what_is_left() {
        let soft = |n| limits(10_000, 0, Some(n)).0;
        assert!(soft(1) > soft(2) && soft(2) > soft(10) && soft(10) > soft(30));
        assert!(soft(5) > limits(10_000, 0, None).0);
        // The more is left and the larger the increment, the longer a move takes.
        assert!(limits(20_000, 0, None).0 > limits(10_000, 0, None).0);
        assert!(limits(10_000, 500, None).0 > limits(10_000, 0, None).0);
    }
}
