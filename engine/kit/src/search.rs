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
}

impl Limits {
    /// Sets the time limits for a move by `side` with this clock: a share of the time left that
    /// grows with the increment, and a hard limit that keeps a reserve.
    #[must_use]
    pub fn with_clock(mut self, clock: Clock, side: Side, overhead_ms: u64) -> Limits {
        let left = clock.left_ms[side.index()];
        let inc = clock.inc_ms[side.index()];
        let usable = left.saturating_sub(overhead_ms);
        // Games are long: assume about 35 more own moves, fewer as the clock runs down.
        let share = usable / 35 + inc * 3 / 4;
        let hard = (share * 4).min(usable * 2 / 5).max(1);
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
