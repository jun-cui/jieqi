//! One search thread: iterative deepening, alpha-beta with chance nodes, quiescence.
//!
//! The root tries every move the rules allow (rule 9.8 forbids some), with aspiration windows
//! from the second iteration on. Below it, alpha-beta with the usual pruning and reductions runs
//! until the quiescence search takes over at depth 0. A move by a dark piece is a chance node
//! over what the piece turns out to be (`chance.rs`); moves are ordered by the transposition
//! table, captures by value and exchange, killers and histories (`ordering.rs`).

mod chance;
mod ordering;
#[cfg(test)]
mod tests;

use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;
use std::time::Instant;

use jieqi_core::{
    Bitboard, Layout, MOVE_LIMIT, Move, MoveList, Moves, PieceType, Point, Side, Undo, Verdict,
    forbidden, span_verdict,
};

use super::history::{CorrectionIndex, CorrectionWeights, Corrections, Histories, kind};
use super::pace::Pace;
use super::params::Params;
use super::tt::{Bound, NO_EVAL};
use super::{Limits, Shared};
use ordering::Ranked;

use crate::nnue::{AccumulatorStack, Network, output_to_score};
use crate::pos::{Pos, PosUndo};
use crate::score::*;

/// How many chance nodes one line of the quiescence search may open for captures by dark pieces
/// with a further quiescence search below each outcome. None: in the opening nearly every
/// position has several, each with six outcomes, and opening them (even only for captures of a
/// revealed Chariot, Cannon or Horse) cost several times the nodes without winning games at equal
/// time. A dark piece's capture of a revealed Horse, Chariot or Cannon is still tried, each of
/// its outcomes scored by evaluation alone (`qs_dark`), which is cheap.
const QS_CHANCE_BUDGET: u8 = 0;

/// How many nodes a thread searches between two looks at the clock, the shared node count and
/// the signal to stop.
const CHECK_EVERY: u64 = 256;

/// The score of a game won or lost by the repetition rules: certain, but not a kill.
const RULE_WIN: Score = 7_000;

/// What follows a move.
#[derive(Clone, Copy)]
enum Next {
    /// A full search to this depth.
    Search { depth: i32, cut_node: bool },
    /// The quiescence search, with this many chance nodes left.
    Quiescence { budget: u8 },
    /// Only the static evaluation, for the outcomes of dark moves deep in the quiescence search.
    Static,
}

#[derive(Clone, Copy)]
struct Frame {
    eval: Score,
    /// The move made from this ply's position, `None` for a pass.
    mv: Option<Move>,
    /// The kind of piece that made it, and where it went.
    piece: usize,
    to: Point,
    killers: [Option<Move>; 2],
    /// How many of the nodes searched at this ply since the last one two plies up have cut off.
    cutoffs: i32,
    /// The move that this node is being searched without.
    excluded: Option<Move>,
    /// The points the side not to move attacks, for the histories of the quiet moves.
    attacked: Bitboard,
}

const EMPTY_FRAME: Frame = Frame {
    eval: NONE,
    mv: None,
    piece: 0,
    to: Point::from_index(0).unwrap(),
    killers: [None; 2],
    cutoffs: 0,
    excluded: None,
    attacked: Bitboard::EMPTY,
};

/// One move of the game or of the line searched, for the repetition rules.
#[derive(Clone, Copy)]
struct Step {
    /// The board's key before the move.
    key: u64,
    /// Nothing before this step can repeat: a capture, a reveal or a pass.
    barrier: bool,
    undo: Option<Undo>,
}

/// The value of one outcome of a root move.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Reveal {
    /// What the moving piece turns out to be.
    pub identity: PieceType,
    /// How many of the pool's identities are this.
    pub count: u32,
    /// The size of the pool.
    pub total: u32,
    /// The score of the move if the piece turns out to be this.
    pub score: Score,
}

/// A move at the root, with what the search found out about it.
#[derive(Clone, Debug)]
pub struct RootMove {
    /// The move.
    pub mv: Move,
    /// Its score in the last iteration, `-INFINITE` if it was only shown to be worse.
    pub score: Score,
    /// Its score in the iteration before.
    pub prev_score: Score,
    /// The line it leads to, the move itself first.
    pub pv: Vec<Move>,
    /// The values of its outcomes, for a move by a dark piece, when asked for.
    pub reveals: Vec<Reveal>,
    /// The nodes searched below it, in all iterations.
    pub nodes: u64,
}

/// What one completed iteration found, for reports.
#[derive(Clone, Debug)]
pub struct Iteration {
    /// The depth completed.
    pub depth: i32,
    /// The deepest ply reached.
    pub seldepth: usize,
    /// The root moves, best first.
    pub moves: Vec<RootMove>,
}

/// A search thread.
pub struct Searcher {
    pos: Pos,
    layout: Option<Layout>,
    net: Arc<Network>,
    shared: Arc<Shared>,
    acc: AccumulatorStack,
    hist: Histories,
    corrections: Corrections,
    frames: Vec<Frame>,
    pv: Vec<[Move; MAX_PLY + 2]>,
    pv_len: Vec<usize>,
    steps: Vec<Step>,
    /// The moves of the game since the last capture or reveal, for the moves the repetition
    /// rules forbid at the root (rule 9.8).
    root_stretch: Vec<Undo>,
    lmr: Vec<[i32; 64]>,
    root_moves: Vec<RootMove>,
    root_depth: i32,
    seldepth: usize,
    nodes: u64,
    published: u64,
    node_limit: u64,
    stopped: bool,
    main: bool,
    limits: Limits,
    start: Instant,
    /// What the search has found out about the time it needs, under a clock.
    pace: Pace,
    /// Time is counted in nodes, one for a millisecond, so that a match with a clock does not
    /// depend on how busy the machine is.
    node_time: bool,
    /// The nodes between two checks of the limits: [`CHECK_EVERY`], or fewer while positions
    /// are kept.
    check_every: u64,
    /// The node count at which the next check is due.
    next_check: u64,
    /// While they are wanted ([`Searcher::keep_samples`]): the position at every check of the
    /// limits, with its distance from the root.
    samples: Option<Vec<(Pos, u32)>>,
    /// Searches every move to the full depth without pruning, extensions or quiescence, so that
    /// tests can compare it with plain expectimax.
    exact: bool,
    /// The search's numbers.
    p: Params,
}

/// Late-move reductions by depth and move count.
fn lmr_table(p: &Params) -> Vec<[i32; 64]> {
    let mut lmr = vec![[0i32; 64]; 64];
    let (base, div) = (f64::from(p.lmr_base) / 100.0, f64::from(p.lmr_div.max(1)) / 100.0);
    for (depth, row) in lmr.iter_mut().enumerate().skip(1) {
        for (count, r) in row.iter_mut().enumerate().skip(1) {
            *r = (base + (depth as f64).ln() * (count as f64).ln() / div) as i32;
        }
    }
    lmr
}

impl Searcher {
    /// A search thread with a network and the state it shares with other threads.
    pub fn new(net: Arc<Network>, shared: Arc<Shared>) -> Searcher {
        let p = Params::default();
        let lmr = lmr_table(&p);
        let start = jieqi_core::Position::start();
        let general = start.board().general(Side::Red);
        Searcher {
            pos: Pos::new(&start),
            layout: None,
            net,
            shared,
            acc: AccumulatorStack::new(),
            hist: Histories::new(),
            corrections: Corrections::new(),
            frames: vec![EMPTY_FRAME; MAX_PLY + 8],
            pv: vec![[Move::new(general, general); MAX_PLY + 2]; MAX_PLY + 2],
            pv_len: vec![0; MAX_PLY + 2],
            steps: Vec::with_capacity(1024),
            root_stretch: Vec::new(),
            lmr,
            root_moves: Vec::new(),
            root_depth: 0,
            seldepth: 0,
            nodes: 0,
            published: 0,
            node_limit: u64::MAX,
            stopped: false,
            main: true,
            limits: Limits::default(),
            start: Instant::now(),
            pace: Pace::default(),
            node_time: false,
            check_every: CHECK_EVERY,
            next_check: CHECK_EVERY,
            samples: None,
            exact: false,
            p,
        }
    }

    /// Searches with these parameters from the next search on.
    pub fn set_params(&mut self, params: Params) {
        self.lmr = lmr_table(&params);
        self.p = params;
    }

    /// Counts time in nodes from the next search on, one for a millisecond, or in milliseconds.
    pub fn set_node_time(&mut self, on: bool) {
        self.node_time = on;
    }

    /// Turns pruning, extensions and quiescence off, for tests.
    #[cfg(test)]
    pub(crate) fn set_exact(&mut self, exact: bool) {
        self.exact = exact;
    }

    /// Uses another network from the next search on.
    pub fn set_net(&mut self, net: Arc<Network>) {
        self.net = net;
    }

    /// The network.
    pub fn net(&self) -> &Network {
        &self.net
    }

    /// Forgets everything learned in earlier searches, for a new game.
    pub fn clear(&mut self) {
        self.hist.clear();
        self.corrections.clear();
    }

    /// The nodes searched in the last search.
    pub fn nodes(&self) -> u64 {
        self.nodes
    }

    /// The position the search starts from: a position as the searching side knows it, the
    /// layout if it is the arbiter's, and the moves since the last capture or reveal.
    pub fn set_root(
        &mut self,
        position: &jieqi_core::Position,
        layout: Option<&Layout>,
        stretch: &[Undo],
    ) {
        self.set_root_pos(Pos::new(position), layout, stretch);
    }

    /// The same for a position as the search itself holds it.
    pub fn set_root_pos(&mut self, pos: Pos, layout: Option<&Layout>, stretch: &[Undo]) {
        self.pos = pos;
        self.layout = layout.cloned();
        self.steps.clear();
        self.root_stretch = stretch.to_vec();
        for &undo in stretch {
            self.steps.push(Step {
                key: undo.key(),
                barrier: undo.is_irreversible(),
                undo: Some(undo),
            });
        }
        self.acc.reset();
        // The sums of every position are worked out from the nearest earlier ply that has them.
        // A position whose evaluation the table already holds is never evaluated, so without
        // the root's sums a line of such positions sent nearly every evaluation back to the
        // root, and it summed everything afresh (nine evaluations in ten, the search's speed
        // half what it is).
        self.acc.evaluate(&self.net, &self.pos);
    }

    /// Keeps the position at one node in `every` that the searches from now on go through, until
    /// they are taken.
    pub fn keep_samples(&mut self, every: u64) {
        self.check_every = every.clamp(1, CHECK_EVERY);
        self.samples = Some(Vec::new());
    }

    /// The positions kept, each with its distance from the root; no more are kept.
    pub fn take_samples(&mut self) -> Vec<(Pos, u32)> {
        self.check_every = CHECK_EVERY;
        self.samples.take().unwrap_or_default()
    }

    /// The static evaluation of the root position, for tests and tools.
    pub fn static_eval(&mut self) -> Score {
        self.evaluate()
    }

    /// Searches the root position within `limits`. `report` is called after every completed
    /// iteration of the main thread.
    pub fn think(
        &mut self,
        limits: Limits,
        main: bool,
        report: &mut dyn FnMut(&Iteration, u64, &Searcher),
    ) -> Option<Iteration> {
        self.limits = self.timed(limits);
        self.main = main;
        self.start = Instant::now();
        self.nodes = 0;
        self.next_check = self.check_every;
        self.published = 0;
        self.stopped = false;
        self.seldepth = 0;
        self.node_limit =
            if self.shared.threads() == 1 { limits.nodes.unwrap_or(u64::MAX) } else { u64::MAX };
        self.frames.fill(EMPTY_FRAME);
        if self.p.hist_keep < 100 {
            self.hist.fade(self.p.hist_keep);
        }
        // The first iteration takes the moves in the order of a static guess.
        let moves = self.allowed_root_moves();
        self.frames[0].attacked = self.attacks_on_us();
        let mut ranked = Ranked::new();
        self.rank_moves(&moves, None, 0, &mut ranked);
        self.root_moves = ranked
            .sorted()
            .map(|mv| RootMove {
                mv,
                score: -INFINITE,
                prev_score: -INFINITE,
                pv: vec![mv],
                reveals: Vec::new(),
                nodes: 0,
            })
            .collect();
        if self.root_moves.is_empty() {
            return None;
        }
        self.pace = Pace::new(self.root_moves.len());

        let max_depth = limits.depth.unwrap_or(MAX_PLY as i32 - 10).clamp(1, MAX_PLY as i32 - 10);
        let multipv = limits.candidates.clamp(1, self.root_moves.len());
        let mut last: Option<Iteration> = None;
        for depth in 1..=max_depth {
            self.root_depth = depth;
            for pv_index in 0..multipv {
                self.aspiration(depth, pv_index);
                if self.stopped {
                    break;
                }
            }
            if self.stopped && last.is_some() {
                // The moves this iteration searched before it was stopped are sorted with the
                // rest: one that beat the last iteration's best move did so at this depth.
                if self.p.partial != 0
                    && multipv == 1
                    && let Some(previous) = &last
                    && self.root_moves[0].mv != previous.moves[0].mv
                    && self.root_moves[0].score > -INFINITE
                {
                    last = Some(Iteration {
                        depth: depth - 1,
                        seldepth: self.seldepth,
                        moves: self.root_moves.clone(),
                    });
                }
                break;
            }
            if limits.candidates > 0 && !self.stopped && self.layout.is_none() {
                self.breakdowns(depth, multipv);
            }
            // A search stopped in its first iteration still has to answer.
            let completed = !self.stopped;
            for r in &mut self.root_moves {
                if r.score > -INFINITE {
                    r.prev_score = r.score;
                }
            }
            let iteration = Iteration {
                depth: if completed { depth } else { depth - 1 }.max(1),
                seldepth: self.seldepth,
                moves: self.root_moves.clone(),
            };
            self.publish_nodes();
            if main {
                report(&iteration, self.shared.nodes.load(Relaxed), self);
            }
            last = Some(iteration);
            let best = &self.root_moves[0];
            let effort = best.nodes as f64 / self.nodes.max(1) as f64;
            self.pace.iteration(best.mv, ev(best.score), effort);
            if self.stopped || self.time_up_for_next_iteration() {
                break;
            }
            // A proven result needs no deeper search unless asked for.
            if !limits.infinite && is_proven(self.root_moves[0].score) && depth >= 6 {
                let kill = kill_moves(self.root_moves[0].score).unwrap_or(0).unsigned_abs() as i32;
                if depth > 2 * kill + 2 {
                    break;
                }
            }
        }
        self.publish_nodes();
        last
    }

    /// Searches the root move at `pv_index` (and the ones after it) to `depth` in a window around
    /// its last score, widened until the score falls inside, and keeps the root moves sorted.
    fn aspiration(&mut self, depth: i32, pv_index: usize) {
        let prev = self.root_moves[pv_index].prev_score;
        let mut delta = self.p.asp_delta;
        let (mut alpha, mut beta) =
            if !self.exact && depth >= 4 && prev > -EVAL_MAX && prev < EVAL_MAX {
                (prev - delta, prev + delta)
            } else {
                (-INFINITE, INFINITE)
            };
        loop {
            let value = self.root_search(alpha, beta, depth, pv_index);
            self.root_moves[pv_index..].sort_by_key(|r| -r.score);
            if self.stopped {
                break;
            }
            if value <= alpha {
                beta = (alpha + beta) / 2;
                alpha = (value - delta).max(-INFINITE);
            } else if value >= beta {
                beta = (value + delta).min(INFINITE);
            } else {
                break;
            }
            delta += delta / 2 + 8;
            if delta > 1500 {
                alpha = -INFINITE;
                beta = INFINITE;
            }
        }
        self.root_moves[..=pv_index].sort_by_key(|r| -r.score);
    }

    /// The value of every move the root may play from a shallow search, the move itself and
    /// the quiescence search after it, for choosing a random good move; `None` if that would
    /// take more than `nodes` nodes.
    pub fn shallow_values(&mut self, nodes: u64) -> Option<Vec<(Move, Score)>> {
        self.limits = Limits::default();
        self.main = false;
        self.start = Instant::now();
        self.nodes = 0;
        self.next_check = self.check_every;
        self.published = 0;
        self.stopped = false;
        self.node_limit = nodes;
        self.root_depth = 1;
        let moves = self.allowed_root_moves();
        let mut values = Vec::with_capacity(moves.len());
        for &mv in &moves {
            let value = self.child::<true>(mv, -INFINITE, INFINITE, 0, 0, false);
            if self.stopped {
                return None;
            }
            values.push((mv, value));
        }
        Some(values)
    }

    /// The legal moves of the root but those the repetition rules forbid (rule 9.8).
    fn allowed_root_moves(&self) -> MoveList {
        let board = self.pos.board();
        let mut moves = MoveList::new();
        board.generate(Moves::All, &mut moves);
        if self.root_stretch.len() < 7 {
            return moves;
        }
        let mut allowed = MoveList::new();
        for &mv in &moves {
            if forbidden(board, &self.root_stretch, mv).is_none() {
                allowed.push(mv);
            }
        }
        allowed
    }

    /// The limits with the time spent where the search's parameters want it.
    fn timed(&self, mut limits: Limits) -> Limits {
        let part = |ms: u64, of: i32, all: u64| (ms * of.max(0) as u64 / all).max(1);
        if limits.fixed_time {
            limits.soft_ms = limits.hard_ms.map(|hard| part(hard, self.p.fixed_soft, 1000));
        } else {
            let percent = match self.pos.board().dark().count() {
                0..=4 => self.p.clock_late,
                5..=15 => self.p.clock_middle,
                _ => self.p.clock_opening,
            };
            limits.soft_ms = limits.soft_ms.map(|soft| part(soft, percent, 100));
            // The hard limit keeps the clock's reserve: it may fall, but not rise.
            limits.hard_ms = limits.hard_ms.map(|hard| part(hard, percent.min(100), 100));
        }
        limits
    }

    fn time_up_for_next_iteration(&self) -> bool {
        if !self.main || self.limits.infinite {
            return false;
        }
        match self.limits.soft_ms {
            Some(soft) if self.limits.fixed_time => self.elapsed() >= soft,
            Some(soft) => self.elapsed() as f64 >= soft as f64 * self.pace.factor(&self.p),
            None => false,
        }
    }

    /// The time since the search began, in milliseconds, or in nodes.
    fn elapsed(&self) -> u64 {
        if self.node_time {
            self.shared.nodes.load(Relaxed)
        } else {
            self.start.elapsed().as_millis() as u64
        }
    }

    fn publish_nodes(&mut self) {
        let fresh = self.nodes - self.published;
        self.shared.nodes.fetch_add(fresh, Relaxed);
        self.published = self.nodes;
    }

    /// The exact value of every outcome of the best `count` root moves, for the reveal
    /// breakdowns of the engine protocol.
    fn breakdowns(&mut self, depth: i32, count: usize) {
        for i in 0..count.min(self.root_moves.len()) {
            let mv = self.root_moves[i].mv;
            if !self.pos.board().is_dark(mv.from()) {
                self.root_moves[i].reveals.clear();
                continue;
            }
            let pool = self.pos.pool(self.pos.turn());
            let total = pool.size();
            let mut reveals = Vec::new();
            for (identity, count) in pool.iter() {
                let next = Next::Search { depth: depth - 1, cut_node: false };
                let score =
                    self.descend(mv, Some(identity), None, -INFINITE, INFINITE, 0, next, true);
                if self.stopped {
                    return;
                }
                reveals.push(Reveal { identity, count, total, score });
            }
            reveals.sort_by(|a, b| b.count.cmp(&a.count).then(b.score.cmp(&a.score)));
            self.root_moves[i].reveals = reveals;
        }
    }

    fn root_search(&mut self, mut alpha: Score, beta: Score, depth: i32, pv_index: usize) -> Score {
        let mut best = -INFINITE;
        self.pv_len[0] = 0;
        for i in pv_index..self.root_moves.len() {
            let mv = self.root_moves[i].mv;
            let new_depth = depth - 1;
            let before = self.nodes;
            let value = if i == pv_index {
                self.child::<true>(mv, alpha, beta, new_depth, 0, false)
            } else {
                let reduce = i32::from(!self.exact && depth >= 4 && i > pv_index + 3);
                let mut v = self.child::<false>(mv, alpha, alpha + 1, new_depth - reduce, 0, true);
                if v > alpha && reduce > 0 {
                    v = self.child::<false>(mv, alpha, alpha + 1, new_depth, 0, false);
                }
                if v > alpha && v < beta {
                    v = self.child::<true>(mv, alpha, beta, new_depth, 0, false);
                }
                v
            };
            let rm = &mut self.root_moves[i];
            rm.nodes += self.nodes - before;
            if self.stopped {
                break;
            }
            if i == pv_index || value > alpha {
                rm.score = value;
                rm.pv.clear();
                rm.pv.push(mv);
                let len = self.pv_len[1];
                rm.pv.extend_from_slice(&self.pv[1][1..len.max(1)]);
                if value > alpha {
                    alpha = value;
                }
            } else {
                rm.score = -INFINITE;
            }
            best = best.max(value);
            if value >= beta {
                break;
            }
        }
        best
    }

    // --- the tree ---------------------------------------------------------------------------

    #[inline(always)]
    fn tick(&mut self) -> bool {
        self.nodes += 1;
        if self.nodes >= self.node_limit {
            self.stopped = true;
        }
        if self.nodes >= self.next_check {
            self.check_limits();
        }
        self.stopped
    }

    #[cold]
    fn check_limits(&mut self) {
        self.next_check = self.nodes + self.check_every;
        self.publish_nodes();
        if let Some(samples) = &mut self.samples {
            let distance = self.steps.len() - self.root_stretch.len();
            samples.push((self.pos.clone(), distance as u32));
        }
        if self.shared.stop.load(Relaxed) {
            self.stopped = true;
            return;
        }
        if let Some(limit) = self.limits.nodes
            && self.shared.nodes.load(Relaxed) >= limit
        {
            self.stopped = true;
        }
        if self.main
            && let Some(hard) = self.limits.hard_ms
            && self.elapsed() >= hard
        {
            self.stopped = true;
        }
        if self.stopped {
            self.shared.stop.store(true, Relaxed);
        }
    }

    #[inline(always)]
    fn evaluate(&mut self) -> Score {
        output_to_score(self.acc.evaluate(&self.net, &self.pos))
    }

    /// By how many plies the `count`-th move of the node at `ply` is searched less deep than the
    /// first, as far as that is known before the move is made.
    #[inline(always)]
    fn reduction(
        &self,
        mv: Move,
        count: usize,
        depth: i32,
        ply: usize,
        cut_node: bool,
        improving: bool,
    ) -> i32 {
        let mut r = self.lmr[(depth as usize).min(63)][count.min(63)];
        r += cut_node as i32 * self.p.lmr_cut;
        r -= improving as i32 * self.p.lmr_improving;
        if self.pos.board().piece(mv.to()).is_none() {
            let history = self.hist.quiet(self.pos.turn(), mv, self.frames[ply].attacked);
            r -= (history / self.p.lmr_hist.max(1)).clamp(-2, 2);
        }
        r
    }

    /// Where the corrections of the position at `ply` are.
    #[inline(always)]
    fn correction_index(&self, ply: usize) -> CorrectionIndex {
        let [previous, _] = self.earlier_moves(ply);
        Corrections::index(self.pos.board(), self.pos.turn(), previous)
    }

    /// What to add to the static evaluation of a position whose corrections are at `at`.
    #[inline(always)]
    fn correction(&self, at: CorrectionIndex) -> Score {
        let weights = CorrectionWeights {
            structure: self.p.corr_structure,
            pieces: self.p.corr_pieces,
            moved: self.p.corr_moved,
        };
        self.corrections.get(at, weights)
    }

    /// The points on which the side not to move could capture.
    #[inline(always)]
    fn attacks_on_us(&self) -> Bitboard {
        self.pos.board().attacked_by(self.pos.turn().opponent())
    }

    /// The identities a move reveals and discloses when the layout is known.
    #[inline(always)]
    fn known_outcome(&self, mv: Move) -> (Option<PieceType>, Option<PieceType>) {
        let board = self.pos.board();
        match &self.layout {
            Some(layout) => (
                board.is_dark(mv.from()).then(|| layout.identity(mv.from())).flatten(),
                board.is_dark(mv.to()).then(|| layout.identity(mv.to())).flatten(),
            ),
            None => (None, None),
        }
    }

    #[inline(always)]
    fn make(
        &mut self,
        mv: Move,
        reveal: Option<PieceType>,
        told: Option<PieceType>,
        ply: usize,
    ) -> PosUndo {
        let next_key = self.pos.key_after(mv, reveal, told);
        self.shared.tt.prefetch(next_key);
        let piece = self.pos.mover(mv);
        self.acc.push(&self.pos, mv, reveal, told);
        let frame = &mut self.frames[ply];
        frame.mv = Some(mv);
        frame.piece = kind(piece);
        frame.to = mv.to();
        let key = self.pos.board().key();
        let undo = self.pos.make(mv, reveal, told);
        debug_assert_eq!(self.pos.key(), next_key);
        let board_undo = undo.board();
        self.steps.push(Step {
            key,
            barrier: board_undo.is_irreversible(),
            undo: Some(board_undo),
        });
        undo
    }

    #[inline(always)]
    fn unmake(&mut self, undo: PosUndo) {
        self.pos.unmake(undo);
        self.acc.pop();
        self.steps.pop();
    }

    fn make_null(&mut self, ply: usize) {
        self.frames[ply].mv = None;
        let key = self.pos.board().key();
        self.pos.pass();
        self.acc.push_null();
        self.steps.push(Step { key, barrier: true, undo: None });
    }

    fn unmake_null(&mut self) {
        self.pos.pass();
        self.acc.pop();
        self.steps.pop();
    }

    /// The value of a position decided by the rules other than rule 8.1, checked in the order
    /// of rule 8.9: repetition, the natural move limit, bare Generals.
    #[inline(always)]
    fn rule_score(&self, ply: usize) -> Option<Score> {
        let repetition = self.repetition();
        let limit = self.pos.limit() >= MOVE_LIMIT;
        let bare = self.pos.piece_count() == 2;
        if repetition.is_none() && !limit && !bare {
            return None;
        }
        // A side with no legal move has lost, whatever else holds (rule 8.9).
        if !self.pos.board().has_legal_move() {
            return Some(mated_in(ply));
        }
        Some(repetition.unwrap_or(DRAW))
    }

    /// If the position has occurred before since the last irreversible move, what the
    /// repetition rules would make of the cycle if it went on (rules 9.6 to 9.8): a draw, or a
    /// loss for an offender that has just moved round it, which it would have to break. An
    /// offender to move has to change its move, and the search finds out what that is worth.
    fn repetition(&self) -> Option<Score> {
        let key = self.pos.board().key();
        let n = self.steps.len();
        let mut i = n;
        while i > 0 {
            i -= 1;
            let step = &self.steps[i];
            if step.barrier {
                return None;
            }
            let distance = n - i;
            if distance >= 4 && distance.is_multiple_of(2) && step.key == key {
                let span: Vec<Undo> = self.steps[i..].iter().filter_map(|s| s.undo).collect();
                let us = self.pos.turn();
                return match span_verdict(self.pos.board(), &span) {
                    Verdict::Draw => Some(DRAW),
                    Verdict::Offender(side, _) if side != us => Some(RULE_WIN),
                    Verdict::Offender(..) => None,
                };
            }
        }
        None
    }

    /// The value of a move for the side making it.
    #[inline(always)]
    fn child<const PV: bool>(
        &mut self,
        mv: Move,
        alpha: Score,
        beta: Score,
        depth: i32,
        ply: usize,
        cut_node: bool,
    ) -> Score {
        let next = Next::Search { depth, cut_node };
        if self.layout.is_none() && self.pos.board().is_dark(mv.from()) {
            self.chance(mv, alpha, beta, ply, next, PV)
        } else {
            let (reveal, told) = self.known_outcome(mv);
            self.descend(mv, reveal, told, alpha, beta, ply, next, PV)
        }
    }

    /// Makes a move with a known outcome, searches on, and takes it back.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn descend(
        &mut self,
        mv: Move,
        reveal: Option<PieceType>,
        told: Option<PieceType>,
        alpha: Score,
        beta: Score,
        ply: usize,
        next: Next,
        pv: bool,
    ) -> Score {
        let undo = self.make(mv, reveal, told, ply);
        let jiang = self.pos.board().is_under_jiang(self.pos.turn());
        let value = match next {
            Next::Search { depth, cut_node } => {
                // A move that gives jiang is searched a ply deeper, up to a point.
                let extend = jiang && !self.exact && (ply as i32) < 2 * self.root_depth;
                let depth = depth + i32::from(extend);
                if pv {
                    -self.search::<true>(-beta, -alpha, depth, ply + 1, false, jiang)
                } else {
                    -self.search::<false>(-beta, -alpha, depth, ply + 1, cut_node, jiang)
                }
            }
            Next::Quiescence { budget } => {
                if pv {
                    -self.qsearch::<true>(-beta, -alpha, ply + 1, budget, false, jiang)
                } else {
                    -self.qsearch::<false>(-beta, -alpha, ply + 1, budget, false, jiang)
                }
            }
            Next::Static => {
                self.nodes += 1;
                if self.pos.board().has_legal_move() {
                    -self.evaluate()
                } else {
                    -mated_in(ply + 1)
                }
            }
        };
        self.unmake(undo);
        value
    }

    /// The value of the position, from a search of `depth` plies. `in_jiang`: whether the side to
    /// move is under jiang.
    fn search<const PV: bool>(
        &mut self,
        mut alpha: Score,
        mut beta: Score,
        mut depth: i32,
        ply: usize,
        cut_node: bool,
        in_jiang: bool,
    ) -> Score {
        if depth <= 0 && !self.exact {
            let first = self.p.qs_jiang != 0;
            return self.qsearch::<PV>(alpha, beta, ply, QS_CHANCE_BUDGET, first, in_jiang);
        }
        if PV {
            self.pv_len[ply] = ply;
            self.seldepth = self.seldepth.max(ply + 1);
        }
        if self.tick() {
            return DRAW;
        }
        if let Some(score) = self.rule_score(ply) {
            return score;
        }
        if depth <= 0 {
            return if self.pos.board().has_legal_move() { self.evaluate() } else { mated_in(ply) };
        }
        let us = self.pos.turn();
        if ply >= MAX_PLY - 4 {
            return if in_jiang { DRAW } else { self.evaluate() };
        }
        alpha = alpha.max(mated_in(ply));
        beta = beta.min(mate_in(ply + 1));
        if alpha >= beta {
            return alpha;
        }

        let key = self.pos.key();
        let entry = self.shared.tt.probe(key);
        let tt_move = entry.and_then(|e| e.mv);
        let excluded = self.frames[ply].excluded;
        if !PV
            && !self.exact
            && excluded.is_none()
            && let Some(e) = entry
            && e.depth >= depth
            && let Some(score) = e.cutoff(ply, alpha, beta)
        {
            // A quiet move that cuts from the table has earned the same as one that is searched.
            if score >= beta
                && let Some(mv) = tt_move
                && self.pos.board().piece(mv.from()).is_some()
                && self.pos.board().piece(mv.to()).is_none()
            {
                self.frames[ply].attacked = self.attacks_on_us();
                self.reward(ply, mv, depth, &[], &[]);
            }
            return score;
        }

        // Under jiang there is no static evaluation: the table keeps it as NO_EVAL, which is
        // NONE, the frames' "none".
        let eval = if in_jiang {
            NONE
        } else if let Some(e) = entry
            && e.eval != NO_EVAL
        {
            e.eval
        } else {
            self.evaluate()
        };
        self.frames[ply].eval = eval;
        self.frames[ply + 2].killers = [None; 2];
        self.frames[ply + 2].cutoffs = 0;
        let improving = !in_jiang
            && ply >= 2
            && self.frames[ply - 2].eval != NONE
            && eval > self.frames[ply - 2].eval;
        // From here on the evaluation is corrected by how far such evaluations have been off; the
        // table and the frames keep what the network said.
        let (raw, corrects) = (eval, !in_jiang && !self.exact && eval.abs() < EVAL_MAX / 2);
        let at = self.correction_index(ply);
        let eval = if corrects { raw + self.correction(at) } else { raw };

        if !PV
            && !self.exact
            && excluded.is_none()
            && !in_jiang
            && eval < MATE_BAND
            && eval > -MATE_BAND
        {
            // Reverse futility: far enough above beta that a shallow search will not fall back
            // (`rfp_margin` a ply; 80 rather than 110 was +12 Elo in 12,000 games at 5,000
            // nodes, and tuning with the other margins at 20,000 nodes moved it to 99). Not when
            // beta says the side is being killed: an evaluation cannot refute a kill, and the cut
            // would hide a quicker one from the side that has it. Nor when the side stands to
            // lose more than its lead, to a trapped piece or to two attacked at once: what an
            // evaluation misjudges most. In a 2026-12-04 game it gave +765 to a side whose
            // Chariot was trapped, and the cut made the best move at the root (General takes
            // Horse, 75%) look lost from depth 11 on. This check: +5 Elo in 6,000 games at 5,000
            // nodes; skipping the cut whenever a piece was attacked lost over 20.
            let lead = eval - self.p.rfp_margin * (depth - improving as i32) - beta;
            if depth <= self.p.rfp_depth
                && beta > -MATE_BAND
                && lead >= 0
                && !self.loses_more_than(us, lead)
            {
                return eval;
            }
            // Null move: if passing is still good enough, moving is too.
            if depth >= self.p.nmp_depth
                && eval >= beta
                && ply > 0
                && self.frames[ply - 1].mv.is_some()
                && beta > -MATE_BAND
                && self.pos.has_attackers(us)
            {
                let r = self.p.nmp_base
                    + depth / self.p.nmp_div.max(1)
                    + ((eval - beta) / self.p.nmp_eval.max(1)).min(3);
                self.make_null(ply);
                // The move before left the other side out of jiang, and passing changes nothing.
                let v =
                    -self.search::<false>(-beta, -beta + 1, depth - r, ply + 1, !cut_node, false);
                self.unmake_null();
                if self.stopped {
                    return DRAW;
                }
                if v >= beta {
                    return if v >= MATE_BAND { beta } else { v };
                }
            }
        }

        if !self.exact && depth >= self.p.iir_depth && tt_move.is_none() && (PV || cut_node) {
            depth -= 1;
        }

        // The table's move goes first, before the others are even generated: it often cuts.
        let mut first = tt_move.filter(|&mv| excluded != Some(mv) && self.pos.board().is_legal(mv));
        let mut generated = false;
        let mut others = Ranked::new();
        let mut attacked = Bitboard::EMPTY;

        let mut best = -INFINITE;
        let mut best_move = None;
        let mut quiets = [None; 32];
        let mut n_quiets = 0;
        let mut captures = [None; 16];
        let mut n_captures = 0;
        let mut count = 0usize;
        let has_attackers = self.pos.has_attackers(us);
        let dark = self.pos.board().dark().count() as i32;
        // Worked out once a move asks for them.
        let mut jiang_points = None;
        loop {
            let next = first.take().or_else(|| {
                if !generated {
                    generated = true;
                    attacked = self.attacks_on_us();
                    self.frames[ply].attacked = attacked;
                    let mut moves = MoveList::new();
                    self.pos.board().generate(Moves::All, &mut moves);
                    self.rank_moves(&moves, tt_move, ply, &mut others);
                }
                others.next()
            });
            let Some(mv) = next else { break };
            // The table's move comes again among the others.
            if excluded == Some(mv) || count > 0 && Some(mv) == tt_move {
                continue;
            }
            count += 1;
            let captured = self.pos.board().piece(mv.to());
            let quiet = captured.is_none();
            let killer = self.frames[ply].killers.contains(&Some(mv));
            let reduces =
                !self.exact && depth >= 3 && count > 1 + 2 * PV as usize && (quiet || cut_node);

            if !self.exact && best > -MATE_BAND && has_attackers && !in_jiang && quiet && !killer {
                // Late moves at low depth rarely matter.
                let enough = self.p.lmp_base + self.p.lmp_dark * dark + depth * depth;
                let late =
                    depth <= self.p.lmp_depth && count > enough as usize >> usize::from(!improving);
                // Neither do quiet moves that would need a large swing to reach alpha, unless
                // alpha is a kill already found: a quiet move may kill sooner. Nor those that
                // lose the piece that moves, or much of its worth. Both count the plies that the
                // move would be searched to.
                let lacks = |plies: i32| {
                    eval != NONE
                        && alpha < MATE_BAND
                        && eval + self.p.fut_base + self.p.fut_margin * plies <= alpha
                };
                let risk =
                    if attacked.contains(mv.to()) { self.value(self.pos.mover(mv)) } else { 0 };
                let poor = || {
                    let plies = if reduces {
                        let r = self.reduction(mv, count, depth, ply, cut_node, improving);
                        depth - r.clamp(0, depth - 1)
                    } else {
                        depth
                    };
                    let bearable = self.p.see_quiet * plies * plies;
                    (plies <= self.p.fut_depth && lacks(plies))
                        || (risk > bearable && self.see(mv) < -bearable)
                };
                // A move that gives jiang is spared all this: it may start a kill that no
                // evaluation sees, and leaves few answers to search.
                let mut gives_jiang = || {
                    let board = self.pos.board();
                    let points = jiang_points.get_or_insert_with(|| board.jiang_points());
                    self.p.spare_jiang != 0 && board.gives_jiang(mv, points)
                };
                if (late || ((lacks(1) || risk > self.p.see_quiet) && poor())) && !gives_jiang() {
                    continue;
                }
            }

            let mut new_depth = depth - 1;
            // The table's move is searched a ply deeper if it alone holds its score: if in a
            // search half as deep every other move falls short of it by a margin. If instead
            // another move beats beta by that much as well, the node is cut.
            if Some(mv) == tt_move
                && count == 1
                && ply > 0
                && depth >= self.p.se_depth
                && dark <= self.p.se_dark
                && (ply as i32) < 2 * self.root_depth
                && !self.exact
                && !self.pos.board().is_dark(mv.from())
                && excluded.is_none()
                && let Some(e) = entry
                && e.depth >= depth - 3
                && e.bound != Bound::Upper
                && e.score.abs() < MATE_BAND
            {
                let bar = e.score - self.p.se_margin * depth;
                self.frames[ply].excluded = Some(mv);
                let v =
                    self.search::<false>(bar - 1, bar, (depth - 1) / 2, ply, cut_node, in_jiang);
                self.frames[ply].excluded = None;
                if self.stopped {
                    return DRAW;
                }
                if v < bar {
                    new_depth += 1;
                } else if bar >= beta {
                    return bar;
                }
            }
            let value = if count == 1 {
                self.child::<PV>(mv, alpha, beta, new_depth, ply, !PV && !cut_node)
            } else {
                let mut r = 0;
                if reduces {
                    r = self.reduction(mv, count, depth, ply, cut_node, improving);
                    r -= PV as i32;
                    r -= killer as i32;
                    // Where the positions after this node's moves keep cutting off, no move of
                    // it is likely to be good.
                    r += i32::from(self.frames[ply + 1].cutoffs > self.p.lmr_cutoffs);
                    // A piece that is attacked and gets away is a better bet than most.
                    let escapes = attacked.contains(mv.from()) && !attacked.contains(mv.to());
                    r -= i32::from(quiet && escapes) * self.p.lmr_escape;
                    r = r.clamp(0, new_depth - 1);
                }
                let mut v = self.child::<false>(mv, alpha, alpha + 1, new_depth - r, ply, true);
                if v > alpha && r > 0 {
                    v = self.child::<false>(mv, alpha, alpha + 1, new_depth, ply, !cut_node);
                }
                if v > alpha && v < beta {
                    // A chance node can hand a wide window to a node that is not on the main
                    // line; there, too, a move that beats alpha needs an exact value.
                    v = if PV {
                        self.child::<true>(mv, alpha, beta, new_depth, ply, false)
                    } else {
                        self.child::<false>(mv, alpha, beta, new_depth, ply, false)
                    };
                }
                v
            };
            if self.stopped {
                return DRAW;
            }
            if value > best {
                best = value;
                if value > alpha {
                    best_move = Some(mv);
                    if PV {
                        self.update_pv(ply, mv);
                    }
                    if value >= beta {
                        if !generated {
                            self.frames[ply].attacked = self.attacks_on_us();
                        }
                        self.reward(ply, mv, depth, &quiets[..n_quiets], &captures[..n_captures]);
                        self.frames[ply].cutoffs += 1;
                        break;
                    }
                    alpha = value;
                }
            }
            if quiet {
                if n_quiets < quiets.len() {
                    quiets[n_quiets] = Some(mv);
                    n_quiets += 1;
                }
            } else if n_captures < captures.len() {
                captures[n_captures] = Some(mv);
                n_captures += 1;
            }
        }
        if excluded.is_some() {
            // Every other move may have been skipped, or there may be none.
            return best.max(alpha);
        }
        if count == 0 {
            return mated_in(ply);
        }
        let bound = Bound::of(best, beta, PV && best_move.is_some());
        // The search corrects the evaluation, unless a capture decided it or its score is but a
        // bound that the evaluation lies within.
        if corrects
            && best.abs() < EVAL_MAX / 2
            && best_move.is_none_or(|mv| self.pos.board().piece(mv.to()).is_none())
            && !(bound == Bound::Lower && best <= eval)
            && !(bound == Bound::Upper && best >= eval)
        {
            self.corrections.learn(at, best - raw, depth, self.p.corr_slowness.max(16));
        }
        self.shared.tt.store(key, best_move.or(tt_move), to_tt(best, ply), raw, depth, bound);
        best
    }

    /// The value of the position once its captures, and its evasions under jiang, are played out.
    /// `budget`: how many more reveals to branch on; `first`: whether this is its first ply, where
    /// quiet moves that give jiang are tried too; `in_jiang` as for [`search`](Self::search).
    fn qsearch<const PV: bool>(
        &mut self,
        mut alpha: Score,
        beta: Score,
        ply: usize,
        budget: u8,
        first: bool,
        in_jiang: bool,
    ) -> Score {
        if PV {
            self.pv_len[ply] = ply;
            self.seldepth = self.seldepth.max(ply + 1);
        }
        if self.tick() {
            return DRAW;
        }
        // The rules decide here too. A chain of jiang and evasions, which this search follows,
        // can go round in a circle; without the repetition rules it was followed to the move
        // limit, billions of nodes in a position self-play once spent hours on.
        if let Some(score) = self.rule_score(ply) {
            return score;
        }
        if ply >= MAX_PLY - 4 {
            return if in_jiang { DRAW } else { self.evaluate() };
        }

        let key = self.pos.key();
        let entry = self.shared.tt.probe(key);
        if !PV
            && let Some(e) = entry
            && let Some(score) = e.cutoff(ply, alpha, beta)
        {
            return score;
        }

        // Under jiang every evasion is searched, and there is no static evaluation to stand on.
        let eval;
        let mut best;
        if in_jiang {
            eval = NONE;
            best = -INFINITE;
        } else {
            eval = match entry {
                Some(e) if e.eval != NO_EVAL => e.eval,
                _ => self.evaluate(),
            };
            best = eval;
            if eval.abs() < EVAL_MAX / 2 {
                best += self.correction(self.correction_index(ply));
            }
            if best >= beta {
                if entry.is_none() {
                    self.shared.tt.store(key, None, to_tt(best, ply), eval, -1, Bound::Lower);
                }
                return best;
            }
            alpha = alpha.max(best);
        }

        let mut moves = MoveList::new();
        let board = self.pos.board();
        let mut attacked = Bitboard::EMPTY;
        if in_jiang {
            board.generate(Moves::All, &mut moves);
            if moves.is_empty() {
                return mated_in(ply);
            }
            attacked = self.attacks_on_us();
        } else {
            board.generate(Moves::Captures, &mut moves);
            if first {
                board.generate_quiet_jiang(&board.jiang_points(), &mut moves);
            }
        }
        self.frames[ply].attacked = attacked;
        let mut ranked = Ranked::new();
        self.rank_moves(&moves, entry.and_then(|e| e.mv), ply, &mut ranked);
        let mut best_move = None;
        for mv in ranked {
            let dark = self.layout.is_none() && self.pos.board().is_dark(mv.from());
            // No delta pruning (skipping a capture whose victim's value cannot lift the
            // evaluation to alpha): scores are logits, so what a piece adds depends on where the
            // evaluation stands, and no margin bounds it. A Chariot recaptured at -1325 was worth
            // 1965, not 900 + 260; skipping it made one move at least 33 under one window and at
            // most -1325 under another, and the search lost the best move at the root from depth
            // 7 on. It saved 0.06% of the nodes; without it, +5 Elo in 10,000 games at 5,000 nodes.
            if !in_jiang {
                let victim = self.pos.board().piece(mv.to()).map_or(0, |p| self.value(p));
                // With no chance nodes left, a dark piece only takes a piece worth taking, and
                // its outcomes are scored by evaluation alone.
                if dark && budget == 0 && (self.p.qs_dark == 0 || victim < self.p.qs_dark) {
                    continue;
                }
                // Taking a piece worth at least the one that takes it cannot lose material.
                let mover = self.pos.board().piece(mv.from()).map_or(0, |p| self.value(p));
                if victim < mover && self.see(mv) < 0 {
                    continue;
                }
            }
            let value = if dark {
                let next = if budget == 0 {
                    Next::Static
                } else {
                    Next::Quiescence { budget: budget - 1 }
                };
                self.chance(mv, alpha, beta, ply, next, PV)
            } else {
                let (reveal, told) = self.known_outcome(mv);
                self.descend(mv, reveal, told, alpha, beta, ply, Next::Quiescence { budget }, PV)
            };
            if self.stopped {
                return DRAW;
            }
            if value > best {
                best = value;
                if value > alpha {
                    best_move = Some(mv);
                    if PV {
                        self.update_pv(ply, mv);
                    }
                    if value >= beta {
                        break;
                    }
                    alpha = value;
                }
            }
        }
        if best == -INFINITE {
            // In jiang, with every evasion skipped: cannot happen, but stay safe.
            return mated_in(ply);
        }
        let bound = Bound::of(best, beta, PV && best_move.is_some());
        self.shared.tt.store(key, best_move, to_tt(best, ply), eval, 0, bound);
        best
    }

    #[inline(always)]
    fn update_pv(&mut self, ply: usize, mv: Move) {
        self.pv[ply][ply] = mv;
        let child_len = self.pv_len[ply + 1].max(ply + 1);
        let (head, tail) = self.pv.split_at_mut(ply + 1);
        head[ply][ply + 1..child_len].copy_from_slice(&tail[0][ply + 1..child_len]);
        self.pv_len[ply] = child_len;
    }
}
