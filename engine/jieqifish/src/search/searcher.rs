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
    Layout, MOVE_LIMIT, Move, MoveList, Moves, PieceType, Point, Side, Undo, Verdict, forbidden,
    span_verdict,
};

use super::history::{Histories, kind};
use super::tt::{Bound, NO_EVAL};
use super::{Limits, Shared};
use ordering::pick;

use crate::nnue::{AccumulatorStack, Network, output_to_score};
use crate::pos::{Pos, PosUndo};
use crate::score::*;

/// How many chance nodes one line of the quiescence search may open for captures by dark pieces.
/// None: in the opening nearly every position has several, each with six outcomes, and opening
/// them (even only for captures of a revealed Chariot, Cannon or Horse) cost several times the
/// nodes without winning games at equal time. The main search sees them.
const QS_CHANCE_BUDGET: u8 = 0;

/// The score of a game won or lost by the repetition rules: certain, but not a kill.
const RULE_WIN: Score = 7_000;

/// Late-move pruning: at depth `d` a node skips the quiet moves that come after its first
/// `(LATE_MOVES + d²) / 2` moves, or after twice as many while its evaluation improves. With 3,
/// as it was (2 moves at depth 1), the search was 54 Elo weaker at 5,000 nodes; 24 and 32 did
/// equally well, 48 worse. A Jieqi position has many pieces with many moves, dark ones above
/// all, and the order the histories give them is far from sure.
const LATE_MOVES: i32 = 24;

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
}

const EMPTY_FRAME: Frame =
    Frame { eval: NONE, mv: None, piece: 0, to: Point::from_index(0).unwrap(), killers: [None; 2] };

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
    /// Searches every move to the full depth without pruning, extensions or quiescence, so that
    /// tests can compare it with plain expectimax.
    exact: bool,
}

impl Searcher {
    /// A search thread with a network and the state it shares with other threads.
    pub fn new(net: Arc<Network>, shared: Arc<Shared>) -> Searcher {
        let mut lmr = vec![[0i32; 64]; 64];
        for (depth, row) in lmr.iter_mut().enumerate().skip(1) {
            for (count, r) in row.iter_mut().enumerate().skip(1) {
                *r = (0.5 + (depth as f64).ln() * (count as f64).ln() / 2.25) as i32;
            }
        }
        let start = jieqi_core::Position::start();
        let general = start.board().general(Side::Red);
        Searcher {
            pos: Pos::new(&start),
            layout: None,
            net,
            shared,
            acc: AccumulatorStack::new(),
            hist: Histories::new(),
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
            exact: false,
        }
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

    /// Forgets everything learned in earlier searches, for a new game.
    pub fn clear(&mut self) {
        self.hist.clear();
    }

    /// Lets what earlier searches learned count for less, between moves of a game.
    pub fn age(&mut self) {
        self.hist.age();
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
        self.pos = Pos::new(position);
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
        self.limits = limits;
        self.main = main;
        self.start = Instant::now();
        self.nodes = 0;
        self.published = 0;
        self.stopped = false;
        self.seldepth = 0;
        self.node_limit =
            if self.shared.threads() == 1 { limits.nodes.unwrap_or(u64::MAX) } else { u64::MAX };
        self.frames.fill(EMPTY_FRAME);
        // The first iteration takes the moves in the order of a static guess.
        let moves = self.allowed_root_moves();
        let mut scores = [0i32; MoveList::CAPACITY];
        self.score_moves(&moves, None, 0, &mut scores);
        let mut order: Vec<(Move, i32)> = moves.iter().copied().zip(scores).collect();
        order.sort_by_key(|&(_, s)| -s);
        self.root_moves = order
            .into_iter()
            .map(|(mv, _)| RootMove {
                mv,
                score: -INFINITE,
                prev_score: -INFINITE,
                pv: vec![mv],
                reveals: Vec::new(),
            })
            .collect();
        if self.root_moves.is_empty() {
            return None;
        }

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
        let mut delta = 36;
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

    fn time_up_for_next_iteration(&self) -> bool {
        if !self.main || self.limits.infinite {
            return false;
        }
        match self.limits.soft_ms {
            Some(soft) => self.start.elapsed().as_millis() as u64 >= soft,
            None => false,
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
            if self.stopped {
                break;
            }
            let rm = &mut self.root_moves[i];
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
        if self.nodes & 511 == 0 {
            self.check_limits();
        }
        self.stopped
    }

    #[cold]
    fn check_limits(&mut self) {
        self.publish_nodes();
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
            && self.start.elapsed().as_millis() as u64 >= hard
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
        let piece = self.pos.mover(mv);
        self.acc.push(self.pos.board(), self.pos.pools(), self.pos.limit(), mv, reveal, told);
        let frame = &mut self.frames[ply];
        frame.mv = Some(mv);
        frame.piece = kind(piece);
        frame.to = mv.to();
        let key = self.pos.board().key();
        let undo = self.pos.make(mv, reveal, told);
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

    #[inline(always)]
    fn extension(&self, ply: usize) -> i32 {
        if self.exact {
            return 0;
        }
        let gives_jiang = self.pos.board().is_under_jiang(self.pos.turn());
        i32::from(gives_jiang && (ply as i32) < 2 * self.root_depth)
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
        let value = match next {
            Next::Search { depth, cut_node } => {
                let depth = depth + self.extension(ply);
                if pv {
                    -self.search::<true>(-beta, -alpha, depth, ply + 1, false)
                } else {
                    -self.search::<false>(-beta, -alpha, depth, ply + 1, cut_node)
                }
            }
            Next::Quiescence { budget } => {
                if pv {
                    -self.qsearch::<true>(-beta, -alpha, ply + 1, budget)
                } else {
                    -self.qsearch::<false>(-beta, -alpha, ply + 1, budget)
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

    fn search<const PV: bool>(
        &mut self,
        mut alpha: Score,
        mut beta: Score,
        mut depth: i32,
        ply: usize,
        cut_node: bool,
    ) -> Score {
        if depth <= 0 && !self.exact {
            return self.qsearch::<PV>(alpha, beta, ply, QS_CHANCE_BUDGET);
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
        let in_jiang = self.pos.board().is_under_jiang(us);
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
        if !PV
            && !self.exact
            && let Some(e) = entry
            && e.depth >= depth
            && let Some(score) = e.cutoff(ply, alpha, beta)
        {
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
        let improving = !in_jiang
            && ply >= 2
            && self.frames[ply - 2].eval != NONE
            && eval > self.frames[ply - 2].eval;

        if !PV && !self.exact && !in_jiang && eval < MATE_BAND && eval > -MATE_BAND {
            // Reverse futility: far enough above beta that a shallow search will not fall back
            // (80 a ply rather than 110: +12 Elo in 12,000 games at 5,000 nodes). Not when beta
            // says the side is being killed: an evaluation cannot refute a kill, and the cut
            // would hide a quicker one from the side that has it. Nor when the side stands to
            // lose more than its lead, to a trapped piece or to two attacked at once: what an
            // evaluation misjudges most. In a 2026-12-04 game it gave +765 to a side whose
            // Chariot was trapped, and the cut made the best move at the root (General takes
            // Horse, 75%) look lost from depth 11 on. This check: +5 Elo in 6,000 games at 5,000
            // nodes; skipping the cut whenever a piece was attacked lost over 20.
            let lead = eval - 80 * (depth - improving as i32) - beta;
            if depth <= 6 && beta > -MATE_BAND && lead >= 0 && !self.loses_more_than(us, lead) {
                return eval;
            }
            // Null move: if passing is still good enough, moving is too.
            if depth >= 3
                && eval >= beta
                && ply > 0
                && self.frames[ply - 1].mv.is_some()
                && beta > -MATE_BAND
                && self.pos.has_attackers(us)
            {
                let r = 3 + depth / 3 + ((eval - beta) / 300).min(3);
                self.make_null(ply);
                let v = -self.search::<false>(-beta, -beta + 1, depth - r, ply + 1, !cut_node);
                self.unmake_null();
                if self.stopped {
                    return DRAW;
                }
                if v >= beta {
                    return if v >= MATE_BAND { beta } else { v };
                }
            }
        }

        if !self.exact && depth >= 4 && tt_move.is_none() && (PV || cut_node) {
            depth -= 1;
        }

        let mut moves = MoveList::new();
        self.pos.board().generate(Moves::All, &mut moves);
        if moves.is_empty() {
            return mated_in(ply);
        }
        let mut scores = [0i32; MoveList::CAPACITY];
        self.score_moves(&moves, tt_move, ply, &mut scores);
        let len = moves.len();

        let mut best = -INFINITE;
        let mut best_move = None;
        let mut quiets = [None; 32];
        let mut n_quiets = 0;
        let mut captures = [None; 16];
        let mut n_captures = 0;
        let mut count = 0usize;
        let has_attackers = self.pos.has_attackers(us);
        for i in 0..len {
            let mv = pick(&mut moves, &mut scores, i, len);
            count += 1;
            let captured = self.pos.board().piece(mv.to());
            let quiet = captured.is_none();
            let killer = self.frames[ply].killers.contains(&Some(mv));

            if !self.exact && best > -MATE_BAND && has_attackers && !in_jiang && quiet && !killer {
                // Late moves at low depth rarely matter.
                if depth <= 6
                    && count > (LATE_MOVES + depth * depth) as usize / (2 - improving as usize)
                {
                    continue;
                }
                // Neither do quiet moves that would need a large swing to reach alpha, unless
                // alpha is a kill already found: a quiet move may kill sooner.
                if depth <= 5
                    && eval != NONE
                    && alpha < MATE_BAND
                    && eval + 140 + 110 * depth <= alpha
                {
                    continue;
                }
            }

            let new_depth = depth - 1;
            let value = if count == 1 {
                self.child::<PV>(mv, alpha, beta, new_depth, ply, !PV && !cut_node)
            } else {
                let mut r = 0;
                if !self.exact && depth >= 3 && count > 1 + 2 * PV as usize && (quiet || cut_node) {
                    r = self.lmr[(depth as usize).min(63)][count.min(63)];
                    r += cut_node as i32;
                    r -= PV as i32;
                    r -= improving as i32;
                    r -= killer as i32;
                    if quiet {
                        r -= (self.hist.quiet(us, mv) / 6000).clamp(-2, 2);
                    }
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
                        self.reward(ply, mv, depth, &quiets[..n_quiets], &captures[..n_captures]);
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
        let bound = Bound::of(best, beta, PV && best_move.is_some());
        self.shared.tt.store(key, best_move.or(tt_move), to_tt(best, ply), eval, depth, bound);
        best
    }

    fn qsearch<const PV: bool>(
        &mut self,
        mut alpha: Score,
        beta: Score,
        ply: usize,
        budget: u8,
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
        let us = self.pos.turn();
        let in_jiang = self.pos.board().is_under_jiang(us);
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
            if best >= beta {
                if entry.is_none() {
                    self.shared.tt.store(key, None, to_tt(best, ply), eval, -1, Bound::Lower);
                }
                return best;
            }
            alpha = alpha.max(best);
        }

        let mut moves = MoveList::new();
        let kind_of_moves = if in_jiang { Moves::All } else { Moves::Captures };
        self.pos.board().generate(kind_of_moves, &mut moves);
        if in_jiang && moves.is_empty() {
            return mated_in(ply);
        }
        let mut scores = [0i32; MoveList::CAPACITY];
        self.score_moves(&moves, entry.and_then(|e| e.mv), ply, &mut scores);
        let len = moves.len();
        let mut best_move = None;
        for i in 0..len {
            let mv = pick(&mut moves, &mut scores, i, len);
            let dark = self.layout.is_none() && self.pos.board().is_dark(mv.from());
            // No delta pruning (skipping a capture whose victim's value cannot lift the
            // evaluation to alpha): scores are logits, so what a piece adds depends on where the
            // evaluation stands, and no margin bounds it. A Chariot recaptured at -1325 was worth
            // 1965, not 900 + 260; skipping it made one move at least 33 under one window and at
            // most -1325 under another, and the search lost the best move at the root from depth
            // 7 on. It saved 0.06% of the nodes; without it, +5 Elo in 10,000 games at 5,000 nodes.
            if !in_jiang {
                if dark && budget == 0 {
                    continue;
                }
                // Taking a piece worth at least the one that takes it cannot lose material.
                let victim = self.pos.board().piece(mv.to()).map_or(0, |p| self.value(p));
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
