//! The root: iterative deepening over the moves the rules allow, until a limit is reached.

use jieqi_core::{Move, MoveCode, MoveList, PieceType, forbidden};
use jieqi_engine_kit::search::Limits;

use super::ordering::Ranked;
use super::tree::Next;
use super::{Frame, Searcher};
use crate::score::*;
use crate::search::pace::Pace;

/// The deepest iteration, a little short of the deepest ply.
const MAX_DEPTH: i32 = MAX_PLY as i32 - 10;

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
    /// The last score it had in an earlier iteration.
    pub prev_score: Score,
    /// The line it leads to, the move itself first.
    pub pv: Vec<Move>,
    /// The values of its outcomes, for a move by a dark piece, when asked for.
    pub reveals: Vec<Reveal>,
    /// The nodes searched below it, in all iterations.
    pub nodes: u64,
}

impl RootMove {
    fn new(mv: Move) -> RootMove {
        RootMove {
            mv,
            score: -INFINITE,
            prev_score: -INFINITE,
            pv: vec![mv],
            reveals: Vec::new(),
            nodes: 0,
        }
    }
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

impl Searcher {
    /// Searches the root position within `limits`. The main thread is the one with a `report`,
    /// which is called after every completed iteration.
    pub fn think(
        &mut self,
        limits: &Limits,
        mut report: Option<&mut dyn FnMut(&Iteration)>,
    ) -> Option<Iteration> {
        // One thread can keep to a number of nodes exactly.
        let node_limit = limits.nodes.filter(|_| self.shared.threads == 1);
        self.begin(self.timed(limits), report.is_some(), node_limit);
        self.frames.fill(Frame::EMPTY);
        if self.p.hist_keep < 100 {
            self.hist.fade(self.p.hist_keep);
        }
        // The first iteration takes the moves in the order of a static guess.
        self.frames[0].attacked = self.attacks_on_us();
        let mut ranked = Ranked::new();
        self.rank_moves(&self.allowed_root_moves(&limits.only), None, 0, &mut ranked);
        self.root_moves = ranked.sorted().map(RootMove::new).collect();
        if self.root_moves.is_empty() {
            return None;
        }
        self.pace = Pace::new(self.root_moves.len(), self.in_opening());

        let multipv = limits.candidates.clamp(1, self.root_moves.len());
        let mut last: Option<Iteration> = None;
        for depth in 1..=limits.depth.unwrap_or(MAX_DEPTH).clamp(1, MAX_DEPTH) {
            self.root_depth = depth;
            for index in 0..multipv {
                self.aspiration(depth, index);
                if self.stopped {
                    break;
                }
            }
            if self.stopped
                && let Some(previous) = &last
            {
                // The moves this iteration searched before it was stopped are sorted with the
                // rest: one that beat the last iteration's best move did so at this depth.
                let best = &self.root_moves[0];
                if self.p.partial != 0
                    && multipv == 1
                    && best.mv != previous.moves[0].mv
                    && best.score > -INFINITE
                {
                    last = Some(self.iteration(depth - 1));
                }
                break;
            }
            if limits.candidates > 0 && !self.stopped && self.layout.is_none() {
                self.breakdowns(depth, multipv);
            }
            for root in &mut self.root_moves {
                if root.score > -INFINITE {
                    root.prev_score = root.score;
                }
            }
            // A search stopped in its first iteration still has to answer.
            let completed = if self.stopped { depth - 1 } else { depth };
            let iteration = self.iteration(completed.max(1));
            self.publish_nodes();
            if let Some(report) = &mut report {
                report(&iteration);
            }
            let best = &iteration.moves[0];
            self.pace.iteration(best.mv, ev(best.score), best.nodes as f64 / self.nodes as f64);
            // A proven result needs no deeper search unless asked for.
            let proven =
                kill_moves(best.score).is_some_and(|n| depth >= 6 && depth > 2 * n.abs() + 2);
            last = Some(iteration);
            if self.stopped || self.time_is_up() || proven && !limits.infinite {
                break;
            }
        }
        self.publish_nodes();
        last
    }

    /// The root moves as they stand after an iteration of this depth.
    fn iteration(&self, depth: i32) -> Iteration {
        Iteration { depth, seldepth: self.seldepth, moves: self.root_moves.clone() }
    }

    /// Searches the root move at `index` (and the ones after it) to `depth` in a window around
    /// its last score, widened until the score falls inside, and keeps the root moves sorted.
    fn aspiration(&mut self, depth: i32, index: usize) {
        let prev = self.root_moves[index].prev_score;
        let mut delta = self.p.asp_delta;
        let (mut alpha, mut beta) = if depth >= 4 && prev.abs() < EVAL_MAX && !self.exact() {
            (prev - delta, prev + delta)
        } else {
            (-INFINITE, INFINITE)
        };
        loop {
            let value = self.root_search(alpha, beta, depth, index);
            self.root_moves[index..].sort_by_key(|root| -root.score);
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
        self.root_moves[..=index].sort_by_key(|root| -root.score);
    }

    /// The value of the best root move from `index` on.
    fn root_search(&mut self, mut alpha: Score, beta: Score, depth: i32, index: usize) -> Score {
        let mut best = -INFINITE;
        for i in index..self.root_moves.len() {
            let mv = self.root_moves[i].mv;
            let new_depth = depth - 1;
            let before = self.nodes;
            self.best_lines[1].clear();
            let value = if i == index {
                self.child::<true>(mv, alpha, beta, new_depth, 0, false)
            } else {
                let r = i32::from(depth >= 4 && i > index + 3 && !self.exact());
                let mut v = self.child::<false>(mv, alpha, alpha + 1, new_depth - r, 0, true);
                if v > alpha && r > 0 {
                    v = self.child::<false>(mv, alpha, alpha + 1, new_depth, 0, false);
                }
                if v > alpha && v < beta {
                    v = self.child::<true>(mv, alpha, beta, new_depth, 0, false);
                }
                v
            };
            let root = &mut self.root_moves[i];
            root.nodes += self.nodes - before;
            if self.stopped {
                break;
            }
            if i == index || value > alpha {
                root.score = value;
                root.pv.truncate(1);
                root.pv.extend_from_slice(&self.best_lines[1]);
            } else {
                root.score = -INFINITE;
            }
            best = best.max(value);
            alpha = alpha.max(value);
            if value >= beta {
                break;
            }
        }
        best
    }

    /// The exact value of every outcome of the best `count` root moves, for the reveal
    /// breakdowns of the engine protocol.
    fn breakdowns(&mut self, depth: i32, count: usize) {
        for i in 0..count {
            let mv = self.root_moves[i].mv;
            let mut reveals = Vec::new();
            if self.is_open(mv) {
                // Each is asked about by itself, so none of them counts as lucky.
                self.frames[0].luck = 0;
                let pool = self.pos.pool(self.pos.turn());
                for (identity, count) in pool.iter() {
                    let code = MoveCode::revealing(mv, identity);
                    let next = Next::Search { depth: depth - 1, cut_node: false };
                    let score = self.descend(code, -INFINITE, INFINITE, 0, next, true);
                    if self.stopped {
                        return;
                    }
                    reveals.push(Reveal { identity, count, total: pool.size(), score });
                }
                reveals.sort_by_key(|reveal| (-(reveal.count as i32), -reveal.score));
            }
            self.root_moves[i].reveals = reveals;
        }
    }

    /// The value of every move the root may play from a shallow search, the move itself and
    /// the quiescence search after it, for choosing a random good move; `None` if that would
    /// take more than `nodes` nodes.
    pub fn shallow_values(&mut self, nodes: u64) -> Option<Vec<(Move, Score)>> {
        self.begin(Limits::default(), false, Some(nodes));
        self.root_depth = 1;
        let moves = self.allowed_root_moves(&[]);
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

    /// The legal moves of the root but those the repetition rules forbid (rule 9.8), and only
    /// those of `only` if there are any there.
    fn allowed_root_moves(&self, only: &[Move]) -> MoveList {
        let board = self.pos.board();
        let mut allowed = MoveList::new();
        for &mv in &board.legal_moves() {
            if (only.is_empty() || only.contains(&mv))
                && forbidden(board, &self.root_stretch, mv).is_none()
            {
                allowed.push(mv);
            }
        }
        allowed
    }

    /// Whether the game is in its opening, as far as the clock goes: more search is worth little
    /// there.
    fn in_opening(&self) -> bool {
        self.pos.board().dark().count() > 15
    }

    /// The limits with the time spent where the search's parameters want it.
    pub(super) fn timed(&self, limits: &Limits) -> Limits {
        let mut limits = limits.clone();
        let part = |ms: u64, of: i32, all: u64| (ms * of.max(0) as u64 / all).max(1);
        if limits.fixed_time {
            limits.soft_ms = limits.hard_ms.map(|hard| part(hard, self.p.fixed_soft, 1000));
        } else {
            let percent = match self.pos.board().dark().count() {
                0..=4 => self.p.clock_late,
                _ if self.in_opening() => self.p.clock_opening,
                _ => self.p.clock_middle,
            };
            limits.soft_ms = limits.soft_ms.map(|soft| part(soft, percent, 100));
            // The hard limit keeps the clock's reserve: it may fall, but not rise.
            limits.hard_ms = limits.hard_ms.map(|hard| part(hard, percent.min(100), 100));
        }
        limits
    }

    /// Whether there is no time for another iteration.
    fn time_is_up(&self) -> bool {
        if !self.main || self.limits.infinite {
            return false;
        }
        match self.limits.soft_ms {
            Some(soft) if self.limits.fixed_time => self.elapsed() >= soft,
            Some(soft) => {
                self.elapsed() as f64 >= soft as f64 * self.pace.factor(self.nodes, &self.p)
            }
            None => false,
        }
    }
}
