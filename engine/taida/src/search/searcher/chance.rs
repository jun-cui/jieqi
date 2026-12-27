//! Chance nodes: the value of a move by a dark piece.
//!
//! A move by a dark piece has as many outcomes as the mover's pool has identities, each as
//! likely as its share of the pool (spec 8). Its value is the average of the outcomes' values,
//! weighted by their probability, taken on expected scores (see [`crate::score`]). Proven results
//! need care: an average is only a proven win when every outcome is, and its distance is then
//! the longest of theirs.
//!
//! Alpha-beta asks of each node whether its value lies below, inside or above a window. A chance
//! node answers that with as little work as it can, keeping a lower and an upper bound on every
//! outcome's expected score (0 and 1 before it is searched). After each search the bounds are
//! added up: when the weighted sum of lower bounds reaches the top of the window, or that of the
//! upper bounds the bottom, the node is decided.
//!
//! 1. Each outcome is searched once, most likely first. In a zero-width window, the usual case,
//!    each is searched with the node's own window, which settles cheaply whether it lies above or
//!    below. In a wider window the outcome is searched with the window that would decide the node
//!    given the bounds of the others (Ballard's Star1), so the first outcome is searched exactly.
//!    In the quiescence search, whose outcomes are only evaluated, this is all.
//! 2. The scores that came back from a zero-width window put the average on one side of it. The
//!    outcomes that lie on the other are searched again, to show that they do not outweigh that.
//! 3. If the node is still open, the outcome with the most uncertain weight is searched again with
//!    the Star1 window. A result outside that window decides the node; one inside makes the
//!    outcome exact. This ends after at most one search per outcome.
//!
//! Before all this, a reveal of a few plies whose outcomes look bad enough at a glance, on
//! average, fails low without a search.
//!
//! The capture of a dark piece is not branched on. Who captures it is told its identity, but the
//! search keeps it in the pool as if neither side were told, which is exact for that knowledge
//! (spec 8, theorem 2) and only leaves out what the capturer would learn.

use std::mem;

use jieqi_core::{Move, MoveCode, PieceType, Pool};

use super::Searcher;
use super::tree::Next;
use crate::score::*;
use crate::search::tt::Bound;

impl Searcher {
    /// The value of a move by a dark piece: the average over what it turns out to be.
    pub(super) fn chance(
        &mut self,
        mv: Move,
        alpha: Score,
        beta: Score,
        ply: usize,
        next: Next,
        pv: bool,
    ) -> Score {
        let pool = self.pos.pool(self.pos.turn());
        let mut node = Chance::new(mv, pool, alpha, beta, ply, next);
        if node.len == 1 {
            return self.outcome(&node, 0, alpha, beta, pv);
        }

        // Asked about proven results alone, wins or losses, it is one only if every outcome is,
        // and then the longest of them.
        for (sign, bar) in [(1, alpha), (-1, -beta)] {
            if bar >= MATE_BAND {
                let mut longest = INFINITE;
                for i in 0..node.len {
                    let v = sign * self.outcome(&node, i, alpha, beta, pv && i == 0);
                    if self.stopped {
                        return DRAW;
                    }
                    if v <= bar {
                        return sign * if is_win(v) { v } else { EVAL_MAX };
                    }
                    longest = longest.min(v);
                }
                return sign * longest;
            }
        }

        if let Next::Search { depth, cut_node } = next
            && !self.exact()
        {
            if (2..=self.p.reveal_depth).contains(&depth) && beta - alpha == 1 {
                let mut average = 0.0;
                for i in 0..node.len {
                    average += node.outcomes[i].p * ev(self.glance(&node, i));
                }
                let most = average + f64::from(self.p.reveal_margin) / 1000.0;
                if most <= node.ev_alpha {
                    return fail_low(most, alpha);
                }
            }
            // Every outcome but the most likely is searched a ply less deep. In the main search a
            // reveal is a chance node with up to six outcomes, nearly all of the opening is
            // reveals, and searching each outcome to the full depth spent most of the nodes on the
            // unlikely ones: without this the search is 37 Elo weaker at 5,000 nodes.
            if depth >= 1 {
                let depth = depth - 1 - i32::from(depth >= self.p.chance_deep);
                for outcome in &mut node.outcomes[1..] {
                    outcome.next = Next::Search { depth, cut_node };
                }
            }
        }

        let score = self.average(&mut node, matches!(next, Next::Static), pv);
        if pv {
            // The line to show is that of the most likely outcome, which the others overwrote.
            self.best_lines[ply + 1] = node.line;
        }
        score
    }

    /// The value of a chance node with several outcomes. `estimate`: whether that of its outcomes'
    /// first values will do.
    fn average(&mut self, node: &mut Chance, estimate: bool, pv: bool) -> Score {
        let zero_width = !pv && node.beta - node.alpha == 1;
        for i in 0..node.len {
            let window = if zero_width { (node.alpha, node.beta) } else { node.window(i) };
            // What the table knows of the next outcome can load while this one is searched.
            if i + 1 < node.len {
                self.shared.tt.prefetch(self.pos.key_after(node.code(i + 1)));
            }
            let decided = self.probe(node, i, window, pv && i == 0);
            if pv && i == 0 {
                node.line = mem::take(&mut self.best_lines[node.ply + 1]);
            }
            if let Some(score) = decided {
                return score;
            }
        }
        if estimate {
            return node.proven().unwrap_or_else(|| from_ev(node.sum(|o| ev(o.value))));
        }

        // If the scores put the average above the window, try to show with zero-width windows
        // that the outcomes that came back low are not low enough to pull it under, giving each a
        // share of the margin; and the other way round.
        if zero_width {
            let average = node.sum(|o| ev(o.value));
            let above = average >= node.ev_beta;
            // The bound that an outcome on the other side has.
            let bound = |o: &Outcome| {
                let (bound, none) = if above { (o.hi, 1.0) } else { (o.lo, 0.0) };
                (bound != none && !o.is_known()).then_some(bound)
            };
            let open = node.sum(|o| f64::from(u8::from(bound(o).is_some())));
            let margin = if above { average - node.ev_beta } else { node.ev_alpha - average };
            let share = margin.max(0.0) / open;
            for i in 0..node.len {
                let Some(bound) = bound(&node.outcomes[i]) else { continue };
                let bar = if above { bound - share } else { bound + share };
                let bar = ceil_score(bar.clamp(ev(-EVAL_MAX + 1), ev(EVAL_MAX - 1)));
                if let Some(score) = self.probe(node, i, (bar - 1, bar), false) {
                    return score;
                }
            }
        }

        while let Some(i) = node.most_uncertain() {
            let (low, high) = node.window(i);
            if let Some(score) = self.probe(node, i, (low, high), pv) {
                return score;
            }
            // Outside its window the outcome decides the node; only rounding can leave it open.
            let value = node.outcomes[i].value;
            if value <= low {
                return node.fail_low();
            }
            if value >= high {
                return node.fail_high();
            }
        }
        node.known()
    }

    /// Searches an outcome of a chance node in a window, and gives the node's score if what is
    /// known then decides it.
    fn probe(
        &mut self,
        node: &mut Chance,
        i: usize,
        (low, high): (Score, Score),
        pv: bool,
    ) -> Option<Score> {
        // The bounds of the others decide the node; only rounding can have left it open.
        if low >= INFINITE {
            return Some(node.fail_low());
        }
        if high <= -INFINITE {
            return Some(node.fail_high());
        }
        let value = self.outcome(node, i, low, high, pv && high - low > 1);
        if self.stopped {
            return Some(DRAW);
        }
        node.outcomes[i].record(value, low, high);
        node.decide()
    }

    /// The value of an outcome of a chance node.
    #[inline(always)]
    fn outcome(&mut self, node: &Chance, i: usize, alpha: Score, beta: Score, pv: bool) -> Score {
        self.descend(node.code(i), alpha, beta, node.ply, node.outcomes[i].next, pv)
    }

    /// The value of an outcome of a chance node at a glance: what the table knows of it, or else
    /// its static evaluation, which the table then keeps.
    #[inline(always)]
    fn glance(&mut self, node: &Chance, i: usize) -> Score {
        let code = node.code(i);
        let key = self.pos.key_after(code);
        if let Some(e) = self.shared.tt.probe(key)
            && e.eval != NONE
        {
            return -e.estimate(node.ply + 1);
        }
        let undo = self.make(code, node.ply);
        self.nodes += 1;
        let board = self.pos.board();
        let value = if !board.has_legal_move() {
            mated_in(node.ply + 1)
        } else if board.is_under_jiang(self.pos.turn()) {
            self.evaluate()
        } else {
            let eval = self.evaluate();
            // With a bound that says nothing.
            self.shared.tt.store(key, None, mated_in(0), eval, -1, Bound::Lower);
            eval
        };
        self.unmake(undo);
        -value
    }
}

/// An outcome of a reveal, and what is known of its value.
#[derive(Clone, Copy)]
struct Outcome {
    identity: PieceType,
    /// How likely it is.
    p: f64,
    /// What follows it.
    next: Next,
    /// Bounds on its expected score.
    lo: f64,
    hi: f64,
    /// The score that its last search returned.
    value: Score,
}

impl Outcome {
    /// Whether its expected score is known, not just bounded.
    #[inline(always)]
    fn is_known(&self) -> bool {
        self.hi <= self.lo
    }

    /// Takes in the score that a search in the window `alpha..beta` returned.
    fn record(&mut self, value: Score, alpha: Score, beta: Score) {
        let bound = ev(value).min(self.hi).max(self.lo);
        if value <= alpha {
            self.hi = bound;
        } else if value >= beta {
            self.lo = bound;
        } else {
            (self.lo, self.hi) = (ev(value), ev(value));
        }
        self.value = value;
    }
}

/// A chance node with the window it is searched in.
struct Chance {
    mv: Move,
    ply: usize,
    /// The first `len` are its outcomes, the most likely first.
    outcomes: [Outcome; PieceType::IDENTITIES.len()],
    len: usize,
    alpha: Score,
    beta: Score,
    /// The expected scores that the window's ends stand for.
    ev_alpha: f64,
    ev_beta: f64,
    /// The best line after the most likely outcome, in a node on the main line.
    line: Vec<Move>,
}

impl Chance {
    /// The node of the move `mv` by a dark piece of the side with this pool.
    fn new(mv: Move, pool: Pool, alpha: Score, beta: Score, ply: usize, next: Next) -> Chance {
        let nothing =
            Outcome { identity: PieceType::Soldier, p: 0.0, next, lo: 0.0, hi: 1.0, value: DRAW };
        let mut outcomes = [nothing; PieceType::IDENTITIES.len()];
        let mut len = 0;
        for (identity, count) in pool.iter() {
            let p = f64::from(count) / f64::from(pool.size());
            outcomes[len] = Outcome { identity, p, ..nothing };
            len += 1;
        }
        debug_assert!(len > 0, "a dark piece with an empty pool");
        outcomes[..len].sort_by(|a, b| b.p.total_cmp(&a.p));
        let (ev_alpha, ev_beta) = (ev(alpha), ev(beta));
        Chance { mv, ply, outcomes, len, alpha, beta, ev_alpha, ev_beta, line: Vec::new() }
    }

    fn outcomes(&self) -> &[Outcome] {
        &self.outcomes[..self.len]
    }

    /// The move with outcome `i`.
    #[inline(always)]
    fn code(&self, i: usize) -> MoveCode {
        MoveCode::revealing(self.mv, self.outcomes[i].identity)
    }

    /// The average of a number that each outcome has.
    #[inline(always)]
    fn sum(&self, of: impl Fn(&Outcome) -> f64) -> f64 {
        self.outcomes().iter().map(|o| o.p * of(o)).sum()
    }

    /// The window of outcome `i` in which any result outside decides the node (Star1).
    fn window(&self, i: usize) -> (Score, Score) {
        let (mut lo, mut hi) = (0.0, 0.0);
        for (_, other) in self.outcomes().iter().enumerate().filter(|&(j, _)| j != i) {
            lo += other.p * other.lo;
            hi += other.p * other.hi;
        }
        let p = self.outcomes[i].p;
        (floor_score((self.ev_alpha - hi) / p), ceil_score((self.ev_beta - lo) / p))
    }

    /// The outcome whose uncertainty weighs most, if any is open.
    fn most_uncertain(&self) -> Option<usize> {
        let weight = |i: usize| self.outcomes[i].p * (self.outcomes[i].hi - self.outcomes[i].lo);
        (0..self.len)
            .filter(|&i| !self.outcomes[i].is_known())
            .max_by(|&a, &b| weight(a).total_cmp(&weight(b)))
    }

    /// The node's score if what is known decides it: its value once every outcome is known,
    /// or a bound once the bounds clear the window.
    fn decide(&self) -> Option<Score> {
        if self.outcomes().iter().all(Outcome::is_known) {
            Some(self.known())
        } else if self.sum(|o| o.lo) >= self.ev_beta {
            Some(self.fail_high())
        } else if self.sum(|o| o.hi) <= self.ev_alpha {
            Some(self.fail_low())
        } else {
            None
        }
    }

    /// The node's value once every outcome is known.
    fn known(&self) -> Score {
        self.proven().unwrap_or_else(|| from_ev(self.sum(|o| o.lo)))
    }

    /// The longest of the outcomes' scores if all are proven wins, or all proven losses.
    fn proven(&self) -> Option<Score> {
        let scores = self.outcomes().iter().map(|o| o.value);
        if scores.clone().all(is_win) {
            scores.min()
        } else if scores.clone().all(is_loss) {
            scores.max()
        } else {
            None
        }
    }

    /// The node's score at or above the top of its window.
    fn fail_high(&self) -> Score {
        floor_score(self.sum(|o| o.lo)).min(EVAL_MAX).max(self.beta)
    }

    /// The node's score at or below the bottom of its window.
    fn fail_low(&self) -> Score {
        fail_low(self.sum(|o| o.hi), self.alpha)
    }
}

/// The score of a chance node at or below alpha, with this upper bound on its expected score.
#[inline(always)]
fn fail_low(upper: f64, alpha: Score) -> Score {
    ceil_score(upper).max(-EVAL_MAX).min(alpha)
}
