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
//! outcome's expected score (0 and 1 before it is searched):
//!
//! 1. Each outcome is searched once, most likely first. In a zero-width window, the usual case,
//!    each is searched with the node's own window, which settles cheaply whether it lies above or
//!    below. In a wider window the outcome is searched with the window that would decide the node
//!    given the bounds of the others (Ballard's Star1), so the first outcome is searched exactly.
//! 2. After each search the bounds are added up. When the weighted sum of lower bounds reaches the
//!    top of the window, or that of the upper bounds the bottom, the node is decided.
//! 3. If it is still open, the outcome with the most uncertain weight is searched again with the
//!    Star1 window. A result outside that window decides the node; one inside makes the outcome
//!    exact. This ends after at most one search per outcome.
//!
//! Before all this, a reveal of a few plies whose outcomes look bad enough at a glance, on
//! average, fails low without a search.
//!
//! The capture of a dark piece is not branched on. Who captures it is told its identity, but the
//! search keeps it in the pool as if neither side were told, which is exact for that knowledge
//! (spec 8, theorem 2) and only leaves out what the capturer would learn.

use jieqi_core::{Move, PieceType};

use super::{Next, Searcher};
use crate::score::*;
use crate::search::tt::{Bound, NO_EVAL};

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
        let total = pool.size();
        let mut outcomes = [(PieceType::Soldier, 0u32); 6];
        let mut n = 0;
        for (identity, count) in pool.iter() {
            outcomes[n] = (identity, count);
            n += 1;
        }
        debug_assert!(n > 0, "a dark piece with an empty pool");
        if n == 0 {
            return DRAW;
        }
        outcomes[..n].sort_by_key(|&(_, count)| std::cmp::Reverse(count));
        if n == 1 {
            return self.descend(mv, Some(outcomes[0].0), None, alpha, beta, ply, next, pv);
        }

        // Asked whether it is a proven win at least this short: only if every outcome is.
        if alpha >= MATE_BAND {
            let mut worst = INFINITE;
            for (i, &(identity, _)) in outcomes[..n].iter().enumerate() {
                let v =
                    self.descend(mv, Some(identity), None, alpha, beta, ply, next, pv && i == 0);
                if self.stopped {
                    return DRAW;
                }
                if v <= alpha {
                    return if is_win(v) { v } else { EVAL_MAX };
                }
                worst = worst.min(v);
            }
            return worst;
        }
        // Asked whether it is a proven loss: likewise.
        if beta <= -MATE_BAND {
            let mut best = -INFINITE;
            for (i, &(identity, _)) in outcomes[..n].iter().enumerate() {
                let v =
                    self.descend(mv, Some(identity), None, alpha, beta, ply, next, pv && i == 0);
                if self.stopped {
                    return DRAW;
                }
                if v >= beta {
                    return if is_loss(v) { v } else { -EVAL_MAX };
                }
                best = best.max(v);
            }
            return best;
        }

        let (ea, eb) = (ev(alpha), ev(beta));
        if let Next::Search { depth, .. } = next
            && (2..=self.p.reveal_depth).contains(&depth)
            && beta - alpha == 1
            && !self.exact
        {
            let mut sum = 0.0;
            for &(identity, count) in &outcomes[..n] {
                sum += f64::from(count) * ev(self.glance(mv, identity, ply));
            }
            let most = sum / f64::from(total) + f64::from(self.p.reveal_margin) / 1000.0;
            if most <= ea {
                return fail_low(most, alpha);
            }
        }

        // Every outcome but the most likely is searched a ply less deep. In the main search a
        // reveal is a chance node with up to six outcomes, nearly all of the opening is reveals,
        // and searching each outcome to the full depth spent most of the nodes on the unlikely
        // ones: without this the search is 37 Elo weaker at 5,000 nodes.
        let mut nexts = [next; 6];
        if let Next::Search { depth, cut_node } = next
            && depth >= 1
            && !self.exact
        {
            let less = 1 + i32::from(depth >= self.p.chance_deep);
            for later in &mut nexts[1..n] {
                *later = Next::Search { depth: depth - less, cut_node };
            }
        }
        let mut chance = Chance::new(&outcomes[..n], total);
        let mut saved: Option<Vec<Move>> = None;
        let quiescence = matches!(next, Next::Quiescence { .. } | Next::Static);

        for (i, &(identity, _)) in outcomes[..n].iter().enumerate() {
            // A wide window takes each outcome with the window that would decide the node given
            // what is known of the others (Star1); a zero-width one probes every outcome at it.
            let (ca, cb) =
                if pv || beta - alpha > 1 { chance.window(i, ea, eb) } else { (alpha, beta) };
            if ca >= INFINITE {
                return fail_low(chance.upper(), alpha);
            }
            if cb <= -INFINITE {
                return fail_high(chance.lower(), beta);
            }
            // What the table knows of the next outcome can load while this one is searched.
            if let Some(&(later, _)) = outcomes[..n].get(i + 1) {
                self.shared.tt.prefetch(self.pos.key_after(mv, Some(later), None));
            }
            let child_pv = pv && i == 0 && cb - ca > 1;
            let v = self.descend(mv, Some(identity), None, ca, cb, ply, nexts[i], child_pv);
            if self.stopped {
                return DRAW;
            }
            if child_pv {
                let len = self.pv_len[ply + 1];
                saved = Some(self.pv[ply + 1][ply + 1..len.max(ply + 1)].to_vec());
            }
            chance.record(i, v, ca, cb);
            if let Some(score) = chance.decide(ea, eb, alpha, beta) {
                return self.finish_chance(score, saved, ply);
            }
        }

        // The quiescence search is an estimate already: rather than pinning every outcome down,
        // it takes the outcomes' values as they came back, which there are mostly exact
        // evaluations of quiet positions.
        if quiescence {
            let score = chance.estimate();
            return self.finish_chance(score, saved, ply);
        }

        // The values the probes came back with are estimates of the outcomes. If they put the
        // average above the window, try to show with zero-width windows that the outcomes that
        // came back low are not low enough to pull it under, giving each a share of the margin;
        // and the other way round.
        if !pv && beta - alpha == 1 {
            let estimate: f64 = (0..n).map(|i| chance.p[i] * ev(chance.values[i])).sum();
            let high = estimate >= eb;
            let (slack, open) = if high {
                let open: f64 = (0..n)
                    .filter(|&i| !chance.done(i) && chance.hi[i] < 1.0)
                    .map(|i| chance.p[i])
                    .sum();
                (estimate - eb, open)
            } else {
                let open: f64 = (0..n)
                    .filter(|&i| !chance.done(i) && chance.lo[i] > 0.0)
                    .map(|i| chance.p[i])
                    .sum();
                (ea - estimate, open)
            };
            if open > 0.0 {
                let share = slack.max(0.0) / open;
                for (i, &(identity, _)) in outcomes[..n].iter().enumerate() {
                    if chance.done(i) {
                        continue;
                    }
                    let t = if high && chance.hi[i] < 1.0 {
                        chance.hi[i] - share
                    } else if !high && chance.lo[i] > 0.0 {
                        chance.lo[i] + share
                    } else {
                        continue;
                    };
                    let threshold = ceil_score(t.clamp(ev(-EVAL_MAX + 1), ev(EVAL_MAX - 1)));
                    let (ca, cb) = (threshold - 1, threshold);
                    let v = self.descend(mv, Some(identity), None, ca, cb, ply, nexts[i], false);
                    if self.stopped {
                        return DRAW;
                    }
                    chance.record(i, v, ca, cb);
                    if let Some(score) = chance.decide(ea, eb, alpha, beta) {
                        return self.finish_chance(score, saved, ply);
                    }
                }
            }
        }

        while let Some(k) = chance.most_uncertain() {
            let (ca, cb) = chance.window(k, ea, eb);
            if ca >= INFINITE {
                return fail_low(chance.upper(), alpha);
            }
            if cb <= -INFINITE {
                return fail_high(chance.lower(), beta);
            }
            let v = self.descend(
                mv,
                Some(outcomes[k].0),
                None,
                ca,
                cb,
                ply,
                nexts[k],
                pv && cb - ca > 1,
            );
            if self.stopped {
                return DRAW;
            }
            chance.record(k, v, ca, cb);
            if let Some(score) = chance.decide(ea, eb, alpha, beta) {
                return self.finish_chance(score, saved, ply);
            }
            // Outside its window the outcome decides the node; only rounding can leave it open.
            if v <= ca {
                return fail_low(chance.upper(), alpha);
            }
            if v >= cb {
                return fail_high(chance.lower(), beta);
            }
        }
        let score = chance.decide(ea, eb, alpha, beta).unwrap_or_else(|| from_ev(chance.lower()));
        self.finish_chance(score, saved, ply)
    }

    /// The value of an outcome of a reveal at a glance: what the table knows of it, or else its
    /// static evaluation, which the table then keeps.
    #[inline(always)]
    fn glance(&mut self, mv: Move, identity: PieceType, ply: usize) -> Score {
        let key = self.pos.key_after(mv, Some(identity), None);
        if let Some(e) = self.shared.tt.probe(key)
            && e.eval != NO_EVAL
        {
            return -e.estimate(ply + 1);
        }
        let undo = self.make(mv, Some(identity), None, ply);
        self.nodes += 1;
        let board = self.pos.board();
        let value = if !board.has_legal_move() {
            mated_in(ply + 1)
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

    /// Puts back the line of the most likely outcome, which the other outcomes overwrote.
    fn finish_chance(&mut self, score: Score, saved: Option<Vec<Move>>, ply: usize) -> Score {
        if let Some(line) = saved {
            self.pv[ply + 1][ply + 1..ply + 1 + line.len()].copy_from_slice(&line);
            self.pv_len[ply + 1] = ply + 1 + line.len();
        }
        score
    }
}

/// What a chance node knows about its outcomes: their probabilities, and bounds on their
/// expected scores.
struct Chance {
    n: usize,
    p: [f64; 6],
    lo: [f64; 6],
    hi: [f64; 6],
    exact: [bool; 6],
    values: [Score; 6],
}

impl Chance {
    fn new(outcomes: &[(PieceType, u32)], total: u32) -> Chance {
        let mut p = [0.0; 6];
        for (i, &(_, count)) in outcomes.iter().enumerate() {
            p[i] = f64::from(count) / f64::from(total);
        }
        Chance {
            n: outcomes.len(),
            p,
            lo: [0.0; 6],
            hi: [1.0; 6],
            exact: [false; 6],
            values: [DRAW; 6],
        }
    }

    #[inline(always)]
    fn done(&self, i: usize) -> bool {
        self.exact[i] || self.hi[i] <= self.lo[i]
    }

    /// The lowest expected score the node can have.
    fn lower(&self) -> f64 {
        (0..self.n).map(|i| self.p[i] * self.lo[i]).sum()
    }

    /// The highest.
    fn upper(&self) -> f64 {
        (0..self.n).map(|i| self.p[i] * self.hi[i]).sum()
    }

    /// The window of outcome `i` in which any result outside decides the node (Star1).
    fn window(&self, i: usize, ea: f64, eb: f64) -> (Score, Score) {
        let others = |b: &[f64; 6]| -> f64 {
            (0..self.n).filter(|&j| j != i).map(|j| self.p[j] * b[j]).sum()
        };
        let a = (ea - others(&self.hi)) / self.p[i];
        let b = (eb - others(&self.lo)) / self.p[i];
        (floor_score(a), ceil_score(b))
    }

    /// Bounds outcome `i` by its search result in the window `(ca, cb)`.
    fn record(&mut self, i: usize, v: Score, ca: Score, cb: Score) {
        let e = ev(v);
        if v <= ca {
            self.hi[i] = e.min(self.hi[i]).max(self.lo[i]);
        } else if v >= cb {
            self.lo[i] = e.max(self.lo[i]).min(self.hi[i]);
        } else {
            self.lo[i] = e;
            self.hi[i] = e;
            self.exact[i] = true;
        }
        self.values[i] = v;
    }

    /// The node's value with every outcome taken at the value its search returned, whatever
    /// the window made of it.
    fn estimate(&self) -> Score {
        let values = &self.values[..self.n];
        if values.iter().all(|&v| is_win(v)) {
            return values.iter().min().copied().unwrap_or(DRAW);
        }
        if values.iter().all(|&v| is_loss(v)) {
            return values.iter().max().copied().unwrap_or(DRAW);
        }
        from_ev((0..self.n).map(|i| self.p[i] * ev(self.values[i])).sum())
    }

    /// The outcome whose uncertainty weighs most, if any is open.
    fn most_uncertain(&self) -> Option<usize> {
        (0..self.n).filter(|&k| !self.done(k)).max_by(|&a, &b| {
            let wa = self.p[a] * (self.hi[a] - self.lo[a]);
            let wb = self.p[b] * (self.hi[b] - self.lo[b]);
            wa.total_cmp(&wb)
        })
    }

    /// The node's score if what is known decides it: its value once every outcome is known,
    /// or a bound once the bounds clear the window.
    fn decide(&self, ea: f64, eb: f64, alpha: Score, beta: Score) -> Option<Score> {
        let values = &self.values[..self.n];
        if (0..self.n).all(|i| self.done(i)) {
            if values.iter().all(|&v| is_win(v)) {
                return values.iter().min().copied();
            }
            if values.iter().all(|&v| is_loss(v)) {
                return values.iter().max().copied();
            }
            return Some(from_ev(self.lower()));
        }
        let (lower, upper) = (self.lower(), self.upper());
        if lower >= eb {
            return Some(fail_high(lower, beta));
        }
        if upper <= ea {
            return Some(fail_low(upper, alpha));
        }
        None
    }
}

/// A chance node at or above the top of its window, with this lower bound on its expected score.
#[inline(always)]
fn fail_high(lower: f64, beta: Score) -> Score {
    floor_score(lower).min(EVAL_MAX).max(beta)
}

/// A chance node at or below the bottom of its window, with this upper bound.
#[inline(always)]
fn fail_low(upper: f64, alpha: Score) -> Score {
    ceil_score(upper).max(-EVAL_MAX).min(alpha)
}
