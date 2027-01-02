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
//! 1. The outcomes are first looked at without a search: what the table knows of each, or else
//!    its static evaluation, and the bounds that follow. In a zero-width window, the usual case,
//!    they may decide the node already, and a reveal of a few plies whose outcomes look bad
//!    enough on average fails low here.
//! 2. Each outcome is searched once, most likely first. In a zero-width window it is asked
//!    whether it is as much better or worse than it looked as the average would have to be to
//!    reach the window: what a move does to a position is much the same whatever it reveals, so
//!    the outcomes mostly agree, and then the node is decided. In a wider window it is searched
//!    with the window that would decide the node given the bounds of the others (Ballard's
//!    Star1), or the part of it that is close to how the outcome looked. In the quiescence
//!    search, whose outcomes are only evaluated, this is all.
//! 3. The scores that came back from the zero-width windows put the average on one side of the
//!    node's. The outcomes that lie on the other are searched again, to show that they do not
//!    outweigh that.
//! 4. If the node is still open, the outcome with the most uncertain weight is searched again with
//!    the Star1 window. A result outside that window decides the node; one inside makes the
//!    outcome exact. This ends after at most one search per outcome.
//!
//! The capture of a dark piece is not branched on. Who captures it is told its identity, but the
//! search keeps it in the pool as if neither side were told, which is exact for that knowledge
//! (spec 8, theorem 2) and only leaves out what the capturer would learn.

use std::mem;

use jieqi_core::{Move, MoveCode, PieceType, Pool};

use super::Searcher;
use super::tree::Next;
use crate::score::*;
use crate::search::exchange::VALUES;
use crate::search::history::Played;
use crate::search::tt::Bound;

/// The least expected score, and the least short of 1, that an outcome is asked about.
const LEAST: f64 = 1e-4;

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
            // Every outcome but the most likely is searched a ply less deep. In the main search a
            // reveal is a chance node with up to six outcomes, nearly all of the opening is
            // reveals, and searching each outcome to the full depth spent most of the nodes on the
            // unlikely ones: without this the search is 37 Elo weaker at 5,000 nodes.
            if depth >= 1 {
                let less = depth - 1 - i32::from(depth >= self.p.chance_deep);
                for outcome in &mut node.outcomes[1..] {
                    outcome.next = Next::Search { depth: less, cut_node };
                }
            }
            if beta - alpha == 1 {
                if let Some(score) = self.look_ahead(&mut node, depth) {
                    return score;
                }
            } else if self.p.chance_asp > 0 && depth >= 1 {
                self.expect_all(&mut node);
                if pv {
                    // It is searched in any case, for its line.
                    (node.outcomes[0].lo, node.outcomes[0].hi) = (0.0, 1.0);
                }
                node.reach = self.p.chance_asp;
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
            let outcome = &node.outcomes[i];
            let bar = outcome.bar;
            // What is known already may answer this.
            if outcome.is_known() || zero_width && outcome.answers(bar) {
                continue;
            }
            let window = if zero_width { (bar - 1, bar) } else { node.near_window(i) };
            // What the table knows of the next outcome can load while this one is searched.
            if i + 1 < node.len {
                self.shared.tt.prefetch(self.pos.key_after(node.code(i + 1)));
            }
            if let Some(score) = self.probe(node, i, window, pv && i == 0) {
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
            if let Some(score) = self.probe(node, i, node.rest_window(i, low, high), pv) {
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

    /// What can be said of a chance node with a zero-width window before any outcome is searched:
    /// its score if that is enough, or else a first window for each outcome.
    fn look_ahead(&mut self, node: &mut Chance, depth: i32) -> Option<Score> {
        let average = self.expect_all(node);
        if let Some(score) = node.decide() {
            return Some(score);
        }
        let most = average + f64::from(self.p.reveal_margin) / 1000.0;
        if (2..=self.p.reveal_depth).contains(&depth) && most <= node.ev_alpha {
            return Some(fail_low(most, node.alpha));
        }
        // Asked for the node's own window, a Chariot says yes and a Soldier no, which decides
        // nothing. So each outcome is asked for as much more or less than it looks as the average
        // lacks.
        let shift = node.ev_beta - average;
        for outcome in &mut node.outcomes[..node.len] {
            outcome.bar = ceil_score((ev(outcome.glance) + shift).clamp(LEAST, 1.0 - LEAST));
        }
        None
    }

    /// Takes in what is known of every outcome before any is searched, and how lucky each is.
    /// Returns the expected score that they have at a glance, on average.
    fn expect_all(&mut self, node: &mut Chance) -> f64 {
        // The same move leads to all of them, and their corrections go by it.
        self.frames[node.ply].played = Some(Played::new(self.pos.mover(node.mv), node.mv.to()));
        // The table's slots for all of them load at the same time.
        for i in 0..node.len {
            node.outcomes[i].key = self.pos.key_after(node.code(i));
            self.shared.tt.prefetch(node.outcomes[i].key);
        }
        for i in 0..node.len {
            self.expect(node, i);
        }
        let average = node.sum(|o| ev(o.glance));
        let fair = from_ev(average.clamp(LEAST, 1.0 - LEAST));
        for outcome in &mut node.outcomes[..node.len] {
            outcome.luck = (outcome.glance - fair).clamp(-1000, 1000);
        }
        average
    }

    /// Takes in what is known of an outcome before it is searched: how good it looks, and the
    /// bounds that the table and the evaluation put on it.
    #[inline(always)]
    fn expect(&mut self, node: &mut Chance, i: usize) {
        let ply = node.ply + 1;
        let depth = match node.outcomes[i].next {
            Next::Search { depth, .. } => depth.max(0),
            _ => 0,
        };
        let entry = self.shared.tt.probe(node.outcomes[i].key).filter(|e| e.eval != NONE);
        let (value, stands) = match entry {
            Some(mut e) => {
                // The corrections go by the position, but the network need not see the move.
                let undo = self.pos.make(node.code(i));
                e.eval = self.corrected(e.eval, ply).0;
                self.pos.unmake(undo);
                (-e.estimate(ply), Some(-e.eval))
            }
            None => self.glance(node, i),
        };
        let outcome = &mut node.outcomes[i];
        (outcome.glance, outcome.value) = (value, value);
        if let Some(e) = entry
            && e.depth >= depth
        {
            outcome.value = -from_tt(e.score, ply);
            if e.bound != Bound::Lower {
                outcome.lo = ev(outcome.value);
            }
            if e.bound != Bound::Upper {
                outcome.hi = ev(outcome.value);
            }
        } else if is_win(value) {
            outcome.lo = 1.0;
        } else if depth == 0
            && let Some(stands) = stands
        {
            // The quiescence search lets the other side stand on the evaluation, so it finds the
            // outcome no better than this.
            outcome.hi = ev(stands);
        }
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
        let pv = pv && high - low > 1;
        let value = self.outcome(node, i, low, high, pv);
        if pv && i == 0 {
            node.line = mem::take(&mut self.best_lines[node.ply + 1]);
        }
        if self.stopped {
            return Some(DRAW);
        }
        node.outcomes[i].record(value, low, high);
        node.decide()
    }

    /// The value of an outcome of a chance node.
    #[inline(always)]
    fn outcome(&mut self, node: &Chance, i: usize, alpha: Score, beta: Score, pv: bool) -> Score {
        self.frames[node.ply].luck = node.outcomes[i].luck;
        self.descend(node.code(i), alpha, beta, node.ply, node.outcomes[i].next, pv)
    }

    /// The value of an outcome of a chance node by static evaluation, which the table then keeps,
    /// and the same if the other side may stand on it: not under jiang.
    #[inline(always)]
    fn glance(&mut self, node: &Chance, i: usize) -> (Score, Option<Score>) {
        let undo = self.make(node.code(i), node.ply);
        self.nodes += 1;
        let board = self.pos.board();
        let (value, stands) = if !board.has_legal_move() {
            (mated_in(node.ply + 1), false)
        } else if board.is_under_jiang(self.pos.turn()) {
            (self.evaluate(), false)
        } else {
            let eval = self.evaluate();
            // With a bound that says nothing.
            let key = node.outcomes[i].key;
            self.shared.tt.store(key, None, mated_in(0), eval, -1, Bound::Lower);
            (self.corrected(eval, node.ply + 1).0, true)
        };
        self.unmake(undo);
        (-value, stands.then_some(-value))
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
    /// The key of the position it leads to, once the table is asked about it.
    key: u64,
    /// Bounds on its expected score.
    lo: f64,
    hi: f64,
    /// The score that its last search returned.
    value: Score,
    /// Its score at a glance: what the table knows of it, or else its static evaluation.
    glance: Score,
    /// How much better it looks than all of them on average, as a score.
    luck: Score,
    /// Where the first zero-width window it is searched in ends.
    bar: Score,
}

impl Outcome {
    /// Whether its expected score is known, not just bounded.
    #[inline(always)]
    fn is_known(&self) -> bool {
        self.hi <= self.lo
    }

    /// Whether what is known of it says if its score reaches `bar`.
    #[inline(always)]
    fn answers(&self, bar: Score) -> bool {
        self.lo >= ev(bar) || self.hi <= ev(bar - 1)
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
    /// How far from its expected score an outcome's first window reaches, if not 0.
    reach: Score,
}

impl Chance {
    /// The node of the move `mv` by a dark piece of the side with this pool.
    fn new(mv: Move, pool: Pool, alpha: Score, beta: Score, ply: usize, next: Next) -> Chance {
        let nothing = Outcome {
            identity: PieceType::Soldier,
            p: 0.0,
            next,
            key: 0,
            lo: 0.0,
            hi: 1.0,
            value: DRAW,
            glance: DRAW,
            luck: 0,
            bar: beta,
        };
        let mut outcomes = [nothing; PieceType::IDENTITIES.len()];
        let mut len = 0;
        for (identity, count) in pool.iter() {
            let p = f64::from(count) / f64::from(pool.size());
            outcomes[len] = Outcome { identity, p, ..nothing };
            len += 1;
        }
        debug_assert!(len > 0, "a dark piece with an empty pool");
        outcomes[..len].sort_by(|a, b| b.p.total_cmp(&a.p));
        // Of the others the strongest first: where a Chariot does not help, the rest rarely do.
        let worth = |o: &Outcome| VALUES[o.identity.index()];
        outcomes[1..len].sort_by(|a, b| b.p.total_cmp(&a.p).then_with(|| worth(b).cmp(&worth(a))));
        let (ev_alpha, ev_beta) = (ev(alpha), ev(beta));
        Chance {
            mv,
            ply,
            outcomes,
            len,
            alpha,
            beta,
            ev_alpha,
            ev_beta,
            line: Vec::new(),
            reach: 0,
        }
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

    /// The part of the window of outcome `i` that is close to its expected score.
    fn near_window(&self, i: usize) -> (Score, Score) {
        let (low, high) = self.window(i);
        let value = self.outcomes[i].value;
        if self.reach == 0 || is_proven(value) {
            return (low, high);
        }
        let near = (low.max(value - self.reach), high.min(value + self.reach));
        if near.0 < near.1 { near } else { (low, high) }
    }

    /// The part of the window `low..high` of outcome `i` that its bounds leave open, where its first
    /// window was but a part as well.
    fn rest_window(&self, i: usize, low: Score, high: Score) -> (Score, Score) {
        if self.reach == 0 {
            return (low, high);
        }
        let o = &self.outcomes[i];
        let least = if o.lo > 0.0 { from_ev(o.lo) - 1 } else { -INFINITE };
        let most = if o.hi < 1.0 { from_ev(o.hi) + 1 } else { INFINITE };
        let rest = (low.max(least), high.min(most));
        if rest.0 < rest.1 { rest } else { (low, high) }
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

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::nnue::Network;
    use crate::search::{Shared, bench};

    #[test]
    fn luck_is_what_an_outcome_is_worth_beyond_the_average() {
        let net = Arc::new(Network::randomized(5));
        let mut searcher = Searcher::new(net, Arc::new(Shared::new(1, 1)));
        let next = Next::Search { depth: 1, cut_node: false };
        for game in bench::positions() {
            searcher.set_root(&game);
            let board = searcher.pos.board();
            let moves = board.legal_moves();
            let Some(&mv) = moves.iter().find(|mv| board.is_dark(mv.from())) else { continue };
            let pool = searcher.pos.pool(board.turn());
            let mut node = Chance::new(mv, pool, -INFINITE, INFINITE, 0, next);
            let average = from_ev(searcher.expect_all(&mut node));
            let luck = node.sum(|o| f64::from(o.luck));
            // One side is well ahead, and still good and bad luck even out.
            assert!(
                average.abs() > 50 && luck.abs() < 2.0,
                "{average}, {luck}: {}",
                game.position()
            );
        }
    }
}
