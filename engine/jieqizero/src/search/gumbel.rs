//! Gumbel search at the root (Danihelka et al., *Policy improvement by planning with Gumbel*,
//! 2022): sequential halving over the most promising moves, with completed values.
//!
//! The root draws Gumbel noise g(a) for every move and keeps the m moves with the largest
//! g(a) + logit(a). It spends its simulations in rounds: each move still in play is visited up
//! to the round's share, and then the better half by g(a) + logit(a) + σ(q̂(a)) goes on, where
//! q̂ is a move's value completed by its action value if it has not been visited. The move
//! played is the last one left; the policy target is softmax(logit + σ(q̂)) over every move.
//!
//! Several simulations of a round may be under way at once: a round ends, and the move is chosen,
//! only once every simulation started in it is back.

use jieqi_engine_kit::rng::Rng;

use super::Search;
use super::tree::{NONE, Tree};

/// What a Gumbel search does next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    /// A simulation through the root move at this edge.
    Visit(usize),
    /// Nothing until the simulations under way are back.
    Wait,
    /// The budget is spent: the move can be chosen.
    Done,
}

/// The root's schedule of a Gumbel search.
#[derive(Clone, Debug)]
pub struct GumbelRoot {
    /// Simulations to spend.
    pub budget: u32,
    /// Simulations spent.
    pub spent: u32,
    candidates: Vec<usize>,
    noise: Vec<f32>,
    target: u32,
    phases: u32,
}

/// A standard Gumbel sample.
fn gumbel(rng: &mut Rng) -> f32 {
    let u = rng.next_f64().clamp(1e-12, 1.0 - 1e-12);
    -(-(u.ln())).ln() as f32
}

impl GumbelRoot {
    /// The schedule for a search of `budget` simulations over at most `m` moves, the root being
    /// evaluated. Without `noise`, the moves are compared by logit and value alone.
    pub fn new(search: &Search, budget: u32, m: usize, noise: bool, rng: &mut Rng) -> GumbelRoot {
        let edges = search.tree.edges(Tree::ROOT);
        let noise: Vec<f32> = edges.iter().map(|_| if noise { gumbel(rng) } else { 0.0 }).collect();
        let mut order: Vec<usize> = (0..edges.len()).collect();
        let key = |i: usize| noise[i] + edges[i].prior.max(1e-12).ln();
        order.sort_by(|&a, &b| key(b).total_cmp(&key(a)));
        order.truncate(m.clamp(1, edges.len().max(1)));
        let phases = (order.len() as f32).log2().ceil().max(1.0) as u32;
        let mut root = GumbelRoot { budget, spent: 0, candidates: order, noise, target: 0, phases };
        root.target = root.share();
        root
    }

    /// The visits each move in play gets in a round.
    fn share(&self) -> u32 {
        (self.budget / (self.phases * self.candidates.len().max(1) as u32)).max(1)
    }

    /// The simulations through root move `i`, those under way included.
    fn started(search: &Search, i: usize) -> u32 {
        search.edge_started(i)
    }

    /// g(a) + logit(a) + σ(q̂(a)) of every root move.
    fn scores(&self, search: &Search) -> Vec<f32> {
        let edges = search.tree.edges(Tree::ROOT);
        let max_visits = (0..edges.len()).map(|i| search.edge_visits(i)).max().unwrap_or(0);
        let q = search.completed(Tree::ROOT);
        (0..edges.len())
            .map(|i| {
                self.noise[i] + edges[i].prior.max(1e-12).ln() + search.sigma(max_visits, q[i])
            })
            .collect()
    }

    /// The root move the next simulation takes; or to wait for the simulations under way, which
    /// end the round; or that the budget is spent.
    pub fn next(&mut self, search: &Search) -> Step {
        let waiting = search.tree.node(Tree::ROOT).inflight > 0;
        if self.spent >= self.budget || self.candidates.is_empty() {
            return if waiting { Step::Wait } else { Step::Done };
        }
        loop {
            let least = *self
                .candidates
                .iter()
                .min_by_key(|&&i| (Self::started(search, i), i))
                .expect("a candidate");
            if Self::started(search, least) < self.target || self.candidates.len() == 1 {
                self.spent += 1;
                return Step::Visit(least);
            }
            if waiting {
                return Step::Wait;
            }
            // The round is over: the better half goes on.
            let scores = self.scores(search);
            self.candidates.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
            let keep = self.candidates.len().div_ceil(2);
            self.candidates.truncate(keep);
            self.target += self.share();
        }
    }

    /// Takes back the simulation the last [`GumbelRoot::next`] gave, which could not start.
    pub fn unspend(&mut self) {
        self.spent = self.spent.saturating_sub(1);
    }

    /// The move to play: the best of those still in play.
    pub fn chosen(&self, search: &Search) -> usize {
        let scores = self.scores(search);
        *self
            .candidates
            .iter()
            .max_by(|&&a, &&b| scores[a].total_cmp(&scores[b]))
            .expect("a candidate")
    }

    /// Whether the root move at edge `i` has a node yet.
    pub fn visited(search: &Search, i: usize) -> bool {
        search.tree.edges(Tree::ROOT)[i].child != NONE
    }
}
