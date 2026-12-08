//! The search: Monte Carlo tree search over decision, chance and terminal nodes.
//!
//! A simulation walks from the root to a position the tree has not evaluated, choosing moves at
//! decision nodes (PUCT, or the improved policy of Gumbel search) and outcomes at chance nodes
//! (the one furthest behind its share of the visits), and asks the network about it, or finds it
//! ended by the rules or proven by a kill probe. Its value then goes back up the line.
//!
//! [`Search::visit`] runs a simulation as far as it can without the network and hands back the
//! position to evaluate; [`Search::finish`] completes it with the network's outputs. A player
//! gathers many such leaves into one batch for the GPU (see [`play`]); self-play advances a
//! thousand games one simulation each (see [`crate::selfplay`]).

pub mod gumbel;
pub mod line;
pub mod play;
pub mod tree;

use jieqi_core::{MOVE_LIMIT, Move, PieceType, Pool, Verdict, View, forbidden, repetition};
use jieqi_engine_kit::search::{Candidate, Eval, RevealEval};

use crate::cache::Cache;
use crate::encode::{self, Row, Snapshot, VALUES};
use crate::kill;
use crate::net::Output;
use line::{Context, Line};
use tree::{Edge, Kill, Kind, NONE, Node, Outcome, Proof, Tree, for_parent};

/// How a search chooses.
#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    /// PUCT: c(N) = c_init + c_factor · ln((N + c_base) / c_base).
    pub cpuct_init: f32,
    /// See `cpuct_init`.
    pub cpuct_base: f32,
    /// See `cpuct_init`.
    pub cpuct_factor: f32,
    /// The softmax temperature of the priors.
    pub policy_temperature: f32,
    /// First-play urgency: an unvisited move counts as its action value less this times the
    /// square root of the prior already visited.
    pub fpu_reduction: f32,
    /// Whether unvisited moves and outcomes take the network's action values; otherwise the
    /// parent's value.
    pub action_values: bool,
    /// Whether nodes below the root choose by Gumbel search's improved policy instead of PUCT.
    pub gumbel: bool,
    /// Gumbel search: σ(q) = (c_visit + max N) · c_scale · q.
    pub c_visit: f32,
    /// See `c_visit`.
    pub c_scale: f32,
    /// How many of its own moves a kill probe looks ahead; 0 for none.
    pub kill_depth: u32,
    /// The positions a kill probe may search.
    pub kill_budget: u32,
    /// The most nodes the tree may hold; beyond them a search stops.
    pub max_nodes: usize,
    /// The nodes the proof search for kills from the root (proof.rs) may use, beside the tree
    /// search; 0 for none.
    pub proof_budget: usize,
}

impl Settings {
    /// For play and analysis.
    pub fn play() -> Settings {
        Settings {
            cpuct_init: 1.745,
            cpuct_base: 38739.0,
            cpuct_factor: 3.894,
            policy_temperature: 1.36,
            fpu_reduction: 0.33,
            action_values: true,
            gumbel: false,
            c_visit: 50.0,
            c_scale: 0.1,
            kill_depth: 3,
            kill_budget: 2000,
            max_nodes: 1_500_000,
            proof_budget: 2_000_000,
        }
    }

    /// For self-play, with Gumbel search.
    pub fn selfplay() -> Settings {
        Settings {
            policy_temperature: 1.0,
            gumbel: true,
            kill_depth: 2,
            kill_budget: 300,
            max_nodes: 200_000,
            proof_budget: 0,
            ..Settings::play()
        }
    }
}

/// A simulation that waits for the network.
#[derive(Clone, Debug)]
pub struct Leaf {
    /// The nodes from the root to the leaf.
    pub path: Vec<u32>,
    /// The legal moves, in the order of the network's outputs.
    pub moves: Vec<Move>,
    /// For each move, which of the network's values it takes: 0 that of a revealed piece's
    /// move, 1 the pool's average for a dark piece, 2 to 7 that of a known identity.
    pub values: Vec<u8>,
    /// The odds of the mover's pool, Advisor to Soldier.
    pub odds: [f32; 6],
    /// The hash of its input.
    pub hash: u64,
    /// Moves from the root.
    pub depth: usize,
}

/// What became of a simulation.
#[derive(Debug)]
pub enum Visit {
    /// It is over and backed up; it went this many moves deep.
    Done(usize),
    /// It waits for the network, whose input is written.
    Wait(Leaf),
    /// It reached a leaf another simulation is evaluating, and was given up.
    Blocked,
}

/// One search tree, from one view.
pub struct Search {
    /// The tree.
    pub tree: Tree,
    /// The root.
    pub context: Context,
    /// How it chooses.
    pub settings: Settings,
    /// Earlier positions the network reads.
    pub history: usize,
}

/// The odds of each identity of a pool, in pool order.
fn odds(pool: Pool) -> Vec<(Option<PieceType>, f32)> {
    let size = pool.size() as f32;
    pool.iter().map(|(identity, count)| (Some(identity), count as f32 / size)).collect()
}

impl Search {
    /// A search from `context`.
    pub fn new(context: Context, settings: Settings, history: usize) -> Search {
        Search { tree: Tree::new(), context, settings, history }
    }

    /// The outcome of a move that has only one: its reveal and its disclosure, if the view is
    /// told it.
    fn certain(&self, line: &Line, mv: Move) -> (Option<PieceType>, Option<PieceType>) {
        let board = line.board();
        let us = board.turn();
        let single = |pool: Pool| pool.iter().next().map(|(identity, _)| identity);
        let reveal = if !board.is_dark(mv.from()) {
            None
        } else if self.context.view == View::Arbiter {
            self.context.known(board, mv.from())
        } else {
            single(line.position.pool(us))
        };
        let told = if !board.is_dark(mv.to()) || !self.context.view.is_told(us, self.context.rules)
        {
            None
        } else if self.context.view == View::Arbiter {
            self.context.known(board, mv.to())
        } else {
            single(line.position.pool(us.opponent()))
        };
        (reveal, told)
    }

    /// Creates the child of the edge at `index` of `node`: a chance node if the move has more
    /// than one outcome the view will see, else the position it leads to.
    fn expand_edge(&mut self, node: u32, index: usize, line: &Line) -> u32 {
        let edge = self.tree.edges[index];
        let board = line.board();
        let us = board.turn();
        let view = self.context.view;
        let arbiter = view == View::Arbiter;
        let reveals = if board.is_dark(edge.mv.from()) && !arbiter {
            odds(line.position.pool(us))
        } else {
            vec![(None, 1.0)]
        };
        let told = board.is_dark(edge.mv.to()) && view.is_told(us, self.context.rules);
        let disclosures = if told && !arbiter {
            odds(line.position.pool(us.opponent()))
        } else {
            vec![(None, 1.0)]
        };
        let child = if reveals.len() * disclosures.len() > 1 {
            let first = self.tree.outcomes.len() as u32;
            for &(reveal, p) in &reveals {
                for &(told, q) in &disclosures {
                    let estimate = edge.value_as(reveal);
                    self.tree.outcomes.push(Outcome {
                        reveal,
                        told,
                        p: p * q,
                        estimate,
                        child: NONE,
                    });
                }
            }
            let draw = self.tree.node(node).net_draw;
            self.tree.add(Node {
                kind: Kind::Chance,
                first,
                count: (reveals.len() * disclosures.len()) as u32,
                net_ev: edge.value,
                net_draw: draw,
                ev: edge.value,
                draw,
                ..Node::leaf(3)
            })
        } else {
            let (reveal, _) = self.certain(line, edge.mv);
            let kind = line.kind_of(edge.mv, reveal);
            self.tree.add(Node::leaf(kind))
        };
        self.tree.edges[index].child = child;
        child
    }

    /// The edge a decision node visits next.
    fn select(&self, node: u32) -> usize {
        if self.settings.gumbel && node != Tree::ROOT {
            return self.select_gumbel(node);
        }
        let parent = self.tree.node(node);
        let edges = self.tree.edges(node);
        let total = (parent.child_n + parent.inflight).max(1) as f32;
        let s = &self.settings;
        let c = s.cpuct_init + s.cpuct_factor * ((total + s.cpuct_base) / s.cpuct_base).ln();
        let numerator = c * total.sqrt();
        let mut visited_prior = 0.0;
        for edge in edges {
            if edge.child != NONE && self.visits(edge.child) > 0 {
                visited_prior += edge.prior;
            }
        }
        let reduction = s.fpu_reduction * visited_prior.sqrt();
        let mut best = (f32::NEG_INFINITY, 0usize);
        for (i, edge) in edges.iter().enumerate() {
            let (visits, q) = if edge.child == NONE {
                (0, self.first_play(parent, edge) - reduction)
            } else {
                let child = self.tree.node(edge.child);
                let own =
                    child.proof.map(|p| if child.kind == Kind::Chance { p } else { p.flipped() });
                if own.is_some() && parent.proof.is_some() {
                    // Below a proven root only what is unproven is worth a visit.
                    continue;
                }
                if own.is_some_and(Proof::is_loss) {
                    // A proven loss is chosen only when nothing else is left.
                    if best.0 == f32::NEG_INFINITY {
                        best.1 = i;
                    }
                    continue;
                }
                let visits = child.n + child.inflight;
                if visits == 0 {
                    (0, self.first_play(parent, edge) - reduction)
                } else {
                    let (ev, _) = for_parent(child);
                    // Visits under way count as losses, so that parallel simulations spread.
                    (visits, child.n as f32 * ev / visits as f32)
                }
            };
            let score = q + numerator * edge.prior / (1 + visits) as f32;
            if score > best.0 {
                best = (score, i);
            }
        }
        if parent.proof.is_some() && best.0 == f32::NEG_INFINITY {
            return usize::MAX;
        }
        best.1
    }

    /// The value an unvisited move is taken to have.
    fn first_play(&self, parent: &Node, edge: &Edge) -> f32 {
        if self.settings.action_values { edge.value } else { parent.ev }
    }

    /// Visits of a node, those under way included.
    fn visits(&self, node: u32) -> u32 {
        let node = self.tree.node(node);
        node.n + node.inflight
    }

    /// Completed values of a decision node's moves for Gumbel search: searched where visited,
    /// otherwise the action value, scaled to [0, 1] over the node's moves.
    pub fn completed(&self, node: u32) -> Vec<f32> {
        let parent = self.tree.node(node);
        let mut q: Vec<f32> = self
            .tree
            .edges(node)
            .iter()
            .map(|edge| {
                if edge.child != NONE && self.tree.node(edge.child).is_known() {
                    for_parent(self.tree.node(edge.child)).0
                } else {
                    self.first_play(parent, edge)
                }
            })
            .collect();
        let (lo, hi) = q.iter().fold((f32::MAX, f32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
        if hi - lo > 1e-6 {
            for v in &mut q {
                *v = (*v - lo) / (hi - lo);
            }
        } else {
            q.fill(0.5);
        }
        q
    }

    /// Gumbel search's σ, for a node whose most visited move has `max_visits`.
    pub fn sigma(&self, max_visits: u32, q: f32) -> f32 {
        (self.settings.c_visit + max_visits as f32) * self.settings.c_scale * q
    }

    /// The improved policy of a decision node: softmax(logit + σ(completed value)).
    pub fn improved_policy(&self, node: u32) -> Vec<f32> {
        let edges = self.tree.edges(node);
        let max_visits = edges
            .iter()
            .map(|e| if e.child == NONE { 0 } else { self.tree.node(e.child).n })
            .max()
            .unwrap_or(0);
        let q = self.completed(node);
        let scores: Vec<f32> = edges
            .iter()
            .zip(&q)
            .map(|(e, &q)| e.prior.max(1e-12).ln() + self.sigma(max_visits, q))
            .collect();
        softmax(&scores)
    }

    /// The value of a decision node by its improved policy: the expected score and draw
    /// probability of its moves, each searched if visited and otherwise its action value,
    /// weighted by the improved policy; for a proven node, its exact value.
    ///
    /// Self-play records this as the root's value and resigns by it. The node's own value, the
    /// average over its visits, is no estimate of the position at the root of a Gumbel search:
    /// sequential halving spends visits on moves only to drop them, and a fast search of 24
    /// simulations visits each of 16 moves once, so that average falls far below the value of
    /// the moves the search would play.
    pub fn improved_value(&self, node: u32) -> (f32, f32) {
        let current = self.tree.node(node);
        if let Some(proof) = current.proof {
            return (proof.ev, proof.draw);
        }
        if current.kind != Kind::Decision {
            return (current.ev, current.draw);
        }
        let policy = self.improved_policy(node);
        let (mut ev, mut draw) = (0.0f32, 0.0f32);
        for (edge, &p) in self.tree.edges(node).iter().zip(&policy) {
            let (e, d) = if edge.child != NONE && self.tree.node(edge.child).is_known() {
                for_parent(self.tree.node(edge.child))
            } else {
                (self.first_play(current, edge), current.net_draw)
            };
            ev += p * e;
            draw += p * d;
        }
        (ev.clamp(0.0, 1.0), draw.clamp(0.0, 1.0))
    }

    /// The edge a node below the root visits next in Gumbel search: the one whose share of the
    /// visits lags furthest behind the improved policy.
    fn select_gumbel(&self, node: u32) -> usize {
        let policy = self.improved_policy(node);
        let edges = self.tree.edges(node);
        let total: u32 =
            edges.iter().map(|e| if e.child == NONE { 0 } else { self.visits(e.child) }).sum();
        let mut best = (f32::NEG_INFINITY, 0usize);
        for (i, (edge, &p)) in edges.iter().zip(&policy).enumerate() {
            let visits = if edge.child == NONE { 0 } else { self.visits(edge.child) };
            let score = p - visits as f32 / (1 + total) as f32;
            if score > best.0 {
                best = (score, i);
            }
        }
        best.1
    }

    /// The outcome a chance node visits next: the one furthest behind its share.
    fn select_outcome(&self, node: u32) -> usize {
        let chance = self.tree.node(node);
        let n = (chance.n + chance.inflight) as f32;
        let mut best = (f32::NEG_INFINITY, 0.0f32, 0usize);
        for (i, outcome) in self.tree.outcomes(node).iter().enumerate() {
            let visits = if outcome.child == NONE { 0 } else { self.visits(outcome.child) };
            let deficit = outcome.p * (n + 1.0) - visits as f32;
            if deficit > best.0 + 1e-6 || (deficit > best.0 - 1e-6 && outcome.p > best.1) {
                best = (deficit, outcome.p, i);
            }
        }
        best.2
    }

    /// Runs one simulation as far as it can go without the network. `root` forces the root's
    /// move (Gumbel search); `row` receives the input to evaluate, if there is one.
    pub fn visit(&mut self, root: Option<usize>, row: Row, cache: Option<&Cache>) -> Visit {
        let mut line = Line::new(&self.context);
        let mut path = Vec::with_capacity(24);
        let mut node = Tree::ROOT;
        let mut into_chance: Option<Move> = None;
        loop {
            path.push(node);
            self.tree.node_mut(node).inflight += 1;
            let current = self.tree.node(node);
            // A proven root goes on looking for a quicker kill among its unproven moves.
            let searching_on = node == Tree::ROOT && current.kind == Kind::Decision;
            if (current.proof.is_some() && !searching_on) || current.kind == Kind::Terminal {
                let old = (current.n, current.ev, current.draw);
                let current = self.tree.node_mut(node);
                current.n += 1;
                current.inflight -= 1;
                self.tree.backup(&path, old);
                return Visit::Done(line.depth);
            }
            match current.kind {
                Kind::Leaf => {
                    if current.inflight > 1 {
                        self.tree.abandon(&path);
                        return Visit::Blocked;
                    }
                    return self.evaluate(path, line, row, cache);
                }
                Kind::Decision => {
                    if self.tree.nodes.len() >= self.settings.max_nodes {
                        self.tree.abandon(&path);
                        return Visit::Blocked;
                    }
                    let e = match root {
                        Some(e) if node == Tree::ROOT => e,
                        _ => self.select(node),
                    };
                    if e == usize::MAX {
                        // A proven root whose every move is proven: nothing is left to search.
                        self.tree.abandon(&path);
                        return Visit::Blocked;
                    }
                    let index = self.tree.node(node).first as usize + e;
                    let edge = self.tree.edges[index];
                    let child = if edge.child == NONE {
                        self.expand_edge(node, index, &line)
                    } else {
                        edge.child
                    };
                    if self.tree.node(child).kind == Kind::Chance {
                        into_chance = Some(edge.mv);
                    } else {
                        let (reveal, told) = self.certain(&line, edge.mv);
                        line.play(edge.mv, reveal, told, self.tree.node(child).move_kind);
                    }
                    node = child;
                }
                Kind::Chance => {
                    let o = self.select_outcome(node);
                    let index = self.tree.node(node).first as usize + o;
                    let outcome = self.tree.outcomes[index];
                    let mv = into_chance.take().expect("the move into a chance node");
                    line.play(mv, outcome.reveal, outcome.told, 3);
                    node = if outcome.child == NONE {
                        let child = self.tree.add(Node::leaf(3));
                        self.tree.outcomes[index].child = child;
                        child
                    } else {
                        outcome.child
                    };
                }
                Kind::Terminal => unreachable!("handled above"),
            }
        }
    }

    /// The end of a simulation at a position not evaluated yet: the rules, a kill probe, the
    /// cache, or else the network.
    fn evaluate(&mut self, path: Vec<u32>, line: Line, row: Row, cache: Option<&Cache>) -> Visit {
        let node = *path.last().expect("a path");
        let at_root = path.len() == 1;
        let board = line.board();
        let us = board.turn();
        let all = board.legal_moves();
        let mut moves: Vec<Move> = Vec::new();
        // The rules, in the order of rule 8.9; then, below the root, the repetition the tree
        // sees coming and a kill probe.
        let mut proof = if all.is_empty() {
            Some(Proof::KILLED)
        } else if matches!(repetition(board, &line.stretch), Some(Verdict::Draw)) {
            Some(Proof::DRAW)
        } else {
            None
        };
        if proof.is_none() {
            moves = if line.stretch.len() >= 7 {
                all.iter()
                    .copied()
                    .filter(|&mv| forbidden(board, &line.stretch, mv).is_none())
                    .collect()
            } else {
                all.iter().copied().collect()
            };
            if moves.is_empty() {
                proof = Some(Proof::LOSS);
            } else if line.position.limit_count() >= MOVE_LIMIT || board.occupied().count() == 2 {
                proof = Some(Proof::DRAW);
            } else if !at_root {
                proof = match line.cycle() {
                    Some(v) if v >= 1.0 => Some(Proof::WIN),
                    Some(_) => Some(Proof::DRAW),
                    None => None,
                };
            }
        }
        if proof.is_none() && !at_root && self.settings.kill_depth > 0 {
            let s = &self.settings;
            proof = kill::probe(
                board,
                line.position.pools(),
                line.position.limit_count(),
                &line.stretch,
                s.kill_depth,
                s.kill_budget,
            )
            .map(|moves| Proof { ev: 1.0, draw: 0.0, kill: Some(Kill::Win(moves)) });
        }
        if let Some(proof) = proof {
            let leaf = self.tree.node_mut(node);
            leaf.kind = Kind::Terminal;
            leaf.proof = Some(proof);
            leaf.n = 1;
            leaf.inflight -= 1;
            (leaf.ev, leaf.draw) = (proof.ev, proof.draw);
            self.tree.backup(&path, (0, 0.5, 0.0));
            return Visit::Done(line.depth);
        }

        let pool = line.position.pool(us);
        let mut odds = [0.0f32; 6];
        let size = pool.size().max(1) as f32;
        for (k, identity) in PieceType::IDENTITIES.into_iter().enumerate() {
            odds[k] = pool.count(identity) as f32 / size;
        }
        let arbiter = self.context.view == View::Arbiter;
        let values = moves
            .iter()
            .map(|mv| {
                if !board.is_dark(mv.from()) {
                    0
                } else if arbiter {
                    self.context.known(board, mv.from()).map_or(1, |id| 1 + id.index() as u8)
                } else {
                    1
                }
            })
            .collect();
        let history = line.history(&self.context, self.history);
        let snapshot = Snapshot {
            board,
            pools: line.position.pools(),
            limit: line.position.limit_count(),
            knowledge: self.context.knowledge(us),
            rules: self.context.rules,
            layout: if arbiter { self.context.layout.as_ref() } else { None },
            history: &history,
            last_moves: line.last_moves,
            repetition: line.repetition(),
            moves: &moves,
        };
        let hash = encode::encode(&snapshot, self.history, false, row);
        let leaf = Leaf { path, moves, values, odds, hash, depth: line.depth };
        if let Some(found) = cache.and_then(|cache| cache.get(hash)) {
            let depth = leaf.depth;
            self.finish(&leaf, found.output());
            return Visit::Done(depth);
        }
        Visit::Wait(leaf)
    }

    /// Writes the root's input mirrored left to right into `row`, for a root the first
    /// simulation left waiting as `leaf`: a symmetry of the rules, whose evaluation the player
    /// averages with the unmirrored one.
    pub fn mirrored_root(&self, leaf: &Leaf, row: Row) {
        let line = Line::new(&self.context);
        let us = line.position.turn();
        let history = line.history(&self.context, self.history);
        let arbiter = self.context.view == View::Arbiter;
        let snapshot = Snapshot {
            board: line.board(),
            pools: line.position.pools(),
            limit: line.position.limit_count(),
            knowledge: self.context.knowledge(us),
            rules: self.context.rules,
            layout: if arbiter { self.context.layout.as_ref() } else { None },
            history: &history,
            last_moves: line.last_moves,
            repetition: line.repetition(),
            moves: &leaf.moves,
        };
        encode::encode(&snapshot, self.history, true, row);
    }

    /// Completes a simulation with the network's outputs for its leaf.
    pub fn finish(&mut self, leaf: &Leaf, output: Output) {
        let node = *leaf.path.last().expect("a path");
        let n = leaf.moves.len();
        let t = self.settings.policy_temperature;
        let max = output.policy[..n].iter().fold(f32::MIN, |a, &b| a.max(b));
        let exps: Vec<f32> = output.policy[..n].iter().map(|&l| ((l - max) / t).exp()).collect();
        let sum: f32 = exps.iter().sum();
        let first = self.tree.edges.len() as u32;
        let (outputs, _) = output.values.as_chunks::<VALUES>();
        for (((&mv, &which), v), &exp) in
            leaf.moves.iter().zip(&leaf.values).zip(outputs).zip(&exps)
        {
            let mut values = [0u16; 6];
            for (value, &estimate) in values.iter_mut().zip(&v[1..]) {
                *value = (estimate.clamp(0.0, 1.0) * 65535.0).round() as u16;
            }
            let value = match which {
                0 => v[0],
                1 => leaf.odds.iter().zip(&v[1..]).map(|(p, q)| p * q).sum(),
                k => v[usize::from(k) - 1],
            };
            let prior = if sum > 0.0 { exp / sum } else { 1.0 / n as f32 };
            self.tree.edges.push(Edge { mv, prior, value, values, child: NONE });
        }
        let [win, draw, _] = output.wdl;
        let ev = (win + draw / 2.0).clamp(0.0, 1.0);
        let leaf_node = self.tree.node_mut(node);
        leaf_node.kind = Kind::Decision;
        leaf_node.first = first;
        leaf_node.count = n as u32;
        (leaf_node.net_ev, leaf_node.net_draw, leaf_node.moves_left) =
            (ev, draw, output.moves_left);
        (leaf_node.ev, leaf_node.draw) = (ev, draw);
        leaf_node.n = 1;
        leaf_node.inflight = leaf_node.inflight.saturating_sub(1);
        self.tree.backup(&leaf.path, (0, 0.5, 0.0));
    }

    /// Gives up a simulation that waited for the network, as when a search stops.
    pub fn abandon(&mut self, leaf: &Leaf) {
        self.tree.abandon(&leaf.path);
    }

    /// Visits of the root's move at edge `i`.
    pub fn edge_visits(&self, i: usize) -> u32 {
        let edge = self.tree.edges(Tree::ROOT)[i];
        if edge.child == NONE { 0 } else { self.tree.node(edge.child).n }
    }

    /// The simulations through the root's move at edge `i`, those under way included.
    pub fn edge_started(&self, i: usize) -> u32 {
        let edge = self.tree.edges(Tree::ROOT)[i];
        if edge.child == NONE { 0 } else { self.visits(edge.child) }
    }

    /// The value of the root's move at edge `i`, for the root's side: searched, or estimated.
    pub fn edge_value(&self, i: usize) -> (f32, f32) {
        let edge = self.tree.edges(Tree::ROOT)[i];
        if edge.child != NONE && self.tree.node(edge.child).is_known() {
            for_parent(self.tree.node(edge.child))
        } else {
            (edge.value, self.tree.node(Tree::ROOT).net_draw)
        }
    }

    /// The proof of the root's move at edge `i`, for the root's side.
    pub fn edge_proof(&self, i: usize) -> Option<Proof> {
        let edge = self.tree.edges(Tree::ROOT)[i];
        if edge.child == NONE {
            return None;
        }
        let child = self.tree.node(edge.child);
        child.proof.map(|p| if child.kind == Kind::Chance { p } else { p.flipped() })
    }

    /// The root's move to play: a proven win in the fewest moves, else the most visited move
    /// (the better valued of equals), never a proven loss while there is anything else.
    pub fn best(&self) -> Option<usize> {
        let edges = self.tree.edges(Tree::ROOT);
        if edges.is_empty() {
            return None;
        }
        let mut best: Option<(usize, (u8, i64, f32))> = None;
        for i in 0..edges.len() {
            let key = match self.edge_proof(i) {
                Some(p) if p.is_win() => {
                    let moves = match p.kill {
                        Some(Kill::Win(n)) => i64::from(n),
                        _ => 1_000,
                    };
                    (3u8, -moves, 1.0)
                }
                Some(p) if p.is_loss() => {
                    let moves = match p.kill {
                        Some(Kill::Loss(n)) => i64::from(n),
                        _ => 0,
                    };
                    (0, moves, 0.0)
                }
                _ => (1, i64::from(self.edge_visits(i)), self.edge_value(i).0),
            };
            if best.is_none_or(|(_, b)| {
                key.0 > b.0 || (key.0 == b.0 && (key.1 > b.1 || (key.1 == b.1 && key.2 > b.2)))
            }) {
                best = Some((i, key));
            }
        }
        best.map(|(i, _)| i)
    }

    /// The root's value as the protocol reports it.
    pub fn eval(&self) -> Eval {
        let root = self.tree.node(Tree::ROOT);
        let kill = root.proof.and_then(|p| p.kill).map(protocol_kill);
        Eval { ev: f64::from(root.ev), kill, wdl: Some(wdl(root.ev, root.draw)) }
    }

    /// The line the search expects from the root's move at edge `first`: the most visited move
    /// at each decision node, the most likely outcome at each chance node.
    pub fn line_from(&self, first: usize, max: usize) -> Vec<Move> {
        let edges = self.tree.edges(Tree::ROOT);
        let mut line = vec![edges[first].mv];
        let mut node = edges[first].child;
        while node != NONE && line.len() < max {
            let current = self.tree.node(node);
            match current.kind {
                Kind::Chance => {
                    let outcomes = self.tree.outcomes(node);
                    let mut best = 0;
                    for (i, o) in outcomes.iter().enumerate() {
                        if o.p > outcomes[best].p + 1e-6 {
                            best = i;
                        }
                    }
                    node = outcomes[best].child;
                }
                Kind::Decision if current.n > 1 => {
                    let edges = self.tree.edges(node);
                    let Some((i, _)) = edges
                        .iter()
                        .enumerate()
                        .filter(|(_, e)| e.child != NONE)
                        .max_by_key(|(_, e)| self.tree.node(e.child).n)
                    else {
                        break;
                    };
                    line.push(edges[i].mv);
                    node = edges[i].child;
                }
                _ => break,
            }
        }
        line
    }

    /// The `k` most visited root moves, as the protocol reports candidates.
    pub fn candidates(&self, k: usize) -> Vec<Candidate> {
        let edges = self.tree.edges(Tree::ROOT);
        let mut order: Vec<usize> = (0..edges.len()).collect();
        order.sort_by_key(|&i| {
            std::cmp::Reverse((self.edge_visits(i), (self.edge_value(i).0 * 1e6) as i64))
        });
        order.truncate(k);
        let root = &self.context;
        let board = root.position.board();
        let us = board.turn();
        let arbiter = root.view == View::Arbiter;
        order
            .into_iter()
            .map(|i| {
                let edge = edges[i];
                let (ev, draw) = self.edge_value(i);
                let kill = self.edge_proof(i).and_then(|p| p.kill).map(protocol_kill);
                let mut reveals = Vec::new();
                let mut captures = Vec::new();
                let chance = (edge.child != NONE
                    && self.tree.node(edge.child).kind == Kind::Chance)
                    .then_some(edge.child);
                if board.is_dark(edge.mv.from()) && !arbiter {
                    for (identity, p) in odds(root.position.pool(us)) {
                        let ev = match chance {
                            Some(c) => self.outcome_average(c, |o| o.reveal == identity),
                            None => edge.value_as(identity),
                        };
                        reveals.push(RevealEval {
                            identity: identity.expect("an identity"),
                            p: f64::from(p),
                            eval: Eval::ev(f64::from(ev)),
                        });
                    }
                }
                if board.is_dark(edge.mv.to()) && !arbiter && root.view.is_told(us, root.rules) {
                    for (identity, p) in odds(root.position.pool(us.opponent())) {
                        let ev = match chance {
                            Some(c) => self.outcome_average(c, |o| o.told == identity),
                            None => edge.value,
                        };
                        captures.push(RevealEval {
                            identity: identity.expect("an identity"),
                            p: f64::from(p),
                            eval: Eval::ev(f64::from(ev)),
                        });
                    }
                }
                Candidate {
                    mv: edge.mv,
                    eval: Eval { ev: f64::from(ev), kill, wdl: Some(wdl(ev, draw)) },
                    reveals,
                    captures,
                    visits: Some(u64::from(self.edge_visits(i))),
                    line: self.line_from(i, 24),
                }
            })
            .collect()
    }

    /// The average value of a chance node's outcomes that `keep` keeps, for the side that moved.
    fn outcome_average(&self, chance: u32, keep: impl Fn(&Outcome) -> bool) -> f32 {
        let net_draw = self.tree.node(chance).net_draw;
        let (mut sum, mut weight) = (0.0, 0.0);
        for outcome in self.tree.outcomes(chance).iter().filter(|o| keep(o)) {
            sum += outcome.p * self.tree.outcome_value(outcome, net_draw).0;
            weight += outcome.p;
        }
        if weight > 0.0 { sum / weight } else { 0.5 }
    }
}

/// A softmax.
pub fn softmax(scores: &[f32]) -> Vec<f32> {
    let max = scores.iter().fold(f32::MIN, |a, &b| a.max(b));
    let exps: Vec<f32> = scores.iter().map(|&s| (s - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    exps.into_iter().map(|e| e / sum).collect()
}

/// Win, draw and loss from an expected score and a draw probability.
pub fn wdl(ev: f32, draw: f32) -> [f64; 3] {
    let draw = f64::from(draw.clamp(0.0, 1.0));
    let ev = f64::from(ev.clamp(0.0, 1.0));
    let win = (ev - draw / 2.0).clamp(0.0, 1.0 - draw);
    [win, draw, (1.0 - win - draw).max(0.0)]
}

/// A kill as the protocol counts it: the side to move's own moves, or the opponent's.
pub fn protocol_kill(kill: Kill) -> i32 {
    match kill {
        Kill::Win(n) => ((i32::from(n) + 1) / 2).max(1),
        Kill::Loss(n) => -(i32::from(n) / 2).max(1),
    }
}

#[cfg(test)]
mod invariants {
    use jieqi_core::View;
    use jieqi_engine_kit::search::{Limits, Root};

    use super::play::{self, Stopper};
    use super::tree::{Kind, NONE, Tree, for_parent};
    use super::*;
    use crate::bench;
    use crate::cache::Cache;
    use crate::net::stub::Hashed;

    /// Checks every node of a finished search's tree: nothing left under way, values in range,
    /// the visits and priors adding up, and each value the average its children make.
    fn check(tree: &Tree, what: &str) {
        for (i, node) in tree.nodes.iter().enumerate() {
            let at = format!("{what}, node {i} ({:?})", node.kind);
            assert_eq!(node.inflight, 0, "{at}: visits left under way");
            assert!((0.0..=1.0).contains(&node.ev), "{at}: ev {}", node.ev);
            assert!((0.0..=1.0).contains(&node.draw), "{at}: draw {}", node.draw);
            match node.kind {
                Kind::Decision => {
                    let edges = tree.edges(i as u32);
                    let child_n: u32 = edges
                        .iter()
                        .filter(|e| e.child != NONE)
                        .map(|e| tree.node(e.child).n)
                        .sum();
                    assert_eq!(node.child_n, child_n, "{at}: the children's visits");
                    if node.proof.is_none() {
                        assert_eq!(node.n, 1 + child_n, "{at}: visits");
                    }
                    let prior: f32 = edges.iter().map(|e| e.prior).sum();
                    assert!((prior - 1.0).abs() < 1e-3, "{at}: priors add up to {prior}");
                    if node.proof.is_none() {
                        let sum: f64 = edges
                            .iter()
                            .filter(|e| e.child != NONE && tree.node(e.child).n > 0)
                            .map(|e| {
                                let child = tree.node(e.child);
                                f64::from(child.n) * f64::from(for_parent(child).0)
                            })
                            .sum();
                        let expected = (f64::from(node.net_ev) + sum) / (1.0 + f64::from(child_n));
                        assert!(
                            (expected - f64::from(node.ev)).abs() < 2e-3,
                            "{at}: ev {} where its children make {expected}",
                            node.ev
                        );
                    }
                }
                Kind::Chance => {
                    let outcomes = tree.outcomes(i as u32);
                    let p: f32 = outcomes.iter().map(|o| o.p).sum();
                    assert!((p - 1.0).abs() < 1e-3, "{at}: odds add up to {p}");
                    let n: u32 = outcomes
                        .iter()
                        .filter(|o| o.child != NONE)
                        .map(|o| tree.node(o.child).n)
                        .sum();
                    if node.proof.is_none() {
                        assert_eq!(node.n, n, "{at}: visits");
                        let expected: f32 = outcomes
                            .iter()
                            .map(|o| o.p * tree.outcome_value(o, node.net_draw).0)
                            .sum();
                        assert!(
                            (expected - node.ev).abs() < 2e-3,
                            "{at}: ev {} where its outcomes make {expected}",
                            node.ev
                        );
                    }
                }
                Kind::Leaf | Kind::Terminal => {}
            }
        }
        let root = tree.node(Tree::ROOT);
        assert!(root.kind != Kind::Leaf, "{what}: the root was searched");
    }

    #[test]
    fn the_root_is_valued_by_the_moves_it_would_play_not_by_its_visits() {
        // A root as a fast Gumbel search leaves it: its likeliest move good and visited twice,
        // seven poor moves visited once each, as sequential halving visits them, and two moves
        // not at all.
        let game = &bench::positions()[0];
        let root = Root {
            view: View::of(game.turn()),
            position: game.position(),
            layout: None,
            stretch: game.stretch(),
            game: Some(game),
        };
        let mut search = Search::new(Context::new(&root, game.rules()), Settings::selfplay(), 3);
        let moves: Vec<Move> = game.legal_moves().iter().copied().take(10).collect();
        assert_eq!(moves.len(), 10);
        let tree = &mut search.tree;
        let (mut sum_ev, mut child_n) = (0.0f64, 0u32);
        for (i, &mv) in moves.iter().enumerate() {
            // The prior, the visits and the value for the root's side.
            let (prior, visits, value) = match i {
                0 => (0.6, 2, 0.6),
                1..=7 => (0.05, 1, 0.2),
                _ => (0.025, 0, 0.3),
            };
            let child = if visits > 0 {
                sum_ev += f64::from(visits) * f64::from(value);
                child_n += visits;
                // A child's value is for its own side to move, the root's opponent.
                let ev = 1.0 - value;
                tree.add(Node { kind: Kind::Decision, n: visits, ev, net_ev: ev, ..Node::leaf(0) })
            } else {
                NONE
            };
            tree.edges.push(Edge { mv, prior, value, values: [0; 6], child });
        }
        let node = tree.node_mut(Tree::ROOT);
        (node.kind, node.first, node.count) = (Kind::Decision, 0, moves.len() as u32);
        (node.net_ev, node.n, node.child_n, node.sum_ev) = (0.5, 1 + child_n, child_n, sum_ev);
        tree.refresh_decision(Tree::ROOT);

        let average = search.tree.node(Tree::ROOT).ev;
        assert!((average - 0.31).abs() < 1e-3, "the average over the visits is {average}");
        let (ev, draw) = search.improved_value(Tree::ROOT);
        assert!((ev - 0.6).abs() < 0.01, "the improved policy's value is {ev}");
        assert_eq!(draw, 0.0);
        // A proven root is worth exactly its proof.
        search.tree.node_mut(Tree::ROOT).proof = Some(Proof::DRAW);
        assert_eq!(search.improved_value(Tree::ROOT), (0.5, 1.0));
    }

    #[test]
    fn searches_keep_their_trees_consistent() {
        for (k, settings) in [Settings::play(), Settings::selfplay()].into_iter().enumerate() {
            let settings = Settings { proof_budget: 0, ..settings };
            for (i, game) in bench::positions().iter().enumerate() {
                let root = Root {
                    view: View::of(game.turn()),
                    position: game.position(),
                    layout: None,
                    stretch: game.stretch(),
                    game: Some(game),
                };
                let mut search =
                    Search::new(Context::new(&root, game.rules()), settings.clone(), 3);
                let limits = Limits { nodes: Some(1500), ..Limits::default() };
                let cache = Cache::new(1 << 12);
                play::run(
                    &mut search,
                    &Hashed,
                    &cache,
                    &limits,
                    16,
                    &Stopper::default(),
                    &mut |_| {},
                )
                .expect("the stand-in network never fails");
                let what = format!("settings {k}, position {i}");
                check(&search.tree, &what);
                // What is kept for the next move: the subtree after the most visited move and its
                // most visited outcome.
                let Some(best) = search.best() else { continue };
                let mut next = search.tree.edges(Tree::ROOT)[best].child;
                if next != NONE && search.tree.node(next).kind == Kind::Chance {
                    next = search
                        .tree
                        .outcomes(next)
                        .iter()
                        .filter(|o| o.child != NONE)
                        .max_by_key(|o| search.tree.node(o.child).n)
                        .map_or(NONE, |o| o.child);
                }
                if next != NONE && search.tree.node(next).kind == Kind::Decision {
                    check(&search.tree.subtree(next), &format!("{what}, kept"));
                }
            }
        }
    }
}
