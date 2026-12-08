//! The tree: decision, chance and terminal nodes in one arena, their values and their proofs.
//!
//! Every value belongs to the node's owner: the side to move for a decision or terminal node,
//! the side that made the move for a chance node. A value is an expected score (`ev`, a win 1, a
//! draw ½) and the probability of a draw.
//!
//! A decision node's value is (v + Σ N(a) · Q(a)) / (1 + Σ N(a)): the network's value v and the
//! children's *current* values Q(a), weighted by their visits. A chance node's value is the
//! probability-weighted average of its outcomes, each the searched value if the outcome was
//! visited and the network's value for that identity if not. Both are kept up to date in
//! constant time per node on the line of a simulation.

use jieqi_core::{Move, PieceType};

/// No node.
pub const NONE: u32 = u32::MAX;

/// What a node is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// A position not evaluated yet.
    Leaf,
    /// A position whose side to move chooses a move.
    Decision,
    /// A move whose outcome is drawn.
    Chance,
    /// A position the rules end, or that the tree ends as a repetition.
    Terminal,
}

/// A forced end of the game by rule 8.1, in moves from the node, for its owner.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kill {
    /// The owner kills or traps within this many moves.
    Win(u16),
    /// The owner is killed or trapped within this many moves.
    Loss(u16),
}

/// An exact value: a proof.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Proof {
    /// The expected score.
    pub ev: f32,
    /// The probability of a draw.
    pub draw: f32,
    /// A kill, when the result is one.
    pub kill: Option<Kill>,
}

impl Proof {
    /// A loss by rule 8.1, now.
    pub const KILLED: Proof = Proof { ev: 0.0, draw: 0.0, kill: Some(Kill::Loss(0)) };
    /// A draw.
    pub const DRAW: Proof = Proof { ev: 0.5, draw: 1.0, kill: None };
    /// A win that is certain but no kill, such as the repetition rules give.
    pub const WIN: Proof = Proof { ev: 1.0, draw: 0.0, kill: None };
    /// A loss that is certain but no kill.
    pub const LOSS: Proof = Proof { ev: 0.0, draw: 0.0, kill: None };

    /// The same proof for the other side, a move earlier.
    #[must_use]
    pub fn flipped(self) -> Proof {
        Proof {
            ev: 1.0 - self.ev,
            draw: self.draw,
            kill: self.kill.map(|kill| match kill {
                Kill::Win(n) => Kill::Loss(n.saturating_add(1)),
                Kill::Loss(n) => Kill::Win(n.saturating_add(1)),
            }),
        }
    }

    /// Whether the owner wins for certain.
    pub fn is_win(self) -> bool {
        self.ev >= 1.0
    }

    /// Whether the owner loses for certain.
    pub fn is_loss(self) -> bool {
        self.ev <= 0.0
    }
}

/// A node.
#[derive(Clone, Debug)]
pub struct Node {
    /// What it is.
    pub kind: Kind,
    /// The kind of the move that led to it, for the repetition rules: 0 idle, 1 chase, 2 jiang,
    /// 3 a capture or a reveal.
    pub move_kind: u8,
    /// Visits completed.
    pub n: u32,
    /// Visits under way.
    pub inflight: u32,
    /// The current expected score, for the owner.
    pub ev: f32,
    /// The current probability of a draw.
    pub draw: f32,
    /// The network's expected score (decision nodes), or the action value of the move (chance
    /// nodes).
    pub net_ev: f32,
    /// The network's probability of a draw.
    pub net_draw: f32,
    /// The moves the network expects the game to last.
    pub moves_left: f32,
    /// Σ N(a) · Q(a) over the children, for the owner.
    pub sum_ev: f64,
    /// Σ N(a) · draw(a).
    pub sum_draw: f64,
    /// Σ N(a).
    pub child_n: u32,
    /// The first edge or outcome.
    pub first: u32,
    /// How many edges or outcomes.
    pub count: u32,
    /// The exact value, once it is known.
    pub proof: Option<Proof>,
}

impl Node {
    /// A position not evaluated yet, reached by a move of this kind.
    pub fn leaf(move_kind: u8) -> Node {
        Node {
            kind: Kind::Leaf,
            move_kind,
            n: 0,
            inflight: 0,
            ev: 0.5,
            draw: 0.0,
            net_ev: 0.5,
            net_draw: 0.0,
            moves_left: 0.0,
            sum_ev: 0.0,
            sum_draw: 0.0,
            child_n: 0,
            first: 0,
            count: 0,
            proof: None,
        }
    }

    /// Whether it has been visited or is known exactly: whether its value means something.
    pub fn is_known(&self) -> bool {
        self.n > 0 || self.proof.is_some()
    }
}

/// A move from a decision node.
#[derive(Clone, Copy, Debug)]
pub struct Edge {
    /// The move.
    pub mv: Move,
    /// Its prior probability.
    pub prior: f32,
    /// Its action value: the network's expected score after the move, for its side, averaged
    /// over its outcomes with the pool odds.
    pub value: f32,
    /// The action value for each identity, Advisor to Soldier, × 65535, for a move of a dark
    /// piece.
    pub values: [u16; 6],
    /// The node it leads to.
    pub child: u32,
}

impl Edge {
    /// The action value if the moving piece turns out to be `identity`.
    pub fn value_as(&self, identity: Option<PieceType>) -> f32 {
        match identity {
            Some(identity) => f32::from(self.values[identity.index() - 1]) / 65535.0,
            None => self.value,
        }
    }
}

/// An outcome of a chance node.
#[derive(Clone, Copy, Debug)]
pub struct Outcome {
    /// What the moving piece turns out to be.
    pub reveal: Option<PieceType>,
    /// What the captured piece turns out to be, when the searching side is told.
    pub told: Option<PieceType>,
    /// Its probability.
    pub p: f32,
    /// The network's value of the move for this outcome, for the side that moved.
    pub estimate: f32,
    /// The node it leads to.
    pub child: u32,
}

/// The arena.
#[derive(Clone, Debug, Default)]
pub struct Tree {
    /// The nodes; the root is the first.
    pub nodes: Vec<Node>,
    /// The edges of the decision nodes.
    pub edges: Vec<Edge>,
    /// The outcomes of the chance nodes.
    pub outcomes: Vec<Outcome>,
}

/// The value of child `node` for the owner of its parent: the same owner for a chance node,
/// the other side for any other.
#[inline]
pub fn for_parent(node: &Node) -> (f32, f32) {
    if node.kind == Kind::Chance { (node.ev, node.draw) } else { (1.0 - node.ev, node.draw) }
}

impl Tree {
    /// A tree with an unevaluated root.
    pub fn new() -> Tree {
        Tree { nodes: vec![Node::leaf(3)], edges: Vec::new(), outcomes: Vec::new() }
    }

    /// The root.
    pub const ROOT: u32 = 0;

    /// Adds a node.
    pub fn add(&mut self, node: Node) -> u32 {
        self.nodes.push(node);
        (self.nodes.len() - 1) as u32
    }

    /// A node.
    #[inline]
    pub fn node(&self, i: u32) -> &Node {
        &self.nodes[i as usize]
    }

    /// A node, to change.
    #[inline]
    pub fn node_mut(&mut self, i: u32) -> &mut Node {
        &mut self.nodes[i as usize]
    }

    /// The edges of a decision node.
    #[inline]
    pub fn edges(&self, i: u32) -> &[Edge] {
        let node = self.node(i);
        &self.edges[node.first as usize..(node.first + node.count) as usize]
    }

    /// The outcomes of a chance node.
    #[inline]
    pub fn outcomes(&self, i: u32) -> &[Outcome] {
        let node = self.node(i);
        &self.outcomes[node.first as usize..(node.first + node.count) as usize]
    }

    /// The value of an outcome for the side that moved: searched, or estimated.
    #[inline]
    pub fn outcome_value(&self, outcome: &Outcome, net_draw: f32) -> (f32, f32) {
        if outcome.child != NONE && self.node(outcome.child).is_known() {
            for_parent(self.node(outcome.child))
        } else {
            (outcome.estimate, net_draw)
        }
    }

    /// Recomputes a chance node's value from its outcomes.
    pub fn refresh_chance(&mut self, i: u32) {
        let node = self.node(i);
        if let Some(proof) = node.proof {
            let node = self.node_mut(i);
            (node.ev, node.draw) = (proof.ev, proof.draw);
            return;
        }
        let net_draw = node.net_draw;
        let (mut ev, mut draw) = (0.0f32, 0.0f32);
        for outcome in self.outcomes(i) {
            let (e, d) = self.outcome_value(outcome, net_draw);
            ev += outcome.p * e;
            draw += outcome.p * d;
        }
        let node = self.node_mut(i);
        (node.ev, node.draw) = (ev, draw);
    }

    /// Recomputes a decision node's value from its sums.
    pub fn refresh_decision(&mut self, i: u32) {
        let node = self.node_mut(i);
        if let Some(proof) = node.proof {
            (node.ev, node.draw) = (proof.ev, proof.draw);
        } else {
            let k = 1.0 + f64::from(node.child_n);
            node.ev = ((f64::from(node.net_ev) + node.sum_ev) / k) as f32;
            node.draw = ((f64::from(node.net_draw) + node.sum_draw) / k) as f32;
        }
    }

    /// Whether a decision node has become proven, from its children's proofs.
    /// A node proven already is looked at again: a quicker win than the one it has may be
    /// found among its children.
    pub fn prove_decision(&mut self, i: u32) {
        // The quickest kill is the best win; a certain win that is no kill comes after kills.
        let rank = |p: Proof| match p.kill {
            Some(Kill::Win(n)) => u32::from(n),
            _ => u32::MAX,
        };
        // Among results that are not wins, the best expected score, and among losses the slowest.
        let better = |a: Proof, b: Proof| {
            if a.ev != b.ev {
                return a.ev > b.ev;
            }
            match (a.kill, b.kill) {
                (Some(Kill::Loss(n)), Some(Kill::Loss(m))) => n > m,
                (None, Some(Kill::Loss(_))) => true,
                _ => false,
            }
        };
        let mut all = true;
        let mut win: Option<Proof> = None;
        let mut best: Option<Proof> = None;
        for edge in self.edges(i) {
            let child = (edge.child != NONE).then(|| self.node(edge.child));
            let Some(proof) = child.and_then(|c| {
                c.proof.map(|p| if c.kind == Kind::Chance { p } else { p.flipped() })
            }) else {
                all = false;
                continue;
            };
            if proof.is_win() {
                if win.is_none_or(|w| rank(proof) < rank(w)) {
                    win = Some(proof);
                }
            } else if best.is_none_or(|b| better(proof, b)) {
                best = Some(proof);
            }
        }
        let proven = win.or(if all { best } else { None });
        if proven.is_some() {
            self.node_mut(i).proof = proven;
            self.refresh_decision(i);
        }
    }

    /// Whether a chance node has become proven: only when every outcome is.
    pub fn prove_chance(&mut self, i: u32) {
        if self.node(i).proof.is_some() {
            return;
        }
        let (mut ev, mut draw) = (0.0f32, 0.0f32);
        let (mut wins, mut losses, mut longest) = (true, true, 0u16);
        for outcome in self.outcomes(i) {
            if outcome.child == NONE {
                return;
            }
            let Some(proof) = self.node(outcome.child).proof else { return };
            let proof = proof.flipped();
            ev += outcome.p * proof.ev;
            draw += outcome.p * proof.draw;
            match proof.kill {
                Some(Kill::Win(n)) => {
                    losses = false;
                    longest = longest.max(n);
                }
                Some(Kill::Loss(n)) => {
                    wins = false;
                    longest = longest.max(n);
                }
                None => (wins, losses) = (false, false),
            }
        }
        let kill = if wins {
            Some(Kill::Win(longest))
        } else if losses {
            Some(Kill::Loss(longest))
        } else {
            None
        };
        // An average of certain outcomes is exact, but a win or a loss only when every outcome
        // is one.
        let ev = if wins {
            1.0
        } else if losses {
            0.0
        } else {
            ev.clamp(0.0, 1.0)
        };
        self.node_mut(i).proof = Some(Proof { ev, draw, kill });
        self.refresh_chance(i);
    }

    /// Backs up a simulation along `path`, root first, whose last node has just been visited:
    /// `old` is that node's visits and value before the visit.
    pub fn backup(&mut self, path: &[u32], old: (u32, f32, f32)) {
        let mut old = old;
        let mut child = *path.last().expect("a path");
        for &parent in path[..path.len() - 1].iter().rev() {
            let c = self.node(child);
            let new = (c.n, c.ev, c.draw);
            let same = c.kind == Kind::Chance;
            let proven = c.proof.is_some();
            let p = self.node(parent);
            let parent_old = (p.n, p.ev, p.draw);
            let kind = p.kind;
            let p = self.node_mut(parent);
            p.inflight = p.inflight.saturating_sub(1);
            p.n += 1;
            match kind {
                Kind::Decision => {
                    let conv = |ev: f32| f64::from(if same { ev } else { 1.0 - ev });
                    p.sum_ev += f64::from(new.0) * conv(new.1) - f64::from(old.0) * conv(old.1);
                    p.sum_draw +=
                        f64::from(new.0) * f64::from(new.2) - f64::from(old.0) * f64::from(old.2);
                    p.child_n += new.0 - old.0;
                    if proven {
                        self.prove_decision(parent);
                    }
                    self.refresh_decision(parent);
                }
                Kind::Chance => {
                    if proven {
                        self.prove_chance(parent);
                    }
                    self.refresh_chance(parent);
                }
                Kind::Leaf | Kind::Terminal => {
                    unreachable!("a parent is a decision or a chance node")
                }
            }
            old = parent_old;
            child = parent;
        }
    }

    /// Takes back the visits under way that a simulation added along `path` and then gave up.
    pub fn abandon(&mut self, path: &[u32]) {
        for &i in path {
            let node = self.node_mut(i);
            node.inflight = node.inflight.saturating_sub(1);
        }
    }

    /// A new tree holding only the subtree of `root`, which becomes the new root.
    #[must_use]
    pub fn subtree(&self, root: u32) -> Tree {
        let mut tree = Tree::default();
        let mut map = vec![NONE; self.nodes.len()];
        let mut stack = vec![root];
        // Nodes are copied first, in the order they are found; children are linked after.
        let mut order = Vec::new();
        while let Some(i) = stack.pop() {
            map[i as usize] = tree.nodes.len() as u32;
            tree.nodes.push(self.node(i).clone());
            order.push(i);
            let node = self.node(i);
            match node.kind {
                Kind::Decision => {
                    stack.extend(self.edges(i).iter().rev().map(|e| e.child).filter(|&c| c != NONE))
                }
                Kind::Chance => stack
                    .extend(self.outcomes(i).iter().rev().map(|o| o.child).filter(|&c| c != NONE)),
                _ => {}
            }
        }
        for (new, &old) in order.iter().enumerate() {
            let node = self.node(old);
            match node.kind {
                Kind::Decision => {
                    let first = tree.edges.len() as u32;
                    for edge in self.edges(old) {
                        let child =
                            if edge.child == NONE { NONE } else { map[edge.child as usize] };
                        tree.edges.push(Edge { child, ..*edge });
                    }
                    tree.nodes[new].first = first;
                }
                Kind::Chance => {
                    let first = tree.outcomes.len() as u32;
                    for outcome in self.outcomes(old) {
                        let child =
                            if outcome.child == NONE { NONE } else { map[outcome.child as usize] };
                        tree.outcomes.push(Outcome { child, ..*outcome });
                    }
                    tree.nodes[new].first = first;
                }
                _ => {}
            }
            tree.nodes[new].inflight = 0;
        }
        tree
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proofs_flip_and_count_moves() {
        assert_eq!(Proof::KILLED.flipped().kill, Some(Kill::Win(1)));
        assert_eq!(Proof::KILLED.flipped().flipped().kill, Some(Kill::Loss(2)));
        assert_eq!(Proof::DRAW.flipped(), Proof::DRAW);
    }

    fn chance_with(tree: &mut Tree, children: &[Option<Proof>], ps: &[f32]) -> u32 {
        let chance = tree.add(Node { kind: Kind::Chance, ..Node::leaf(3) });
        let first = tree.outcomes.len() as u32;
        for (proof, &p) in children.iter().zip(ps) {
            let child = tree.add(Node {
                kind: Kind::Terminal,
                n: 1,
                proof: *proof,
                ev: proof.map_or(0.5, |p| p.ev),
                ..Node::leaf(3)
            });
            tree.outcomes.push(Outcome { reveal: None, told: None, p, estimate: 0.5, child });
        }
        let node = tree.node_mut(chance);
        (node.first, node.count) = (first, children.len() as u32);
        chance
    }

    #[test]
    fn a_chance_node_is_a_kill_only_if_every_outcome_is() {
        let mut tree = Tree::new();
        let all = chance_with(&mut tree, &[Some(Proof::KILLED), Some(Proof::KILLED)], &[0.5, 0.5]);
        tree.prove_chance(all);
        assert_eq!(tree.node(all).proof.unwrap().kill, Some(Kill::Win(1)));
        assert_eq!(tree.node(all).ev, 1.0);
        let mixed =
            chance_with(&mut tree, &[Some(Proof::KILLED), Some(Proof::DRAW)], &[0.25, 0.75]);
        tree.prove_chance(mixed);
        let proof = tree.node(mixed).proof.unwrap();
        assert_eq!(proof.kill, None);
        assert!((proof.ev - (0.25 + 0.75 * 0.5)).abs() < 1e-6);
        let open = chance_with(&mut tree, &[Some(Proof::KILLED), None], &[0.5, 0.5]);
        tree.prove_chance(open);
        assert!(tree.node(open).proof.is_none());
    }
}
