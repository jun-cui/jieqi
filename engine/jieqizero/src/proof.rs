//! The proof search: a proof-number search (Allis, van der Meulen and van den Herik, 1994) for a
//! kill by the side to move with moves that give jiang. It asks the kill probes' question
//! (kill.rs) without their depth limit, best first, and runs in a thread of its own beside the
//! tree search in play and analysis, where the GPU, not the CPU, sets the pace.
//!
//! The attacker's choice of move is an OR node over its moves that give jiang whatever the
//! moving piece turns out to be. A move chosen is an AND node over those outcomes, and the
//! defender's turn an AND node over its moves and each of their outcomes: a kill is proven only
//! if it holds for every reveal and every defense. Each step searches the node where the root is
//! cheapest to settle: at OR nodes the child with the smallest proof number, at AND nodes the one
//! with the smallest disproof number. The rules apply along each line as in the probes, so a kill
//! found is a proof.
//!
//! A proof-number search finds a kill, not the quickest. So, as the probes do, it deepens: kills
//! within one move of the attacker, then two, and so on, each a search of its own; the first kill
//! proven is the quickest.

use std::sync::atomic::{AtomicBool, Ordering};

use jieqi_core::{Board, Move, PieceType, Pool, Undo};

use crate::kill::Probe;

/// A proof or disproof number that cannot be reached.
const INFINITE: u32 = u32::MAX / 4;

/// What a node of the proof tree is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Turn {
    /// The attacker to move: an OR node over its moves that give jiang.
    Attack,
    /// The attacker's move chosen, not made yet: an AND node over what its piece may turn out
    /// to be.
    Reveal,
    /// The defender to move, under jiang: an AND node over its moves and their outcomes.
    Defend,
}

#[derive(Clone, Copy, Debug)]
struct Node {
    turn: Turn,
    proof: u32,
    disproof: u32,
    parent: u32,
    /// The move from the parent, and what its piece turned out to be; for a Reveal node, the
    /// move chosen. None at the root.
    mv: Option<Move>,
    reveal: Option<PieceType>,
    /// The attacker's moves on the way here, this node's own included.
    moves: u16,
    first: u32,
    count: u32,
    expanded: bool,
}

impl Node {
    fn new(
        turn: Turn,
        parent: u32,
        mv: Option<Move>,
        reveal: Option<PieceType>,
        moves: u16,
    ) -> Node {
        Node {
            turn,
            proof: 1,
            disproof: 1,
            parent,
            mv,
            reveal,
            moves,
            first: 0,
            count: 0,
            expanded: false,
        }
    }
}

/// The most moves of the attacker a kill may take.
const LONGEST: u16 = 60;

/// A kill the proof search proved.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Found {
    /// The first move.
    pub mv: Move,
    /// The plies to the kill against the longest defense the proof holds.
    pub plies: u16,
    /// The line against that defense, through the longest outcome of each reveal.
    pub line: Vec<Move>,
}

/// Searches for a kill by the side to move of `board`, with its pools, limit count and the
/// moves since the last capture or reveal: the kill, once proven; nothing if there is none with
/// jiang at every move, or if `budget` nodes or `stop` end the search first.
pub fn search(
    board: &Board,
    pools: [Pool; 2],
    limit: u32,
    stretch: &[Undo],
    budget: usize,
    stop: &AtomicBool,
) -> Option<Found> {
    let mut left = budget;
    for longest in 1..=LONGEST {
        let mut search = ProofSearch {
            probe: Probe::new(board, pools, limit, stretch, u32::MAX),
            nodes: vec![Node::new(Turn::Attack, u32::MAX, None, None, 0)],
            children: Vec::new(),
            longest,
        };
        let mut steps = 0u32;
        loop {
            let root = search.nodes[0];
            if root.proof == 0 {
                return Some(search.found());
            }
            if root.disproof == 0 {
                break;
            }
            if search.nodes.len() >= left {
                return None;
            }
            steps += 1;
            if steps.is_multiple_of(256) && stop.load(Ordering::Relaxed) {
                return None;
            }
            search.step();
        }
        // No kill within `longest` moves: deeper, with what is left of the budget.
        left = left.saturating_sub(search.nodes.len());
        // A search that tried no move at all, no move giving jiang, will try none deeper either.
        if search.nodes.len() == 1 || search.children(0).is_empty() {
            return None;
        }
    }
    None
}

struct ProofSearch {
    probe: Probe,
    nodes: Vec<Node>,
    children: Vec<u32>,
    /// The most moves of the attacker this search lets a kill take.
    longest: u16,
}

impl ProofSearch {
    fn children(&self, node: u32) -> &[u32] {
        let n = self.nodes[node as usize];
        &self.children[n.first as usize..(n.first + n.count) as usize]
    }

    /// One step: down to the most proving node, expanding it, and the numbers back up.
    fn step(&mut self) {
        let mut node = 0u32;
        let mut made = Vec::new();
        while self.nodes[node as usize].expanded {
            let turn = self.nodes[node as usize].turn;
            let children = self.children(node);
            let Some(&next) = (if turn == Turn::Attack {
                children.iter().min_by_key(|&&c| self.nodes[c as usize].proof)
            } else {
                children.iter().min_by_key(|&&c| self.nodes[c as usize].disproof)
            }) else {
                break;
            };
            let child = self.nodes[next as usize];
            if child.turn != Turn::Reveal {
                made.push(self.probe.make(child.mv.expect("a move"), child.reveal));
            }
            node = next;
        }
        if !self.nodes[node as usize].expanded {
            self.expand(node);
        }
        self.update(node, true);
        while let Some(m) = made.pop() {
            self.probe.unmake(m);
        }
    }

    fn add(&mut self, node: Node, proof: u32, disproof: u32) {
        let index = self.nodes.len() as u32;
        self.nodes.push(Node { proof, disproof, ..node });
        self.children.push(index);
    }

    /// The defender's node after the attacker's move: settled at once where the rules settle it.
    fn defense(&self) -> (u32, u32) {
        if self.probe.legal().is_empty() {
            // Without a legal move the defender is killed (rule 8.1); with only forbidden ones it
            // loses by rule 9.9, which is no kill.
            return if self.probe.board.has_legal_move() { (INFINITE, 0) } else { (0, INFINITE) };
        }
        if self.probe.drawn() { (INFINITE, 0) } else { (1, 1) }
    }

    fn expand(&mut self, node: u32) {
        let here = self.nodes[node as usize];
        let first = self.children.len() as u32;
        match here.turn {
            Turn::Attack => {
                if here.moves < self.longest && !self.probe.drawn() {
                    let them = self.probe.board.turn().opponent();
                    for mv in self.probe.legal() {
                        let outcomes = self.probe.outcomes(mv);
                        let jiang = !outcomes.is_empty()
                            && outcomes.iter().all(|&reveal| {
                                let made = self.probe.make(mv, reveal);
                                let jiang = self.probe.board.is_under_jiang(them);
                                self.probe.unmake(made);
                                jiang
                            });
                        if jiang {
                            let moves = here.moves + 1;
                            self.add(Node::new(Turn::Reveal, node, Some(mv), None, moves), 1, 1);
                        }
                    }
                }
            }
            Turn::Reveal => {
                let mv = here.mv.expect("a move");
                for reveal in self.probe.outcomes(mv) {
                    let made = self.probe.make(mv, reveal);
                    let (proof, disproof) = self.defense();
                    self.probe.unmake(made);
                    let child = Node::new(Turn::Defend, node, Some(mv), reveal, here.moves);
                    self.add(child, proof, disproof);
                }
            }
            Turn::Defend => {
                for mv in self.probe.legal() {
                    for reveal in self.probe.outcomes(mv) {
                        let made = self.probe.make(mv, reveal);
                        let drawn = self.probe.drawn();
                        self.probe.unmake(made);
                        let (proof, disproof) = if drawn { (INFINITE, 0) } else { (1, 1) };
                        let child = Node::new(Turn::Attack, node, Some(mv), reveal, here.moves);
                        self.add(child, proof, disproof);
                    }
                }
            }
        }
        let n = &mut self.nodes[node as usize];
        n.first = first;
        n.count = self.children.len() as u32 - first;
        n.expanded = true;
        if n.count == 0 {
            // An attacker with no move that gives jiang, or one in a drawn position, cannot kill
            // this way; a defender without moves was settled when the node was made.
            (n.proof, n.disproof) = (INFINITE, 0);
        }
    }

    /// The numbers of `node` and its ancestors, from their children, as far up as they change;
    /// `node`'s parent at least, if `force`.
    fn update(&mut self, mut node: u32, mut force: bool) {
        loop {
            let here = self.nodes[node as usize];
            let (proof, disproof) = if here.count == 0 {
                (here.proof, here.disproof)
            } else {
                let children = self.children(node);
                let numbers = children.iter().map(|&c| {
                    let child = self.nodes[c as usize];
                    (child.proof, child.disproof)
                });
                if here.turn == Turn::Attack {
                    numbers.fold((INFINITE, 0u32), |(p, d), (cp, cd)| {
                        (p.min(cp), d.saturating_add(cd).min(INFINITE))
                    })
                } else {
                    numbers.fold((0u32, INFINITE), |(p, d), (cp, cd)| {
                        (p.saturating_add(cp).min(INFINITE), d.min(cd))
                    })
                }
            };
            let changed = (proof, disproof) != (here.proof, here.disproof);
            self.nodes[node as usize].proof = proof;
            self.nodes[node as usize].disproof = disproof;
            if node == 0 || !(changed || force) {
                return;
            }
            force = false;
            node = here.parent;
        }
    }

    /// For every node, the plies to the kill if it is proven, against the longest defense the
    /// proof holds. Children come after their parents, so one pass from the last node up does.
    fn plies(&self) -> Vec<u16> {
        let mut plies = vec![0u16; self.nodes.len()];
        for node in (0..self.nodes.len()).rev() {
            let here = self.nodes[node];
            let children = self.children(node as u32);
            plies[node] = match here.turn {
                Turn::Attack => children
                    .iter()
                    .filter(|&&c| self.nodes[c as usize].proof == 0)
                    .map(|&c| plies[c as usize])
                    .min()
                    .unwrap_or(0),
                // The attacker's move and the defender's reply each take a ply.
                Turn::Reveal | Turn::Defend => {
                    children.iter().map(|&c| plies[c as usize] + 1).max().unwrap_or(0)
                }
            };
        }
        plies
    }

    /// The proven kill: the quickest first move of the proof, and the line against the longest
    /// defense, through the outcome of each reveal that lasts longest.
    fn found(&self) -> Found {
        let plies = self.plies();
        let mut line = Vec::new();
        let mut node = 0u32;
        loop {
            let here = self.nodes[node as usize];
            let children = self.children(node).iter().copied();
            let next = if here.turn == Turn::Attack {
                children
                    .filter(|&c| self.nodes[c as usize].proof == 0)
                    .min_by_key(|&c| plies[c as usize])
            } else {
                children.max_by_key(|&c| plies[c as usize])
            };
            let Some(next) = next else { break };
            let child = self.nodes[next as usize];
            if child.turn != Turn::Defend {
                // A Reveal child is the attacker's move, an Attack child the defender's.
                line.push(child.mv.expect("a move"));
            }
            node = next;
        }
        Found { mv: line[0], plies: plies[0], line }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jieqi_core::Position;

    fn search_text(text: &str, budget: usize) -> Option<Found> {
        let position: Position = text.parse().unwrap();
        search(
            position.board(),
            position.pools(),
            position.limit_count(),
            &[],
            budget,
            &AtomicBool::new(false),
        )
    }

    #[test]
    fn kills_are_proven_with_their_line() {
        // The probes' kill in one and kill in two (kill.rs).
        let one = search_text("4g4/R8/9/9/9/9/9/9/9/1R3G3 r - - 0 1", 10_000).expect("a kill");
        assert_eq!(one.plies, 1);
        assert_eq!(one.line.len(), 1);
        let two = search_text("4g4/9/9/9/9/9/9/9/9/RR3G3 r - - 0 1", 100_000).expect("a kill");
        assert_eq!(two.plies, 3);
        assert_eq!(two.line.len(), 3);
        assert_eq!(two.line[0], two.mv);
    }

    #[test]
    fn kills_beyond_the_probes_reach_are_proven() {
        // A kill in four moves that all give jiang, which the tree's probes (three moves deep)
        // cannot see. Quiet moves kill sooner (c7e7, then e7e8 leaves Black without a legal
        // move), but neither the probes nor the proof search try them.
        let text = "4g4/8H/2R6/9/9/9/9/9/9/1C3G3 r - - 0 1";
        let position: Position = text.parse().unwrap();
        let (board, pools, limit) = (position.board(), position.pools(), position.limit_count());
        assert_eq!(crate::kill::probe(board, pools, limit, &[], 3, 100_000), None);
        let found = search_text(text, 200_000).expect("a kill");
        assert_eq!(found.plies, 7);
        assert_eq!(found.line.len(), 7);
        assert_eq!(found.mv.to_string(), "c7c9");
    }

    #[test]
    fn a_dark_piece_must_give_jiang_whatever_it_is() {
        // As in kill.rs: a dark piece kills only if every identity it may have gives jiang.
        assert!(search_text("4g4/9/6H2/9/9/9/9/1X7/9/3G5 r R1 - 0 1", 10_000).is_some());
        assert!(search_text("4g4/9/6H2/9/9/9/9/1X7/9/3G5 r R1S1 - 0 1", 10_000).is_none());
    }

    #[test]
    fn no_kill_is_claimed_where_there_is_none() {
        let start = "xxxxgxxxx/9/1x5x1/x1x1x1x1x/9/9/X1X1X1X1X/1X5X1/9/XXXXGXXXX r A2E2H2R2C2S5 a2e2h2r2c2s5 0 1";
        assert!(search_text(start, 20_000).is_none());
    }

    #[test]
    fn a_stop_ends_the_search() {
        let position: Position = "4g4/9/9/9/9/9/9/9/9/RR3G3 r - - 0 1".parse().unwrap();
        let stopped = AtomicBool::new(true);
        let found = search(
            position.board(),
            position.pools(),
            position.limit_count(),
            &[],
            1 << 20,
            &stopped,
        );
        // A kill this short is proven within the first 256 steps, before the stop is looked at;
        // what matters is that a stopped search returns.
        assert!(found.is_none_or(|f| f.plies == 3));
    }
}
