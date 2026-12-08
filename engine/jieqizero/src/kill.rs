//! Kill probes: whether the side to move can force a kill (rule 8.1) with moves that give
//! jiang, searched before the network is asked about a new position.
//!
//! The probe is an AND-OR search. The attacker's moves are OR nodes, and only those that give
//! jiang whatever the moving piece turns out to be are tried: once revealed, a piece attacks as
//! its identity, not its role. The defender's moves are AND nodes, and so are the outcomes of
//! every move by a dark piece, the attacker's and the defender's: a kill is proven only if it
//! holds for each of them. The repetition rules and the natural move limit apply as in the game,
//! so a kill the probe finds is a proof.

use jieqi_core::{Board, MOVE_LIMIT, Move, PieceType, Pool, Undo, Verdict, forbidden, repetition};

/// The moves to a forced kill by the side to move, if the probe finds one within `depth` of its
/// own moves and `budget` positions. `stretch` holds the moves since the last capture or reveal.
pub fn probe(
    board: &Board,
    pools: [Pool; 2],
    limit: u32,
    stretch: &[Undo],
    depth: u32,
    budget: u32,
) -> Option<u16> {
    if depth == 0 {
        return None;
    }
    let mut probe = Probe::new(board, pools, limit, stretch, budget);
    // The shortest kill within reach: deeper searches only when shallower ones fail.
    (1..=depth).find_map(|d| probe.attack(d))
}

/// A position that moves are made and unmade in, with the rules' bookkeeping: what the probes
/// and the proof search (proof.rs) walk.
pub(crate) struct Probe {
    pub(crate) board: Board,
    pools: [Pool; 2],
    limit: u32,
    /// The moves since the stretch began, the probe's own included.
    line: Vec<Undo>,
    /// Where the moves since the last irreversible one begin in `line`.
    start: usize,
    budget: u32,
}

/// What undoes a move of the probe.
pub(crate) struct Made {
    undo: Undo,
    pools: [Pool; 2],
    limit: u32,
    start: usize,
}

impl Probe {
    /// The position of `board`, with its pools, limit count and stretch.
    pub(crate) fn new(
        board: &Board,
        pools: [Pool; 2],
        limit: u32,
        stretch: &[Undo],
        budget: u32,
    ) -> Probe {
        Probe { board: board.clone(), pools, limit, line: stretch.to_vec(), start: 0, budget }
    }

    fn stretch(&self) -> &[Undo] {
        &self.line[self.start..]
    }

    /// The legal moves, less those the repetition rules forbid.
    pub(crate) fn legal(&self) -> Vec<Move> {
        let moves = self.board.legal_moves();
        let stretch = self.stretch();
        if stretch.len() < 7 {
            return moves.iter().copied().collect();
        }
        moves.iter().copied().filter(|&mv| forbidden(&self.board, stretch, mv).is_none()).collect()
    }

    /// The identities a moving piece may turn out to have: those of its side's pool for a dark
    /// piece, none for a revealed one.
    pub(crate) fn outcomes(&self, mv: Move) -> Vec<Option<PieceType>> {
        if self.board.is_dark(mv.from()) {
            let pool = self.pools[self.board.turn().index()];
            pool.iter().map(|(identity, _)| Some(identity)).collect()
        } else {
            vec![None]
        }
    }

    pub(crate) fn make(&mut self, mv: Move, reveal: Option<PieceType>) -> Made {
        let us = self.board.turn();
        let made = Made {
            undo: self.board.make_move(mv, reveal),
            pools: self.pools,
            limit: self.limit,
            start: self.start,
        };
        if let Some(identity) = reveal {
            self.pools[us.index()].remove(identity);
        }
        self.limit = if made.undo.captured().is_some() { 0 } else { self.limit + 1 };
        self.line.push(made.undo);
        if made.undo.is_irreversible() {
            self.start = self.line.len();
        }
        made
    }

    pub(crate) fn unmake(&mut self, made: Made) {
        self.line.pop();
        self.board.unmake_move(made.undo);
        (self.pools, self.limit, self.start) = (made.pools, made.limit, made.start);
    }

    /// Whether the game goes on in the current position, other than by rule 8.1: a repetition
    /// without an offender and the natural move limit end it in a draw.
    pub(crate) fn drawn(&self) -> bool {
        self.limit >= MOVE_LIMIT
            || matches!(repetition(&self.board, self.stretch()), Some(Verdict::Draw))
    }

    /// Moves to a kill by the side to move within `depth` of its moves, giving jiang each time.
    fn attack(&mut self, depth: u32) -> Option<u16> {
        if depth == 0 || self.drawn() {
            return None;
        }
        let them = self.board.turn().opponent();
        'moves: for mv in self.legal() {
            let outcomes = self.outcomes(mv);
            if outcomes.is_empty() {
                continue;
            }
            let mut slowest = 0u16;
            for reveal in outcomes {
                if self.budget == 0 {
                    return None;
                }
                self.budget -= 1;
                let made = self.make(mv, reveal);
                let result =
                    if self.board.is_under_jiang(them) { self.defend(depth) } else { None };
                self.unmake(made);
                match result {
                    Some(moves) => slowest = slowest.max(moves + 1),
                    None => continue 'moves,
                }
            }
            return Some(slowest);
        }
        None
    }

    /// Moves to the defender's end, under jiang, if every defense loses within `depth` of the
    /// attacker's moves, this one counted.
    fn defend(&mut self, depth: u32) -> Option<u16> {
        let moves = self.legal();
        if moves.is_empty() {
            // Without a legal move the defender is killed (rule 8.1); with only forbidden ones
            // it loses by rule 9.9, which is no kill.
            return (!self.board.has_legal_move()).then_some(0);
        }
        if depth <= 1 || self.drawn() {
            return None;
        }
        let mut slowest = 0u16;
        for mv in moves {
            for reveal in self.outcomes(mv) {
                if self.budget == 0 {
                    return None;
                }
                self.budget -= 1;
                let made = self.make(mv, reveal);
                let result = self.attack(depth - 1);
                self.unmake(made);
                slowest = slowest.max(result? + 1);
            }
        }
        Some(slowest)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jieqi_core::Position;

    fn probe_text(text: &str, depth: u32) -> Option<u16> {
        let position: Position = text.parse().unwrap();
        probe(position.board(), position.pools(), position.limit_count(), &[], depth, 100_000)
    }

    #[test]
    fn a_kill_in_one_is_found() {
        // The Chariot on a8 holds row 8, the General on f0 column f: b0b9 kills.
        assert_eq!(probe_text("4g4/R8/9/9/9/9/9/9/9/1R3G3 r - - 0 1", 1), Some(1));
    }

    #[test]
    fn a_kill_in_two_is_found_and_none_in_one() {
        // b0e0 leaves the General only d9, where a0d0 kills: two moves of Red's, three in all.
        let text = "4g4/9/9/9/9/9/9/9/9/RR3G3 r - - 0 1";
        assert_eq!(probe_text(text, 1), None);
        assert_eq!(probe_text(text, 2), Some(3));
        assert_eq!(probe_text(text, 3), Some(3));
    }

    #[test]
    fn a_dark_piece_must_give_jiang_whatever_it_is() {
        // The dark piece on b2 moves as a Cannon to e2, where only a Chariot gives jiang; the
        // Horse and the facing General hold every other point. Sure to be a Chariot, it kills;
        // possibly a Soldier, it proves nothing.
        assert_eq!(probe_text("4g4/9/6H2/9/9/9/9/1X7/9/3G5 r R1 - 0 1", 1), Some(1));
        assert_eq!(probe_text("4g4/9/6H2/9/9/9/9/1X7/9/3G5 r R1S1 - 0 1", 1), None);
    }
}
