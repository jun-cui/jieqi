//! What exchanges of pieces win and lose: quick guesses at material that order moves and prune.
//! They only steer the search; the evaluation is the network's.

use jieqi_core::{Move, MoveList, Moves, Piece, PieceType, Point, Side};

use crate::pos::Pos;
use crate::score::Score;

/// The value of a revealed piece by its type, in score units.
pub(super) const VALUES: [Score; PieceType::COUNT] = [3000, 220, 220, 420, 900, 450, 120];

impl Pos {
    /// The value of a dark piece of `side`: the average of what its pool holds.
    #[inline(always)]
    pub(super) fn dark_value(&self, side: Side) -> Score {
        let pool = self.pool(side);
        let sum: Score = pool.iter().map(|(t, count)| VALUES[t.index()] * count as Score).sum();
        sum / pool.size().max(1) as Score
    }

    /// The value of the piece on `point`, 0 if there is none.
    #[inline(always)]
    pub(super) fn value_on(&self, point: Point) -> Score {
        match self.board().piece(point) {
            Some(Piece::Revealed(_, piece_type)) => VALUES[piece_type.index()],
            Some(Piece::Dark(side)) => self.dark_value(side),
            None => 0,
        }
    }

    /// The static exchange evaluation of a move: what its side wins or loses on its target
    /// point if both sides then keep capturing there with their least valuable piece, each free
    /// to stop. Pins and jiang are not looked at.
    pub(super) fn see(&self, mv: Move) -> Score {
        let board = self.board();
        let to = mv.to();
        // gain[d]: what the side making capture d has won once it is made, if it is.
        let mut gain = [0; 40];
        gain[0] = self.value_on(to);
        let mut on_point = self.value_on(mv.from());
        let mut from = mv.from();
        let mut occupied = board.occupied();
        let mut side = board.turn();
        let mut d = 0;
        loop {
            d += 1;
            gain[d] = on_point - gain[d - 1];
            // Neither side would go on from here.
            if (-gain[d - 1]).max(gain[d]) < 0 || d == gain.len() - 1 {
                break;
            }
            // Removing the piece that captured can open a line, or a Cannon's screen.
            occupied = occupied.without(from);
            side = side.opponent();
            let mut least: Option<(Point, Score)> = None;
            (board.attackers(to, side, occupied) & occupied).for_each(|point| {
                let value = self.value_on(point);
                if least.is_none_or(|(_, least)| value < least) {
                    least = Some((point, value));
                }
            });
            let Some((point, value)) = least else { break };
            from = point;
            on_point = value;
        }
        // Each side takes the better of capturing and stopping, from the last capture back.
        while d > 1 {
            d -= 1;
            gain[d - 1] = -(-gain[d - 1]).max(gain[d]);
        }
        gain[0]
    }

    /// Whether the side to move has a capture that wins material by static exchange: what such a
    /// position is worth is for a search to say, not for an evaluation.
    pub fn wins_by_capture(&self) -> bool {
        let mut captures = MoveList::new();
        self.board().generate(Moves::Captures, &mut captures);
        captures.iter().any(|&mv| self.see(mv) > 0)
    }

    /// Whether the side to move stands to lose more than `margin` to attacks on its pieces other
    /// than the General: two of them would each cost more, and it can save only one, or one
    /// would and has no move that keeps it safe. An attacked piece costs its value if nothing
    /// defends it, else what it is worth above its cheapest attacker. Pins, jiang and other
    /// defenses (taking the attacker, blocking it) are not looked at.
    pub(super) fn loses_more_than(&self, margin: Score) -> bool {
        let board = self.board();
        let (us, occupied) = (board.turn(), board.occupied());
        let mut attacked = None;
        for point in board.side(us).without(board.general(us)) {
            let value = self.value_on(point);
            if value <= margin {
                continue;
            }
            let attackers = board.attackers(point, us.opponent(), occupied);
            let Some(cheapest) = attackers.into_iter().map(|a| self.value_on(a)).min() else {
                continue;
            };
            if board.attackers(point, us, occupied).any() && value - cheapest <= margin {
                continue;
            }
            if attacked.is_some() {
                return true;
            }
            attacked = Some(point);
        }
        attacked.is_some_and(|point| self.is_trapped(point))
    }

    /// Whether every legal move of the piece on `point`, which belongs to the side to move,
    /// loses material by static exchange.
    fn is_trapped(&self, point: Point) -> bool {
        let board = self.board();
        // The legal moves of one piece: the points it reaches, where its General stays safe.
        !board.moves_from(point).into_iter().any(|to| {
            let mv = Move::new(point, to);
            board.is_safe(mv) && self.see(mv) >= 0
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_trapped_piece_is_one_whose_every_move_loses_material() {
        let a0 = Point::parse("a0").unwrap();
        for (jps, trapped) in [
            // Red's Chariot on a0, hemmed in by its own Horse and Elephant, can only go to a1 or
            // b0, and Black's Horse on c2 takes it on either.
            ("4g4/9/9/9/9/9/9/H1h6/9/R1E2G3 r - - 0 1", true),
            ("4g4/9/9/9/9/9/9/H8/9/R1E2G3 r - - 0 1", false),
        ] {
            let pos = Pos::new(&jps.parse().unwrap());
            // What the legal moves of the whole side say.
            let moves = pos.board().legal_moves();
            let saved = moves.iter().any(|&mv| mv.from() == a0 && pos.see(mv) >= 0);
            assert_eq!((!saved, pos.is_trapped(a0)), (trapped, trapped), "{jps}");
        }
    }
}
