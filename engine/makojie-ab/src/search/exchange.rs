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
}
