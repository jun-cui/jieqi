//! Safety of the General (rule 6).
//!
//! In Xiangqi the pieces that may not move freely are not simply those standing in the way of
//! an attack: a Cannon attacks over exactly one screen, a Horse or an Elephant is blocked next
//! to the General, and the Generals may not face each other. Instead of trying every move,
//! [`Safety`] works out once per position which pieces and points matter.

use crate::attacks::{
    advisor_attacks, blocking_points, cannon_attacks, chariot_attacks, elephant_attacks,
    horse_attackers, lines, short_range, soldier_attackers,
};
use crate::bitboard::Bitboard;
use crate::board::Board;
use crate::moves::Move;
use crate::piece::{Piece, PieceType, Side};
use crate::point::Point;

/// What bears on a General.
pub(crate) struct Safety {
    /// The opposing pieces that give jiang, the other General among them if the two face each
    /// other.
    pub jiang: Bitboard,
    /// The pieces that shield the General by standing where they do: the only piece between it
    /// and a Chariot or the other General, either of two pieces between it and a Cannon, or a
    /// piece on a horse's leg or an elephant's eye. The first two are on a line of the General,
    /// the last is not.
    pub shields: Bitboard,
    /// The empty points between the General and a Cannon without a screen. A piece moving onto
    /// one becomes the screen and puts its own General under jiang.
    pub barred: Bitboard,
}

/// What a side's moves need to give jiang, worked out once for a position (see
/// [`Board::jiang_points`]).
#[derive(Clone, Copy, Debug)]
pub struct JiangPoints {
    /// The other side's General.
    general: Point,
    /// By piece type, the points from which it attacks the General.
    direct: [Bitboard; PieceType::COUNT],
    /// The pieces whose leaving may uncover jiang.
    shields: Bitboard,
    /// The empty points where any piece becomes the screen of a Cannon that has none.
    screens: Bitboard,
}

impl JiangPoints {
    /// The points where a piece of `side` that makes a quiet move can give jiang; any point, if
    /// one of them can uncover an attack by leaving.
    #[inline]
    pub(crate) fn targets(&self, side: Bitboard) -> Bitboard {
        if (self.shields & side).any() {
            return Bitboard::FULL;
        }
        self.direct.iter().fold(self.screens, |points, &direct| points | direct)
    }
}

impl Board {
    /// Whether `side`'s General is under jiang, or faces the other General (rules 6.1 and 6.2).
    #[inline]
    pub fn is_under_jiang(&self, side: Side) -> bool {
        self.giving_jiang(side).any()
    }

    /// The pieces that put `side`'s General under jiang, the other General among them if the
    /// two face each other.
    #[inline]
    pub fn giving_jiang(&self, side: Side) -> Bitboard {
        self.safety(side, self.general(side), self.occupied()).jiang
    }

    /// What the side to move needs to give jiang, for [`Board::gives_jiang`].
    #[inline]
    pub fn jiang_points(&self) -> JiangPoints {
        let us = self.turn();
        let (general, occupied) = (self.general(us.opponent()), self.occupied());
        let safety = self.safety(us.opponent(), general, occupied);
        let mut direct = [Bitboard::EMPTY; PieceType::COUNT];
        direct[PieceType::Advisor.index()] = advisor_attacks(general);
        direct[PieceType::Elephant.index()] = elephant_attacks(general, occupied);
        direct[PieceType::Horse.index()] = horse_attackers(general, occupied);
        direct[PieceType::Chariot.index()] = chariot_attacks(general, occupied);
        direct[PieceType::Cannon.index()] = cannon_attacks(general, occupied);
        direct[PieceType::Soldier.index()] = soldier_attackers(us, general);
        JiangPoints { general, direct, shields: safety.shields, screens: safety.barred }
    }

    /// Whether a legal move gives jiang, by the piece that moves or by one it uncovers; `points`
    /// are those of this position. What a dark piece turns out to be is not known before it
    /// moves, so its move counts only for what it uncovers.
    #[inline]
    pub fn gives_jiang(&self, mv: Move, points: &JiangPoints) -> bool {
        let (from, to) = (mv.from(), mv.to());
        let after = self.occupied().without(from).with(to);
        let direct = match self.piece(from) {
            // A Cannon that moves along a line of the General is not in its own way.
            Some(Piece::Revealed(_, PieceType::Cannon)) if lines(points.general).contains(from) => {
                cannon_attacks(points.general, after).contains(to)
            }
            Some(Piece::Revealed(_, piece_type)) => points.direct[piece_type.index()].contains(to),
            _ => false,
        };
        direct
            || (points.shields.contains(from) || points.screens.contains(to))
                && self.general_attackers(points.general, self.turn(), after).without(from).any()
    }

    /// Whether `mv` leaves the General of the piece that makes it safe (rule 6.3), whichever
    /// side is to move. The move has to follow the movement rules.
    #[inline]
    pub fn is_safe(&self, mv: Move) -> bool {
        let (from, to) = (mv.from(), mv.to());
        let (us, occupied) = (self.code(from).side(), self.occupied());
        let general = self.general(us);
        if from == general {
            self.general_safe_on(to, us.opponent(), occupied ^ Bitboard::of(from))
        } else {
            self.safe_after(from, to, general, us.opponent(), occupied)
        }
    }

    /// Whether the General on `general` is safe from `them` after another piece of its side has
    /// moved.
    #[inline(always)]
    pub(crate) fn safe_after(
        &self,
        from: Point,
        to: Point,
        general: Point,
        them: Side,
        occupied: Bitboard,
    ) -> bool {
        let after = occupied.without(from).with(to);
        self.general_attackers(general, them, after).without(to).is_empty()
    }

    /// The pieces of `by` that would capture a General on `point` if exactly the points of
    /// `occupied` held pieces, `by`'s General among them if the two faced each other.
    ///
    /// Only for points of the palace opposite `by`. Dark pieces need no care there: none of
    /// their starting points bears on that palace.
    #[inline(always)]
    fn general_attackers(&self, point: Point, by: Side, occupied: Bitboard) -> Bitboard {
        let movers = |piece_type| self.movers(piece_type);
        let chariots = movers(PieceType::Chariot) | movers(PieceType::General);
        ((chariot_attacks(point, occupied) & chariots)
            | (cannon_attacks(point, occupied) & movers(PieceType::Cannon))
            | (horse_attackers(point, occupied) & movers(PieceType::Horse))
            | (elephant_attacks(point, occupied) & movers(PieceType::Elephant))
            | (advisor_attacks(point) & movers(PieceType::Advisor))
            | (soldier_attackers(by, point) & movers(PieceType::Soldier)))
            & self.side(by)
    }

    /// Whether a General could stand on `point`, safe from `them`. It has been lifted off the
    /// board in `occupied`.
    ///
    /// Chariots and Cannons only matter on the lines through the point and all other pieces
    /// only close by, so two masks settle most calls without looking up an attack.
    #[inline(always)]
    pub(crate) fn general_safe_on(&self, point: Point, them: Side, occupied: Bitboard) -> bool {
        let theirs = self.side(them);
        let aligned = lines(point) & theirs;
        let line_pieces = self.movers(PieceType::Chariot) | self.movers(PieceType::Cannon);
        if (aligned & line_pieces).any() && self.attacked_along_lines(point, them, occupied) {
            return false;
        }
        let their_general = self.general(them);
        if aligned.contains(their_general)
            && (blocking_points(point, their_general) & occupied).is_empty()
        {
            return false;
        }
        !((short_range(point) & theirs).any() && self.attacked_from_close_by(point, them, occupied))
    }

    #[inline(never)]
    fn attacked_along_lines(&self, point: Point, them: Side, occupied: Bitboard) -> bool {
        let attackers = chariot_attacks(point, occupied) & self.movers(PieceType::Chariot)
            | cannon_attacks(point, occupied) & self.movers(PieceType::Cannon);
        (attackers & self.side(them)).any()
    }

    #[inline(never)]
    fn attacked_from_close_by(&self, point: Point, them: Side, occupied: Bitboard) -> bool {
        let attackers = horse_attackers(point, occupied) & self.movers(PieceType::Horse)
            | elephant_attacks(point, occupied) & self.movers(PieceType::Elephant)
            | advisor_attacks(point) & self.movers(PieceType::Advisor)
            | soldier_attackers(them, point) & self.movers(PieceType::Soldier);
        (attackers & self.side(them)).any()
    }

    /// The Horses and Elephants of `them` that would give jiang to the General if it were not
    /// for the piece on `block`, next to it.
    #[inline(always)]
    pub(crate) fn blocked_at(&self, block: Point, general: Point, them: Side) -> Bitboard {
        let in_reach = self.horses_and_elephants_in_reach(general) & self.side(them);
        in_reach
            .into_iter()
            .filter(|&attacker| blocking_points(general, attacker).contains(block))
            .collect()
    }

    /// The Horses and Elephants that attack `point` unless they are blocked.
    #[inline(always)]
    fn horses_and_elephants_in_reach(&self, point: Point) -> Bitboard {
        horse_attackers(point, Bitboard::EMPTY) & self.movers(PieceType::Horse)
            | elephant_attacks(point, Bitboard::EMPTY) & self.movers(PieceType::Elephant)
    }

    /// Works out what bears on the General of `us`, which stands on `general`. No attacks are
    /// looked up: for a piece on a line of the General or close to it, the blocking points say
    /// what decides its attack, and the number of pieces on them tells the cases apart.
    #[inline(always)]
    pub(crate) fn safety(&self, us: Side, general: Point, occupied: Bitboard) -> Safety {
        let them = us.opponent();
        let theirs = self.side(them);
        let (mut jiang, mut shields, mut barred) =
            (Bitboard::EMPTY, Bitboard::EMPTY, Bitboard::EMPTY);

        let aligned = lines(general) & theirs;
        // Chariots, and the other General on the column, attack past no piece at all.
        let chariots = self.movers(PieceType::Chariot) | self.movers(PieceType::General);
        for attacker in aligned & chariots {
            let between = blocking_points(general, attacker) & occupied;
            if between.is_empty() {
                jiang |= Bitboard::of(attacker);
            } else if between.is_single() {
                shields |= between;
            }
        }
        // Cannons attack over exactly one piece.
        for attacker in aligned & self.movers(PieceType::Cannon) {
            let gap = blocking_points(general, attacker);
            let between = gap & occupied;
            match between.count() {
                0 => barred |= gap,
                1 => jiang |= Bitboard::of(attacker),
                2 => shields |= between,
                _ => {}
            }
        }
        let near = short_range(general) & theirs;
        if near.any() {
            // Horses and Elephants attack unless there is a piece on the leg or the eye.
            for attacker in near & self.horses_and_elephants_in_reach(general) {
                let block = blocking_points(general, attacker) & occupied;
                if block.is_empty() {
                    jiang |= Bitboard::of(attacker);
                } else {
                    shields |= block;
                }
            }
            jiang |= near
                & (advisor_attacks(general) & self.movers(PieceType::Advisor)
                    | soldier_attackers(them, general) & self.movers(PieceType::Soldier));
        }
        Safety { jiang, shields, barred }
    }
}
