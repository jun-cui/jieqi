//! Legal moves.
//!
//! Away from jiang, a move that involves none of the pieces and points of [`Safety`] is legal
//! as it is, so the moves onto a whole set of points are written, or merely counted, at once.
//! The same goes for nearly every move of a piece that shields the General. Only its captures
//! on a line of the General take an exact test. One jiang is answered in a similar way; against
//! two at once every reply is tested.

use crate::attacks::{
    COLUMN_A, COLUMN_I, advisor_attacks, blocking_points, cannon_attacks, chariot_attacks,
    elephant_attacks, far_side, general_attacks, horse_attacks, lines, palace, soldier_attacks,
};
use crate::bitboard::Bitboard;
use crate::board::Board;
use crate::moves::{Move, MoveList};
use crate::piece::{PieceType, Side};
use crate::point::Point;
use crate::safety::{JiangPoints, Safety};

/// Which legal moves [`Board::generate`] produces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Moves {
    /// Every legal move.
    All,
    /// The moves that capture.
    Captures,
    /// The moves that do not capture.
    NonCaptures,
}

/// Where generated moves go.
trait Sink {
    /// Whether no more moves are wanted.
    #[inline(always)]
    fn is_full(&self) -> bool {
        false
    }

    /// Takes one move.
    fn take(&mut self, mv: Move);

    /// Takes the moves from `from` to each of `targets`.
    fn take_all(&mut self, from: Point, targets: Bitboard);

    /// The same for the longer sets of targets of Chariots and Cannons.
    #[inline(always)]
    fn take_many(&mut self, from: Point, targets: Bitboard) {
        self.take_all(from, targets);
    }

    /// Takes a move onto each of `targets` from the point `step` numbers before it.
    ///
    /// # Safety
    /// Every target has to be `step` numbers after some point.
    unsafe fn take_steps(&mut self, targets: Bitboard, step: i8);
}

impl Sink for MoveList {
    #[inline(always)]
    fn take(&mut self, mv: Move) {
        self.push(mv);
    }

    #[inline(always)]
    fn take_all(&mut self, from: Point, targets: Bitboard) {
        self.extend(targets, |_| from);
    }

    #[inline(always)]
    fn take_many(&mut self, from: Point, targets: Bitboard) {
        self.extend_from(from, targets);
    }

    #[inline(always)]
    unsafe fn take_steps(&mut self, targets: Bitboard, step: i8) {
        // SAFETY: undoes the step, which leads back to a point.
        self.extend(targets, |to| unsafe { to.offset_unchecked(-step) });
    }
}

/// Counts moves.
struct Tally(u32);

impl Sink for Tally {
    #[inline(always)]
    fn take(&mut self, _: Move) {
        self.0 += 1;
    }

    #[inline(always)]
    fn take_all(&mut self, _: Point, targets: Bitboard) {
        self.0 += targets.count();
    }

    #[inline(always)]
    unsafe fn take_steps(&mut self, targets: Bitboard, _: i8) {
        self.0 += targets.count();
    }
}

/// Counts moves, those of dark pieces `weight` times.
struct WeightedTally {
    count: u32,
    weight: u32,
    dark: Bitboard,
}

impl Sink for WeightedTally {
    #[inline(always)]
    fn take(&mut self, mv: Move) {
        self.count += if self.dark.contains(mv.from()) { self.weight } else { 1 };
    }

    #[inline(always)]
    fn take_all(&mut self, from: Point, targets: Bitboard) {
        self.count += targets.count() * if self.dark.contains(from) { self.weight } else { 1 };
    }

    #[inline(always)]
    unsafe fn take_steps(&mut self, targets: Bitboard, step: i8) {
        let steps = step.unsigned_abs() as u32;
        let dark =
            if step > 0 { self.dark.shifted_up(steps) } else { self.dark.shifted_down(steps) };
        let from_dark = (targets & dark).count();
        self.count += targets.count() - from_dark + from_dark * self.weight;
    }
}

/// Finds out whether there is any move.
struct Any(bool);

impl Sink for Any {
    #[inline(always)]
    fn is_full(&self) -> bool {
        self.0
    }

    #[inline(always)]
    fn take(&mut self, _: Move) {
        self.0 = true;
    }

    #[inline(always)]
    fn take_all(&mut self, _: Point, targets: Bitboard) {
        self.0 |= targets.any();
    }

    #[inline(always)]
    unsafe fn take_steps(&mut self, targets: Bitboard, _: i8) {
        self.0 |= targets.any();
    }
}

impl Board {
    /// Adds legal moves to `list`.
    ///
    /// This is the way to generate moves in a search: a list returned by value, as by
    /// [`Board::legal_moves`], is copied if the compiler cannot avoid it.
    #[inline]
    pub fn generate(&self, moves: Moves, list: &mut MoveList) {
        let wanted = match moves {
            Moves::All => Bitboard::FULL,
            Moves::Captures => self.side(self.turn().opponent()),
            Moves::NonCaptures => !self.occupied(),
        };
        self.emit(list, wanted);
    }

    /// Adds the legal moves to `list` that capture nothing and give jiang, as far as
    /// [`Board::gives_jiang`] knows; `points` are those of this position.
    #[inline]
    pub fn generate_quiet_jiang(&self, points: &JiangPoints, list: &mut MoveList) {
        let wanted = points.targets(self.side(self.turn())).minus(self.occupied());
        let mut quiet = MoveList::new();
        self.emit(&mut quiet, wanted);
        for &mv in &quiet {
            if self.gives_jiang(mv, points) {
                list.push(mv);
            }
        }
    }

    /// Every legal move.
    #[inline]
    pub fn legal_moves(&self) -> MoveList {
        let mut list = MoveList::new();
        self.generate(Moves::All, &mut list);
        list
    }

    /// The number of legal moves.
    #[inline]
    pub fn count_legal_moves(&self) -> u32 {
        let mut tally = Tally(0);
        self.emit(&mut tally, Bitboard::FULL);
        tally.0
    }

    /// The number of legal moves and reveals, if a dark piece can turn out to be any of
    /// `identities` things: the moves of dark pieces count that many times.
    #[inline]
    pub fn count_outcomes(&self, identities: u32) -> u32 {
        let mut tally = WeightedTally { count: 0, weight: identities, dark: self.dark() };
        self.emit(&mut tally, Bitboard::FULL);
        tally.count
    }

    /// Whether there is a legal move. If there is none, the side to move has lost (rule 8.1).
    #[inline]
    pub fn has_legal_move(&self) -> bool {
        let mut any = Any(false);
        self.emit(&mut any, Bitboard::FULL);
        any.0
    }

    /// Whether `mv` is legal.
    pub fn is_legal(&self, mv: Move) -> bool {
        let code = self.code(mv.from());
        !code.is_empty()
            && code.side() == self.turn()
            && self.moves_from(mv.from()).contains(mv.to())
            && self.is_safe(mv)
    }

    /// The points the piece on `point` can move to under the movement rules (3 to 5),
    /// whichever side is to move and whether or not its General is safe afterwards.
    #[inline]
    pub fn moves_from(&self, point: Point) -> Bitboard {
        let side = self.code(point).side();
        let attacks = match self.moves_as(point) {
            Some(PieceType::General) => general_attacks(point),
            _ => self.reach(point, side, self.occupied()),
        };
        attacks.minus(self.side(side))
    }

    /// The points on which some piece of `side` could capture under the movement rules (3 to 5):
    /// those for which [`Board::attackers`] finds a piece of `side`.
    #[inline]
    pub fn attacked_by(&self, side: Side) -> Bitboard {
        let occupied = self.occupied();
        let movers = |piece_type| self.side(side) & self.movers(piece_type);
        let mut attacked = general_attacks(self.general(side));
        movers(PieceType::Chariot).for_each(|from| attacked |= chariot_attacks(from, occupied));
        movers(PieceType::Cannon).for_each(|from| attacked |= cannon_attacks(from, occupied));
        movers(PieceType::Horse).for_each(|from| attacked |= horse_attacks(from, occupied));
        let near =
            movers(PieceType::Elephant) | movers(PieceType::Advisor) | movers(PieceType::Soldier);
        near.for_each(|from| attacked |= self.reach(from, side, occupied));
        attacked
    }

    /// Emits the legal moves that end on a point of `wanted`.
    #[inline(always)]
    fn emit<S: Sink>(&self, sink: &mut S, wanted: Bitboard) {
        let us = self.turn();
        let (own, enemy) = (self.side(us), self.side(us.opponent()));
        let occupied = own | enemy;
        let general = self.general(us);
        let safety = self.safety(us, general, occupied);
        let open = wanted.minus(own);

        // The General is safe on a point if it would be with its own point empty.
        let lifted = occupied ^ Bitboard::of(general);
        for to in general_attacks(general) & open {
            if self.general_safe_on(to, us.opponent(), lifted) {
                sink.take(Move::new(general, to));
                if sink.is_full() {
                    return;
                }
            }
        }

        let movers = own ^ Bitboard::of(general);
        if safety.jiang.any() {
            return self.emit_replies(sink, &safety, open);
        }
        let open = open.minus(safety.barred);
        let free = movers.minus(safety.shields);
        let free = |piece_type| free & self.movers(piece_type);
        free(PieceType::Chariot).for_each(|from| {
            sink.take_many(from, chariot_attacks(from, occupied) & open);
        });
        free(PieceType::Cannon).for_each(|from| {
            let moves = chariot_attacks(from, occupied).minus(occupied);
            let captures = cannon_attacks(from, occupied) & enemy;
            sink.take_many(from, (moves | captures) & open);
        });
        if sink.is_full() {
            return;
        }
        free(PieceType::Horse).for_each(|from| {
            sink.take_all(from, horse_attacks(from, occupied) & open);
        });
        free(PieceType::Elephant).for_each(|from| {
            sink.take_all(from, elephant_attacks(from, occupied) & open);
        });
        let advisors = free(PieceType::Advisor);
        advisors.minus(self.dark()).for_each(|from| {
            sink.take_all(from, advisor_attacks(from) & open);
        });
        // In the Advisor role, a dark piece is confined to the palace (rule 3.3).
        (advisors & self.dark()).for_each(|from| {
            sink.take_all(from, advisor_attacks(from) & palace(us) & open);
        });
        // Soldiers move as a set, one direction at a time, without those that would leave the
        // board sideways.
        let soldiers = free(PieceType::Soldier);
        if soldiers.any() {
            let (forward, step) = match us {
                Side::Red => (soldiers.shifted_up(9), 9),
                Side::Black => (soldiers.shifted_down(9), -9),
            };
            let crossed = soldiers & far_side(us);
            // SAFETY: each set of targets is a set of points moved by that very step.
            unsafe {
                sink.take_steps(forward & open, step);
                sink.take_steps(crossed.minus(COLUMN_A).shifted_down(1) & open, -1);
                sink.take_steps(crossed.minus(COLUMN_I).shifted_up(1) & open, 1);
            }
        }
        if sink.is_full() {
            return;
        }
        let shields = movers & safety.shields;
        if shields.any() {
            self.emit_shields(sink, shields, open);
        }
    }

    /// Emits the moves of pieces that shield the General, which is not under jiang.
    #[inline(never)]
    fn emit_shields<S: Sink>(&self, sink: &mut S, shields: Bitboard, open: Bitboard) {
        let us = self.turn();
        let (general, them, occupied) = (self.general(us), us.opponent(), self.occupied());
        for from in shields {
            let targets = self.reach(from, us, occupied) & open;
            if lines(general).contains(from) {
                // A piece on a line of the General may not leave it. As long as it captures
                // nothing, the pieces on the line keep their order, and what they attack.
                let along = targets & lines(general) & lines(from);
                let captures = along & self.side(them);
                sink.take_all(from, along ^ captures);
                for to in captures {
                    if self.safe_after(from, to, general, them, occupied) {
                        sink.take(Move::new(from, to));
                    }
                }
            } else {
                // A piece on a leg or an eye may only capture the one piece that it blocks.
                let blocked = self.blocked_at(from, general, them);
                if blocked.is_single() {
                    sink.take_all(from, targets & blocked);
                }
            }
        }
    }

    /// Emits the replies to jiang other than the General's moves.
    #[inline(never)]
    fn emit_replies<S: Sink>(&self, sink: &mut S, safety: &Safety, open: Bitboard) {
        let us = self.turn();
        let general = self.general(us);
        let occupied = self.occupied();
        let movers = self.side(us) ^ Bitboard::of(general);
        // A reply has to deal with the first piece that gives jiang: capture it, or move onto
        // an empty point that blocks it…
        let attacker = safety.jiang.first().expect("the General is under jiang");
        let blocking = blocking_points(general, attacker);
        let answers = (blocking.minus(occupied) | Bitboard::of(attacker)) & open;
        // … or, for the screen of a Cannon, move off the line.
        let is_cannon = self.movers(PieceType::Cannon).contains(attacker);
        let screen = if is_cannon { blocking & movers } else { Bitboard::EMPTY };
        self.emit_tested(sink, screen, open);
        let movers = movers.minus(screen);
        if !safety.jiang.is_single() {
            // Only an exact test can tell which replies answer both.
            return self.emit_tested(sink, movers, answers);
        }
        // Against one attacker, a piece that does not shield the General from others answers it
        // on any of these points, unless it becomes the screen of another Cannon there.
        let answers = answers.minus(safety.barred);
        if answers.is_empty() {
            return;
        }
        // One that does has to stay on its line. On a leg or an eye it cannot help.
        for from in movers & safety.shields & lines(general) {
            self.emit_tested(sink, Bitboard::of(from), answers & lines(general) & lines(from));
        }
        for from in movers.minus(safety.shields) {
            let targets = self.reach(from, us, occupied) & answers;
            if targets.any() {
                sink.take_all(from, targets);
            }
        }
    }

    /// Emits the moves of `pieces` onto `targets` that leave the General safe.
    #[inline(never)]
    fn emit_tested<S: Sink>(&self, sink: &mut S, pieces: Bitboard, targets: Bitboard) {
        let us = self.turn();
        let general = self.general(us);
        let occupied = self.occupied();
        for from in pieces {
            for to in self.reach(from, us, occupied) & targets {
                if self.safe_after(from, to, general, us.opponent(), occupied) {
                    sink.take(Move::new(from, to));
                    if sink.is_full() {
                        return;
                    }
                }
            }
        }
    }

    /// The points the piece on `from` can move to or attacks, if it is not a General. Points
    /// that hold a piece of its own side are not excluded.
    #[inline(always)]
    fn reach(&self, from: Point, us: Side, occupied: Bitboard) -> Bitboard {
        let code = self.code(from);
        match code.moves_as() {
            Some(PieceType::Chariot) => chariot_attacks(from, occupied),
            Some(PieceType::Cannon) => {
                let captures = cannon_attacks(from, occupied) & self.side(us.opponent());
                chariot_attacks(from, occupied).minus(occupied) | captures
            }
            Some(PieceType::Horse) => horse_attacks(from, occupied),
            Some(PieceType::Elephant) => elephant_attacks(from, occupied),
            // In the Advisor role, a dark piece is confined to the palace (rule 3.3).
            Some(PieceType::Advisor) if code.is_dark() => advisor_attacks(from) & palace(us),
            Some(PieceType::Advisor) => advisor_attacks(from),
            Some(PieceType::Soldier) => soldier_attacks(us, from),
            Some(PieceType::General) | None => Bitboard::EMPTY,
        }
    }
}
