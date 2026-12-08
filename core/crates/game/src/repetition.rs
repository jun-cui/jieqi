//! Repetition (rule 9).

use core::cmp::Ordering;

use jieqi_board::attacks::far_side;
use jieqi_board::{Bitboard, Board, Move, PieceType, Point, Side, Undo};

use crate::result::{GameResult, Reason};

/// The three kinds of move in a repetition span (rule 9.4).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MoveKind {
    /// The move gives jiang (将军).
    Jiang,
    /// The move is not a jiang and makes a new threat against a piece (捉).
    Chase,
    /// Any other move (闲着).
    Idle,
}

impl MoveKind {
    /// The kind of the move that leads from one board to the next.
    pub fn of(before: &Board, after: &Board) -> MoveKind {
        if after.is_under_jiang(after.turn()) {
            MoveKind::Jiang
        } else if is_chase(before, after) {
            MoveKind::Chase
        } else {
            MoveKind::Idle
        }
    }
}

/// What the repetition rules make of a span (rules 9.6 and 9.7).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Verdict {
    /// Both sides commit the same offence, or neither commits one: the game is drawn.
    Draw,
    /// The side commits the more serious offence, [`Reason::PerpetualJiang`] or
    /// [`Reason::PerpetualChase`], and has to change its move.
    Offender(Side, Reason),
}

/// The verdict on the repetition the position on `board` makes, if it repeats: if it has
/// occurred at least twice before within the reversible stretch (rule 9.3).
///
/// `stretch` holds the moves that led to `board` since the last irreversible one. Moves before
/// that do no harm.
pub fn repetition(board: &Board, stretch: &[Undo]) -> Option<Verdict> {
    // The keys rule out nearly every position. It takes four moves to get back to one, and an
    // even number of them.
    let earlier = stretch.iter().rev().skip(3).step_by(2);
    if earlier.filter(|undo| undo.key() == board.key()).count() < 2 {
        return None;
    }
    let occurrences = occurrences(board, stretch);
    // The span starts at the occurrence two before this one.
    let start = occurrences.len().checked_sub(2).map(|i| occurrences[i])?;
    Some(span_verdict(board, &stretch[start..]))
}

/// The draw that rule 9.7 gives when the position on `board` repeats and neither side is the
/// offender. With an offender the game goes on, and the offender has to change its move.
pub fn repetition_result(board: &Board, stretch: &[Undo]) -> Option<GameResult> {
    (repetition(board, stretch)? == Verdict::Draw).then(|| GameResult::draw(Reason::Repetition))
}

/// The offence for which rule 9.8 forbids the legal move `mv`, if it does: when the position
/// after it would repeat with the mover as the offender.
pub fn forbidden(board: &Board, stretch: &[Undo], mv: Move) -> Option<Reason> {
    // Captures and moves of dark pieces end the reversible stretch, and two full cycles take at
    // least eight moves.
    if stretch.len() < 7 || board.is_dark(mv.from()) || board.piece(mv.to()).is_some() {
        return None;
    }
    let mut after = board.clone();
    let undo = after.make_move(mv, None);
    let earlier = stretch.iter().rev().skip(2).step_by(2);
    if earlier.filter(|earlier| earlier.key() == after.key()).count() < 2 {
        return None;
    }
    let mut span = stretch.to_vec();
    span.push(undo);
    match repetition(&after, &span)? {
        Verdict::Offender(side, offence) if side == board.turn() => Some(offence),
        _ => None,
    }
}

/// The legal moves that rule 9.8 forbids, with their offences.
pub fn forbidden_moves(board: &Board, stretch: &[Undo]) -> Vec<(Move, Reason)> {
    if stretch.len() < 7 {
        return Vec::new();
    }
    let moves = board.legal_moves();
    moves.iter().filter_map(|&mv| Some((mv, forbidden(board, stretch, mv)?))).collect()
}

/// If the side to move has legal moves but rule 9.8 forbids every one, the offence it loses by
/// (rule 9.9): perpetual jiang if one of them would be one.
pub fn cannot_change(board: &Board, stretch: &[Undo]) -> Option<Reason> {
    if stretch.len() < 7 {
        return None;
    }
    let moves = board.legal_moves();
    let mut jiang = false;
    for &mv in &moves {
        // A move that is not forbidden is a way out.
        jiang |= forbidden(board, stretch, mv)? == Reason::PerpetualJiang;
    }
    let lost = if jiang { Reason::PerpetualJiang } else { Reason::PerpetualChase };
    (!moves.is_empty()).then_some(lost)
}

/// The indices of the moves in `stretch` that were made from the position on `board`, oldest
/// first. A key only suggests that two positions are the same, so the boards are compared.
fn occurrences(board: &Board, stretch: &[Undo]) -> Vec<usize> {
    let mut earlier = board.clone();
    let mut occurrences = Vec::new();
    for (i, &undo) in stretch.iter().enumerate().rev() {
        if undo.is_irreversible() {
            break;
        }
        earlier.unmake_move(undo);
        if earlier == *board {
            occurrences.push(i);
        }
    }
    occurrences.reverse();
    occurrences
}

/// The verdict on a span of moves that leads from a position back to the same one, on `board`
/// (rules 9.6 and 9.7).
///
/// The rules ask for it when a position repeats, over two cycles. A search may want it after
/// one.
pub fn span_verdict(board: &Board, span: &[Undo]) -> Verdict {
    // For each side, 2 while every move so far gave jiang, 1 while every move gave jiang or
    // chased, 0 once it made an idle move.
    let mut level = [2_u8; 2];
    let mut after = board.clone();
    for &undo in span.iter().rev() {
        let mut before = after.clone();
        before.unmake_move(undo);
        let side = before.turn().index();
        if level[side] > 0 {
            match MoveKind::of(&before, &after) {
                MoveKind::Jiang => {}
                MoveKind::Chase => level[side] = 1,
                MoveKind::Idle => level[side] = 0,
            }
        }
        if level == [0; 2] {
            break;
        }
        after = before;
    }
    let offence = |level| if level == 2 { Reason::PerpetualJiang } else { Reason::PerpetualChase };
    match level[0].cmp(&level[1]) {
        Ordering::Equal => Verdict::Draw,
        Ordering::Greater => Verdict::Offender(Side::ALL[0], offence(level[0])),
        Ordering::Less => Verdict::Offender(Side::ALL[1], offence(level[1])),
    }
}

/// Whether the move that leads from one board to the next is a chase (rule 9.5), given that it
/// does not give jiang.
pub fn is_chase(before: &Board, after: &Board) -> bool {
    let side = before.turn();
    // Under jiang almost no capture is legal; the comparison ignores that (condition 3).
    let under_jiang = before.is_under_jiang(side);
    targets(after, side.opponent()).into_iter().any(|target| {
        attacks(before, side, target, under_jiang).next().is_none()
            && attacks(after, side, target, false).any(|from| threatens(after, from, target))
    })
}

/// The pieces of `side` that can be chased (condition 1): revealed pieces other than the
/// General and Soldiers on their own side of the river.
fn targets(board: &Board, side: Side) -> Bitboard {
    let soldiers = board.movers(PieceType::Soldier).minus(far_side(side));
    board.side(side).minus(board.dark()).minus(board.movers(PieceType::General)).minus(soldiers)
}

/// The pieces, other than the General and Soldiers, with which `side` could capture on `target`
/// if it were its turn: legally, or under the movement rules alone when `ignore_safety`.
fn attacks(
    board: &Board,
    side: Side,
    target: Point,
    ignore_safety: bool,
) -> impl Iterator<Item = Point> {
    let attackers = board
        .attackers(target, side, board.occupied())
        .minus(board.movers(PieceType::General))
        .minus(board.movers(PieceType::Soldier));
    attackers
        .into_iter()
        .filter(move |&from| ignore_safety || board.is_safe(Move::new(from, target)))
}

/// Whether the attack by the piece on `from` threatens the piece on `target`: it is no offer to
/// exchange, and either the target is unprotected or the attacker is worth less.
fn threatens(board: &Board, from: Point, target: Point) -> bool {
    let (attacker, victim) = (board.moves_as(from), board.moves_as(target));
    let defender = side_on(board, target);
    let exchange = attacker == victim
        && board.attackers(from, defender, board.occupied()).contains(target)
        && board.is_safe(Move::new(target, from));
    !exchange && (worth_less(attacker, victim) || !can_recapture(board, from, target))
}

/// Whether an attacker of one type is worth less than a victim of the other (rule 9.5).
fn worth_less(attacker: Option<PieceType>, victim: Option<PieceType>) -> bool {
    use PieceType::{Advisor, Cannon, Chariot, Elephant, Horse};
    let (Some(attacker), Some(victim)) = (attacker, victim) else { return false };
    match victim {
        Chariot => matches!(attacker, Horse | Cannon | Advisor | Elephant),
        Horse | Cannon => matches!(attacker, Advisor | Elephant),
        _ => false,
    }
}

/// Whether the side of the piece on `target` could legally capture on that point right after
/// the piece on `from` has captured there. A protector that may not take back, because that
/// would expose its General, protects nothing (假根).
fn can_recapture(board: &Board, from: Point, target: Point) -> bool {
    let defender = side_on(board, target);
    let mut captured = board.clone();
    if captured.turn() == defender {
        captured.pass();
    }
    // A dark capturer is revealed by the capture. What it turns out to be makes no difference,
    // since the recapture takes it off the board.
    let reveal = captured.is_dark(from).then_some(PieceType::Chariot);
    captured.make_move(Move::new(from, target), reveal);
    let defenders = captured.attackers(target, defender, captured.occupied());
    defenders.into_iter().any(|point| captured.is_safe(Move::new(point, target)))
}

fn side_on(board: &Board, point: Point) -> Side {
    if board.side(Side::Red).contains(point) { Side::Red } else { Side::Black }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::position::Position;

    fn board(text: &str) -> Board {
        let position: Position = format!("{text} - - 0 1").parse().unwrap();
        position.board().clone()
    }

    fn kind(text: &str, mv: &str) -> MoveKind {
        let before = board(text);
        let mut after = before.clone();
        after.make_move(Move::parse(mv).unwrap(), None);
        MoveKind::of(&before, &after)
    }

    #[test]
    fn moves_that_give_jiang_are_jiangs() {
        assert_eq!(kind("4g4/9/9/9/R8/9/9/9/9/3G5 r", "a5e5"), MoveKind::Jiang);
        assert_eq!(kind("4g4/9/9/9/R8/9/9/9/9/3G5 r", "a5d5"), MoveKind::Idle);
    }

    #[test]
    fn a_new_threat_against_an_unprotected_piece_is_a_chase() {
        // The Chariot attacks the Horse, which nothing protects.
        assert_eq!(kind("5g3/9/9/1h7/9/4R4/9/9/9/4G4 r", "e4e6"), MoveKind::Chase);
        // With the Horse protected by a Chariot, the threat is empty.
        assert_eq!(kind("1r3g3/9/9/1h7/9/4R4/9/9/9/4G4 r", "e4e6"), MoveKind::Idle);
        // The threat was there before.
        assert_eq!(kind("5g3/9/9/1h2R4/9/9/9/9/9/4G4 r", "e6f6"), MoveKind::Jiang);
        assert_eq!(kind("5g3/9/9/1h2R4/9/9/9/9/9/4G4 r", "e6d6"), MoveKind::Idle);
    }

    #[test]
    fn a_protector_that_may_not_take_back_protects_nothing() {
        // The Black Chariot on b9 shields its General from the Red Chariot on a9.
        assert_eq!(kind("Rr3g3/9/9/1h7/9/4R4/9/9/9/3G5 r", "e4e6"), MoveKind::Chase);
    }

    #[test]
    fn a_protected_piece_is_chased_by_a_cheaper_attacker() {
        // The Horse attacks a protected Chariot.
        assert_eq!(kind("1r3g3/9/9/1r7/9/9/4H4/9/9/4G4 r", "e3d5"), MoveKind::Chase);
        // An Elephant attacks a protected Horse.
        assert_eq!(kind("2rg5/9/9/9/2h6/9/9/9/2E6/4G4 r", "c1e3"), MoveKind::Chase);
        // A Horse attacking a protected Cannon is not worth less.
        assert_eq!(kind("2rg5/9/9/9/2c6/9/9/1H7/9/4G4 r", "b2d3"), MoveKind::Idle);
    }

    #[test]
    fn an_offer_to_exchange_is_no_chase() {
        // A Chariot attacking a protected Chariot, or an unprotected one that can take it back.
        assert_eq!(kind("1r3g3/9/9/1r7/9/4R4/9/9/9/4G4 r", "e4e6"), MoveKind::Idle);
        assert_eq!(kind("5g3/9/9/1r7/9/4R4/9/9/9/4G4 r", "e4e6"), MoveKind::Idle);
    }

    #[test]
    fn soldiers_on_their_own_side_dark_pieces_and_generals_are_not_chased() {
        assert_eq!(kind("5g3/9/9/1s7/9/4R4/9/9/9/4G4 r", "e4e6"), MoveKind::Idle);
        assert_eq!(kind("5g3/9/9/9/9/1s7/4R4/9/9/4G4 r", "e3e4"), MoveKind::Chase);
        let dark: Position = "5g3/9/9/x8/9/4R4/9/9/9/4G4 r - s1 0 1".parse().unwrap();
        let mut after = dark.board().clone();
        after.make_move(Move::parse("e4e6").unwrap(), None);
        assert_eq!(MoveKind::of(dark.board(), &after), MoveKind::Idle);
    }

    #[test]
    fn generals_and_soldiers_do_not_chase() {
        // The Soldier steps next to a Horse.
        assert_eq!(kind("5g3/9/9/1h7/2S6/9/9/9/9/4G4 r", "c5c6"), MoveKind::Idle);
        // The General steps next to a Horse.
        assert_eq!(kind("5g3/9/9/9/9/9/9/4h4/9/4G4 r", "e0e1"), MoveKind::Idle);
    }

    #[test]
    fn captures_that_expose_the_general_are_no_threat() {
        // The Horse may not leave column e, where it stands between the Generals.
        assert_eq!(kind("4g4/9/9/9/3c5/9/4H4/9/9/3G5 r", "d0e0"), MoveKind::Idle);
        // Moving the General out of the way of the column frees it.
        assert_eq!(kind("4g4/9/9/9/3c5/9/4H4/9/9/4G4 r", "e0d0"), MoveKind::Chase);
    }

    #[test]
    fn escaping_from_jiang_is_no_chase() {
        // Under jiang from the Chariot on d5, the Cannon may not take the Horse on a6; after
        // the escape it may again, which is no new threat.
        assert_eq!(kind("5g3/9/9/h8/3r5/9/S8/9/3G5/C8 r", "d1e1"), MoveKind::Idle);
    }

    fn play(start: &str, moves: &str) -> (Board, Vec<Undo>) {
        let mut board = board(start);
        let stretch = moves.split(' ').map(|mv| board.make_move(Move::parse(mv).unwrap(), None));
        let stretch = stretch.collect();
        (board, stretch)
    }

    #[test]
    fn the_third_occurrence_counts() {
        let mut board = board("5g3/9/9/9/9/9/S8/9/9/3G5 r");
        let mut stretch = Vec::new();
        for mv in ["d0d1", "f9f8", "d1d0", "f8f9", "d0d1", "f9f8", "d1d0", "f8f9"] {
            assert_eq!(repetition(&board, &stretch), None);
            stretch.push(board.make_move(Move::parse(mv).unwrap(), None));
        }
        assert_eq!(occurrences(&board, &stretch), [0, 4]);
        assert_eq!(repetition(&board, &stretch), Some(Verdict::Draw));
        assert_eq!(repetition_result(&board, &stretch), Some(GameResult::draw(Reason::Repetition)));
        assert_eq!(repetition(&board, &stretch[1..]), None);
        stretch.push(board.make_move(Move::parse("d0d1").unwrap(), None));
        assert_eq!(repetition(&board, &stretch[1..]), Some(Verdict::Draw));
    }

    #[test]
    fn the_position_after_an_irreversible_move_is_the_first_that_counts() {
        let mut board = board("5g3/9/9/9/9/s8/S8/9/9/3G5 r");
        let mut stretch = Vec::new();
        let idle = ["f9f8", "d0d1", "f8f9", "d1d0"];
        for mv in ["a3a4"].into_iter().chain(idle).chain(idle) {
            stretch.push(board.make_move(Move::parse(mv).unwrap(), None));
        }
        assert!(stretch[0].is_irreversible());
        assert_eq!(occurrences(&board, &stretch), [1, 5]);
        assert_eq!(repetition(&board, &stretch), repetition(&board, &stretch[1..]));
    }

    #[test]
    fn perpetual_jiang_is_forbidden_and_the_escapes_are_not() {
        let start = "4g4/9/9/9/R8/9/9/9/9/3G5 r";
        let (board, stretch) = play(start, "a5e5 e9f9 e5f5 f9e9 f5e5 e9f9 e5f5 f9e9");
        let forbidden = forbidden_moves(&board, &stretch);
        assert_eq!(forbidden, [(Move::parse("f5e5").unwrap(), Reason::PerpetualJiang)]);
        assert_eq!(cannot_change(&board, &stretch), None);
        // Black's escape one move earlier was not forbidden.
        let (board, stretch) = play(start, "a5e5 e9f9 e5f5 f9e9 f5e5 e9f9 e5f5");
        assert_eq!(forbidden_moves(&board, &stretch), []);
    }

    #[test]
    fn perpetual_jiang_beats_perpetual_chase_and_escapes_are_no_chases() {
        let (board, stretch) =
            play("5g3/9/9/h8/4r4/9/S8/9/3G5/C8 b", "e5d5 d1e1 d5e5 e1d1 e5d5 d1e1 d5e5 e1d1");
        assert_eq!(
            repetition(&board, &stretch),
            Some(Verdict::Offender(Side::Black, Reason::PerpetualJiang))
        );
        assert_eq!(repetition_result(&board, &stretch), None);
        let forbidden = forbidden_moves(&board, &stretch);
        assert_eq!(forbidden, [(Move::parse("e5d5").unwrap(), Reason::PerpetualJiang)]);
    }

    #[test]
    fn a_side_that_cannot_change_loses() {
        let (board, stretch) =
            play("5g3/9/9/4s4/5h3/9/9/9/2s6/3GC1r2 r", "e0f0 f9e9 f0e0 e9f9 e0f0 f9e9 f0e0 e9f9");
        assert_eq!(cannot_change(&board, &stretch), Some(Reason::PerpetualJiang));
    }
}
