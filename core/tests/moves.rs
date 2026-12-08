//! The move generator against a naive one.

mod common;

use common::{Random, Reference, Standing, point, xy};
use jieqi_core::{Bitboard, Board, Move, MoveList, Moves, Piece, PieceType, Point, Side};

fn sorted(moves: &[Move]) -> Vec<Move> {
    let mut moves = moves.to_vec();
    moves.sort_by_key(|mv| mv.bits());
    moves
}

/// Asserts that the board agrees with the reference in every way it can be asked, and returns
/// the legal moves.
fn check(board: &Board) -> Vec<Move> {
    let reference = Reference::new(board);
    let side = board.turn();
    let expected = reference.legal_moves(side);
    assert_eq!(sorted(&board.legal_moves()), expected, "{board:?}");
    assert_eq!(board.count_legal_moves() as usize, expected.len(), "{board:?}");
    assert_eq!(board.has_legal_move(), !expected.is_empty(), "{board:?}");
    assert_eq!(board.is_under_jiang(side), reference.is_under_jiang(side), "{board:?}");

    let dark = expected.iter().filter(|mv| board.is_dark(mv.from())).count();
    assert_eq!(board.count_outcomes(7) as usize, expected.len() + 6 * dark, "{board:?}");

    for (moves, capture) in [(Moves::Captures, true), (Moves::NonCaptures, false)] {
        let mut list = MoveList::new();
        board.generate(moves, &mut list);
        let wanted = expected.iter().filter(|mv| board.piece(mv.to()).is_some() == capture);
        assert!(sorted(&list).iter().eq(wanted), "{moves:?} in {board:?}");
    }

    // Single moves and attackers are tried in some of the positions, to bound the cost.
    if board.key().is_multiple_of(8) {
        check_single_moves(board, &reference, &expected);
    }
    if board.key().is_multiple_of(64) {
        check_attackers(board, &reference);
    }
    expected
}

fn check_single_moves(board: &Board, reference: &Reference, legal: &[Move]) {
    for from in Point::all() {
        let Some(piece) = board.piece(from) else {
            assert!(Point::all().all(|to| !board.is_legal(Move::new(from, to))));
            continue;
        };
        let moves = reference.moves_from(xy(from).0, xy(from).1);
        let their_general = reference.general(piece.side().opponent());
        for to in Point::all() {
            let mv = Move::new(from, to);
            let is_legal = legal.binary_search_by_key(&mv.bits(), |mv| mv.bits()).is_ok();
            assert_eq!(board.is_legal(mv), is_legal, "is_legal({mv}) in {board:?}");
            let can_move = moves.contains(&xy(to));
            assert_eq!(board.moves_from(from).contains(to), can_move, "{mv} in {board:?}");
            if can_move && xy(to) != their_general {
                let safe = reference.is_safe(xy(from), xy(to));
                assert_eq!(board.is_safe(mv), safe, "is_safe({mv}) in {board:?}");
            }
        }
    }
}

fn check_attackers(board: &Board, reference: &Reference) {
    for target in Point::all() {
        for side in Side::ALL {
            // What attacks the point is what could capture a piece of the other side there.
            let (c, r) = xy(target);
            let mut reference = *reference;
            if reference.at(c, r).is_none_or(|piece| piece.side == side) {
                let side = side.opponent();
                let soldier = Standing { side, moves_as: PieceType::Soldier, dark: false };
                reference.0[r as usize][c as usize] = Some(soldier);
            }
            let expected: Bitboard = reference
                .pieces()
                .filter(|(_, _, piece)| piece.side == side)
                .filter(|&(pc, pr, _)| reference.moves_from(pc, pr).contains(&(c, r)))
                .map(|(c, r, _)| point((c, r)))
                .collect();
            let found = board.attackers(target, side, board.occupied().with(target));
            assert_eq!(found, expected, "{target} in {board:?}");
        }
    }
}

#[test]
fn random_games_agree_with_the_reference() {
    let mut random = Random(1);
    let (mut positions, mut jiang) = (0u32, 0u32);
    for _ in 0..1_500 {
        let mut board = Board::start();
        let mut pools = [random.identities(), random.identities()];
        for _ in 0..250 {
            let moves = check(&board);
            positions += 1;
            jiang += board.is_under_jiang(board.turn()) as u32;
            if moves.is_empty() {
                break;
            }
            let mv = random.pick(&moves);
            let pool = &mut pools[board.turn().index()];
            let reveal = if board.is_dark(mv.from()) { pool.pop() } else { None };
            board.make_move(mv, reveal);
        }
    }
    println!("{positions} positions compared, {jiang} of them under jiang");
    assert!(jiang > 1_000, "too few positions under jiang: {jiang}");
}

#[test]
fn random_scatters_agree_with_the_reference() {
    // These are far denser in jiang, shields and screens than anything random play reaches.
    let mut random = Random(2);
    let (mut positions, mut jiang) = (0u32, 0u32);
    while positions < 150_000 {
        let Some(mut board) = random.scatter(15) else { continue };
        // Follow each for a few moves, so that make_move feeds the generator too.
        for _ in 0..4 {
            let moves = check(&board);
            positions += 1;
            jiang += board.is_under_jiang(board.turn()) as u32;
            if moves.is_empty() {
                break;
            }
            let mv = random.pick(&moves);
            let reveal = board.is_dark(mv.from()).then(|| most_hidden(&board));
            board.make_move(mv, reveal);
        }
    }
    println!("{positions} positions compared, {jiang} of them under jiang");
    assert!(jiang > 10_000, "too few positions under jiang: {jiang}");
}

/// The identity of which the side to move has the most pieces that are not revealed.
fn most_hidden(board: &Board) -> PieceType {
    let hidden = |identity: &PieceType| {
        let revealed = Some(Piece::Revealed(board.turn(), *identity));
        let count = Point::all().filter(|&point| board.piece(point) == revealed).count();
        i32::from(identity.owned()) - count as i32
    };
    PieceType::IDENTITIES.into_iter().max_by_key(hidden).unwrap()
}
