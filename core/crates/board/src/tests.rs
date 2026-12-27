//! The rules, one at a time, on positions set up for them.

use super::*;
use crate::splitmix::splitmix64;

const START: &str = "xxxxgxxxx/9/1x5x1/x1x1x1x1x/9/9/X1X1X1X1X/1X5X1/9/XXXXGXXXX r";

/// Reads a board field and a turn, the first two fields of a position string.
fn read(text: &str) -> Result<Board, BoardError> {
    let (board, turn) = text.split_once(' ').unwrap();
    let mut pieces = [None; Point::COUNT];
    let mut points = Point::board_order();
    for letter in board.chars().filter(|&c| c != '/') {
        match letter.to_digit(10) {
            Some(empty) => drop(points.nth(empty as usize - 1)),
            None => pieces[points.next().unwrap().index()] = Piece::from_letter(letter),
        }
    }
    assert!(points.next().is_none(), "{text}");
    Board::new(&pieces, if turn == "r" { Side::Red } else { Side::Black })
}

fn board(text: &str) -> Board {
    read(text).unwrap_or_else(|error| panic!("{text}: {error}"))
}

fn point(name: &str) -> Point {
    Point::parse(name).unwrap()
}

fn mv(name: &str) -> Move {
    Move::parse(name).unwrap()
}

/// Where the piece on a point can legally move to.
fn moves(board: &Board, from: &str) -> String {
    let moves = board.legal_moves();
    let to = moves.iter().filter(|mv| mv.from() == point(from)).map(|mv| mv.to().to_string());
    let mut to: Vec<String> = to.collect();
    to.sort();
    to.join(" ")
}

#[test]
fn the_starting_position_has_44_moves() {
    assert_eq!(board(START), Board::start());
    assert_eq!(format!("{} r", Board::start()), START);
    let start = Board::start();
    assert_eq!((start.dark().count(), start.occupied().count()), (30, 32));
    assert_eq!(start.legal_moves().len(), 44);
    assert_eq!(start.count_legal_moves(), 44);
    // 43 moves by dark pieces and one by the General (spec 8, section 5).
    assert_eq!(start.count_outcomes(6), 259);
    assert_eq!(start.piece(point("h2")), Some(Piece::Dark(Side::Red)));
    assert_eq!(start.moves_as(point("h2")), Some(PieceType::Cannon));
    assert_eq!(start.piece(point("e9")), Some(Piece::Revealed(Side::Black, PieceType::General)));
    assert_eq!(start.piece(point("e5")), None);
}

#[test]
fn invalid_boards_are_rejected() {
    use BoardError::*;
    for (text, error) in [
        ("9/9/9/9/9/9/9/9/9/4G4 r", Generals(Side::Black)),
        ("3gg4/9/9/9/9/9/9/9/9/5G3 r", Generals(Side::Black)),
        ("3g5/9/9/9/9/9/9/9/9/G8 r", OutsidePalace(Side::Red)),
        ("9/9/3g5/9/9/9/9/9/9/4X4 r", DarkPiece(point("e0"))),
        ("3g5/9/9/9/9/4X4/9/9/9/4G4 r", DarkPiece(point("e4"))),
        ("3g5/9/9/9/9/9/9/9/9/x3G4 r", DarkPiece(point("a0"))),
        ("3g5/9/9/9/9/9/9/9/9/RRR1G4 r", TooMany(Side::Red, PieceType::Chariot)),
        ("4g4/9/9/9/9/9/9/9/9/4G4 r", UnderJiang(Side::Black)),
        ("R3g4/9/9/9/9/9/9/9/9/3G5 r", UnderJiang(Side::Black)),
    ] {
        assert_eq!(read(text), Err(error), "{text}");
    }
    assert!(read("R3g4/9/9/9/9/9/9/9/9/3G5 b").is_ok());
}

#[test]
fn a_dark_piece_moves_in_role_and_is_revealed() {
    let start = board("4g4/9/9/9/9/9/9/9/9/X2G5 r");
    assert_eq!(moves(&start, "a0"), "a1 a2 a3 a4 a5 a6 a7 a8 a9 b0 c0");
    let mut after = start.clone();
    let undo = after.make_move(mv("a0a7"), Some(PieceType::Soldier));
    assert!(undo.is_reveal() && undo.is_irreversible() && undo.captured().is_none());
    assert_eq!(after, board("4g4/9/S8/9/9/9/9/9/9/3G5 b"));
    assert_eq!(after.key(), board("4g4/9/S8/9/9/9/9/9/9/3G5 b").key());
    // A revealed piece ignores the reveal. Across the river it moves like the Soldier it is.
    let mut again = after.clone();
    again.pass();
    again.make_move(mv("a7a8"), Some(PieceType::Horse));
    assert_eq!(again, board("4g4/S8/9/9/9/9/9/9/9/3G5 b"));
    let mut again = after.clone();
    again.pass();
    assert_eq!(moves(&again, "a7"), "a8 b7");
    again.pass();
    assert_eq!((again.key(), &again), (after.key(), &after));
    after.unmake_move(undo);
    assert_eq!((after.key(), &after), (start.key(), &start));
}

#[test]
#[should_panic(expected = "without a reveal")]
fn a_dark_piece_cannot_move_without_a_reveal() {
    Board::start().make_move(mv("a0a1"), None);
}

#[test]
#[should_panic(expected = "no piece to move on e5")]
fn an_empty_point_cannot_move() {
    Board::start().make_move(mv("e5e4"), Some(PieceType::Horse));
}

#[test]
fn advisors_and_elephants_are_confined_only_while_dark() {
    let dark = board("3g5/9/9/9/9/9/9/9/9/2XXGXX2 r");
    assert_eq!(moves(&dark, "d0"), "e1");
    assert_eq!(moves(&dark, "f0"), "e1");
    assert_eq!(moves(&dark, "c0"), "a2 e2");
    assert_eq!(moves(&dark, "g0"), "e2 i2");
    assert_eq!(moves(&board("3g5/9/9/9/9/9/9/9/3S5/2X1G4 r"), "c0"), "a2");
    let revealed = board("3g5/9/9/9/2E6/6A2/9/9/9/4G4 r");
    assert_eq!(moves(&revealed, "g4"), "f3 f5 h3 h5");
    assert_eq!(moves(&revealed, "c5"), "a3 a7 e3 e7");
    assert_eq!(moves(&board("3g5/9/9/3s5/2E6/9/9/9/9/4G4 r"), "c5"), "a3 a7 e3");
    assert_eq!(moves(&board("3g5/9/9/9/9/9/9/9/9/3AG4 r"), "d0"), "c1 e1");
}

#[test]
fn soldiers_only_move_sideways_across_the_river() {
    assert_eq!(moves(&board("3g5/9/9/9/9/9/4S4/9/9/4G4 r"), "e3"), "e4");
    assert_eq!(moves(&board("3g5/9/9/9/4S4/9/9/9/9/4G4 r"), "e5"), "d5 e6 f5");
    assert_eq!(moves(&board("S2g5/9/9/9/9/9/9/9/9/4G4 r"), "a9"), "b9");
    assert_eq!(moves(&board("3g5/9/9/9/9/9/9/9/9/2S1G4 r"), "c0"), "c1");
    assert_eq!(moves(&board("3g5/9/9/9/9/8s/9/9/9/4G4 b"), "i4"), "h4 i3");
}

#[test]
fn cannons_capture_over_one_screen_and_horses_need_a_free_leg() {
    let cannon = board("3g5/9/r8/9/s8/9/9/9/9/C3G4 r");
    assert_eq!(moves(&cannon, "a0"), "a1 a2 a3 a4 a7 b0 c0 d0");
    assert_eq!(moves(&board("3g5/9/9/9/9/9/9/9/9/1H2G4 r"), "b0"), "a2 c2 d1");
    assert_eq!(moves(&board("3g5/9/9/9/9/9/9/9/1S7/1H2G4 r"), "b0"), "d1");
}

#[test]
fn revealed_advisors_and_elephants_give_jiang() {
    let advisor = board("4g4/3A5/9/9/9/9/9/9/9/3G5 b");
    assert_eq!(advisor.giving_jiang(Side::Black), Bitboard::of(point("d8")));
    // The Advisor itself stands between d9 and the Red General.
    assert_eq!(moves(&advisor, "e9"), "d9 e8 f9");
    assert!(board("4g4/9/2E6/9/9/9/9/9/9/3G5 b").is_under_jiang(Side::Black));
    let blocked = board("4g4/3s5/2E6/9/9/9/9/9/9/3G5 b");
    assert!(!blocked.is_under_jiang(Side::Black));
    assert_eq!(moves(&blocked, "d8"), "");
}

#[test]
fn generals_may_not_face_each_other() {
    assert_eq!(moves(&board("3g5/9/9/9/9/9/9/9/9/4G4 r"), "e0"), "e1 f0");
    assert_eq!(moves(&board("4g4/9/9/9/4H4/9/9/9/9/4G4 r"), "e5"), "");
    let soldier = board("4g4/9/9/9/4S4/9/9/9/9/4G4 r");
    assert_eq!(moves(&soldier, "e5"), "e6");
    assert_eq!(moves(&soldier, "e0"), "d0 e1 f0");
}

#[test]
fn cannons_hold_pieces_to_their_line_and_bar_points() {
    // Neither of two pieces between a Cannon and the General may leave the line.
    let two = board("3g5/9/9/4c4/9/4H4/9/4R4/9/4G4 r");
    assert_eq!(moves(&two, "e4"), "");
    assert_eq!(moves(&two, "e2"), "e1 e3");
    // With none between them, nothing may become the screen.
    let none = board("3g5/9/9/4c4/9/9/9/R8/9/4G4 r");
    assert_eq!(moves(&none, "a2"), "a0 a1 a3 a4 a5 a6 a7 a8 a9 b2 c2 d2 f2 g2 h2 i2");
    // With one, the General is under jiang and the screen may move off the line.
    let one = board("3g5/9/9/4c4/9/9/9/4H4/9/4G4 r");
    assert!(one.is_under_jiang(Side::Red));
    assert_eq!(moves(&one, "e2"), "c1 c3 d0 d4 f0 f4 g1 g3");
    // Capturing along the line can still uncover an attack from further away.
    let behind = board("3g5/4c4/4r4/9/9/9/9/9/4R4/4G4 r");
    assert_eq!(moves(&behind, "e1"), "e2 e3 e4 e5 e6");
}

#[test]
fn jiang_has_to_be_answered() {
    // Block the horse's leg or step away. On d0 the Horse itself is between the Generals.
    let horse = board("3g5/9/9/9/9/9/9/3h5/R8/4G4 r");
    assert!(horse.is_under_jiang(Side::Red));
    assert_eq!((moves(&horse, "a1"), moves(&horse, "e0")), ("d1".into(), "d0 e1 f0".into()));
    let kill = board("3g5/9/9/9/9/9/9/9/1r7/r3G4 r");
    assert!(kill.is_under_jiang(Side::Red) && !kill.has_legal_move());
    let trap = board("3g5/9/9/9/9/9/9/9/3s1s3/4G4 r");
    assert!(!trap.is_under_jiang(Side::Red) && !trap.has_legal_move());
}

#[test]
fn attackers_follow_the_movement_rules() {
    let attackers = |text: &str, target: &str, side| {
        let board = board(text);
        let found = board.attackers(point(target), side, board.occupied());
        found.into_iter().map(|p| p.to_string()).collect::<Vec<_>>().join(" ")
    };
    let text = "4g4/9/9/4r4/9/2H6/4S4/1C2s4/9/R2G1A3 r";
    assert_eq!(attackers(text, "e3", Side::Red), "c4");
    assert_eq!(attackers(text, "e2", Side::Red), "");
    assert_eq!(attackers(text, "e3", Side::Black), "e6");
    assert_eq!(attackers(text, "e0", Side::Red), "d0");
    assert_eq!(attackers(text, "e1", Side::Red), "f0");
    assert_eq!(attackers(text, "g1", Side::Red), "f0");
    // A dark piece in the Advisor role attacks inside the palace only.
    let text = "3g5/9/9/9/9/9/9/9/9/3X1G3 r";
    assert_eq!(attackers(text, "e1", Side::Red), "d0");
    assert_eq!(attackers(text, "c1", Side::Red), "");
}

#[test]
fn boards_are_small() {
    assert_eq!(size_of::<Board>(), 288);
    assert_eq!(size_of::<Undo>(), 16);
    assert_eq!(size_of::<Move>(), 2);
    assert_eq!(size_of::<Option<Piece>>(), 2);
}

/// Plays random games, calling `f` with every board and the legal moves there.
fn random_games(seed: u64, games: u32, length: u32, mut f: impl FnMut(&mut Board, &MoveList)) {
    let mut state = seed;
    let mut below = |n: usize| (splitmix64(&mut state) % n as u64) as usize;
    for _ in 0..games {
        let mut board = Board::start();
        // The identities that are left to each side.
        let mut pools = [0, 1].map(|_| {
            let of = |&t: &PieceType| core::iter::repeat_n(t, t.owned() as usize);
            PieceType::IDENTITIES.iter().flat_map(of).collect::<Vec<_>>()
        });
        for _ in 0..length {
            let moves = board.legal_moves();
            f(&mut board, &moves);
            if moves.is_empty() {
                break;
            }
            let mv = moves[below(moves.len())];
            let pool = &mut pools[board.turn().index()];
            let reveal = board.is_dark(mv.from()).then(|| pool.swap_remove(below(pool.len())));
            board.make_move(mv, reveal);
        }
    }
}

fn assert_same(a: &Board, b: &Board) {
    assert_eq!(a, b);
    assert_eq!((a.key(), a.dark(), a.occupied()), (b.key(), b.dark(), b.occupied()));
    for side in Side::ALL {
        assert_eq!((a.general(side), a.side(side)), (b.general(side), b.side(side)));
    }
    for piece_type in PieceType::ALL {
        assert_eq!(a.movers(piece_type), b.movers(piece_type));
    }
}

#[test]
fn making_and_unmaking_moves_keeps_everything_consistent() {
    random_games(1, 100, 200, |board, moves| {
        let before = board.clone();
        let rebuilt = Board::new(
            &core::array::from_fn(|i| board.piece(Point::from_index(i).unwrap())),
            board.turn(),
        );
        assert_same(board, &rebuilt.expect("legal play stays valid"));
        for &mv in moves {
            let reveal = board.is_dark(mv.from()).then_some(PieceType::Horse);
            let key = board.key_after(mv, reveal);
            let undo = board.make_move(mv, reveal);
            assert_eq!(board.key(), key);
            assert_eq!((undo.mv(), undo.key()), (mv, before.key()));
            assert_eq!(undo.is_reveal(), before.is_dark(mv.from()));
            assert_eq!(undo.captured(), before.piece(mv.to()));
            board.unmake_move(undo);
            assert_same(board, &before);
        }
    });
}

#[test]
fn attacked_points_are_those_with_attackers() {
    random_games(4, 100, 200, |board, _| {
        for side in Side::ALL {
            let attacked = board.attacked_by(side);
            for point in Bitboard::FULL {
                let attackers = board.attackers(point, side, board.occupied());
                assert_eq!(attacked.contains(point), attackers.any(), "{point}, {board:?}");
            }
        }
    });
}

#[test]
fn moves_that_give_jiang_are_known_beforehand() {
    random_games(3, 200, 200, |board, moves| {
        let points = board.jiang_points();
        for &mv in moves {
            let given = board.gives_jiang(mv, &points);
            let dark = board.is_dark(mv.from());
            let undo = board.make_move(mv, dark.then_some(PieceType::Horse));
            let giving = board.giving_jiang(board.turn());
            // Of a dark piece's move, only what it uncovers is known.
            let giving = if dark { giving.without(mv.to()) } else { giving };
            assert_eq!(given, giving.any(), "{mv}, leading to\n{board:?}");
            board.unmake_move(undo);
        }
        let mut quiet = MoveList::new();
        board.generate_quiet_jiang(&points, &mut quiet);
        let expected =
            |mv: &Move| board.piece(mv.to()).is_none() && board.gives_jiang(*mv, &points);
        assert_eq!(quiet.len(), moves.iter().copied().filter(expected).count(), "{board:?}");
        assert!(quiet.iter().all(|mv| expected(mv) && moves.contains(mv)));
    });
}

#[test]
fn every_way_of_asking_for_moves_agrees() {
    random_games(2, 200, 200, |board, moves| {
        assert_eq!(moves.len() as u32, board.count_legal_moves());
        assert_eq!(!moves.is_empty(), board.has_legal_move());
        let dark = moves.iter().filter(|mv| board.is_dark(mv.from())).count() as u32;
        for identities in [0, 1, 6] {
            let expected = moves.len() as u32 - dark + dark * identities;
            assert_eq!(board.count_outcomes(identities), expected);
        }
        let mut split = MoveList::new();
        board.generate(Moves::Captures, &mut split);
        let captures = split.len();
        board.generate(Moves::NonCaptures, &mut split);
        assert!(split[..captures].iter().all(|mv| board.piece(mv.to()).is_some()));
        assert!(split[captures..].iter().all(|mv| board.piece(mv.to()).is_none()));
        let sorted = |moves: &[Move]| {
            let mut bits: Vec<u16> = moves.iter().map(|mv| mv.bits()).collect();
            bits.sort();
            bits
        };
        assert_eq!(sorted(&split), sorted(moves));
    });
}
