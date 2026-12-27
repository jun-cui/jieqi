//! Every lookup is checked against a walk over the board, one point at a time.

use super::*;
use crate::piece::Side;
use crate::point::Point;
use crate::splitmix::splitmix64;

fn at(column: i32, row: i32) -> Option<Point> {
    on_board(column, row).then(|| Point::new(column as usize, row as usize).unwrap())
}

fn point(name: &str) -> Point {
    Point::parse(name).unwrap()
}

fn points(names: &str) -> Bitboard {
    names.split_whitespace().map(point).collect()
}

/// Walks the four lines from a point: what a Chariot attacks, and what a Cannon attacks.
fn walk_lines(from: Point, occupied: Bitboard) -> (Bitboard, Bitboard) {
    let (mut chariot, mut cannon) = (Bitboard::EMPTY, Bitboard::EMPTY);
    for (dc, dr) in ORTHOGONAL {
        let (mut c, mut r) = (from.column() as i32, from.row() as i32);
        let mut passed = 0;
        while let Some(to) = at(c + dc, r + dr) {
            (c, r) = (c + dc, r + dr);
            match passed {
                0 => chariot = chariot.with(to),
                _ => cannon = cannon.with(to),
            }
            passed += occupied.contains(to) as u32;
            if passed == 2 {
                break;
            }
        }
    }
    (chariot, cannon)
}

fn walk_horse(from: Point, occupied: Bitboard) -> Bitboard {
    let (c, r) = (from.column() as i32, from.row() as i32);
    let mut attacks = Bitboard::EMPTY;
    for (dc, dr) in [(1, 2), (-1, 2), (1, -2), (-1, -2), (2, 1), (2, -1), (-2, 1), (-2, -1)] {
        let leg = if i32::abs(dc) == 2 { at(c + dc / 2, r) } else { at(c, r + dr / 2) };
        if let (Some(to), Some(leg)) = (at(c + dc, r + dr), leg)
            && !occupied.contains(leg)
        {
            attacks = attacks.with(to);
        }
    }
    attacks
}

fn walk_elephant(from: Point, occupied: Bitboard) -> Bitboard {
    let (c, r) = (from.column() as i32, from.row() as i32);
    let mut attacks = Bitboard::EMPTY;
    for (dc, dr) in DIAGONAL {
        if let (Some(to), Some(eye)) = (at(c + 2 * dc, r + 2 * dr), at(c + dc, r + dr))
            && !occupied.contains(eye)
        {
            attacks = attacks.with(to);
        }
    }
    attacks
}

fn random_points(state: &mut u64) -> Bitboard {
    // Intersecting several draws varies the density from crowded to nearly empty.
    let mut draw = || splitmix64(state) as u128 | (splitmix64(state) as u128) << 64;
    let (bits, more) = (draw(), draw() % 3);
    Bitboard::from_bits((0..more).fold(bits, |bits, _| bits & draw()))
}

#[test]
fn chariot_cannon_horse_and_elephant_match_a_walk() {
    let mut state = 1;
    for _ in 0..20_000 {
        let occupied = random_points(&mut state);
        for from in Point::all() {
            let (chariot, cannon) = walk_lines(from, occupied);
            assert_eq!(chariot_attacks(from, occupied), chariot, "Chariot {from}\n{occupied:?}");
            assert_eq!(cannon_attacks(from, occupied), cannon, "Cannon {from}\n{occupied:?}");
            let horse = walk_horse(from, occupied);
            assert_eq!(horse_attacks(from, occupied), horse, "Horse {from}\n{occupied:?}");
            let elephant = walk_elephant(from, occupied);
            assert_eq!(elephant_attacks(from, occupied), elephant, "Elephant {from}\n{occupied:?}");
        }
    }
}

#[test]
fn horse_attackers_invert_horse_attacks() {
    let mut state = 2;
    for _ in 0..5_000 {
        let occupied = random_points(&mut state);
        let attacks: Vec<Bitboard> = Point::all().map(|from| walk_horse(from, occupied)).collect();
        for target in Point::all() {
            let expected: Bitboard =
                Point::all().filter(|from| attacks[from.index()].contains(target)).collect();
            assert_eq!(horse_attackers(target, occupied), expected, "{target}\n{occupied:?}");
        }
    }
}

#[test]
fn single_steps_follow_the_rules() {
    assert_eq!(general_attacks(point("e0")), points("d0 f0 e1"));
    assert_eq!(general_attacks(point("d9")), points("e9 d8"));
    assert_eq!(general_attacks(point("e4")), Bitboard::EMPTY);
    assert_eq!(advisor_attacks(point("a0")), points("b1"));
    assert_eq!(advisor_attacks(point("e5")), points("d4 f4 d6 f6"));
    assert_eq!(soldier_attacks(Side::Red, point("e3")), points("e4"));
    assert_eq!(soldier_attacks(Side::Red, point("e5")), points("e6 d5 f5"));
    assert_eq!(soldier_attacks(Side::Red, point("a9")), points("b9"));
    assert_eq!(soldier_attacks(Side::Black, point("e6")), points("e5"));
    assert_eq!(soldier_attacks(Side::Black, point("i4")), points("i3 h4"));
    assert_eq!(soldier_attackers(Side::Black, point("e0")), points("e1 d0 f0"));
    assert_eq!(soldier_attackers(Side::Red, point("e4")), points("e3"));
    assert_eq!(soldier_attackers(Side::Red, point("e5")), points("e4 d5 f5"));
    for side in Side::ALL {
        for from in Point::all() {
            let attacks = soldier_attacks(side, from);
            for to in Point::all() {
                assert_eq!(attacks.contains(to), soldier_attackers(side, to).contains(from));
            }
            // Sideways steps exist exactly on the far side.
            let sideways = attacks.into_iter().any(|to| to.row() == from.row());
            assert_eq!(sideways, far_side(side).contains(from), "{side} Soldier on {from}");
        }
    }
}

#[test]
fn regions_are_where_the_rules_put_them() {
    assert_eq!(palace(Side::Red), points("d0 e0 f0 d1 e1 f1 d2 e2 f2"));
    assert_eq!(palace(Side::Black), points("d7 e7 f7 d8 e8 f8 d9 e9 f9"));
    assert_eq!(far_side(Side::Red) ^ far_side(Side::Black), Bitboard::FULL);
    assert!(far_side(Side::Red).into_iter().all(|point| point.row() >= 5));
    assert_eq!(COLUMN_A, points("a0 a1 a2 a3 a4 a5 a6 a7 a8 a9"));
    assert_eq!(COLUMN_I, points("i0 i1 i2 i3 i4 i5 i6 i7 i8 i9"));
}

#[test]
fn blocking_points_are_the_ones_that_block() {
    let blocking = |target, attacker| blocking_points(point(target), point(attacker));
    assert_eq!(blocking("e0", "e4"), points("e1 e2 e3"));
    assert_eq!(blocking("a5", "d5"), points("b5 c5"));
    assert_eq!(blocking("e0", "e1"), Bitboard::EMPTY);
    // Horses on d2 and c1 attack e0 past a leg on d1.
    assert_eq!(blocking("e0", "d2"), points("d1"));
    assert_eq!(blocking("e0", "c1"), points("d1"));
    assert_eq!(blocking("e0", "g2"), points("f1"));
    assert_eq!(blocking("e0", "b3"), Bitboard::EMPTY);
    for target in Point::all() {
        assert_eq!(lines(target).count(), 17);
        for attacker in lines(target) {
            let (one_way, _) = walk_lines(target, Bitboard::of(attacker));
            let (other_way, _) = walk_lines(attacker, Bitboard::of(target));
            let between = (one_way & other_way).without(attacker).without(target);
            assert_eq!(blocking_points(target, attacker), between);
        }
    }
}

#[test]
fn short_range_covers_every_attack_from_close_by() {
    for target in Point::all() {
        let mut attackers = horse_attackers(target, Bitboard::EMPTY)
            | elephant_attacks(target, Bitboard::EMPTY)
            | advisor_attacks(target);
        for side in Side::ALL {
            attackers |= soldier_attackers(side, target);
        }
        assert_eq!(short_range(target), attackers, "{target}");
    }
}
