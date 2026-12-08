//! General, Advisor and Soldier: single steps, which nothing blocks.

use super::{DIAGONAL, ORTHOGONAL, bit, point_table};
use crate::bitboard::Bitboard;
use crate::piece::Side;
use crate::point::Point;

const fn neighbors(c: i32, r: i32, offsets: [(i32, i32); 4]) -> u128 {
    let mut points = 0;
    let mut i = 0;
    while i < 4 {
        points |= bit(c + offsets[i].0, r + offsets[i].1);
        i += 1;
    }
    points
}

const fn general_steps(c: i32, r: i32) -> u128 {
    let palace = palace(if r < 5 { Side::Red } else { Side::Black }).bits();
    if bit(c, r) & palace == 0 { 0 } else { neighbors(c, r, ORTHOGONAL) & palace }
}

const fn soldier_steps(c: i32, r: i32, side: Side) -> u128 {
    let forward = match side {
        Side::Red => bit(c, r + 1),
        Side::Black => bit(c, r - 1),
    };
    if bit(c, r) & far_side(side).bits() == 0 {
        forward
    } else {
        forward | bit(c - 1, r) | bit(c + 1, r)
    }
}

/// The points from which a Soldier of `side` steps onto a point.
const fn soldier_origins(c: i32, r: i32, side: Side) -> u128 {
    let mut origins = 0;
    let mut point = 0;
    while point < Point::COUNT as i32 {
        if soldier_steps(point % 9, point / 9, side) & bit(c, r) != 0 {
            origins |= 1 << point;
        }
        point += 1;
    }
    origins
}

static GENERAL: [Bitboard; Point::COUNT] = point_table!(|c, r| general_steps(c, r));
static ADVISOR: [Bitboard; Point::COUNT] = point_table!(|c, r| neighbors(c, r, DIAGONAL));
static SOLDIER: [[Bitboard; Point::COUNT]; 2] = [
    point_table!(|c, r| soldier_steps(c, r, Side::Red)),
    point_table!(|c, r| soldier_steps(c, r, Side::Black)),
];
static SOLDIER_ATTACKERS: [[Bitboard; Point::COUNT]; 2] = [
    point_table!(|c, r| soldier_origins(c, r, Side::Red)),
    point_table!(|c, r| soldier_origins(c, r, Side::Black)),
];

/// The points a General on `point` attacks. None outside the palaces.
#[inline(always)]
pub fn general_attacks(point: Point) -> Bitboard {
    GENERAL[point.index()]
}

/// The points an Advisor on `point` attacks, the palace aside: a revealed Advisor is not
/// confined to it, a dark piece in the Advisor role is.
#[inline(always)]
pub fn advisor_attacks(point: Point) -> Bitboard {
    ADVISOR[point.index()]
}

/// The points a Soldier of `side` on `point` attacks: forward, and sideways once it has
/// crossed the river.
#[inline(always)]
pub fn soldier_attacks(side: Side, point: Point) -> Bitboard {
    SOLDIER[side.index()][point.index()]
}

/// The points from which a Soldier of `side` attacks `point`.
#[inline(always)]
pub fn soldier_attackers(side: Side, point: Point) -> Bitboard {
    SOLDIER_ATTACKERS[side.index()][point.index()]
}

/// The palace (九宫) of `side`.
#[inline(always)]
pub const fn palace(side: Side) -> Bitboard {
    // Columns d to f of three rows.
    const RED: u128 = 0o070_070_070;
    match side {
        Side::Red => Bitboard::from_bits(RED),
        Side::Black => Bitboard::from_bits(RED << 63),
    }
}

/// The far side of the board for `side`: the points on which its Soldiers have crossed the
/// river.
#[inline(always)]
pub const fn far_side(side: Side) -> Bitboard {
    const RED_HALF: u128 = (1 << 45) - 1;
    match side {
        Side::Red => Bitboard::from_bits(!RED_HALF),
        Side::Black => Bitboard::from_bits(RED_HALF),
    }
}
