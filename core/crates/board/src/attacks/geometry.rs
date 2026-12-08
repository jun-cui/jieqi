//! Lines, and the points that decide whether one point is attacked from another.

use super::{COLUMN_A_BITS, bit, point_table};
use crate::bitboard::Bitboard;
use crate::point::Point;

static LINES: [Bitboard; Point::COUNT] =
    point_table!(|c, r| (0x1FF << (9 * r) | COLUMN_A_BITS << c) & !bit(c, r));

static SHORT_RANGE: [Bitboard; Point::COUNT] = point_table!(|c, r| {
    let mut points = 0;
    let mut dc: i32 = -2;
    while dc <= 2 {
        let mut dr: i32 = -2;
        while dr <= 2 {
            // Everything within two steps, except the point itself and the points two steps
            // straight away.
            let straight = dc == 0 || dr == 0;
            if !straight || (dc + dr).abs() == 1 {
                points |= bit(c + dc, r + dr);
            }
            dr += 1;
        }
        dc += 1;
    }
    points
});

const fn blocking(target: usize, attacker: usize) -> u128 {
    let (tc, tr) = ((target % 9) as i32, (target / 9) as i32);
    let (ac, ar) = ((attacker % 9) as i32, (attacker / 9) as i32);
    let (dc, dr) = (tc - ac, tr - ar);
    match (dc.abs(), dr.abs()) {
        (0, 0) => 0,
        (0, _) | (_, 0) => {
            let (step_c, step_r) = (dc.signum(), dr.signum());
            let (mut c, mut r) = (ac + step_c, ar + step_r);
            let mut points = 0;
            while c != tc || r != tr {
                points |= bit(c, r);
                c += step_c;
                r += step_r;
            }
            points
        }
        (1, 2) => bit(ac, ar + dr / 2),
        (2, 1) => bit(ac + dc / 2, ar),
        (2, 2) => bit(ac + dc / 2, ar + dr / 2),
        _ => 0,
    }
}

static BLOCKING: [[Bitboard; Point::COUNT]; Point::COUNT] = {
    let mut table = [[Bitboard::EMPTY; Point::COUNT]; Point::COUNT];
    let mut target = 0;
    while target < Point::COUNT {
        let mut attacker = 0;
        while attacker < Point::COUNT {
            table[target][attacker] = Bitboard::from_bits(blocking(target, attacker));
            attacker += 1;
        }
        target += 1;
    }
    table
};

/// The points whose occupancy decides whether a piece on `attacker` attacks `target`: those
/// between two points on one line, a horse's leg or an elephant's eye. Empty for any other
/// pair of points.
#[inline(always)]
pub fn blocking_points(target: Point, attacker: Point) -> Bitboard {
    BLOCKING[target.index()][attacker.index()]
}

/// The row and the column through `point`, without `point` itself.
#[inline(always)]
pub fn lines(point: Point) -> Bitboard {
    LINES[point.index()]
}

/// Every point from which a Horse, an Elephant, an Advisor or a Soldier could attack `point`
/// on some board.
#[inline(always)]
pub fn short_range(point: Point) -> Bitboard {
    SHORT_RANGE[point.index()]
}
