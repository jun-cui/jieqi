//! Attack tables.
//!
//! The points a piece attacks are those it could capture an opposing piece on; own pieces are
//! not excluded. Every table is built at compile time, so nothing has to be set up at run
//! time.

mod blocked;
mod geometry;
mod lines;
mod steps;
#[cfg(test)]
mod tests;

pub use blocked::{elephant_attacks, horse_attackers, horse_attacks};
pub use geometry::{blocking_points, lines, short_range};
pub use lines::{cannon_attacks, chariot_attacks};
pub use steps::{
    advisor_attacks, far_side, general_attacks, palace, soldier_attackers, soldier_attacks,
};

use crate::bitboard::Bitboard;

/// Offsets `(columns, rows)` to the neighbors of a point.
const ORTHOGONAL: [(i32, i32); 4] = [(0, -1), (-1, 0), (1, 0), (0, 1)];
const DIAGONAL: [(i32, i32); 4] = [(-1, -1), (1, -1), (-1, 1), (1, 1)];

const fn on_board(column: i32, row: i32) -> bool {
    0 <= column && column < 9 && 0 <= row && row < 10
}

/// The bit of a point, or nothing when it is off the board.
const fn bit(column: i32, row: i32) -> u128 {
    if on_board(column, row) { 1 << (row * 9 + column) } else { 0 }
}

const COLUMN_A_BITS: u128 = {
    let mut bits = 0;
    let mut row = 0;
    while row < 10 {
        bits |= bit(0, row);
        row += 1;
    }
    bits
};

/// Column `a`, the edge on Red's left.
pub const COLUMN_A: Bitboard = Bitboard::from_bits(COLUMN_A_BITS);
/// Column `i`, the edge on Red's right.
pub const COLUMN_I: Bitboard = Bitboard::from_bits(COLUMN_A_BITS << 8);

/// Builds a table with one entry per point from an expression in its column and row.
macro_rules! point_table {
    (|$column:ident, $row:ident| $points:expr) => {{
        let mut table = [$crate::bitboard::Bitboard::EMPTY; $crate::point::Point::COUNT];
        let mut point = 0;
        while point < table.len() {
            let ($column, $row) = ((point % 9) as i32, (point / 9) as i32);
            table[point] = $crate::bitboard::Bitboard::from_bits($points);
            point += 1;
        }
        table
    }};
}
use point_table;
