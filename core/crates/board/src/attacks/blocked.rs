//! Horse and Elephant: moves that a piece on the horse's leg or the elephant's eye blocks.
//!
//! Four points decide what either can do: the orthogonal neighbors for a Horse, the diagonal
//! ones for an Elephant. One multiplication hashes their occupancy into a 4-bit key.

use super::{DIAGONAL, ORTHOGONAL, bit, on_board};
use crate::bitboard::Bitboard;
use crate::point::Point;

/// Where the neighbors are in `(occupied << 9) >> point` and `(occupied << 10) >> point`, in
/// the order of `ORTHOGONAL` and `DIAGONAL`.
const ORTHOGONAL_BITS: [u32; 4] = [0, 8, 10, 18];
const DIAGONAL_BITS: [u32; 4] = [0, 2, 18, 20];

const ORTHOGONAL_MASK: u64 = 1 | 1 << 8 | 1 << 10 | 1 << 18;
const DIAGONAL_MASK: u64 = 1 | 1 << 2 | 1 << 18 | 1 << 20;

/// Multipliers that move each of the four masked bits to a bit of its own in the top nibble.
/// Every stray partial product lands below bit 56, so nothing carries in.
const ORTHOGONAL_MAGIC: u64 = 1 << 61 | 1 << 52 | 1 << 45;
const DIAGONAL_MAGIC: u64 = 1 << 60 | 1 << 43;

#[derive(Clone, Copy)]
enum Table {
    /// The points a Horse attacks, blocked by orthogonal neighbors.
    Horse,
    /// The points from which a Horse attacks a point, blocked by diagonal neighbors.
    HorseAttackers,
    /// The points an Elephant attacks, blocked by diagonal neighbors.
    Elephant,
}

const fn build(table: Table) -> [[Bitboard; 16]; Point::COUNT] {
    let (neighbors, bits, magic) = match table {
        Table::Horse => (ORTHOGONAL, ORTHOGONAL_BITS, ORTHOGONAL_MAGIC),
        Table::HorseAttackers | Table::Elephant => (DIAGONAL, DIAGONAL_BITS, DIAGONAL_MAGIC),
    };
    let mut entries = [[Bitboard::EMPTY; 16]; Point::COUNT];
    let mut point = 0;
    while point < Point::COUNT {
        let (c, r) = ((point % 9) as i32, (point / 9) as i32);
        let mut blocked = 0;
        while blocked < 16 {
            let mut pattern = 0u64;
            let mut attacks = 0;
            let mut i = 0;
            while i < 4 {
                let (dc, dr) = neighbors[i];
                if blocked >> i & 1 != 0 {
                    pattern |= 1 << bits[i];
                } else if on_board(c + dc, r + dr) {
                    attacks |= match table {
                        Table::Horse if dc == 0 => bit(c - 1, r + 2 * dr) | bit(c + 1, r + 2 * dr),
                        Table::Horse => bit(c + 2 * dc, r - 1) | bit(c + 2 * dc, r + 1),
                        Table::HorseAttackers => bit(c + dc, r + 2 * dr) | bit(c + 2 * dc, r + dr),
                        Table::Elephant => bit(c + 2 * dc, r + 2 * dr),
                    };
                }
                i += 1;
            }
            // Indexed through the very hash the lookups use, so the two cannot disagree.
            let key = (pattern.wrapping_mul(magic) >> 60) as usize;
            entries[point][key] = Bitboard::from_bits(attacks);
            blocked += 1;
        }
        point += 1;
    }
    entries
}

static HORSE: [[Bitboard; 16]; Point::COUNT] = build(Table::Horse);
static HORSE_ATTACKERS: [[Bitboard; 16]; Point::COUNT] = build(Table::HorseAttackers);
static ELEPHANT: [[Bitboard; 16]; Point::COUNT] = build(Table::Elephant);

#[inline(always)]
fn orthogonal_key(point: Point, occupied: Bitboard) -> usize {
    let neighbors = (occupied.bits() << 9 >> point.index()) as u64 & ORTHOGONAL_MASK;
    (neighbors.wrapping_mul(ORTHOGONAL_MAGIC) >> 60) as usize
}

#[inline(always)]
fn diagonal_key(point: Point, occupied: Bitboard) -> usize {
    let neighbors = (occupied.bits() << 10 >> point.index()) as u64 & DIAGONAL_MASK;
    (neighbors.wrapping_mul(DIAGONAL_MAGIC) >> 60) as usize
}

/// The points a Horse on `point` attacks.
#[inline(always)]
pub fn horse_attacks(point: Point, occupied: Bitboard) -> Bitboard {
    HORSE[point.index()][orthogonal_key(point, occupied)]
}

/// The points from which a Horse attacks `point`. The leg is next to the Horse, so this is
/// not [`horse_attacks`] the other way round.
#[inline(always)]
pub fn horse_attackers(point: Point, occupied: Bitboard) -> Bitboard {
    HORSE_ATTACKERS[point.index()][diagonal_key(point, occupied)]
}

/// The points an Elephant on `point` attacks, the river aside: a revealed Elephant may cross
/// it, and a dark piece in the Elephant role cannot reach it in one move.
#[inline(always)]
pub fn elephant_attacks(point: Point, occupied: Bitboard) -> Bitboard {
    ELEPHANT[point.index()][diagonal_key(point, occupied)]
}
