//! Chariot and Cannon: attacks along the row and the column of a point.
//!
//! Each line is looked up on its own. The occupancy of a row is one shift away; that of a
//! column is gathered with one multiplication. The tables this needs take 15 KiB, where a
//! scheme for the whole 9 × 10 board at once would take some 35 MiB, so they stay in the L1
//! cache.

use crate::bitboard::Bitboard;
use crate::point::Point;

const CHARIOT: usize = 0;
const CANNON: usize = 1;

/// What a piece at `position` on a line of `length` points attacks when the points of
/// `occupied` hold pieces. The Chariot's part runs up to and including the first piece on
/// either side. The Cannon's part runs from behind that piece, the screen, up to and including
/// the next one.
const fn line_attacks(position: i32, length: i32, occupied: u32) -> [u32; 2] {
    let mut attacks = [0, 0];
    let mut direction = -1;
    while direction <= 1 {
        let mut i = position + direction;
        let mut passed = 0;
        while 0 <= i && i < length && passed < 2 {
            attacks[passed] |= 1 << i;
            passed += (occupied >> i & 1) as usize;
            i += direction;
        }
        direction += 2;
    }
    attacks
}

/// `[column][occupancy of columns 1 to 7]`: attacks along the row, 9 bits.
static ROW_ATTACKS: [[[u16; 2]; 128]; 9] = {
    let mut table = [[[0; 2]; 128]; 9];
    let mut column = 0;
    while column < 9 {
        let mut key = 0;
        while key < 128 {
            let attacks = line_attacks(column as i32, 9, (key as u32) << 1);
            table[column][key] = [attacks[CHARIOT] as u16, attacks[CANNON] as u16];
            key += 1;
        }
        column += 1;
    }
    table
};

/// `[row][occupancy of rows 1 to 8]`: attacks along the column, 10 bits, row 0 lowest.
static COLUMN_ATTACKS: [[[u16; 2]; 256]; 10] = {
    let mut table = [[[0; 2]; 256]; 10];
    let mut row = 0;
    while row < 10 {
        let mut key = 0;
        while key < 256 {
            let attacks = line_attacks(row as i32, 10, (key as u32) << 1);
            table[row][key] = [attacks[CHARIOT] as u16, attacks[CANNON] as u16];
            key += 1;
        }
        row += 1;
    }
    table
};

/// `[row]`: multipliers `[low, high]` that put a 9-bit row pattern in its place. The low half
/// of the set is `pattern * low`, the high half `(pattern * high) >> 1`. Row 7 straddles the
/// two (bit 63, then bits 64 to 71), which the pair takes care of.
static ROW_PLACE: [[u64; 2]; 10] = {
    let mut place = [[0; 2]; 10];
    let mut row = 0;
    while row < 10 {
        let low = if row <= 7 { 1 << (9 * row) } else { 0 };
        let high = if row >= 7 { 1 << (9 * (row - 7)) } else { 0 };
        place[row] = [low, high];
        row += 1;
    }
    place
};

/// Spreads a 10-bit column pattern, row 0 lowest, onto column `a` as `[low, high]`, each to be
/// shifted left by the column.
///
/// Multiplying by `0x0101…01` copies the pattern into every byte. The mask then keeps bit `r`
/// of byte `r`, which is bit `9r`: row `r` of column `a`. No partial products overlap, so
/// nothing carries.
///
/// `low` covers rows 0 to 7. Row 7 is on bit 63 and rightly falls off for any column but `a`.
/// `high` holds rows 7 to 9 one bit above their place in the high half, so that after the
/// shift by the column a final `>> 1` drops the bit of row 7 exactly when it belongs to the
/// low half.
#[inline(always)]
const fn spread_column(pattern: u64) -> [u64; 2] {
    [
        ((pattern & 0xFF).wrapping_mul(0x0101_0101_0101_0101)) & 0x8040_2010_0804_0201,
        ((pattern >> 7).wrapping_mul(0x01_0101)) & 0x04_0201,
    ]
}

/// After a column has been shifted down to bit 0, its inner eight points are 9 bits apart.
const COLUMN_SPACING: u64 = 0x8040_2010_0804_0201;
/// This multiplier packs them into the top byte without carries.
const COLUMN_GATHER: u64 = 0x0101_0101_0101_0101;

#[inline(always)]
fn attacks<const PIECE: usize>(point: Point, occupied: Bitboard) -> Bitboard {
    let (column, row) = (point.column(), point.row());
    let (low, high) = (occupied.low(), occupied.high());
    // The seven inner points of a row never straddle the two halves: they start at bit 9r + 1
    // of the low half for rows 0 to 6, and at bit 9r + 1 − 64 of the high half above.
    let start = row * 9 + 1;
    let half = if start < 64 { low } else { high };
    let row_key = (half >> (start & 63)) as usize & 0x7F;
    // The inner points of the column, brought down to bits 0, 9, …, 63 and gathered.
    let start = column + 9;
    let inner = low >> start | high << (64 - start);
    let column_key = ((inner & COLUMN_SPACING).wrapping_mul(COLUMN_GATHER) >> 56) as usize;

    let along_row = ROW_ATTACKS[column][row_key][PIECE] as u64;
    let along_column = COLUMN_ATTACKS[row][column_key][PIECE] as u64;
    let [row_low, row_high] = ROW_PLACE[row];
    let [column_low, column_high] = spread_column(along_column);
    let low = along_row.wrapping_mul(row_low) | column_low << column;
    let high = (along_row.wrapping_mul(row_high) | column_high << column) >> 1;
    // SAFETY: before the final shift the high part reaches bit 26 at most: row 9 is 9 bits
    // from bit 18 on, or bit 18 shifted by a column of at most 8.
    unsafe { Bitboard::from_halves_unchecked(low, high) }
}

/// The points a Chariot on `point` attacks: along each line up to and including the first
/// piece.
#[inline(always)]
pub fn chariot_attacks(point: Point, occupied: Bitboard) -> Bitboard {
    attacks::<CHARIOT>(point, occupied)
}

/// The points a Cannon on `point` can capture on: along each line from behind the screen up to
/// and including the next piece. When it does not capture, it moves like a Chariot.
#[inline(always)]
pub fn cannon_attacks(point: Point, occupied: Bitboard) -> Bitboard {
    attacks::<CANNON>(point, occupied)
}
