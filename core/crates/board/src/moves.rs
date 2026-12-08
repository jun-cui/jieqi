//! Moves and lists of moves.

use core::fmt;
use core::mem::MaybeUninit;
use core::ops::{Deref, DerefMut};

use crate::bitboard::Bitboard;
use crate::point::Point;

/// A move: the point it starts from and the point it ends on.
///
/// What a move reveals or captures follows from the position it is played in. The two
/// points are packed as `from | to << 7`.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct Move(u16);

impl Move {
    /// The move between two points.
    #[inline(always)]
    pub const fn new(from: Point, to: Point) -> Move {
        Move(from.number() as u16 | (to.number() as u16) << 7)
    }

    /// The point the move starts from.
    #[inline(always)]
    pub const fn from(self) -> Point {
        // SAFETY: both halves come from points (see `new` and `from_bits`).
        unsafe { Point::from_index_unchecked((self.0 & 0x7F) as u8) }
    }

    /// The point the move ends on.
    #[inline(always)]
    pub const fn to(self) -> Point {
        // SAFETY: as in `from`.
        unsafe { Point::from_index_unchecked((self.0 >> 7) as u8) }
    }

    /// The packed form, 14 bits.
    #[inline(always)]
    pub const fn bits(self) -> u16 {
        self.0
    }

    /// The move with this packed form, if it names two points.
    #[inline(always)]
    pub const fn from_bits(bits: u16) -> Option<Move> {
        let (from, to) = (bits & 0x7F, bits >> 7);
        if from < Point::COUNT as u16 && to < Point::COUNT as u16 { Some(Move(bits)) } else { None }
    }

    /// Reads two points such as `h2e2`.
    pub fn parse(text: &str) -> Option<Move> {
        if text.len() != 4 || !text.is_ascii() {
            return None;
        }
        Some(Move::new(Point::parse(&text[..2])?, Point::parse(&text[2..])?))
    }
}

impl fmt::Display for Move {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}{}", self.from(), self.to())
    }
}

impl fmt::Debug for Move {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

/// A list of moves kept on the stack. Creating one costs nothing, because its storage stays
/// uninitialized until moves are written to it.
#[derive(Clone)]
pub struct MoveList {
    len: usize,
    /// Room for [`MoveList::CAPACITY`] moves, and for a vector store to run past the last.
    moves: [MaybeUninit<Move>; MoveList::CAPACITY + SPILL],
}

/// How many moves past the last one a vector store may write.
const SPILL: usize = 32;

impl MoveList {
    /// More moves than any position has. A side has at most four pieces that move as a
    /// Chariot and four that move as a Cannon, dark ones included, which gives 8 × 17 moves
    /// for those, 4 × 8 for Horses, 4 × 4 for Elephants, 4 × 4 for Advisors, 5 × 3 + 5 for
    /// Soldiers and 4 for the General: 224.
    pub const CAPACITY: usize = 256;

    /// An empty list.
    #[inline(always)]
    pub const fn new() -> MoveList {
        MoveList { len: 0, moves: [MaybeUninit::uninit(); MoveList::CAPACITY + SPILL] }
    }

    /// Empties the list.
    #[inline(always)]
    pub fn clear(&mut self) {
        self.len = 0;
    }

    /// Adds a move at the end.
    #[inline(always)]
    pub fn push(&mut self, mv: Move) {
        debug_assert!(self.len < Self::CAPACITY);
        // The mask keeps the store in bounds without a branch; it never wraps.
        self.moves[self.len % Self::CAPACITY] = MaybeUninit::new(mv);
        self.len += 1;
    }

    /// Adds a move for every point of `targets`, starting from the point that `from` gives.
    #[inline(always)]
    pub(crate) fn extend(&mut self, targets: Bitboard, from: impl Fn(Point) -> Point) {
        // Keep the length in a register instead of sending it through memory on every push.
        let mut len = self.len;
        targets.for_each(|to| {
            self.moves[len % Self::CAPACITY] = MaybeUninit::new(Move::new(from(to), to));
            len += 1;
        });
        self.len = len;
    }

    /// Adds the moves from `from` to every point of `targets`, all at once where the CPU
    /// has AVX-512.
    ///
    /// The board is held in three vectors of 32 points, each lane a move from `from` to its
    /// point. One compress per vector packs the lanes of `targets` together, however many
    /// there are, which pays off from a handful of targets up.
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512vbmi2"))]
    #[inline(always)]
    pub(crate) fn extend_from(&mut self, from: Point, targets: Bitboard) {
        use core::arch::x86_64::{
            _mm512_maskz_compress_epi16, _mm512_or_si512, _mm512_set1_epi16, _mm512_storeu_si512,
        };
        // SAFETY: this code is only compiled for CPUs with AVX-512 VBMI2.
        let start = unsafe { _mm512_set1_epi16(from.number() as i16) };
        for (i, lanes) in vector::TO.iter().enumerate() {
            let mask = (targets.bits() >> (32 * i)) as u32;
            // SAFETY: as above. The store writes 32 moves from the end of the list, which
            // `SPILL` leaves room for; the mask keeps it in bounds whatever the length.
            unsafe {
                let moves = _mm512_maskz_compress_epi16(mask, _mm512_or_si512(lanes.0, start));
                let end = self.moves.as_mut_ptr().add(self.len % Self::CAPACITY);
                _mm512_storeu_si512(end.cast(), moves);
            }
            self.len += mask.count_ones() as usize;
        }
    }

    /// Adds the moves from `from` to every point of `targets`.
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512vbmi2")))]
    #[inline(always)]
    pub(crate) fn extend_from(&mut self, from: Point, targets: Bitboard) {
        self.extend(targets, |_| from);
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx512vbmi2"))]
mod vector {
    use core::arch::x86_64::__m512i;

    #[derive(Clone, Copy)]
    #[repr(transparent)]
    pub struct Vector(pub __m512i);

    /// The `to` half of a packed move for every point, 32 points to a vector.
    pub static TO: [Vector; 3] = {
        let mut lanes = [[0u16; 32]; 3];
        let mut point = 0;
        while point < 96 {
            lanes[point / 32][point % 32] = (point as u16) << 7;
            point += 1;
        }
        // SAFETY: 32 `u16`s and a 512-bit vector have the same size, and any bits are valid.
        unsafe { core::mem::transmute::<[[u16; 32]; 3], [Vector; 3]>(lanes) }
    };
}

impl Default for MoveList {
    fn default() -> MoveList {
        MoveList::new()
    }
}

impl Deref for MoveList {
    type Target = [Move];

    #[inline(always)]
    fn deref(&self) -> &[Move] {
        let len = self.len.min(Self::CAPACITY);
        // SAFETY: the first `len` entries have been written.
        unsafe { core::slice::from_raw_parts(self.moves.as_ptr().cast::<Move>(), len) }
    }
}

impl DerefMut for MoveList {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [Move] {
        let len = self.len.min(Self::CAPACITY);
        // SAFETY: as for `deref`.
        unsafe { core::slice::from_raw_parts_mut(self.moves.as_mut_ptr().cast::<Move>(), len) }
    }
}

impl<'a> IntoIterator for &'a MoveList {
    type Item = &'a Move;
    type IntoIter = core::slice::Iter<'a, Move>;

    #[inline(always)]
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl fmt::Debug for MoveList {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn moves_round_trip() {
        for from in Point::all() {
            for to in Point::all() {
                let mv = Move::new(from, to);
                assert_eq!((mv.from(), mv.to()), (from, to));
                assert_eq!(Move::from_bits(mv.bits()), Some(mv));
                assert_eq!(Move::parse(&mv.to_string()), Some(mv));
            }
        }
        assert_eq!(Move::from_bits(90), None);
        assert_eq!(Move::from_bits(90 << 7), None);
        for bad in ["", "h2", "h2e", "h2e2=", "H2E2", "h2-e2", "h2éx"] {
            assert_eq!(Move::parse(bad), None, "{bad}");
        }
    }

    #[test]
    fn both_ways_of_extending_a_list_agree() {
        let from = Point::parse("e4").unwrap();
        let targets: Bitboard = Point::all().filter(|p| p.index() % 7 < 3).collect();
        let (mut one, mut all) = (MoveList::new(), MoveList::new());
        for list in [&mut one, &mut all] {
            list.push(Move::new(from, from));
        }
        one.extend(targets, |_| from);
        all.extend_from(from, targets);
        assert_eq!(one[..], all[..]);
        assert_eq!(one.len() as u32, 1 + targets.count());
        let expected: Vec<Move> = targets.into_iter().map(|to| Move::new(from, to)).collect();
        assert_eq!(one[1..], expected);
    }
}
