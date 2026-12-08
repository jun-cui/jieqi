//! Sets of points.

use core::fmt;
use core::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not};

use crate::point::Point;

/// A set of points, one bit per point.
///
/// Only the low 90 bits are ever set. Every constructor and operator preserves this, and the
/// iterators rely on it.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(transparent)]
pub struct Bitboard(u128);

impl Bitboard {
    /// The empty set.
    pub const EMPTY: Bitboard = Bitboard(0);
    /// Every point.
    pub const FULL: Bitboard = Bitboard((1 << Point::COUNT) - 1);

    /// The set with these bits. Bits that do not stand for a point are dropped.
    #[inline(always)]
    pub const fn from_bits(bits: u128) -> Bitboard {
        Bitboard(bits & Self::FULL.0)
    }

    /// # Safety
    /// Only the low 26 bits of `high` (points 64 to 89) may be set.
    #[inline(always)]
    pub(crate) const unsafe fn from_halves_unchecked(low: u64, high: u64) -> Bitboard {
        debug_assert!(high >> 26 == 0);
        Bitboard(low as u128 | (high as u128) << 64)
    }

    /// The bits of the set.
    #[inline(always)]
    pub const fn bits(self) -> u128 {
        self.0
    }

    /// Points 0 to 63: rows 0 to 6, and the first point of row 7.
    #[inline(always)]
    pub const fn low(self) -> u64 {
        self.0 as u64
    }

    /// Points 64 to 89, in the low 26 bits.
    #[inline(always)]
    pub const fn high(self) -> u64 {
        (self.0 >> 64) as u64
    }

    // The accessors below work on the two halves. A variable shift of a `u128` compiles to a
    // double-register shift and some fix-ups, a 64-bit shift of the right half to a single
    // instruction.

    /// The set of one point.
    #[inline(always)]
    pub const fn of(point: Point) -> Bitboard {
        let bit = 1u64 << (point.index() & 63);
        let (low, high) = if point.index() < 64 { (bit, 0) } else { (0, bit) };
        Bitboard(low as u128 | (high as u128) << 64)
    }

    /// Whether the set is empty.
    #[inline(always)]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Whether the set holds any point.
    #[inline(always)]
    pub const fn any(self) -> bool {
        self.0 != 0
    }

    /// Whether the set holds exactly one point.
    #[inline(always)]
    pub const fn is_single(self) -> bool {
        self.0.is_power_of_two()
    }

    /// Whether the set holds `point`.
    #[inline(always)]
    pub const fn contains(self, point: Point) -> bool {
        let half = if point.index() < 64 { self.low() } else { self.high() };
        half >> (point.index() & 63) & 1 != 0
    }

    /// The number of points in the set.
    #[inline(always)]
    pub const fn count(self) -> u32 {
        self.0.count_ones()
    }

    /// The set with `point` added.
    #[inline(always)]
    #[must_use]
    pub const fn with(self, point: Point) -> Bitboard {
        Bitboard(self.0 | Bitboard::of(point).0)
    }

    /// The set with `point` removed.
    #[inline(always)]
    #[must_use]
    pub const fn without(self, point: Point) -> Bitboard {
        Bitboard(self.0 & !Bitboard::of(point).0)
    }

    /// The points of this set that are not in `other`.
    #[inline(always)]
    #[must_use]
    pub const fn minus(self, other: Bitboard) -> Bitboard {
        Bitboard(self.0 & !other.0)
    }

    /// Every point moved `n` numbers up, which is toward row 9 for multiples of 9. Points
    /// that leave the top of the board are dropped. A move between columns wraps around the
    /// edges, which is the caller's concern.
    #[inline(always)]
    #[must_use]
    pub const fn shifted_up(self, n: u32) -> Bitboard {
        Bitboard((self.0 << n) & Self::FULL.0)
    }

    /// Every point moved `n` numbers down.
    #[inline(always)]
    #[must_use]
    pub const fn shifted_down(self, n: u32) -> Bitboard {
        Bitboard(self.0 >> n)
    }

    /// The first point of the set.
    #[inline(always)]
    pub const fn first(self) -> Option<Point> {
        if self.0 == 0 {
            return None;
        }
        // SAFETY: the lowest bit of a non-empty set stands for a point.
        Some(unsafe { Point::from_index_unchecked(self.0.trailing_zeros() as u8) })
    }

    /// Calls `f` with every point of the set in order.
    ///
    /// This is a `for` loop with less work per point: each half is drained by a tight loop of
    /// its own.
    #[inline(always)]
    pub fn for_each(self, mut f: impl FnMut(Point)) {
        let (mut low, mut high) = (self.low(), self.high());
        while low != 0 {
            // SAFETY: a bit of the low half stands for a point below 64.
            f(unsafe { Point::from_index_unchecked(low.trailing_zeros() as u8) });
            low &= low - 1;
        }
        while high != 0 {
            // SAFETY: only the low 26 bits of the high half are ever set.
            f(unsafe { Point::from_index_unchecked(64 + high.trailing_zeros() as u8) });
            high &= high - 1;
        }
    }
}

macro_rules! set_operators {
    ($($trait:ident $method:ident $assign:ident $assign_method:ident $op:tt;)*) => {$(
        impl $trait for Bitboard {
            type Output = Bitboard;
            #[inline(always)]
            fn $method(self, other: Bitboard) -> Bitboard {
                Bitboard(self.0 $op other.0)
            }
        }
        impl $assign for Bitboard {
            #[inline(always)]
            fn $assign_method(&mut self, other: Bitboard) {
                *self = *self $op other;
            }
        }
    )*};
}

set_operators! {
    BitAnd bitand BitAndAssign bitand_assign &;
    BitOr bitor BitOrAssign bitor_assign |;
    BitXor bitxor BitXorAssign bitxor_assign ^;
}

impl Not for Bitboard {
    type Output = Bitboard;

    /// The points that are not in the set.
    #[inline(always)]
    fn not(self) -> Bitboard {
        Bitboard(!self.0 & Self::FULL.0)
    }
}

impl IntoIterator for Bitboard {
    type Item = Point;
    type IntoIter = Points;

    #[inline(always)]
    fn into_iter(self) -> Points {
        Points { low: self.low(), high: self.high() }
    }
}

impl FromIterator<Point> for Bitboard {
    fn from_iter<I: IntoIterator<Item = Point>>(points: I) -> Bitboard {
        points.into_iter().fold(Bitboard::EMPTY, Bitboard::with)
    }
}

/// The points of a [`Bitboard`], in order.
///
/// The two halves are drained in turn: taking the lowest bit of a `u64` is two instructions,
/// of a `u128` closer to ten.
#[derive(Clone, Debug)]
pub struct Points {
    low: u64,
    high: u64,
}

impl Iterator for Points {
    type Item = Point;

    #[inline(always)]
    fn next(&mut self) -> Option<Point> {
        let index = if self.low != 0 {
            let index = self.low.trailing_zeros();
            self.low &= self.low - 1;
            index
        } else if self.high != 0 {
            let index = 64 + self.high.trailing_zeros();
            self.high &= self.high - 1;
            index
        } else {
            return None;
        };
        // SAFETY: the bits come from a `Bitboard`, so they stand for points.
        Some(unsafe { Point::from_index_unchecked(index as u8) })
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = (self.low.count_ones() + self.high.count_ones()) as usize;
        (n, Some(n))
    }
}

impl ExactSizeIterator for Points {}

impl fmt::Debug for Bitboard {
    /// Draws the board with row 9 on top.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for row in (0..Point::ROWS).rev() {
            for column in 0..Point::COLUMNS {
                let point = Point::new(column, row).expect("on the board");
                f.write_str(if self.contains(point) { "x " } else { ". " })?;
            }
            writeln!(f)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sets_behave_like_sets() {
        let points: Vec<Point> = Point::all().filter(|p| p.index() % 5 == 2).collect();
        let set: Bitboard = points.iter().copied().collect();
        assert_eq!(set.into_iter().collect::<Vec<_>>(), points);
        assert_eq!(set.into_iter().len(), points.len());
        assert_eq!(set.count() as usize, points.len());
        assert_eq!(set.first(), points.first().copied());
        let mut visited = Vec::new();
        set.for_each(|point| visited.push(point));
        assert_eq!(visited, points);
        for point in Point::all() {
            assert_eq!(set.contains(point), points.contains(&point));
            assert_eq!(set.with(point).minus(Bitboard::of(point)), set.without(point));
            assert!(Bitboard::of(point).is_single());
        }
        assert_eq!((!set).count() as usize, Point::COUNT - points.len());
        assert_eq!(set | !set, Bitboard::FULL);
        assert!((set & !set).is_empty() && (set ^ set).is_empty() && set.any());
        assert_eq!(Bitboard::from_bits(u128::MAX), Bitboard::FULL);
    }

    #[test]
    fn shifts_move_by_row_and_drop_what_leaves_the_board() {
        let at = |name: &str| Point::parse(name).unwrap();
        let set: Bitboard = [at("a0"), at("e6"), at("i9")].into_iter().collect();
        let up: Bitboard = [at("a1"), at("e7")].into_iter().collect();
        let down: Bitboard = [at("e5"), at("i8")].into_iter().collect();
        assert_eq!(set.shifted_up(9), up);
        assert_eq!(set.shifted_down(9), down);
    }
}
