//! Points, starting points and their roles.

use core::fmt;

use crate::piece::{PieceType, Side};

/// One of the 90 points of the board, numbered `row * 9 + column`.
///
/// Columns `a` to `i` run from Red's left to Red's right and rows `0` to `9` from Red's
/// baseline to Black's, so `a0` is point 0 and `i9` is point 89.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(transparent)]
pub struct Point(u8);

impl Point {
    /// The number of points.
    pub const COUNT: usize = 90;
    /// The number of columns.
    pub const COLUMNS: usize = 9;
    /// The number of rows.
    pub const ROWS: usize = 10;

    /// The point where `column` and `row` cross, both counted from 0.
    #[inline]
    pub const fn new(column: usize, row: usize) -> Option<Point> {
        if column < Self::COLUMNS && row < Self::ROWS {
            Some(Point((row * Self::COLUMNS + column) as u8))
        } else {
            None
        }
    }

    /// The point with this number.
    #[inline]
    pub const fn from_index(index: usize) -> Option<Point> {
        if index < Self::COUNT { Some(Point(index as u8)) } else { None }
    }

    /// # Safety
    /// `index` must be less than [`Point::COUNT`].
    #[inline(always)]
    pub(crate) const unsafe fn from_index_unchecked(index: u8) -> Point {
        debug_assert!((index as usize) < Self::COUNT);
        Point(index)
    }

    /// The point `step` numbers further on: 9 for the next row, 1 for the next column.
    ///
    /// # Safety
    /// The result must be on the board.
    #[inline(always)]
    pub(crate) const unsafe fn offset_unchecked(self, step: i8) -> Point {
        // SAFETY: guaranteed by the caller.
        unsafe { Point::from_index_unchecked(self.0.wrapping_add_signed(step)) }
    }

    /// The number of the point.
    #[inline(always)]
    pub const fn index(self) -> usize {
        // SAFETY: every constructor guarantees a number below 90. Saying so lets the
        // optimizer drop the bounds check of every table lookup.
        unsafe { core::hint::assert_unchecked((self.0 as usize) < Self::COUNT) };
        self.0 as usize
    }

    /// The number of the point, without what `index` tells the optimizer.
    #[inline(always)]
    pub(crate) const fn number(self) -> u8 {
        self.0
    }

    /// The column, 0 for `a` to 8 for `i`.
    #[inline(always)]
    pub const fn column(self) -> usize {
        self.index() % Self::COLUMNS
    }

    /// The row, 0 for Red's baseline to 9 for Black's.
    #[inline(always)]
    pub const fn row(self) -> usize {
        self.index() / Self::COLUMNS
    }

    /// Every point, in order of number.
    pub fn all() -> impl DoubleEndedIterator<Item = Point> + ExactSizeIterator {
        (0..Self::COUNT as u8).map(Point)
    }

    /// Every point in board order, the order in which position strings list the points:
    /// row 9 to row 0, and column `a` to column `i` within a row.
    pub fn board_order() -> impl DoubleEndedIterator<Item = Point> + ExactSizeIterator {
        (0..Self::COUNT as u8).map(|i| Point((9 - i / 9) * 9 + i % 9))
    }

    /// Reads a point such as `e0`.
    pub fn parse(text: &str) -> Option<Point> {
        let &[column, row] = text.as_bytes() else { return None };
        Point::new(column.wrapping_sub(b'a') as usize, row.wrapping_sub(b'0') as usize)
    }

    /// The side whose starting point (原位) this is, and its role (rule 2.1).
    #[inline(always)]
    pub const fn role(self) -> Option<(Side, PieceType)> {
        ROLES[self.index()]
    }

    /// The role of this point for a dark piece of `side`, if it is one of the 15 starting
    /// points where that side's dark pieces stand.
    pub const fn dark_role(self, side: Side) -> Option<PieceType> {
        match self.role() {
            Some((_, PieceType::General)) | None => None,
            Some((owner, role)) if owner as u8 == side as u8 => Some(role),
            Some(_) => None,
        }
    }
}

impl fmt::Display for Point {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}{}", (b'a' + self.column() as u8) as char, self.row())
    }
}

/// The side and the role of every starting point.
static ROLES: [Option<(Side, PieceType)>; Point::COUNT] = {
    use PieceType::*;
    const BASELINE: [PieceType; 9] =
        [Chariot, Horse, Elephant, Advisor, General, Advisor, Elephant, Horse, Chariot];
    let mut roles = [None; Point::COUNT];
    let mut column = 0;
    while column < 9 {
        roles[column] = Some((Side::Red, BASELINE[column]));
        roles[9 * 9 + column] = Some((Side::Black, BASELINE[column]));
        if column == 1 || column == 7 {
            roles[2 * 9 + column] = Some((Side::Red, Cannon));
            roles[7 * 9 + column] = Some((Side::Black, Cannon));
        }
        if column % 2 == 0 {
            roles[3 * 9 + column] = Some((Side::Red, Soldier));
            roles[6 * 9 + column] = Some((Side::Black, Soldier));
        }
        column += 1;
    }
    roles
};

#[cfg(test)]
mod tests {
    use super::*;

    fn at(name: &str) -> Point {
        Point::parse(name).unwrap()
    }

    #[test]
    fn names_round_trip() {
        for point in Point::all() {
            assert_eq!(Point::parse(&point.to_string()), Some(point));
            assert_eq!(Point::new(point.column(), point.row()), Some(point));
        }
        assert_eq!((at("a0").index(), at("i9").index()), (0, 89));
        for bad in ["", "e", "j0", "E0", "e:", "e10", "0e", "ée"] {
            assert_eq!(Point::parse(bad), None, "{bad}");
        }
    }

    #[test]
    fn board_order_lists_black_first() {
        let order: Vec<Point> = Point::board_order().collect();
        assert_eq!(order.len(), Point::COUNT);
        assert_eq!(
            (order[0], order[8], order[9], order[89]),
            (at("a9"), at("i9"), at("a8"), at("i0"))
        );
        assert_eq!(Point::board_order().next_back(), Some(at("i0")));
        // The 15 dark starting points of each side, as spec 6 lists them.
        let names = |side: Side| {
            let points = Point::board_order().filter(|point| point.dark_role(side).is_some());
            points.map(|point| point.to_string()).collect::<Vec<_>>().join(" ")
        };
        assert_eq!(names(Side::Black), "a9 b9 c9 d9 f9 g9 h9 i9 b7 h7 a6 c6 e6 g6 i6");
        assert_eq!(names(Side::Red), "a3 c3 e3 g3 i3 b2 h2 a0 b0 c0 d0 f0 g0 h0 i0");
    }

    #[test]
    fn roles_form_a_full_xiangqi_set() {
        for side in Side::ALL {
            for piece_type in PieceType::ALL {
                let count = Point::all().filter(|p| p.role() == Some((side, piece_type))).count();
                assert_eq!(count, piece_type.owned() as usize, "{side} {piece_type}");
            }
        }
        assert_eq!(at("h2").role(), Some((Side::Red, PieceType::Cannon)));
        assert_eq!(at("e9").role(), Some((Side::Black, PieceType::General)));
        assert_eq!(at("e5").role(), None);
        assert_eq!(at("h2").dark_role(Side::Red), Some(PieceType::Cannon));
        assert_eq!(at("h2").dark_role(Side::Black), None);
        assert_eq!(at("e0").dark_role(Side::Red), None);
    }
}
