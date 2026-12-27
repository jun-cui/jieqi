//! Layouts (spec 6, section 1).

use core::fmt;

use jieqi_board::{Board, Move, Piece, PieceType, Point, Side};

use crate::move_code::{Disclosure, MoveCode};
use crate::pool::Pool;
use crate::position::Position;

/// A layout (布子): the identity of every dark piece, which is the arbiter's secret.
///
/// A dark piece never leaves its starting point without being revealed, so a layout stays
/// valid for as long as the game lasts.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct Layout([Option<PieceType>; Point::COUNT]);

impl Layout {
    /// The layout that gives these identities to the dark pieces of `board`, in board order.
    pub fn new(
        board: &Board,
        identities: impl IntoIterator<Item = PieceType>,
    ) -> Result<Layout, LayoutError> {
        let identities: Vec<PieceType> = identities.into_iter().collect();
        check_length(identities.len(), board)?;
        let mut layout = [None; Point::COUNT];
        for (point, identity) in dark_points(board).zip(identities) {
            if identity == PieceType::General {
                return Err(LayoutError::Letter(identity.letter()));
            }
            layout[point.index()] = Some(identity);
        }
        Ok(Layout(layout))
    }

    /// The layout of the starting position in which every piece stands on its usual Xiangqi
    /// point.
    pub fn unshuffled() -> Layout {
        let board = Board::start();
        let roles = dark_points(&board).map(|point| board.moves_as(point).expect("a dark piece"));
        Layout::new(&board, roles).expect("one identity for every dark piece")
    }

    /// Reads a layout for the dark pieces of `board`: one letter for each, in board order,
    /// uppercase for Red and lowercase for Black.
    pub fn parse(letters: &str, board: &Board) -> Result<Layout, LayoutError> {
        check_length(letters.chars().count(), board)?;
        let mut identities = Vec::with_capacity(letters.len());
        for (point, letter) in dark_points(board).zip(letters.chars()) {
            let Some(Piece::Revealed(side, identity)) = Piece::from_letter(letter) else {
                return Err(LayoutError::Letter(letter));
            };
            if !board.side(side).contains(point) {
                return Err(LayoutError::Case(point));
            }
            identities.push(identity);
        }
        Layout::new(board, identities)
    }

    /// The letters of the dark pieces that are on `board`.
    pub fn letters(&self, board: &Board) -> String {
        let letter = |point| {
            let side = if board.side(Side::Red).contains(point) { Side::Red } else { Side::Black };
            Some(Piece::Revealed(side, self.identity(point)?).letter())
        };
        dark_points(board).filter_map(letter).collect()
    }

    /// The identity of the dark piece that started on `point`.
    #[inline]
    pub const fn identity(&self, point: Point) -> Option<PieceType> {
        self.0[point.index()]
    }

    /// What a move on `board` turns out to be: with everything it reveals and discloses.
    #[inline]
    pub fn outcome(&self, board: &Board, mv: Move) -> MoveCode {
        let dark = |point| if board.is_dark(point) { self.identity(point) } else { None };
        MoveCode { mv, reveal: dark(mv.from()), disclosure: dark(mv.to()).map(Disclosure::Told) }
    }

    /// Whether the layout fits `position`: it covers every dark piece, and the identities of
    /// each side's are exactly that side's pool.
    pub fn validate(&self, position: &Position) -> Result<(), LayoutError> {
        let board = position.board();
        for side in Side::ALL {
            let dark = board.dark() & board.side(side);
            let identities = dark.into_iter().filter_map(|point| self.identity(point));
            let pool: Pool = identities.collect();
            if pool.size() != dark.count() || pool != position.pool(side) {
                return Err(LayoutError::Pool(side));
            }
        }
        Ok(())
    }
}

fn check_length(given: usize, board: &Board) -> Result<(), LayoutError> {
    let dark = board.dark().count() as usize;
    if given == dark { Ok(()) } else { Err(LayoutError::Length { given, dark }) }
}

/// The points of the dark pieces of `board`, in board order.
fn dark_points(board: &Board) -> impl Iterator<Item = Point> {
    Point::board_order().filter(|&point| board.is_dark(point))
}

impl fmt::Debug for Layout {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Layout(")?;
        for point in Point::board_order() {
            if let Some(identity) = self.identity(point) {
                write!(f, "{}", identity.letter())?;
            }
        }
        f.write_str(")")
    }
}

/// Why letters are not a layout, or a layout does not fit a position (spec 3, section 5).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayoutError {
    /// There is not one letter for every dark piece.
    Length {
        /// The number of letters.
        given: usize,
        /// The number of dark pieces.
        dark: usize,
    },
    /// A letter is not an identity.
    Letter(char),
    /// The letter for the dark piece on this point has the case of the other side.
    Case(Point),
    /// The identities of this side's dark pieces are not its pool.
    Pool(Side),
}

impl fmt::Display for LayoutError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            LayoutError::Length { given, dark } => {
                write!(f, "the layout has {given} letters for {dark} dark pieces")
            }
            LayoutError::Letter(letter) => {
                write!(f, "layout letter {letter:?} is not an identity a dark piece can have")
            }
            LayoutError::Case(point) => {
                write!(f, "the layout letter for the dark piece on {point} has the wrong case")
            }
            LayoutError::Pool(side) => write!(f, "the layout does not match the {side} pool"),
        }
    }
}

impl core::error::Error for LayoutError {}

#[cfg(test)]
mod tests {
    use super::*;

    const UNSHUFFLED: &str = "rheaaehrccsssssSSSSSCCRHEAAEHR";

    #[test]
    fn layouts_round_trip() {
        let board = Board::start();
        for letters in [UNSHUFFLED, "scsascassheerhrSESHASSSRCAECRH"] {
            let layout = Layout::parse(letters, &board).unwrap();
            assert_eq!(layout.letters(&board), letters);
            assert_eq!(layout.validate(&Position::start()), Ok(()));
        }
        assert_eq!(Layout::unshuffled(), Layout::parse(UNSHUFFLED, &board).unwrap());
        let layout = Layout::parse("scsascassheerhrSESHASSSRCAECRH", &board).unwrap();
        let identity = |name| layout.identity(Point::parse(name).unwrap());
        assert_eq!(identity("b9"), Some(PieceType::Cannon));
        assert_eq!(identity("b0"), Some(PieceType::Chariot));
        assert_eq!(identity("e0"), None);
    }

    #[test]
    fn moves_turn_out_as_the_layout_has_them() {
        let mut board = Board::start();
        let layout = Layout::unshuffled();
        for (text, outcome) in [("h2e2", "h2e2=C"), ("b9c7", "b9c7=H"), ("e2e6", "e2e6:S")] {
            let code = layout.outcome(&board, Move::parse(text).unwrap());
            assert_eq!(code.to_string(), outcome);
            board.make_move(code.mv, code.reveal);
        }
        // Those of the dark pieces that are left.
        assert_eq!(layout.letters(&board), "reaaehrccssssSSSSSCRHEAAEHR");
    }

    #[test]
    fn what_does_not_fit_is_rejected() {
        let board = Board::start();
        let error = |letters: &str| Layout::parse(letters, &board).unwrap_err();
        assert_eq!(error(&UNSHUFFLED[..29]), LayoutError::Length { given: 29, dark: 30 });
        assert_eq!(error(&format!("{UNSHUFFLED}S")), LayoutError::Length { given: 31, dark: 30 });
        assert_eq!(error(""), LayoutError::Length { given: 0, dark: 30 });
        assert_eq!(error(&UNSHUFFLED.replace('R', "G")), LayoutError::Letter('G'));
        assert_eq!(error(&UNSHUFFLED.replace('R', "X")), LayoutError::Letter('X'));
        assert_eq!(error(&UNSHUFFLED.replace('R', "é")), LayoutError::Letter('é'));
        let upper = UNSHUFFLED.to_uppercase();
        assert_eq!(error(&upper), LayoutError::Case(Point::parse("a9").unwrap()));
        let swapped = format!("{}{}", &UNSHUFFLED[15..], &UNSHUFFLED[..15]);
        assert_eq!(error(&swapped), LayoutError::Case(Point::parse("a9").unwrap()));
        let soldiers = format!("{}{}", "s".repeat(15), "S".repeat(15));
        let layout = Layout::parse(&soldiers, &board).unwrap();
        assert_eq!(layout.validate(&Position::start()), Err(LayoutError::Pool(Side::Red)));
    }
}
