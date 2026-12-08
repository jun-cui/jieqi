//! Position strings, JPS (spec 3).

use core::fmt;
use core::str::FromStr;

use jieqi_board::{Board, Piece, PieceType, Point, Side};

use crate::layout::{Layout, LayoutError};
use crate::pool::Pool;
use crate::position::{Position, PositionError};

/// What a Jieqi Position String (JPS) holds: a position and, if it is the arbiter's, the
/// layout.
///
/// A [`Position`] reads and writes the string of six fields that can be shown to whoever is
/// entitled to its pools. This type also reads and writes the seventh, secret one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Jps {
    /// The position.
    pub position: Position,
    /// The layout, in an arbiter's position.
    pub layout: Option<Layout>,
}

impl fmt::Display for Position {
    /// Writes the six fields of a position string.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let turn = match self.turn() {
            Side::Red => 'r',
            Side::Black => 'b',
        };
        write!(f, "{} {turn} ", self.board())?;
        for side in Side::ALL {
            write_pool(f, self.pool(side), side)?;
            f.write_str(" ")?;
        }
        write!(f, "{} {}", self.limit_count(), self.round())
    }
}

impl fmt::Display for Jps {
    /// Writes the position string, with the layout if there is one and dark pieces are left.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.position.fmt(f)?;
        match &self.layout {
            Some(layout) if self.position.board().dark().any() => {
                write!(f, " {}", layout.letters(self.position.board()))
            }
            _ => Ok(()),
        }
    }
}

fn write_pool(f: &mut fmt::Formatter<'_>, pool: Pool, side: Side) -> fmt::Result {
    if pool.is_empty() {
        return f.write_str("-");
    }
    for (identity, count) in pool.iter() {
        write!(f, "{}{count}", Piece::Revealed(side, identity).letter())?;
    }
    Ok(())
}

/// Why text is not a position string.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JpsError {
    /// There are not six or seven fields, separated by single spaces.
    Fields,
    /// There is a layout where none is allowed.
    Layout,
    /// The board is not ten rows of nine points in canonical form.
    Board,
    /// The turn is not `r` or `b`.
    Turn,
    /// The pool of this side is not in canonical form.
    Pool(Side),
    /// The limit count is not in canonical form.
    LimitCount,
    /// The round is not in canonical form.
    Round,
    /// The position is not valid.
    Invalid(PositionError),
    /// The layout does not fit the position.
    InvalidLayout(LayoutError),
}

impl fmt::Display for JpsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            JpsError::Fields => {
                f.write_str("a position string has 6 or 7 fields separated by single spaces")
            }
            JpsError::Layout => f.write_str("the position string may not contain a layout"),
            JpsError::Board => {
                f.write_str("the board is not ten rows of nine points in canonical form")
            }
            JpsError::Turn => f.write_str("the turn must be \"r\" or \"b\""),
            JpsError::Pool(side) => write!(f, "the {side} pool is not in canonical form"),
            JpsError::LimitCount => f.write_str("the limit count is not in canonical form"),
            JpsError::Round => f.write_str("the round is not in canonical form"),
            JpsError::Invalid(error) => error.fmt(f),
            JpsError::InvalidLayout(error) => error.fmt(f),
        }
    }
}

impl core::error::Error for JpsError {}

impl From<PositionError> for JpsError {
    fn from(error: PositionError) -> JpsError {
        JpsError::Invalid(error)
    }
}

impl From<LayoutError> for JpsError {
    fn from(error: LayoutError) -> JpsError {
        JpsError::InvalidLayout(error)
    }
}

impl FromStr for Position {
    type Err = JpsError;

    /// Reads a position string of six fields.
    fn from_str(text: &str) -> Result<Position, JpsError> {
        let jps: Jps = text.parse()?;
        if jps.layout.is_some() { Err(JpsError::Layout) } else { Ok(jps.position) }
    }
}

impl FromStr for Jps {
    type Err = JpsError;

    /// Reads a position string of six or seven fields. Only the canonical spelling of a valid
    /// position is accepted.
    fn from_str(text: &str) -> Result<Jps, JpsError> {
        let mut fields = text.split(' ');
        let mut next = || fields.next().ok_or(JpsError::Fields);
        let (board, turn, red, black, limit_count, round) =
            (next()?, next()?, next()?, next()?, next()?, next()?);
        let layout = fields.next();
        if fields.next().is_some() || layout == Some("") {
            return Err(JpsError::Fields);
        }
        let pieces = read_board(board).ok_or(JpsError::Board)?;
        let turn = match turn {
            "r" => Side::Red,
            "b" => Side::Black,
            _ => return Err(JpsError::Turn),
        };
        let pool = |field, side| read_pool(field, side).ok_or(JpsError::Pool(side));
        let pools = [pool(red, Side::Red)?, pool(black, Side::Black)?];
        let limit_count = read_number(limit_count).ok_or(JpsError::LimitCount)?;
        let round = read_number(round).ok_or(JpsError::Round)?;

        let board = Board::new(&pieces, turn).map_err(PositionError::Board)?;
        let position = Position::new(board, pools, limit_count, round)?;
        let layout = match layout {
            Some(letters) => {
                let layout = Layout::parse(letters, position.board())?;
                layout.validate(&position)?;
                Some(layout)
            }
            None => None,
        };
        Ok(Jps { position, layout })
    }
}

fn read_board(field: &str) -> Option<[Option<Piece>; Point::COUNT]> {
    let mut pieces = [None; Point::COUNT];
    let mut rows = field.split('/');
    for row in (0..Point::ROWS).rev() {
        let mut column = 0;
        let mut after_empty = false;
        for letter in rows.next()?.chars() {
            match letter {
                // Two runs of empty points in a row are not canonical.
                '1'..='9' if after_empty => return None,
                '1'..='9' => column += letter as usize - '0' as usize,
                _ => {
                    pieces[Point::new(column, row)?.index()] = Some(Piece::from_letter(letter)?);
                    column += 1;
                }
            }
            after_empty = letter.is_ascii_digit();
        }
        if column != Point::COLUMNS {
            return None;
        }
    }
    rows.next().is_none().then_some(pieces)
}

fn read_pool(field: &str, side: Side) -> Option<Pool> {
    if field == "-" {
        return Some(Pool::EMPTY);
    }
    let mut pool = Pool::EMPTY;
    let mut identities = PieceType::IDENTITIES.into_iter();
    let mut letters = field.chars();
    while let Some(letter) = letters.next() {
        let count = letters.next()?.to_digit(10).filter(|&count| count > 0)?;
        // Types come in order, and each at most once.
        let identity = identities.find(|&t| Piece::Revealed(side, t).letter() == letter)?;
        (0..count).for_each(|_| pool.add(identity));
    }
    (!pool.is_empty()).then_some(pool)
}

/// Reads a decimal number without a sign or leading zeros.
fn read_number<N: FromStr>(field: &str) -> Option<N> {
    let canonical = field == "0" || !field.starts_with(['0', '+', '-']);
    if canonical { field.parse().ok() } else { None }
}

#[cfg(test)]
mod tests {
    use super::*;

    const START: &str = "xxxxgxxxx/9/1x5x1/x1x1x1x1x/9/9/X1X1X1X1X/1X5X1/9/XXXXGXXXX r A2E2H2R2C2S5 a2e2h2r2c2s5 0 1";

    #[test]
    fn position_strings_round_trip() {
        assert_eq!(Position::start().to_string(), START);
        for text in [
            START,
            "xxxxgxxxx/9/7x1/x1x1x1x1x/9/9/X1X1X1X1X/1X2C4/9/XcXXGXXXX r A2E2H2R2C1S5 a2e2h2r2c1s5 0 2",
            "R3g4/R8/9/9/9/9/9/9/9/3G5 b - - 0 1",
            "3g5/9/9/9/2E6/9/9/9/9/4G4 b - - 120 4294967297",
            "3g5/9/9/9/9/9/9/9/9/4G4 r S5 a1r2 7 12",
        ] {
            assert_eq!(text.parse::<Position>().unwrap().to_string(), text);
            let jps: Jps = text.parse().unwrap();
            assert_eq!((jps.to_string().as_str(), &jps.layout), (text, &None));
        }
        assert_eq!(START.parse::<Position>().unwrap(), Position::start());
    }

    #[test]
    fn the_layout_is_only_read_and_written_where_it_belongs() {
        let text = format!("{START} scsascassheerhrSESHASSSRCAECRH");
        let jps: Jps = text.parse().unwrap();
        assert_eq!(jps.to_string(), text);
        assert_eq!(jps.position, Position::start());
        assert_eq!(text.parse::<Position>(), Err(JpsError::Layout));
        // Once no dark pieces are left, there is nothing to write.
        let position: Position = "3g5/9/9/9/9/9/9/9/9/4G4 r - - 0 1".parse().unwrap();
        let jps = Jps { position, layout: Some(Layout::unshuffled()) };
        assert_eq!(jps.to_string(), "3g5/9/9/9/9/9/9/9/9/4G4 r - - 0 1");
        let soldiers = format!("{START} {}{}", "s".repeat(15), "S".repeat(15));
        assert!(matches!(soldiers.parse::<Jps>(), Err(JpsError::InvalidLayout(_))));
    }

    #[test]
    fn only_the_canonical_spelling_is_read() {
        let with = |field: usize, text: &str| {
            let mut fields: Vec<&str> = START.split(' ').collect();
            fields[field] = text;
            fields.join(" ")
        };
        let board = "xxxxgxxxx/9/1x5x1/x1x1x1x1x/9/9/X1X1X1X1X/1X5X1/9/XXXXGXXXX";
        for (text, error) in [
            (String::new(), JpsError::Fields),
            (board.to_string(), JpsError::Fields),
            (format!("{START} "), JpsError::Fields),
            (format!(" {START}"), JpsError::Board),
            (format!("{START} a b"), JpsError::Fields),
            (START.replacen(' ', "\t", 1), JpsError::Fields),
            (with(0, &board.replace("/9/1x", "/45/1x")), JpsError::Board),
            (with(0, &board.replace("/9/1x", "/0/1x")), JpsError::Board),
            (with(0, &board.replace("/9/1x", "//1x")), JpsError::Board),
            (with(0, &board.replace("/9/1x", "/91/1x")), JpsError::Board),
            (with(0, &board.replace("/9/1x", "/1x")), JpsError::Board),
            (with(0, &format!("{board}/9")), JpsError::Board),
            (with(0, &format!("{board}X")), JpsError::Board),
            (with(0, &board.replace("XXXXG", "XXXXK")), JpsError::Board),
            (with(1, "w"), JpsError::Turn),
            (with(1, "R"), JpsError::Turn),
            (with(1, ""), JpsError::Turn),
            (with(2, ""), JpsError::Pool(Side::Red)),
            (with(2, "a2e2h2r2c2s5"), JpsError::Pool(Side::Red)),
            (with(2, "E2A2H2R2C2S5"), JpsError::Pool(Side::Red)),
            (with(2, "A2A2"), JpsError::Pool(Side::Red)),
            (with(2, "A0"), JpsError::Pool(Side::Red)),
            (with(2, "A"), JpsError::Pool(Side::Red)),
            (with(2, "A2E2H2R2C2S5-"), JpsError::Pool(Side::Red)),
            (with(2, "G1"), JpsError::Pool(Side::Red)),
            (with(2, "A２"), JpsError::Pool(Side::Red)),
            (with(3, "A2E2H2R2C2S5"), JpsError::Pool(Side::Black)),
            (with(4, "00"), JpsError::LimitCount),
            (with(4, "+1"), JpsError::LimitCount),
            (with(4, ""), JpsError::LimitCount),
            (with(4, &"9".repeat(30)), JpsError::LimitCount),
            (with(5, "01"), JpsError::Round),
            (with(5, "1.0"), JpsError::Round),
        ] {
            assert_eq!(text.parse::<Jps>(), Err(error), "{text:?}");
        }
    }
}
