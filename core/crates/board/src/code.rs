//! What a point holds, in one byte.

use crate::piece::{Piece, PieceType, Side};

/// What a point holds:
///
/// | bits | meaning                                                                     |
/// |------|-----------------------------------------------------------------------------|
/// | 0–2  | the type the piece moves as (its role while dark), or 7 for an empty point  |
/// | 3    | the side, 1 for Black                                                       |
/// | 4    | dark                                                                        |
///
/// One load tells everything about a point, and the byte indexes the key table directly.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(transparent)]
pub(crate) struct Code(u8);

const TYPE: u8 = 0b111;
const SIDE: u8 = 1 << 3;
const DARK: u8 = 1 << 4;

impl Code {
    /// The number of codes a table has to provide for.
    pub const COUNT: usize = 32;

    pub const EMPTY: Code = Code(TYPE);

    #[inline(always)]
    pub const fn revealed(side: Side, piece_type: PieceType) -> Code {
        Code(piece_type as u8 | (side as u8) << 3)
    }

    #[inline(always)]
    pub const fn dark(side: Side, role: PieceType) -> Code {
        Code(role as u8 | (side as u8) << 3 | DARK)
    }

    /// Whether there is no piece: the type is 7.
    #[inline(always)]
    pub const fn is_empty(self) -> bool {
        self.0 & TYPE == TYPE
    }

    #[inline(always)]
    pub const fn is_dark(self) -> bool {
        self.0 & DARK != 0
    }

    /// The side of the piece. Red for an empty point.
    #[inline(always)]
    pub const fn side(self) -> Side {
        if self.0 & SIDE == 0 { Side::Red } else { Side::Black }
    }

    /// The type the piece moves as. `None` takes the unused value 7 in an `Option<PieceType>`,
    /// so this compiles to a mask.
    #[inline(always)]
    pub const fn moves_as(self) -> Option<PieceType> {
        Some(match self.0 & TYPE {
            0 => PieceType::General,
            1 => PieceType::Advisor,
            2 => PieceType::Elephant,
            3 => PieceType::Horse,
            4 => PieceType::Chariot,
            5 => PieceType::Cannon,
            6 => PieceType::Soldier,
            _ => return None,
        })
    }

    /// The piece after a move: itself, or revealed as `reveal` if it is dark. An empty point,
    /// and a dark piece without a reveal, give a code of type 7.
    #[inline(always)]
    pub const fn landed(self, reveal: Option<PieceType>) -> Code {
        let reveal = match reveal {
            Some(identity) => identity as u8,
            None => TYPE,
        };
        // Written so that it compiles to a conditional move: whether the next move is made by
        // a dark piece is hard to predict.
        let piece_type = if self.is_dark() { reveal } else { self.0 & TYPE };
        Code(piece_type | self.0 & SIDE)
    }

    /// The type the piece moves as, as an index: 7 for an empty point.
    #[inline(always)]
    pub const fn slot(self) -> usize {
        (self.0 & TYPE) as usize
    }

    /// The code as a table index, less than [`Code::COUNT`].
    #[inline(always)]
    pub const fn index(self) -> usize {
        self.0 as usize % Code::COUNT
    }

    /// The piece, as everyone sees it.
    #[inline(always)]
    pub const fn piece(self) -> Option<Piece> {
        match self.moves_as() {
            None => None,
            Some(_) if self.is_dark() => Some(Piece::Dark(self.side())),
            Some(piece_type) => Some(Piece::Revealed(self.side(), piece_type)),
        }
    }
}
