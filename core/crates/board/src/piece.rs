//! Sides, piece types and pieces.

use core::fmt;

/// One of the two sides. Red moves first, from rows 0 to 4.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Side {
    /// 红方
    Red = 0,
    /// 黑方
    Black = 1,
}

impl Side {
    /// Both sides, Red first.
    pub const ALL: [Side; 2] = [Side::Red, Side::Black];

    /// 0 for Red, 1 for Black.
    #[inline(always)]
    pub const fn index(self) -> usize {
        // SAFETY: the discriminants are 0 and 1. Saying so lets the optimizer drop bounds
        // checks after the value has been through memory.
        unsafe { core::hint::assert_unchecked((self as usize) < 2) };
        self as usize
    }

    /// The other side.
    #[inline(always)]
    #[must_use]
    pub const fn opponent(self) -> Side {
        match self {
            Side::Red => Side::Black,
            Side::Black => Side::Red,
        }
    }

    /// The name used in records and messages: `red` or `black`.
    pub const fn name(self) -> &'static str {
        match self {
            Side::Red => "red",
            Side::Black => "black",
        }
    }
}

impl fmt::Display for Side {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(match self {
            Side::Red => "Red",
            Side::Black => "Black",
        })
    }
}

/// The seven types of piece (rule 1.5).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PieceType {
    /// 帅 / 将, `G`
    General = 0,
    /// 仕 / 士, `A`
    Advisor = 1,
    /// 相 / 象, `E`
    Elephant = 2,
    /// 马, `H`
    Horse = 3,
    /// 车, `R`
    Chariot = 4,
    /// 炮, `C`
    Cannon = 5,
    /// 兵 / 卒, `S`
    Soldier = 6,
}

impl PieceType {
    /// The number of types.
    pub const COUNT: usize = 7;

    /// Every type.
    pub const ALL: [PieceType; PieceType::COUNT] = [
        PieceType::General,
        PieceType::Advisor,
        PieceType::Elephant,
        PieceType::Horse,
        PieceType::Chariot,
        PieceType::Cannon,
        PieceType::Soldier,
    ];

    /// The identities a dark piece can have, in pool order: `A E H R C S`.
    pub const IDENTITIES: [PieceType; 6] = [
        PieceType::Advisor,
        PieceType::Elephant,
        PieceType::Horse,
        PieceType::Chariot,
        PieceType::Cannon,
        PieceType::Soldier,
    ];

    /// 0 for the General to 6 for the Soldier.
    #[inline(always)]
    pub const fn index(self) -> usize {
        // SAFETY: the discriminants run from 0 to 6.
        unsafe { core::hint::assert_unchecked((self as usize) < PieceType::COUNT) };
        self as usize
    }

    /// How many pieces of this type a side owns.
    #[inline]
    pub const fn owned(self) -> u8 {
        match self {
            PieceType::General => 1,
            PieceType::Soldier => 5,
            _ => 2,
        }
    }

    /// The uppercase letter: `G A E H R C S`.
    pub const fn letter(self) -> char {
        match self {
            PieceType::General => 'G',
            PieceType::Advisor => 'A',
            PieceType::Elephant => 'E',
            PieceType::Horse => 'H',
            PieceType::Chariot => 'R',
            PieceType::Cannon => 'C',
            PieceType::Soldier => 'S',
        }
    }

    /// The type with this uppercase letter.
    pub const fn from_letter(letter: char) -> Option<PieceType> {
        Some(match letter {
            'G' => PieceType::General,
            'A' => PieceType::Advisor,
            'E' => PieceType::Elephant,
            'H' => PieceType::Horse,
            'R' => PieceType::Chariot,
            'C' => PieceType::Cannon,
            'S' => PieceType::Soldier,
            _ => return None,
        })
    }

    /// The identity with this uppercase letter: any type but the General.
    pub const fn identity_from_letter(letter: char) -> Option<PieceType> {
        match PieceType::from_letter(letter) {
            Some(PieceType::General) => None,
            identity => identity,
        }
    }
}

impl fmt::Display for PieceType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(match self {
            PieceType::General => "General",
            PieceType::Advisor => "Advisor",
            PieceType::Elephant => "Elephant",
            PieceType::Horse => "Horse",
            PieceType::Chariot => "Chariot",
            PieceType::Cannon => "Cannon",
            PieceType::Soldier => "Soldier",
        })
    }
}

/// A piece as everyone sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Piece {
    /// A dark piece (暗子).
    Dark(Side),
    /// A revealed piece (明子). Generals are always revealed.
    Revealed(Side, PieceType),
}

impl Piece {
    /// The side the piece belongs to.
    #[inline]
    pub const fn side(self) -> Side {
        match self {
            Piece::Dark(side) | Piece::Revealed(side, _) => side,
        }
    }

    /// Whether the piece is dark.
    #[inline]
    pub const fn is_dark(self) -> bool {
        matches!(self, Piece::Dark(_))
    }

    /// The letter used in position strings: `G A E H R C S`, or `X` for a dark piece,
    /// uppercase for Red and lowercase for Black.
    pub const fn letter(self) -> char {
        let letter = match self {
            Piece::Dark(_) => 'X',
            Piece::Revealed(_, piece_type) => piece_type.letter(),
        };
        match self.side() {
            Side::Red => letter,
            Side::Black => letter.to_ascii_lowercase(),
        }
    }

    /// The piece with this letter in a position string.
    pub const fn from_letter(letter: char) -> Option<Piece> {
        let side = if letter.is_ascii_uppercase() { Side::Red } else { Side::Black };
        match letter.to_ascii_uppercase() {
            'X' => Some(Piece::Dark(side)),
            upper => match PieceType::from_letter(upper) {
                Some(piece_type) => Some(Piece::Revealed(side, piece_type)),
                None => None,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn letters_round_trip() {
        for side in Side::ALL {
            let types = PieceType::ALL.map(|piece_type| Piece::Revealed(side, piece_type));
            for piece in types.into_iter().chain([Piece::Dark(side)]) {
                assert_eq!(Piece::from_letter(piece.letter()), Some(piece));
                assert_eq!(piece.letter().is_ascii_uppercase(), side == Side::Red);
            }
        }
        let letters: Vec<char> =
            ('\0'..='\u{ff}').filter(|&c| Piece::from_letter(c).is_some()).collect();
        assert_eq!(letters.iter().collect::<String>(), "ACEGHRSXaceghrsx");
    }

    #[test]
    fn identities_are_every_type_but_the_general() {
        for piece_type in PieceType::ALL {
            let identity = PieceType::identity_from_letter(piece_type.letter());
            assert_eq!(identity.is_some(), PieceType::IDENTITIES.contains(&piece_type));
        }
        assert_eq!(PieceType::ALL.map(PieceType::owned).iter().sum::<u8>(), 16);
    }
}
