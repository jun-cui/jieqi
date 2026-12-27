//! Move codes (spec 4, section 2).

use core::fmt;
use core::str::FromStr;

use jieqi_board::{Move, PieceType};

/// A move code (着法码): a move, and whatever it revealed as far as the writer knows.
///
/// Without suffixes it is a decision, such as `h2e2`, which is what a player chooses. With
/// them it is an outcome, such as `h2e2=R` or `b2b9=C:?`, which is what happened.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MoveCode {
    /// The move.
    pub mv: Move,
    /// What the moving piece was revealed as, if it was dark.
    pub reveal: Option<PieceType>,
    /// What the captured piece was, if it was dark.
    pub disclosure: Option<Disclosure>,
}

/// A capture disclosure: what a captured dark piece turned out to be (rule 5.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Disclosure {
    /// The writer was told this identity.
    Told(PieceType),
    /// The writer was not told, written `?`.
    Unknown,
}

impl MoveCode {
    /// A move without suffixes.
    pub const fn decision(mv: Move) -> MoveCode {
        MoveCode { mv, reveal: None, disclosure: None }
    }

    /// A move that revealed the piece making it as this.
    pub const fn revealing(mv: Move, identity: PieceType) -> MoveCode {
        MoveCode { mv, reveal: Some(identity), disclosure: None }
    }

    /// The identity of the captured dark piece, if the writer was told it.
    pub const fn told(&self) -> Option<PieceType> {
        match self.disclosure {
            Some(Disclosure::Told(identity)) => Some(identity),
            _ => None,
        }
    }
}

impl From<Move> for MoveCode {
    fn from(mv: Move) -> MoveCode {
        MoveCode::decision(mv)
    }
}

impl fmt::Display for MoveCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.mv)?;
        if let Some(identity) = self.reveal {
            write!(f, "={}", identity.letter())?;
        }
        match self.disclosure {
            Some(Disclosure::Told(identity)) => write!(f, ":{}", identity.letter()),
            Some(Disclosure::Unknown) => f.write_str(":?"),
            None => Ok(()),
        }
    }
}

/// The text is not a move code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoveCodeError;

impl fmt::Display for MoveCodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("not a move code")
    }
}

impl core::error::Error for MoveCodeError {}

impl FromStr for MoveCode {
    type Err = MoveCodeError;

    fn from_str(text: &str) -> Result<MoveCode, MoveCodeError> {
        let (points, mut suffixes) = text.split_at_checked(4).ok_or(MoveCodeError)?;
        let mv = Move::parse(points).filter(|mv| mv.from() != mv.to()).ok_or(MoveCodeError)?;
        // Takes a marker and the letter after it off the front of the suffixes.
        let mut suffix = |marker: char| -> Option<char> {
            let mut letters = suffixes.strip_prefix(marker)?.chars();
            let letter = letters.next()?;
            suffixes = letters.as_str();
            Some(letter)
        };
        let identity = |letter| PieceType::identity_from_letter(letter).ok_or(MoveCodeError);
        let reveal = suffix('=').map(identity).transpose()?;
        let disclosure = match suffix(':') {
            None => None,
            Some('?') => Some(Disclosure::Unknown),
            Some(letter) => Some(Disclosure::Told(identity(letter)?)),
        };
        if !suffixes.is_empty() {
            return Err(MoveCodeError);
        }
        Ok(MoveCode { mv, reveal, disclosure })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codes_round_trip() {
        for text in ["h2e2", "h2e2=R", "b2b9=C:H", "b2b9=C:?", "a0a9:S", "i9i0:?", "e0e1"] {
            let code: MoveCode = text.parse().unwrap();
            assert_eq!(code.to_string(), text);
            assert_eq!(code.told().is_some(), text.contains(':') && !text.contains('?'));
        }
        let code: MoveCode = "b2b9=C:H".parse().unwrap();
        assert_eq!(code.reveal, Some(PieceType::Cannon));
        assert_eq!(code.disclosure, Some(Disclosure::Told(PieceType::Horse)));
        assert_eq!(MoveCode::decision(code.mv).to_string(), "b2b9");
        assert_eq!(MoveCode::revealing(code.mv, PieceType::Soldier).to_string(), "b2b9=S");
    }

    #[test]
    fn anything_else_is_rejected() {
        for text in [
            "", "h2", "h2e", "h2h2", "h2e2=G", "h2e2=c", "h2e2=X", "h2e2=", "h2e2=?", "h2e2:",
            "h2e2:x", "h2e2:G", "H2E2", "h2-e2", "h2e2=C=R", "h2e2:H=C", "h2e2:H:H", "h2e2=CC",
            "j0a0", "a10a9", "h2e2 ", " h2e2", "h2e2=C ", "h2e2=炮", "炮2e2", "h2e2:？",
        ] {
            assert_eq!(text.parse::<MoveCode>(), Err(MoveCodeError), "{text}");
        }
    }
}
