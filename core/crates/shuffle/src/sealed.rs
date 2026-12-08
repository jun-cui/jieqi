//! Sealed shuffles (spec 6, section 4).

use core::fmt;
use core::str::FromStr;

use jieqi_game::{Layout, Position};
use sha2::{Digest, Sha256};

use crate::hex::{self, HexError};
use crate::stream::SeedError;

/// The secret that keeps a commitment from giving the layout away. Written as 64 lowercase
/// hexadecimal digits.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Salt([u8; 32]);

impl Salt {
    /// A salt from the operating system's secure random source.
    ///
    /// # Panics
    /// If the operating system has no random source.
    #[cfg(feature = "secure")]
    pub fn secure() -> Salt {
        let mut bytes = [0; 32];
        getrandom::fill(&mut bytes).expect("a secure random source");
        Salt(bytes)
    }

    /// The salt with these bytes.
    pub const fn new(bytes: [u8; 32]) -> Salt {
        Salt(bytes)
    }
}

impl fmt::Display for Salt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        hex::write(f, &self.0)
    }
}

impl fmt::Debug for Salt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Salt({self})")
    }
}

impl FromStr for Salt {
    type Err = HexError;

    fn from_str(text: &str) -> Result<Salt, HexError> {
        hex::read(text).map(Salt)
    }
}

/// An arbiter's commitment to a layout. Written as `sha256:` and 64 lowercase hexadecimal
/// digits.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Commitment([u8; 32]);

impl Commitment {
    /// The commitment to `layout` in a game from `start`.
    pub fn new(start: &Position, layout: &Layout, salt: &Salt) -> Commitment {
        let board = start.board();
        let letters = layout.letters(board);
        let sealed = format!("jieqi-shuffle\n{board}\n{letters}\n{salt}");
        Commitment(Sha256::digest(sealed).into())
    }
}

impl fmt::Display for Commitment {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("sha256:")?;
        hex::write(f, &self.0)
    }
}

impl fmt::Debug for Commitment {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Commitment({self})")
    }
}

impl FromStr for Commitment {
    type Err = HexError;

    fn from_str(text: &str) -> Result<Commitment, HexError> {
        hex::read(text.strip_prefix("sha256:").ok_or(HexError)?).map(Commitment)
    }
}

/// A sealed shuffle: a layout that the arbiter commits to before the first move.
///
/// The commitment is published before the game, the layout and the salt after it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SealedShuffle {
    layout: Layout,
    salt: Salt,
    commitment: Commitment,
    seed: Option<String>,
}

impl SealedShuffle {
    /// Seals `layout` for a game from `start`.
    pub fn new(start: &Position, layout: Layout, salt: Salt) -> SealedShuffle {
        let commitment = Commitment::new(start, &layout, &salt);
        SealedShuffle { layout, salt, commitment, seed: None }
    }

    /// Draws and seals a layout for a real game, from the operating system's secure random
    /// source.
    ///
    /// # Panics
    /// If the operating system has no random source.
    #[cfg(feature = "secure")]
    pub fn secure(start: &Position) -> SealedShuffle {
        SealedShuffle::new(start, crate::draw::secure_layout(start), Salt::secure())
    }

    /// Seals the layout that a seed produces, for a research game.
    pub fn seeded(start: &Position, seed: &str, salt: Salt) -> Result<SealedShuffle, SeedError> {
        let layout = crate::draw::seeded_layout(start, seed)?;
        let seed = Some(seed.to_string());
        Ok(SealedShuffle { seed, ..SealedShuffle::new(start, layout, salt) })
    }

    /// The layout, the arbiter's secret.
    pub const fn layout(&self) -> &Layout {
        &self.layout
    }

    /// The salt, the arbiter's secret.
    pub const fn salt(&self) -> &Salt {
        &self.salt
    }

    /// The commitment, which is published before the first move.
    pub const fn commitment(&self) -> &Commitment {
        &self.commitment
    }

    /// The seed the layout was drawn from, in a research game.
    pub fn seed(&self) -> Option<&str> {
        self.seed.as_deref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn commitments_bind_the_board_the_layout_and_the_salt() {
        let start = Position::start();
        let shuffle = SealedShuffle::seeded(&start, "demo", Salt::new([0; 32])).unwrap();
        let text = "sha256:4a90e7a564720149631c3ae4ebf13e5e6a7df96de2165e5f2afa1d07c270a67c";
        assert_eq!(shuffle.commitment().to_string(), text);
        assert_eq!(text.parse(), Ok(*shuffle.commitment()));
        assert_eq!(shuffle.seed(), Some("demo"));

        let commitment = |start, layout, salt| Commitment::new(start, layout, &Salt::new(salt));
        assert_ne!(*shuffle.commitment(), commitment(&start, shuffle.layout(), [1; 32]));
        let other = Layout::unshuffled();
        assert_ne!(*shuffle.commitment(), commitment(&start, &other, [0; 32]));
        let mut moved = start.clone();
        moved.play("e0e1".parse().unwrap()).unwrap();
        assert_ne!(*shuffle.commitment(), commitment(&moved, shuffle.layout(), [0; 32]));
    }

    #[test]
    fn salts_and_commitments_have_one_spelling() {
        let salt = "6fa5009475db9e77639184d98816c33244b04cac8e08295eb71a29d605e11d17";
        assert_eq!(salt.parse::<Salt>().unwrap().to_string(), salt);
        for bad in
            [&salt[1..], &salt.to_uppercase(), &format!("{salt}0"), "", &salt.replace('6', "g")]
        {
            assert_eq!(bad.parse::<Salt>(), Err(HexError), "{bad}");
            assert_eq!(format!("sha256:{bad}").parse::<Commitment>(), Err(HexError), "{bad}");
        }
        assert_eq!(salt.parse::<Commitment>(), Err(HexError));
    }

    #[cfg(feature = "secure")]
    #[test]
    fn secure_shuffles_differ() {
        let start = Position::start();
        let (a, b) = (SealedShuffle::secure(&start), SealedShuffle::secure(&start));
        assert_ne!(a.salt(), b.salt());
        assert_ne!(a.commitment(), b.commitment());
        assert_eq!(*a.commitment(), Commitment::new(&start, a.layout(), a.salt()));
        assert_eq!(a.seed(), None);
    }
}
