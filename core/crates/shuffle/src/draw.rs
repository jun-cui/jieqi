//! Drawing layouts (spec 6, section 2).

use jieqi_board::{PieceType, Side};
use jieqi_game::{Layout, Position};

use crate::stream::{SeedError, SeedStream, Words};

/// A whole number less than `n`, each equally likely. Words that would favor some of them are
/// rejected.
fn uniform(words: &mut impl Words, n: u32) -> u32 {
    let limit = (1u64 << 32) / u64::from(n) * u64::from(n);
    loop {
        let word = words.next_word();
        if u64::from(word) < limit {
            return word % n;
        }
    }
}

/// Draws a layout for the dark pieces of `position` from its pools, every one that fits them
/// equally likely.
///
/// If a pool holds more identities than there are dark pieces, the rest belong to captured
/// pieces that the holder of the position was not told about. The layout is then a fair sample
/// of what the holder considers possible (spec 8, theorem 2).
pub fn draw_layout(position: &Position, words: &mut impl Words) -> Layout {
    let mut identities = Vec::with_capacity(30);
    // In board order, Black's dark pieces come first.
    for side in [Side::Black, Side::Red] {
        let mut list: Vec<PieceType> = Vec::with_capacity(15);
        for (identity, count) in position.pool(side).iter() {
            list.extend((0..count).map(|_| identity));
        }
        for i in (1..list.len()).rev() {
            let j = uniform(words, i as u32 + 1);
            list.swap(i, j as usize);
        }
        list.truncate(position.dark_count(side) as usize);
        identities.append(&mut list);
    }
    Layout::new(position.board(), identities).expect("pools cover the dark pieces")
}

/// The layout that `seed` produces for `position` (spec 6, section 3).
pub fn seeded_layout(position: &Position, seed: &str) -> Result<Layout, SeedError> {
    Ok(draw_layout(position, &mut SeedStream::new(seed)?))
}

/// A layout from the operating system's secure random source, for a real game.
///
/// # Panics
/// If the operating system has no random source.
#[cfg(feature = "secure")]
pub fn secure_layout(position: &Position) -> Layout {
    draw_layout(position, &mut crate::stream::SecureStream::new())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layouts_follow_the_standard() {
        let start = Position::start();
        for (seed, letters) in [
            ("demo", "scsascassheerhrSESHASSSRCAECRH"),
            ("harbor", "assrcsreasshehcASSHEASCESRCRHS"),
            ("揭棋", "eesrhscsrcaashsHASESSSHESRARCC"),
        ] {
            let layout = seeded_layout(&start, seed).unwrap();
            assert_eq!(layout.letters(start.board()), letters);
            assert_eq!(layout.validate(&start), Ok(()));
        }
        assert_eq!(seeded_layout(&start, ""), Err(SeedError));
    }

    #[test]
    fn uniform_numbers_favor_none() {
        let mut words = SeedStream::new("uniform").unwrap();
        let mut counts = [0; 3];
        for _ in 0..3_000 {
            counts[uniform(&mut words, 3) as usize] += 1;
        }
        assert!(counts.into_iter().all(|count| (900..1_100).contains(&count)), "{counts:?}");
        // The largest multiple of 3 is 2³² − 1, so the last word is rejected.
        let mut words = [u32::MAX, 7].into_iter();
        assert_eq!(uniform(&mut || words.next().unwrap(), 3), 1);
        let mut words = [u32::MAX].into_iter();
        assert_eq!(uniform(&mut || words.next().unwrap(), 1 << 31), (1 << 31) - 1);
    }

    #[test]
    fn unknown_captured_pieces_take_part() {
        // Red has one dark piece left, which is any of the five identities in its pool.
        let position: Position = "3g5/9/9/9/9/9/9/9/9/X3G4 r A1H1R1S2 - 0 1".parse().unwrap();
        let mut words = SeedStream::new("sample").unwrap();
        let mut soldiers = 0;
        for _ in 0..2_000 {
            let layout = draw_layout(&position, &mut words);
            let letters = layout.letters(position.board());
            assert!(["A", "H", "R", "S"].contains(&letters.as_str()), "{letters}");
            soldiers += (letters == "S") as u32;
        }
        assert!((700..900).contains(&soldiers), "{soldiers}");
    }

    #[cfg(feature = "secure")]
    #[test]
    fn secure_layouts_fit() {
        let start = Position::start();
        assert_eq!(secure_layout(&start).validate(&start), Ok(()));
    }
}
