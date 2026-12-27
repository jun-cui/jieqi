//! Pools and the odds of a reveal (spec 8).

use core::fmt;

use jieqi_board::{PieceType, Side, mix64};

/// A pool (未知子池): the identities of one side that its holder cannot yet account for
/// (rule 7.4). It covers the side's dark pieces on the board and those of its captured dark
/// pieces whose identity the holder was not told.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Pool(u32);

/// Every type has four bits, so a pool fits in one register. The General's stay zero.
const BITS: u32 = 4;
const COUNT: u32 = (1 << BITS) - 1;
const LOW_BITS: u32 = 0x0111_1111;

const fn shift(identity: PieceType) -> u32 {
    identity as u32 * BITS
}

impl Pool {
    /// No identities.
    pub const EMPTY: Pool = Pool(0);

    /// The 15 identities of a side at the start of a game.
    pub const FULL: Pool = {
        let mut bits = 0;
        let mut i = 0;
        while i < PieceType::IDENTITIES.len() {
            let identity = PieceType::IDENTITIES[i];
            bits |= (identity.owned() as u32) << shift(identity);
            i += 1;
        }
        Pool(bits)
    };

    /// The pool as 28 bits, four for every type.
    #[inline]
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// How many of the identities are `identity`.
    #[inline]
    pub const fn count(self, identity: PieceType) -> u32 {
        self.0 >> shift(identity) & COUNT
    }

    /// Whether any of the identities is `identity`.
    #[inline]
    pub const fn contains(self, identity: PieceType) -> bool {
        self.count(identity) != 0
    }

    /// Whether there are no identities.
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// The number of identities.
    #[inline]
    pub const fn size(self) -> u32 {
        // Add up neighboring counts, then all of them in the top byte.
        let pairs = (self.0 & 0x0F0F_0F0F) + (self.0 >> BITS & 0x0F0F_0F0F);
        pairs.wrapping_mul(0x0101_0101) >> 24
    }

    /// The number of different identities.
    #[inline]
    pub const fn distinct(self) -> u32 {
        ((self.0 | self.0 >> 1 | self.0 >> 2 | self.0 >> 3) & LOW_BITS).count_ones()
    }

    /// Adds an identity.
    #[inline]
    pub const fn add(&mut self, identity: PieceType) {
        debug_assert!(self.count(identity) < COUNT);
        self.0 += 1 << shift(identity);
    }

    /// Removes an identity, which has to be in the pool.
    #[inline]
    pub const fn remove(&mut self, identity: PieceType) {
        debug_assert!(self.contains(identity));
        self.0 = self.0.wrapping_sub(1 << shift(identity));
    }

    /// The identities and how many there are of each, in the order `A E H R C S`.
    #[inline]
    pub fn iter(self) -> impl Iterator<Item = (PieceType, u32)> {
        let counts = PieceType::IDENTITIES.into_iter().map(move |t| (t, self.count(t)));
        counts.filter(|&(_, count)| count > 0)
    }

    /// The odds of every identity that a dark piece of the side can turn out to have. They are
    /// the same for each of its dark pieces (spec 8, theorem 2).
    pub fn odds(self) -> impl Iterator<Item = Odds> {
        let total = self.size();
        self.iter().map(move |(identity, count)| Odds { identity, count, total })
    }
}

/// Both sides' pools in one number, for a search: every reveal takes an identity out of one of
/// them, and the key of the next position is made of both. A processor that has just written one
/// half of a number waits before it can read the whole.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Pools(u64);

impl Pools {
    /// Red's pool and Black's.
    #[inline]
    pub const fn new([red, black]: [Pool; 2]) -> Pools {
        Pools(red.0 as u64 | (black.0 as u64) << 32)
    }

    /// The pool of `side`.
    #[inline]
    pub const fn of(self, side: Side) -> Pool {
        Pool((self.0 >> (32 * side.index())) as u32)
    }

    /// Removes an identity from the pool of `side`, which has to have it.
    #[inline]
    pub const fn remove(&mut self, side: Side, identity: PieceType) {
        debug_assert!(self.of(side).contains(identity));
        self.0 = self.0.wrapping_sub(1 << (32 * side.index() as u32 + shift(identity)));
    }

    /// What the pools add to the key of a position ([`Position::key`](crate::Position::key)).
    #[inline]
    pub const fn key(self) -> u64 {
        mix64(self.0)
    }
}

impl FromIterator<PieceType> for Pool {
    fn from_iter<I: IntoIterator<Item = PieceType>>(identities: I) -> Pool {
        let mut pool = Pool::EMPTY;
        identities.into_iter().for_each(|identity| pool.add(identity));
        pool
    }
}

impl fmt::Debug for Pool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Pool(")?;
        for (identity, count) in self.iter() {
            write!(f, "{}{count}", identity.letter())?;
        }
        f.write_str(")")
    }
}

/// How likely a dark piece is to turn out to have an identity: `count` in `total`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Odds {
    /// The identity.
    pub identity: PieceType,
    /// How many of the identities in the pool it is.
    pub count: u32,
    /// The size of the pool.
    pub total: u32,
}

impl Odds {
    /// The odds as a probability.
    pub fn probability(&self) -> f64 {
        f64::from(self.count) / f64::from(self.total)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pools_count_identities() {
        assert_eq!((Pool::FULL.size(), Pool::FULL.distinct()), (15, 6));
        assert_eq!((Pool::EMPTY.size(), Pool::EMPTY.distinct()), (0, 0));
        assert_eq!(Pool::FULL.count(PieceType::General), 0);
        for identity in PieceType::IDENTITIES {
            assert_eq!(Pool::FULL.count(identity), u32::from(identity.owned()));
        }
        let mut pool = Pool::FULL;
        let mut size = 15;
        for identity in PieceType::IDENTITIES {
            for left in (0..u32::from(identity.owned())).rev() {
                pool.remove(identity);
                size -= 1;
                assert_eq!((pool.count(identity), pool.size()), (left, size));
                assert_eq!(pool.contains(identity), left > 0);
                assert_eq!(pool.distinct() as usize, pool.iter().count());
                assert_eq!(pool.iter().map(|(_, count)| count).sum::<u32>(), size);
            }
        }
        assert!(pool.is_empty());
        let refilled: Pool = Pool::FULL
            .iter()
            .flat_map(|(identity, count)| core::iter::repeat_n(identity, count as usize))
            .collect();
        assert_eq!(refilled, Pool::FULL);
        assert_eq!(format!("{refilled:?}"), "Pool(A2E2H2R2C2S5)");
    }

    #[test]
    fn two_pools_in_one_number_stay_apart() {
        let mut apart = [Pool::FULL; 2];
        let mut together = Pools::new(apart);
        for side in Side::ALL {
            for identity in PieceType::IDENTITIES {
                let key = together.key();
                apart[side.index()].remove(identity);
                together.remove(side, identity);
                assert_eq!(together, Pools::new(apart));
                assert_eq!(Side::ALL.map(|side| together.of(side)), apart);
                assert_ne!(together.key(), key);
            }
        }
    }

    #[test]
    fn odds_are_counts_over_the_size_of_the_pool() {
        let odds: Vec<Odds> = Pool::FULL.odds().collect();
        assert_eq!(odds.len(), 6);
        assert_eq!(odds[5], Odds { identity: PieceType::Soldier, count: 5, total: 15 });
        assert!((odds.iter().map(Odds::probability).sum::<f64>() - 1.0).abs() < 1e-12);
    }
}
