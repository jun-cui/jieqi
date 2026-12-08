//! Sources of random words.

use core::fmt;

use sha2::{Digest, Sha256};

/// A source of uniformly random 32-bit words. Any closure that returns them is one.
pub trait Words {
    /// The next word.
    fn next_word(&mut self) -> u32;
}

impl<F: FnMut() -> u32> Words for F {
    fn next_word(&mut self) -> u32 {
        self()
    }
}

/// The stream of words that a seed produces (spec 6, section 3), for research, testing and
/// teaching.
#[derive(Clone)]
pub struct SeedStream {
    /// The hash of everything before the number of a block.
    prefix: Sha256,
    next_block: u32,
    block: [u8; 32],
    used: usize,
}

/// A seed has to be a non-empty string.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SeedError;

impl fmt::Display for SeedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a seed cannot be empty")
    }
}

impl core::error::Error for SeedError {}

impl SeedStream {
    /// The stream of `seed`.
    pub fn new(seed: &str) -> Result<SeedStream, SeedError> {
        if seed.is_empty() {
            return Err(SeedError);
        }
        let prefix = Sha256::new_with_prefix("jieqi-seed\n").chain_update(seed).chain_update("\n");
        Ok(SeedStream { prefix, next_block: 0, block: [0; 32], used: 32 })
    }
}

impl Words for SeedStream {
    fn next_word(&mut self) -> u32 {
        if self.used == self.block.len() {
            let block = self.prefix.clone().chain_update(self.next_block.to_be_bytes());
            self.block = block.finalize().into();
            self.next_block = self.next_block.wrapping_add(1);
            self.used = 0;
        }
        let word = &self.block[self.used..self.used + 4];
        self.used += 4;
        u32::from_be_bytes(word.try_into().expect("four bytes"))
    }
}

impl fmt::Debug for SeedStream {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("SeedStream")
    }
}

/// Words from the operating system's secure random source, for real games.
#[cfg(feature = "secure")]
#[derive(Default)]
pub struct SecureStream {
    words: Vec<u32>,
}

#[cfg(feature = "secure")]
impl SecureStream {
    /// A new stream.
    pub fn new() -> SecureStream {
        SecureStream::default()
    }
}

#[cfg(feature = "secure")]
impl Words for SecureStream {
    /// # Panics
    /// If the operating system has no random source.
    fn next_word(&mut self) -> u32 {
        if self.words.is_empty() {
            let mut bytes = [0; 256];
            getrandom::fill(&mut bytes).expect("a secure random source");
            let (words, _) = bytes.as_chunks();
            self.words.extend(words.iter().map(|&word| u32::from_ne_bytes(word)));
        }
        self.words.pop().expect("just filled")
    }
}

#[cfg(feature = "secure")]
impl fmt::Debug for SecureStream {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("SecureStream")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seed_streams_are_reproducible() {
        let words = |seed: &str| {
            let mut stream = SeedStream::new(seed).unwrap();
            [(); 20].map(|()| stream.next_word())
        };
        assert_eq!(words("demo")[..3], [4030844002, 1225583930, 3228918621]);
        assert_eq!(words("demo"), words("demo"));
        assert_ne!(words("demo"), words("Demo"));
        assert_eq!(SeedStream::new("").err(), Some(SeedError));
    }

    #[cfg(feature = "secure")]
    #[test]
    fn secure_streams_differ() {
        let words = || {
            let mut stream = SecureStream::new();
            (0..100).map(|_| stream.next_word()).collect::<Vec<_>>()
        };
        assert_ne!(words(), words());
    }
}
