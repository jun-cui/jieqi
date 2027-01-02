//! Shuffles, layouts and commitments for Jieqi (揭棋), as defined by
//! [jieqi-standard](https://github.com/jun-cui/jieqi-apps/tree/main/standard) (spec 6).
//!
//! * [`draw_layout`] draws a layout from a source of random words: a [`SecureStream`] in real
//!   games, a [`SeedStream`] in research. An engine can also use it with a source of its own to
//!   sample the hidden positions its side considers possible.
//! * [`SealedShuffle`] is a layout that the arbiter commits to before the game, so that anyone
//!   can check the game afterwards.
//! * [`LayoutNumbers`] name a layout of the starting position with two numbers.
//!
//! ```
//! use jieqi_game::Position;
//! use jieqi_shuffle::seeded_layout;
//!
//! let start = Position::start();
//! let layout = seeded_layout(&start, "demo")?;
//! assert_eq!(layout.letters(start.board()), "scsascassheerhrSESHASSSRCAECRH");
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
#![forbid(unsafe_code)]

mod draw;
mod hex;
mod numbers;
mod sealed;
mod stream;

#[cfg(feature = "secure")]
pub use draw::secure_layout;
pub use draw::{draw_layout, seeded_layout};
pub use hex::HexError;
pub use numbers::{ARRANGEMENTS, LayoutNumbers};
pub use sealed::{Commitment, Salt, SealedShuffle};
#[cfg(feature = "secure")]
pub use stream::SecureStream;
pub use stream::{SeedError, SeedStream, Words};
