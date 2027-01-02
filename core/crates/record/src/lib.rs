//! Jieqi (揭棋) game records, JGR, as defined by
//! [jieqi-standard](https://github.com/jun-cui/jieqi-apps/tree/main/standard) (spec 5).
//!
//! A [`Record`] is read from text with [`str::parse`], checked and replayed with
//! [`Record::replay`], made narrower with [`Record::redacted`] and written with
//! [`Record::to_jgr`] or, as a line of a collection, [`Record::to_jgrl`].
//!
//! ```
//! use jieqi_game::{Game, Position, Ruleset, View};
//! use jieqi_record::Record;
//! use jieqi_shuffle::{Salt, SealedShuffle};
//!
//! let start = Position::start();
//! let shuffle = SealedShuffle::seeded(&start, "demo", Salt::new([7; 32]))?;
//! let mut game = Game::with_layout(start, shuffle.layout().clone(), Ruleset::JIEQI)?;
//! game.play("h2h9".parse()?)?;
//!
//! let record = Record::new(&game, View::Arbiter).with_shuffle(&shuffle);
//! assert_eq!(record.moves[0].to_string(), "h2h9=S:A");
//! let public = record.redacted(View::Public).expect("a narrower view");
//! assert_eq!(public.moves[0].to_string(), "h2h9=S:?");
//! assert_eq!(public.to_jgr().parse::<Record>()?.replay()?.moves().len(), 1);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
#![forbid(unsafe_code)]

mod error;
mod json;
mod record;
mod replay;

pub use error::RecordError;
pub use record::{Annotation, Record, RecordResult, Shuffle};
