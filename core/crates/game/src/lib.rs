//! Jieqi (揭棋) positions, moves and games, as defined by
//! [jieqi-standard](https://github.com/jun-cui/jieqi-apps/tree/main/standard).
//!
//! * [`Position`] is a board with what its holder knows about the hidden pieces, the
//!   [`Pool`]s. It reads and writes position strings (JPS, spec 3).
//! * [`MoveCode`] is a move and what it revealed (spec 4).
//! * [`Game`] plays moves and ends by the rules, perpetual jiang and perpetual chase included
//!   (spec 1). With a [`Layout`] it is the arbiter's game.
//! * [`tree_count`] and its relatives test move generators (spec 8).
//! * [`traditional_notation`] shows moves to people (spec 4).
//!
//! ```
//! use jieqi_game::{Game, Position, Ruleset, View};
//!
//! // A game as a spectator sees it.
//! let mut game = Game::new(Position::start(), Ruleset::JIEQI);
//! for code in ["h2e2=C", "b7b0=C:?"] {
//!     game.play(code.parse()?)?;
//! }
//! let odds = game.position().pool(game.turn()).odds();
//! assert_eq!(odds.map(|odds| odds.total).max(), Some(14));
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
#![forbid(unsafe_code)]

mod game;
mod jps;
mod layout;
mod move_code;
mod notation;
mod pool;
mod position;
mod repetition;
mod result;
mod ruleset;
#[cfg(feature = "serde")]
mod serde;
mod tree_count;

pub use game::{Game, PlayError, Played, rule_result};
pub use jps::{Jps, JpsError};
pub use layout::{Layout, LayoutError};
pub use move_code::{Disclosure, MoveCode, MoveCodeError};
pub use notation::{Language, line_number, piece_name, traditional_notation};
pub use pool::{Odds, Pool, Pools};
pub use position::{MAX_ROUND, MOVE_LIMIT, MoveError, Position, PositionError, PositionUndo};
pub use repetition::{
    MoveKind, Verdict, cannot_change, forbidden, forbidden_moves, is_chase, repetition,
    repetition_result, span_verdict,
};
pub use result::{GameResult, Outcome, Reason, ResultError};
pub use ruleset::{Ruleset, RulesetError, View, ViewError};
pub use tree_count::{
    tree_count, tree_count_by_move, tree_count_by_move_with_layout, tree_count_with_layout,
};
