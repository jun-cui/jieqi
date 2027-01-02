//! The rules of Jieqi (揭棋), as defined by
//! [jieqi-standard](https://github.com/jun-cui/jieqi-apps/tree/main/standard), on bitboards.
//!
//! This crate gathers four smaller ones, which can also be used on their own:
//!
//! | crate           | feature   | contents                                                     |
//! |-----------------|-----------|--------------------------------------------------------------|
//! | `jieqi-board`   |           | points, pieces, bitboards, attack tables, legal moves, jiang |
//! | `jieqi-game`    |           | pools, positions, move codes, games, results, notation       |
//! | `jieqi-shuffle` | `shuffle` | layouts, seeds and commitments                               |
//! | `jieqi-record`  | `record`  | game records                                                 |
//!
//! The first two have no dependencies. `secure` adds shuffles from the operating system's
//! random source, and `serde` lets positions, move codes and other texts be read from and
//! written to JSON. `record` and `secure` are on by default.
#![forbid(unsafe_code)]

pub use jieqi_board::*;
pub use jieqi_game::*;
#[cfg(feature = "record")]
pub use jieqi_record::*;
#[cfg(feature = "shuffle")]
pub use jieqi_shuffle::*;
