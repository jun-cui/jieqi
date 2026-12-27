//! The Jieqi (揭棋) board.
//!
//! This crate is the part of the rules that needs to be fast: points, pieces, bitboards,
//! attack tables, jiang and legal moves (spec 1, rules 1 to 6). It holds no hidden
//! information. Identities, pools, games and file formats are built on top of it, in the
//! `jieqi-game` crate and others.
//!
//! ```
//! use jieqi_board::{Board, MoveList, Moves, PieceType};
//!
//! let mut board = Board::start();
//! let mut moves = MoveList::new();
//! board.generate(Moves::All, &mut moves);
//! assert_eq!(moves.len(), 44);
//!
//! for &mv in &moves {
//!     // A dark piece is revealed when it moves. Here each turns out to be a Cannon.
//!     let reveal = board.is_dark(mv.from()).then_some(PieceType::Cannon);
//!     let undo = board.make_move(mv, reveal);
//!     // ... search ...
//!     board.unmake_move(undo);
//! }
//! ```

pub mod attacks;
mod bitboard;
mod board;
mod code;
mod movegen;
mod moves;
mod piece;
mod point;
mod safety;
mod splitmix;
#[cfg(test)]
mod tests;
mod zobrist;

pub use bitboard::{Bitboard, Points};
pub use board::{Board, BoardError, Undo};
pub use movegen::Moves;
pub use moves::{Move, MoveList};
pub use piece::{Piece, PieceType, Side};
pub use point::Point;
pub use safety::JiangPoints;
pub use splitmix::{mix64, splitmix64};
