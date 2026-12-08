//! The position the search works on.
//!
//! [`jieqi_core::Position`] checks everything a position from outside has to satisfy. Inside the
//! search the moves are known to be legal, so this lighter copy keeps only what the search needs:
//! the board, the pools of the side whose view the search takes, and the limit count. It can also
//! pass, which the null-move heuristic needs and no rule allows.

use jieqi_core::{Board, Move, Piece, PieceType, Pool, Position, Side, Undo};

use jieqi_engine_kit::rng::mix64;

/// A board, the pools as the searching side knows them, and the limit count.
#[derive(Clone, PartialEq, Eq)]
pub struct Pos {
    board: Board,
    pools: [Pool; 2],
    limit: u32,
}

/// What [`Pos::unmake`] needs to take a move back.
#[derive(Clone, Copy, Debug)]
pub struct PosUndo {
    board: Undo,
    pools: [Pool; 2],
    limit: u32,
}

impl PosUndo {
    /// The board's part of it, which the repetition rules look at.
    #[inline]
    pub const fn board(&self) -> Undo {
        self.board
    }
}

impl Pos {
    /// The position as the search sees it.
    pub fn new(position: &Position) -> Pos {
        Pos::from_parts(position.board().clone(), position.pools(), position.limit_count())
    }

    /// A position from its parts, which the caller vouches for: unlike [`Position::new`] this
    /// checks nothing, so the pools have to fit the board.
    pub const fn from_parts(board: Board, pools: [Pool; 2], limit: u32) -> Pos {
        Pos { board, pools, limit }
    }

    /// The board.
    #[inline(always)]
    pub const fn board(&self) -> &Board {
        &self.board
    }

    /// The side to move.
    #[inline(always)]
    pub const fn turn(&self) -> Side {
        self.board.turn()
    }

    /// The pool of `side`.
    #[inline(always)]
    pub const fn pool(&self, side: Side) -> Pool {
        self.pools[side.index()]
    }

    /// Both pools, Red's first.
    #[inline(always)]
    pub const fn pools(&self) -> [Pool; 2] {
        self.pools
    }

    /// The limit count: moves since the last capture (rule 8.3).
    #[inline(always)]
    pub const fn limit(&self) -> u32 {
        self.limit
    }

    /// The number of pieces on the board.
    #[inline(always)]
    pub fn piece_count(&self) -> u32 {
        self.board.occupied().count()
    }

    /// The number of `side`'s dark pieces on the board.
    #[inline]
    pub fn dark_count(&self, side: Side) -> u32 {
        (self.board.dark() & self.board.side(side)).count()
    }

    /// A key of the board, the side to move and both pools (rule 9.1).
    #[inline(always)]
    pub fn key(&self) -> u64 {
        let pools = u64::from(self.pools[0].bits()) | u64::from(self.pools[1].bits()) << 32;
        self.board.key() ^ mix64(pools)
    }

    /// Makes a legal move. `reveal` is the identity of the moving piece if it is dark, and `told`
    /// that of the captured piece if it is dark and the searching side is to know it.
    #[inline(always)]
    pub fn make(
        &mut self,
        mv: Move,
        reveal: Option<PieceType>,
        told: Option<PieceType>,
    ) -> PosUndo {
        let us = self.turn();
        let (pools, limit) = (self.pools, self.limit);
        let undo = PosUndo { board: self.board.make_move(mv, reveal), pools, limit };
        if let Some(identity) = reveal
            && undo.board.is_reveal()
        {
            self.pools[us.index()].remove(identity);
        }
        if let Some(identity) = told {
            self.pools[us.opponent().index()].remove(identity);
        }
        // Only a capture resets the limit count (rule 8.3); a reveal does not.
        self.limit = if undo.board.captured().is_some() { 0 } else { self.limit + 1 };
        undo
    }

    /// Takes back the last move made.
    #[inline(always)]
    pub fn unmake(&mut self, undo: PosUndo) {
        self.board.unmake_move(undo.board);
        self.pools = undo.pools;
        self.limit = undo.limit;
    }

    /// Gives the turn to the other side. Doing it twice changes nothing.
    #[inline(always)]
    pub fn pass(&mut self) {
        self.board.pass();
    }

    /// Whether `side` has a piece that can give jiang from afar or a dark piece: a Chariot, a
    /// Cannon or a Horse. Without one, passing is a poor guide to the value of moving.
    #[inline]
    pub fn has_attackers(&self, side: Side) -> bool {
        let own = self.board.side(side);
        let heavy = self.board.movers(PieceType::Chariot)
            | self.board.movers(PieceType::Cannon)
            | self.board.movers(PieceType::Horse)
            | self.board.dark();
        (own & heavy).any()
    }

    /// The piece on the point a move leaves.
    #[inline(always)]
    pub fn mover(&self, mv: Move) -> Piece {
        self.board.piece(mv.from()).expect("a piece to move")
    }
}
