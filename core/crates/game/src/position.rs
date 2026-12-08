//! Positions: the board together with what their holder knows (spec 3).

use core::fmt;
use core::hash::{Hash, Hasher};

use jieqi_board::{Board, BoardError, Move, PieceType, Side, Undo};

use crate::move_code::{Disclosure, MoveCode};
use crate::pool::Pool;

/// The number of moves without a capture after which the game is drawn, the natural move
/// limit (自然限着, rule 8.3).
pub const MOVE_LIMIT: u32 = 120;

/// The last round a position can be in, which no game comes close to.
pub const MAX_ROUND: u64 = (1 << 53) - 1;

/// A position (局面): the board, what its holder knows about the hidden pieces of each side,
/// and the two counters.
///
/// A position never holds the identities of dark pieces. Those are in a
/// [`Layout`](crate::Layout), which is kept apart, so a position can be shown to anyone who is
/// entitled to its pools.
#[derive(Clone, PartialEq, Eq)]
pub struct Position {
    board: Board,
    pools: [Pool; 2],
    limit_count: u32,
    round: u64,
}

/// What [`Position::unmake_move`] needs to take a move back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PositionUndo {
    board: Undo,
    pools: [Pool; 2],
    limit_count: u32,
}

impl PositionUndo {
    /// What the board needs to take the move back.
    #[inline]
    pub const fn board(&self) -> Undo {
        self.board
    }
}

impl Position {
    /// The position at the start of a game.
    pub fn start() -> Position {
        Position { board: Board::start(), pools: [Pool::FULL; 2], limit_count: 0, round: 1 }
    }

    /// The position with these pools, Red's first, and these counters, if it is valid
    /// (spec 3, section 5).
    pub fn new(
        board: Board,
        pools: [Pool; 2],
        limit_count: u32,
        round: u64,
    ) -> Result<Position, PositionError> {
        let position = Position { board, pools, limit_count, round };
        let waiting = position.turn().opponent();
        if position.board.is_under_jiang(waiting) {
            return Err(PositionError::Board(BoardError::UnderJiang(waiting)));
        }
        for side in Side::ALL {
            let (pool, own) = (position.pool(side), position.board.side(side));
            for identity in PieceType::IDENTITIES {
                let revealed = (own & position.board.movers(identity)).minus(position.board.dark());
                if revealed.count() + pool.count(identity) > u32::from(identity.owned()) {
                    return Err(PositionError::TooMany(side, identity));
                }
            }
            if pool.size() < position.dark_count(side) {
                return Err(PositionError::PoolTooSmall(side));
            }
        }
        if limit_count > MOVE_LIMIT {
            return Err(PositionError::LimitCount);
        }
        if !(1..=MAX_ROUND).contains(&round) {
            return Err(PositionError::Round);
        }
        Ok(position)
    }

    /// The board.
    #[inline]
    pub const fn board(&self) -> &Board {
        &self.board
    }

    /// Confines revealed Advisors and Elephants as the `confined` modifier says (rule 11), or
    /// frees them. [`Game`](crate::Game) sets this from its ruleset.
    #[inline]
    pub fn set_confined(&mut self, confined: bool) {
        self.board.set_confined(confined);
    }

    /// The side to move.
    #[inline]
    pub const fn turn(&self) -> Side {
        self.board.turn()
    }

    /// The pool of `side`.
    #[inline]
    pub const fn pool(&self, side: Side) -> Pool {
        self.pools[side.index()]
    }

    /// Both pools, Red's first.
    #[inline]
    pub const fn pools(&self) -> [Pool; 2] {
        self.pools
    }

    /// The number of moves since the last capture (rule 8.3).
    #[inline]
    pub const fn limit_count(&self) -> u32 {
        self.limit_count
    }

    /// The round (回合), from 1 up.
    #[inline]
    pub const fn round(&self) -> u64 {
        self.round
    }

    /// The number of `side`'s dark pieces on the board.
    #[inline]
    pub fn dark_count(&self, side: Side) -> u32 {
        (self.board.dark() & self.board.side(side)).count()
    }

    /// The number of `side`'s captured dark pieces whose identity the holder does not know.
    #[inline]
    pub fn unknown_captured(&self, side: Side) -> u32 {
        self.pool(side).size() - self.dark_count(side)
    }

    /// A key of everything that makes two positions the same (rule 9.1): the board, the side
    /// to move and the pools.
    #[inline]
    pub const fn key(&self) -> u64 {
        // The finalizer of SplitMix64 spreads the pools over the key.
        let mut z = (self.pools[0].bits() as u64) | (self.pools[1].bits() as u64) << 32;
        z = (z ^ z >> 30).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ z >> 27).wrapping_mul(0x94D0_49BB_1331_11EB);
        self.board.key() ^ z ^ z >> 31
    }

    /// Checks a move code against the position (spec 4, section 2.3): the move is legal, the
    /// suffixes are there exactly where they are needed, and the identities are still in their
    /// pools.
    pub fn validate(&self, code: MoveCode) -> Result<(), MoveError> {
        if !self.board.is_legal(code.mv) {
            return Err(MoveError::Illegal(code.mv));
        }
        let pool = self.pool(self.turn());
        match (self.board.is_dark(code.mv.from()), code.reveal) {
            (true, None) => return Err(MoveError::NoReveal),
            (false, Some(_)) => return Err(MoveError::NotDark),
            (true, Some(identity)) if !pool.contains(identity) => {
                return Err(MoveError::RevealNotInPool(identity));
            }
            _ => {}
        }
        let pool = self.pool(self.turn().opponent());
        match (self.board.is_dark(code.mv.to()), code.disclosure) {
            (true, None) => Err(MoveError::NoDisclosure),
            (false, Some(_)) => Err(MoveError::NotDarkCapture),
            (true, Some(Disclosure::Told(identity))) if !pool.contains(identity) => {
                Err(MoveError::DisclosureNotInPool(identity))
            }
            _ => Ok(()),
        }
    }

    /// Makes the move of a code, if the code passes [`Position::validate`].
    pub fn play(&mut self, code: MoveCode) -> Result<PositionUndo, MoveError> {
        self.validate(code)?;
        Ok(self.make_move(code.mv, code.reveal, code.told()))
    }

    /// Makes a move without checking it. `reveal` is the identity of the moving piece if it is
    /// dark, and `told` that of the captured piece if it is dark and the holder of the position
    /// is told.
    ///
    /// # Panics
    /// If there is no piece to move, or if a dark piece moves and `reveal` is `None`.
    #[inline]
    pub fn make_move(
        &mut self,
        mv: Move,
        reveal: Option<PieceType>,
        told: Option<PieceType>,
    ) -> PositionUndo {
        let us = self.turn();
        let (pools, limit_count) = (self.pools, self.limit_count);
        let board = self.board.make_move(mv, reveal);
        if let Some(identity) = reveal
            && board.is_reveal()
        {
            self.pools[us.index()].remove(identity);
        }
        if let Some(identity) = told {
            debug_assert!(board.captured().is_some_and(|piece| piece.is_dark()));
            self.pools[us.opponent().index()].remove(identity);
        }
        // Only a capture resets the natural move limit (rule 8.3); a reveal does not.
        self.limit_count = if board.captured().is_some() { 0 } else { limit_count + 1 };
        self.round += us.index() as u64;
        PositionUndo { board, pools, limit_count }
    }

    /// Takes back the last move made, from what making it returned.
    #[inline]
    pub fn unmake_move(&mut self, undo: PositionUndo) {
        self.board.unmake_move(undo.board);
        self.pools = undo.pools;
        self.limit_count = undo.limit_count;
        self.round -= self.turn().index() as u64;
    }

    /// The same position as someone with other pools knows it.
    pub(crate) fn with_pools(&self, pools: [Pool; 2]) -> Position {
        Position { pools, ..self.clone() }
    }
}

impl Hash for Position {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u64(self.key());
    }
}

impl fmt::Debug for Position {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Position({self})")
    }
}

/// Why a position is not valid (spec 3, section 5).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PositionError {
    /// The board is not valid.
    Board(BoardError),
    /// A side has more pieces of a type, revealed ones and those in its pool, than it owns.
    TooMany(Side, PieceType),
    /// A side has more dark pieces than its pool has identities.
    PoolTooSmall(Side),
    /// The limit count is more than 120.
    LimitCount,
    /// The round is out of range.
    Round,
}

impl From<BoardError> for PositionError {
    fn from(error: BoardError) -> PositionError {
        PositionError::Board(error)
    }
}

impl fmt::Display for PositionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            PositionError::Board(error) => error.fmt(f),
            PositionError::TooMany(side, identity) => {
                let owned = identity.owned();
                write!(f, "{side} has more than {owned} {identity}s on the board and in its pool")
            }
            PositionError::PoolTooSmall(side) => {
                write!(f, "the {side} pool holds fewer identities than {side} has dark pieces")
            }
            PositionError::LimitCount => write!(f, "the limit count is more than {MOVE_LIMIT}"),
            PositionError::Round => write!(f, "the round is not from 1 to {MAX_ROUND}"),
        }
    }
}

impl core::error::Error for PositionError {}

/// Why a move code does not fit a position (spec 4, section 2.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoveError {
    /// The move is not legal.
    Illegal(Move),
    /// A dark piece moves, but the code does not say what it is revealed as.
    NoReveal,
    /// The code says what the moving piece is revealed as, but it is not dark.
    NotDark,
    /// The moving piece cannot be this, because it is not in the pool.
    RevealNotInPool(PieceType),
    /// A dark piece is captured, but the code has no capture disclosure.
    NoDisclosure,
    /// The code has a capture disclosure, but no dark piece is captured.
    NotDarkCapture,
    /// The captured piece cannot be this, because it is not in the pool.
    DisclosureNotInPool(PieceType),
}

impl fmt::Display for MoveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MoveError::Illegal(mv) => write!(f, "{mv} is not legal"),
            MoveError::NoReveal => {
                f.write_str("a dark piece moves, so the code must give its reveal")
            }
            MoveError::NotDark => {
                f.write_str("the moving piece is not dark, so there is no reveal")
            }
            MoveError::RevealNotInPool(identity) => {
                write!(f, "the piece cannot be revealed as {identity}: none is left in the pool")
            }
            MoveError::NoDisclosure => {
                f.write_str("a dark piece is captured, so the code must give its identity or ?")
            }
            MoveError::NotDarkCapture => {
                f.write_str("no dark piece is captured, so there is no capture disclosure")
            }
            MoveError::DisclosureNotInPool(identity) => {
                write!(f, "the captured piece cannot be {identity}: none is left in the pool")
            }
        }
    }
}

impl core::error::Error for MoveError {}

#[cfg(test)]
mod tests {
    use super::*;

    fn position(text: &str) -> Position {
        text.parse().unwrap_or_else(|error| panic!("{text}: {error}"))
    }

    fn code(text: &str) -> MoveCode {
        text.parse().unwrap()
    }

    #[test]
    fn moves_update_the_pools_and_the_counters() {
        let mut p = Position::start();
        let mut undos = Vec::new();
        for (text, expected) in [
            (
                "e0e1",
                "xxxxgxxxx/9/1x5x1/x1x1x1x1x/9/9/X1X1X1X1X/1X5X1/4G4/XXXX1XXXX b A2E2H2R2C2S5 a2e2h2r2c2s5 1 1",
            ),
            (
                "e9e8",
                "xxxx1xxxx/4g4/1x5x1/x1x1x1x1x/9/9/X1X1X1X1X/1X5X1/4G4/XXXX1XXXX r A2E2H2R2C2S5 a2e2h2r2c2s5 2 2",
            ),
            // A reveal does not reset the limit count; the capture after it does.
            (
                "h2e2=C",
                "xxxx1xxxx/4g4/1x5x1/x1x1x1x1x/9/9/X1X1X1X1X/1X2C4/4G4/XXXX1XXXX b A2E2H2R2C1S5 a2e2h2r2c2s5 3 2",
            ),
            (
                "b7b0=C:?",
                "xxxx1xxxx/4g4/7x1/x1x1x1x1x/9/9/X1X1X1X1X/1X2C4/4G4/XcXX1XXXX r A2E2H2R2C1S5 a2e2h2r2c1s5 0 3",
            ),
        ] {
            undos.push((p.clone(), p.play(code(text)).unwrap()));
            assert_eq!(p.to_string(), expected);
            assert_eq!(p.key(), position(expected).key());
        }
        assert_eq!((p.dark_count(Side::Red), p.unknown_captured(Side::Red)), (13, 1));
        for (before, undo) in undos.into_iter().rev() {
            p.unmake_move(undo);
            assert_eq!((p.key(), &p), (before.key(), &before));
        }

        // Told that the piece it took was a Horse, Black knows more than a spectator.
        let mut told = Position::start();
        for text in ["h2e2=C", "b7b0=C:H"] {
            told.play(code(text)).unwrap();
        }
        assert_eq!(told.pool(Side::Red).count(PieceType::Horse), 1);
        assert_eq!(told.unknown_captured(Side::Red), 0);
        let mut untold = Position::start();
        for text in ["h2e2=C", "b7b0=C:?"] {
            untold.play(code(text)).unwrap();
        }
        assert_eq!(told.board(), untold.board());
        assert_ne!(told.key(), untold.key());
    }

    #[test]
    fn codes_have_to_fit_the_position() {
        let p = Position::start();
        let error = |p: &Position, text: &str| p.validate(code(text)).unwrap_err();
        assert_eq!(error(&p, "h2h8=C"), MoveError::Illegal(code("h2h8").mv));
        assert_eq!(error(&p, "h7e7=C"), MoveError::Illegal(code("h7e7").mv));
        assert_eq!(error(&p, "h2e2"), MoveError::NoReveal);
        assert_eq!(error(&p, "e0e1=C"), MoveError::NotDark);
        assert_eq!(error(&p, "h2h9=C"), MoveError::NoDisclosure);
        assert_eq!(error(&p, "h2e2=C:H"), MoveError::NotDarkCapture);
        assert_eq!(p.validate(code("h2h9=C:?")), Ok(()));
        assert_eq!(p.validate(code("h2h9=C:R")), Ok(()));
        let mut p = p;
        for text in ["h2e2=C", "e6e5=S", "b2b4=C", "a6a5=S"] {
            p.play(code(text)).unwrap();
        }
        assert_eq!(error(&p, "a3a4=C"), MoveError::RevealNotInPool(PieceType::Cannon));
        let p = position("3g5/9/9/x8/9/9/9/9/9/R3G4 r - r1 0 1");
        assert_eq!(error(&p, "a0a6:C"), MoveError::DisclosureNotInPool(PieceType::Cannon));
        assert_eq!(p.validate(code("a0a6:R")), Ok(()));
    }

    #[test]
    fn a_side_cannot_pass_under_jiang() {
        let mut board = position("R3g4/9/9/9/9/9/9/9/9/3G5 b - - 0 1").board().clone();
        board.pass();
        let error = Position::new(board, [Pool::EMPTY; 2], 0, 1);
        assert_eq!(error, Err(PositionError::Board(BoardError::UnderJiang(Side::Black))));
    }

    #[test]
    fn invalid_positions_are_rejected() {
        let error = |text: &str| match text.parse::<Position>() {
            Err(crate::JpsError::Invalid(error)) => error,
            other => panic!("{text}: {other:?}"),
        };
        let board = |error| PositionError::Board(error);
        assert_eq!(
            error("9/9/9/9/9/9/9/9/9/4G4 r - - 0 1"),
            board(BoardError::Generals(Side::Black))
        );
        assert_eq!(
            error("3g5/9/9/9/9/9/9/9/9/R3G4 r R2 - 0 1"),
            PositionError::TooMany(Side::Red, PieceType::Chariot)
        );
        assert_eq!(
            error("3g5/9/9/9/9/9/9/9/9/X3G4 r - - 0 1"),
            PositionError::PoolTooSmall(Side::Red)
        );
        assert_eq!(error("5g3/9/9/9/9/9/S8/9/9/3G5 r - - 121 70"), PositionError::LimitCount);
        assert_eq!(error("5g3/9/9/9/9/9/S8/9/9/3G5 r - - 0 0"), PositionError::Round);
        assert_eq!(
            error("5g3/9/9/9/9/9/S8/9/9/3G5 r - - 0 9007199254740992"),
            PositionError::Round
        );
    }
}
