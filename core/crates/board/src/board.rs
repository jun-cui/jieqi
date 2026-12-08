//! The board: setting it up, reading it, making and unmaking moves.

use core::fmt;
use core::hash::{Hash, Hasher};

use crate::attacks::{
    advisor_attacks, cannon_attacks, chariot_attacks, elephant_attacks, far_side, general_attacks,
    horse_attackers, palace, soldier_attackers,
};
use crate::bitboard::Bitboard;
use crate::code::Code;
use crate::moves::Move;
use crate::piece::{Piece, PieceType, Side};
use crate::point::Point;
use crate::zobrist;

/// The public part of a position: what stands on each point, and which side is to move.
///
/// A board holds no hidden information. It knows where the dark pieces are and what role each
/// has, which is all that legality depends on (rule 6.4), but not their identities. Whoever
/// makes a move with a dark piece says what it is revealed as.
#[derive(Clone)]
pub struct Board {
    /// The pieces of each side.
    sides: [Bitboard; 2],
    /// The pieces by the type they move as, which for a dark piece is its role. The eighth
    /// slot, that of an empty point, stays empty; with it any code can index the array.
    types: [Bitboard; 8],
    dark: Bitboard,
    codes: [Code; Point::COUNT],
    generals: [Point; 2],
    turn: Side,
    key: u64,
    /// Revealed Advisors stay in their palace and revealed Elephants on their own side of the
    /// river, as under the `confined` modifier (rule 11).
    confined: bool,
}

/// What [`Board::unmake_move`] needs to take a move back.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Undo {
    key: u64,
    mv: Move,
    moved: Code,
    captured: Code,
}

impl Undo {
    /// The move that was made.
    #[inline(always)]
    pub const fn mv(&self) -> Move {
        self.mv
    }

    /// The key of the board before the move.
    #[inline(always)]
    pub const fn key(&self) -> u64 {
        self.key
    }

    /// Whether the move revealed a dark piece.
    #[inline(always)]
    pub const fn is_reveal(&self) -> bool {
        self.moved.is_dark()
    }

    /// The piece that was captured.
    #[inline(always)]
    pub const fn captured(&self) -> Option<Piece> {
        self.captured.piece()
    }

    /// Whether the move was irreversible: a capture or a reveal (rule 9.2).
    #[inline(always)]
    pub const fn is_irreversible(&self) -> bool {
        self.moved.is_dark() || !self.captured.is_empty()
    }
}

impl fmt::Debug for Undo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Undo({})", self.mv)
    }
}

/// Why pieces do not make up a board that can be played on (spec 3, section 5).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoardError {
    /// A side does not have exactly one General.
    Generals(Side),
    /// A General stands outside its palace.
    OutsidePalace(Side),
    /// A dark piece stands on a point that is not one of its side's dark starting points.
    DarkPiece(Point),
    /// A side has more revealed pieces of a type than it owns.
    TooMany(Side, PieceType),
    /// The side that is not to move is under jiang, or the Generals face each other.
    UnderJiang(Side),
}

impl fmt::Display for BoardError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            BoardError::Generals(side) => write!(f, "{side} must have exactly one General"),
            BoardError::OutsidePalace(side) => {
                write!(f, "the {side} General is outside its palace")
            }
            BoardError::DarkPiece(point) => {
                write!(f, "the dark piece on {point} is not on one of its side's starting points")
            }
            BoardError::TooMany(side, piece_type) => {
                write!(f, "{side} has more than {} revealed {piece_type}s", piece_type.owned())
            }
            BoardError::UnderJiang(side) => write!(
                f,
                "{side} is not to move, but its General is under jiang or faces the other General"
            ),
        }
    }
}

impl core::error::Error for BoardError {}

impl Board {
    /// The board at the start of a game (rule 2).
    pub fn start() -> Board {
        let mut pieces = [None; Point::COUNT];
        for point in Point::all() {
            pieces[point.index()] = match point.role() {
                Some((side, PieceType::General)) => Some(Piece::Revealed(side, PieceType::General)),
                Some((side, _)) => Some(Piece::Dark(side)),
                None => None,
            };
        }
        Board::new(&pieces, Side::Red).expect("the starting position is valid")
    }

    /// The board with these pieces, indexed by point, and with `turn` to move.
    pub fn new(pieces: &[Option<Piece>; Point::COUNT], turn: Side) -> Result<Board, BoardError> {
        let mut board = Board {
            sides: [Bitboard::EMPTY; 2],
            types: [Bitboard::EMPTY; 8],
            dark: Bitboard::EMPTY,
            codes: [Code::EMPTY; Point::COUNT],
            generals: [const { Point::from_index(0).unwrap() }; 2],
            turn,
            key: if turn == Side::Black { zobrist::BLACK_TO_MOVE } else { 0 },
            confined: false,
        };
        let mut revealed = [[0u8; PieceType::COUNT]; 2];
        for point in Point::all() {
            let Some(piece) = pieces[point.index()] else { continue };
            let side = piece.side();
            let code = match piece {
                Piece::Dark(_) => {
                    let role = point.dark_role(side).ok_or(BoardError::DarkPiece(point))?;
                    board.dark |= Bitboard::of(point);
                    Code::dark(side, role)
                }
                Piece::Revealed(_, piece_type) => {
                    revealed[side.index()][piece_type.index()] += 1;
                    if piece_type == PieceType::General {
                        board.generals[side.index()] = point;
                    }
                    Code::revealed(side, piece_type)
                }
            };
            board.codes[point.index()] = code;
            board.sides[side.index()] |= Bitboard::of(point);
            board.types[code.slot()] |= Bitboard::of(point);
            board.key ^= zobrist::key(code, point);
        }
        for side in Side::ALL {
            let revealed = &revealed[side.index()];
            if revealed[PieceType::General.index()] != 1 {
                return Err(BoardError::Generals(side));
            }
            if !palace(side).contains(board.general(side)) {
                return Err(BoardError::OutsidePalace(side));
            }
            if let Some(&piece_type) =
                PieceType::ALL.iter().find(|t| revealed[t.index()] > t.owned())
            {
                return Err(BoardError::TooMany(side, piece_type));
            }
        }
        if board.is_under_jiang(turn.opponent()) {
            return Err(BoardError::UnderJiang(turn.opponent()));
        }
        Ok(board)
    }

    /// The side to move.
    #[inline(always)]
    pub const fn turn(&self) -> Side {
        self.turn
    }

    /// A Zobrist key of everything the board holds, kept up to date by every move. Boards that
    /// are equal have the same key.
    #[inline(always)]
    pub const fn key(&self) -> u64 {
        self.key
    }

    /// The points that hold a piece.
    #[inline(always)]
    pub fn occupied(&self) -> Bitboard {
        self.sides[0] | self.sides[1]
    }

    /// The pieces of `side`.
    #[inline(always)]
    pub const fn side(&self, side: Side) -> Bitboard {
        self.sides[side.index()]
    }

    /// The dark pieces of both sides.
    #[inline(always)]
    pub const fn dark(&self) -> Bitboard {
        self.dark
    }

    /// The pieces of both sides that move as `piece_type`: revealed pieces of that type and
    /// dark pieces in that role.
    #[inline(always)]
    pub const fn movers(&self, piece_type: PieceType) -> Bitboard {
        self.types[piece_type.index()]
    }

    /// The point of `side`'s General.
    #[inline(always)]
    pub const fn general(&self, side: Side) -> Point {
        self.generals[side.index()]
    }

    /// The piece on `point`.
    #[inline(always)]
    pub const fn piece(&self, point: Point) -> Option<Piece> {
        self.codes[point.index()].piece()
    }

    /// Whether there is a dark piece on `point`.
    #[inline(always)]
    pub const fn is_dark(&self, point: Point) -> bool {
        self.codes[point.index()].is_dark()
    }

    /// The type the piece on `point` moves as: its identity, or its role while it is dark.
    #[inline(always)]
    pub const fn moves_as(&self, point: Point) -> Option<PieceType> {
        self.codes[point.index()].moves_as()
    }

    #[inline(always)]
    pub(crate) const fn code(&self, point: Point) -> Code {
        self.codes[point.index()]
    }

    /// Whether revealed Advisors stay in their palace and revealed Elephants on their own side
    /// of the river, as under the `confined` modifier (rule 11). Dark pieces in those roles
    /// always do (rule 3.3).
    #[inline(always)]
    pub const fn confined(&self) -> bool {
        self.confined
    }

    /// Confines revealed Advisors and Elephants (the `confined` modifier), or frees them
    /// (rules 4.2 and 4.3). A game sets this from its ruleset; moves keep it.
    #[inline]
    pub fn set_confined(&mut self, confined: bool) {
        self.confined = confined;
    }

    /// The pieces of both sides that move as `piece_type` and can reach the other side's
    /// palace: under the `confined` modifier no Advisor or Elephant can.
    #[inline(always)]
    pub(crate) fn far_movers(&self, piece_type: PieceType) -> Bitboard {
        if self.confined { Bitboard::EMPTY } else { self.movers(piece_type) }
    }

    /// The pieces of `side` that could capture on `point` under the movement rules (3 to 5) if
    /// exactly the points of `occupied` held pieces.
    #[inline]
    pub fn attackers(&self, point: Point, side: Side, occupied: Bitboard) -> Bitboard {
        let mut advisors = self.movers(PieceType::Advisor);
        if !palace(side).contains(point) {
            // In the Advisor role, a dark piece is confined to the palace, and under the
            // `confined` modifier a revealed one too.
            advisors = if self.confined { Bitboard::EMPTY } else { advisors.minus(self.dark) };
        }
        let mut elephants = self.movers(PieceType::Elephant);
        if self.confined && far_side(side).contains(point) {
            elephants = Bitboard::EMPTY;
        }
        ((chariot_attacks(point, occupied) & self.movers(PieceType::Chariot))
            | (cannon_attacks(point, occupied) & self.movers(PieceType::Cannon))
            | (horse_attackers(point, occupied) & self.movers(PieceType::Horse))
            | (elephant_attacks(point, occupied) & elephants)
            | (advisor_attacks(point) & advisors)
            | (soldier_attackers(side, point) & self.movers(PieceType::Soldier))
            | (general_attacks(point) & self.movers(PieceType::General)))
            & self.side(side)
    }

    /// Makes `mv`. If the moving piece is dark, it is revealed as `reveal`; for a revealed piece
    /// `reveal` is ignored.
    ///
    /// The move must be legal. Any other leaves the board in an unspecified state, though
    /// without breaking memory safety.
    ///
    /// # Panics
    /// If there is no piece to move, or if a dark piece moves and `reveal` is `None`.
    #[inline(always)]
    pub fn make_move(&mut self, mv: Move, reveal: Option<PieceType>) -> Undo {
        let (from, to) = (mv.from(), mv.to());
        let (us, them) = (self.turn, self.turn.opponent());
        let (moved, captured) = (self.code(from), self.code(to));
        let landed = moved.landed(reveal);
        if landed.is_empty() {
            cannot_move(from);
        }
        debug_assert!(moved.side() == us && (captured.is_empty() || captured.side() == them));
        debug_assert!(!moved.is_dark() || reveal != Some(PieceType::General));

        let undo = Undo { key: self.key, mv, moved, captured };
        let (from_bit, to_bit) = (Bitboard::of(from), Bitboard::of(to));

        self.sides[us.index()] ^= from_bit | to_bit;
        self.types[moved.slot()] ^= from_bit;
        self.types[landed.slot()] ^= to_bit;
        if !captured.is_empty() {
            self.sides[them.index()] ^= to_bit;
            self.types[captured.slot()] ^= to_bit;
        }
        // Neither point holds a dark piece after the move.
        self.dark = self.dark.minus(from_bit | to_bit);
        self.codes[from.index()] = Code::EMPTY;
        self.codes[to.index()] = landed;
        if landed.slot() == PieceType::General.index() {
            self.generals[us.index()] = to;
        }
        self.key ^= zobrist::BLACK_TO_MOVE
            ^ zobrist::key(moved, from)
            ^ zobrist::key(captured, to)
            ^ zobrist::key(landed, to);
        self.turn = them;
        undo
    }

    /// Takes back the last move made, from what making it returned.
    #[inline(always)]
    pub fn unmake_move(&mut self, undo: Undo) {
        let (from, to) = (undo.mv.from(), undo.mv.to());
        let (us, them) = (self.turn.opponent(), self.turn);
        let landed = self.code(to);
        let (from_bit, to_bit) = (Bitboard::of(from), Bitboard::of(to));

        self.sides[us.index()] ^= from_bit | to_bit;
        self.types[landed.slot()] ^= to_bit;
        self.types[undo.moved.slot()] ^= from_bit;
        if !undo.captured.is_empty() {
            self.sides[them.index()] ^= to_bit;
            self.types[undo.captured.slot()] ^= to_bit;
        }
        let dark = |code: Code, bit| if code.is_dark() { bit } else { Bitboard::EMPTY };
        self.dark |= dark(undo.moved, from_bit) | dark(undo.captured, to_bit);
        self.codes[from.index()] = undo.moved;
        self.codes[to.index()] = undo.captured;
        if landed.slot() == PieceType::General.index() {
            self.generals[us.index()] = from;
        }
        self.key = undo.key;
        self.turn = us;
    }

    /// Gives the turn to the other side, which no rule allows but a search may want. Doing it
    /// twice changes nothing.
    #[inline]
    pub fn pass(&mut self) {
        self.turn = self.turn.opponent();
        self.key ^= zobrist::BLACK_TO_MOVE;
    }
}

#[cold]
#[inline(never)]
fn cannot_move(point: Point) -> ! {
    panic!("no piece to move on {point}, or a dark piece that moves without a reveal")
}

impl PartialEq for Board {
    fn eq(&self, other: &Board) -> bool {
        // Everything else follows from these. `confined` is left out, as it is from the key: it
        // is a rule of the game, not part of the position.
        self.turn == other.turn && self.codes == other.codes
    }
}

impl Eq for Board {}

impl Hash for Board {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u64(self.key);
    }
}

impl fmt::Display for Board {
    /// Writes the board field of a position string (spec 3, section 3.1).
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for row in (0..Point::ROWS).rev() {
            let mut empty = 0;
            for column in 0..Point::COLUMNS {
                match self.piece(Point::new(column, row).expect("on the board")) {
                    Some(piece) => {
                        if empty > 0 {
                            write!(f, "{empty}")?;
                        }
                        empty = 0;
                        write!(f, "{}", piece.letter())?;
                    }
                    None => empty += 1,
                }
            }
            if empty > 0 {
                write!(f, "{empty}")?;
            }
            if row > 0 {
                f.write_str("/")?;
            }
        }
        Ok(())
    }
}

impl fmt::Debug for Board {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Board({self}, {} to move)", self.turn)
    }
}
