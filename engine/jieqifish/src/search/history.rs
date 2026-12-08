//! What earlier searches learned about which moves tend to be good, for ordering moves.

use jieqi_core::{Move, Piece, Point, Side};

/// The largest magnitude a history entry reaches.
const MAX: i32 = 16_384;

/// A piece as the histories tell pieces apart: its side, and its type, or "dark" (whose role
/// the point already gives). 16 kinds.
#[inline(always)]
pub fn kind(piece: Piece) -> usize {
    match piece {
        Piece::Dark(side) => side.index() * 8 + 7,
        Piece::Revealed(side, piece_type) => side.index() * 8 + piece_type.index(),
    }
}

/// Moves a value toward `bonus`, more slowly the larger it already is.
#[inline(always)]
fn gravity(entry: &mut i16, bonus: i32) {
    let bonus = bonus.clamp(-MAX, MAX);
    let value = i32::from(*entry);
    *entry = (value + bonus - value * bonus.abs() / MAX) as i16;
}

/// All the histories of one search thread.
pub struct Histories {
    /// By side and move.
    butterfly: Vec<i16>,
    /// By moving piece kind, destination and captured piece kind.
    captures: Vec<i16>,
    /// By the previous move's piece kind and destination, then this move's.
    continuation: Vec<i16>,
    /// The move that refuted a move last time, by its piece kind and destination.
    counter: Vec<Option<Move>>,
}

const PIECE_TO: usize = 16 * Point::COUNT;

impl Default for Histories {
    fn default() -> Histories {
        Histories::new()
    }
}

impl Histories {
    /// Empty histories.
    pub fn new() -> Histories {
        Histories {
            butterfly: vec![0; 2 * Point::COUNT * Point::COUNT],
            captures: vec![0; PIECE_TO * 16],
            continuation: vec![0; PIECE_TO * PIECE_TO],
            counter: vec![None; PIECE_TO],
        }
    }

    /// Forgets everything.
    pub fn clear(&mut self) {
        self.butterfly.fill(0);
        self.captures.fill(0);
        self.continuation.fill(0);
        self.counter.fill(None);
    }

    /// Halves everything, between searches.
    pub fn age(&mut self) {
        for v in self.butterfly.iter_mut().chain(&mut self.captures).chain(&mut self.continuation) {
            *v /= 2;
        }
    }

    #[inline(always)]
    fn butterfly_index(side: Side, mv: Move) -> usize {
        (side.index() * Point::COUNT + mv.from().index()) * Point::COUNT + mv.to().index()
    }

    #[inline(always)]
    fn capture_index(piece: usize, to: Point, captured: usize) -> usize {
        piece_to((piece, to)) * 16 + captured
    }

    #[inline(always)]
    fn continuation_index(previous: (usize, Point), piece: usize, to: Point) -> usize {
        piece_to(previous) * PIECE_TO + piece_to((piece, to))
    }

    /// The history of a quiet move.
    #[inline(always)]
    pub fn quiet(&self, side: Side, mv: Move) -> i32 {
        i32::from(self.butterfly[Self::butterfly_index(side, mv)])
    }

    /// Updates the history of a quiet move.
    #[inline(always)]
    pub fn update_quiet(&mut self, side: Side, mv: Move, bonus: i32) {
        gravity(&mut self.butterfly[Self::butterfly_index(side, mv)], bonus);
    }

    /// The history of a capture.
    #[inline(always)]
    pub fn capture(&self, piece: usize, to: Point, captured: usize) -> i32 {
        i32::from(self.captures[Self::capture_index(piece, to, captured)])
    }

    /// Updates the history of a capture.
    #[inline(always)]
    pub fn update_capture(&mut self, piece: usize, to: Point, captured: usize, bonus: i32) {
        gravity(&mut self.captures[Self::capture_index(piece, to, captured)], bonus);
    }

    /// The continuation history of a move by `piece` to `to` after `previous`, a piece kind and
    /// destination.
    #[inline(always)]
    pub fn continuation(&self, previous: (usize, Point), piece: usize, to: Point) -> i32 {
        i32::from(self.continuation[Self::continuation_index(previous, piece, to)])
    }

    /// Updates a continuation history.
    #[inline(always)]
    pub fn update_continuation(
        &mut self,
        previous: (usize, Point),
        piece: usize,
        to: Point,
        bonus: i32,
    ) {
        gravity(&mut self.continuation[Self::continuation_index(previous, piece, to)], bonus);
    }

    /// The move that answered `previous` well last time.
    #[inline(always)]
    pub fn counter(&self, previous: (usize, Point)) -> Option<Move> {
        self.counter[piece_to(previous)]
    }

    /// Remembers the answer to `previous`.
    #[inline(always)]
    pub fn set_counter(&mut self, previous: (usize, Point), mv: Move) {
        self.counter[piece_to(previous)] = Some(mv);
    }
}

/// The index of a piece kind and a point among the `PIECE_TO` pairs.
#[inline(always)]
fn piece_to((piece, to): (usize, Point)) -> usize {
    piece * Point::COUNT + to.index()
}

/// The bonus for a move that caused a cutoff at `depth`.
#[inline(always)]
pub fn bonus(depth: i32) -> i32 {
    (16 * depth * depth + 32 * depth).min(1600)
}
