//! What earlier searches learned: which moves tend to be good, for ordering moves, and how far
//! static evaluations tend to be off.

use jieqi_core::{Bitboard, Board, Move, Piece, PieceType, Point, Side};

use crate::score::Score;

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
    /// Quiet moves by side, by whether the point they leave and the one they reach are attacked,
    /// and by move: a move that saves a piece is another matter than the same move of a safe one.
    quiets: Vec<i16>,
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
            quiets: vec![0; 2 * 4 * Point::COUNT * Point::COUNT],
            captures: vec![0; PIECE_TO * 16],
            continuation: vec![0; PIECE_TO * PIECE_TO],
            counter: vec![None; PIECE_TO],
        }
    }

    /// Keeps this many percent of what the last search learned, for a new one.
    pub fn fade(&mut self, percent: i32) {
        for table in [&mut self.quiets, &mut self.captures, &mut self.continuation] {
            for entry in table.iter_mut() {
                *entry = (i32::from(*entry) * percent / 100) as i16;
            }
        }
    }

    /// Forgets everything.
    pub fn clear(&mut self) {
        self.quiets.fill(0);
        self.captures.fill(0);
        self.continuation.fill(0);
        self.counter.fill(None);
    }

    #[inline(always)]
    fn quiet_index(side: Side, mv: Move, attacked: Bitboard) -> usize {
        let (from, to) = (mv.from(), mv.to());
        let threats = 2 * usize::from(attacked.contains(from)) + usize::from(attacked.contains(to));
        ((side.index() * 4 + threats) * Point::COUNT + from.index()) * Point::COUNT + to.index()
    }

    #[inline(always)]
    fn capture_index(piece: usize, to: Point, captured: usize) -> usize {
        piece_to((piece, to)) * 16 + captured
    }

    #[inline(always)]
    fn continuation_index(previous: (usize, Point), piece: usize, to: Point) -> usize {
        piece_to(previous) * PIECE_TO + piece_to((piece, to))
    }

    /// The history of a quiet move where the other side attacks the points of `attacked`.
    #[inline(always)]
    pub fn quiet(&self, side: Side, mv: Move, attacked: Bitboard) -> i32 {
        i32::from(self.quiets[Self::quiet_index(side, mv, attacked)])
    }

    /// Updates the history of a quiet move.
    #[inline(always)]
    pub fn update_quiet(&mut self, side: Side, mv: Move, attacked: Bitboard, bonus: i32) {
        gravity(&mut self.quiets[Self::quiet_index(side, mv, attacked)], bonus);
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

/// How far off static evaluations have lately been, as the searches of the same positions found.
/// A position shares what is learned with those that are like it: of the same structure (the same
/// points held by Soldiers, Advisors, Elephants and dark pieces), with one side's Horses,
/// Chariots, Cannons and General on the same points, or reached by the same move.
pub struct Corrections {
    /// By side to move and a hash of the structure.
    structure: Vec<i16>,
    /// By whose pieces they are (the side to move's first), side to move, and a hash of where
    /// they stand.
    pieces: Vec<i16>,
    /// By the kind of the piece that made the last move, and where it went.
    moved: Vec<i16>,
}

/// How much each kind of correction counts, in percent.
#[derive(Clone, Copy)]
pub struct CorrectionWeights {
    /// That of the structure (the search's parameter `corr_structure`).
    pub structure: i32,
    /// That of each side's pieces (`corr_pieces`).
    pub pieces: i32,
    /// That of the last move (`corr_moved`).
    pub moved: i32,
}

/// Where a position's corrections are.
#[derive(Clone, Copy)]
pub struct CorrectionIndex {
    structure: usize,
    pieces: [usize; 2],
    moved: Option<usize>,
}

/// Hashes of sets of points have this many bits.
const HASH_BITS: u32 = 14;

/// Random odd numbers to hash sets of points with, two for each set.
static HASH_FACTORS: [[u64; 2]; 7] = {
    let mut factors = [[0; 2]; 7];
    let mut state = 0u64;
    let mut i = 0;
    while i < 14 {
        // SplitMix64.
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut x = state;
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        factors[i / 2][i % 2] = (x ^ (x >> 31)) | 1;
        i += 1;
    }
    factors
};

/// A hash of sets of points: a sum of independent products, which the processor works out side by
/// side.
#[inline(always)]
fn hash<const N: usize>(sets: [Bitboard; N]) -> usize {
    let mut sum = 0u64;
    for (points, [low, high]) in sets.into_iter().zip(&HASH_FACTORS) {
        sum = sum
            .wrapping_add(points.low().wrapping_mul(*low))
            .wrapping_add(points.high().wrapping_mul(*high));
    }
    (sum >> (64 - HASH_BITS)) as usize
}

impl Default for Corrections {
    fn default() -> Corrections {
        Corrections::new()
    }
}

impl Corrections {
    /// Entries count in this fraction of a point.
    const UNIT: i32 = 64;
    /// A single search counts as if it had found the evaluation at most this far off.
    const MOST: i32 = 256;

    /// None yet.
    pub fn new() -> Corrections {
        Corrections {
            structure: vec![0; 2 << HASH_BITS],
            pieces: vec![0; 4 << HASH_BITS],
            moved: vec![0; PIECE_TO],
        }
    }

    /// Forgets everything.
    pub fn clear(&mut self) {
        self.structure.fill(0);
        self.pieces.fill(0);
        self.moved.fill(0);
    }

    /// Where the corrections of a position are that `previous` led to, a piece kind and
    /// destination (none after a pass).
    #[inline(always)]
    pub fn index(board: &Board, us: Side, previous: Option<(usize, Point)>) -> CorrectionIndex {
        use PieceType::*;
        let (red, dark) = (board.side(Side::Red), board.dark());
        let [soldiers, advisors, elephants] = [Soldier, Advisor, Elephant].map(|t| board.movers(t));
        let of_red = [soldiers, advisors, elephants].map(|points| points & red);
        let structure =
            hash([dark, of_red[0], of_red[1], of_red[2], soldiers, advisors, elephants]);
        let pieces = |side: Side| {
            let revealed = board.side(side).minus(dark);
            hash([Horse, Chariot, Cannon, General].map(|t| board.movers(t) & revealed))
        };
        let at = |table: usize, hash: usize| (table * 2 + us.index()) << HASH_BITS | hash;
        CorrectionIndex {
            structure: at(0, structure),
            pieces: [at(0, pieces(us)), at(1, pieces(us.opponent()))],
            moved: previous.map(piece_to),
        }
    }

    /// What to add to a static evaluation.
    #[inline(always)]
    pub fn get(&self, at: CorrectionIndex, weights: CorrectionWeights) -> Score {
        let structure = i32::from(self.structure[at.structure]);
        let pieces: i32 = at.pieces.iter().map(|&at| i32::from(self.pieces[at])).sum();
        let moved = at.moved.map_or(0, |at| i32::from(self.moved[at]));
        (structure * weights.structure + pieces * weights.pieces + moved * weights.moved)
            / (100 * Self::UNIT)
    }

    /// Learns that a search of `depth` plies found the evaluation `off` too low: moves what was
    /// learned toward that by `depth / slowness`.
    #[inline(always)]
    pub fn learn(&mut self, at: CorrectionIndex, off: Score, depth: i32, slowness: i32) {
        let found = off.clamp(-Self::MOST, Self::MOST) * Self::UNIT;
        let move_toward = |entry: &mut i16| {
            *entry += ((found - i32::from(*entry)) * depth.min(16) / slowness) as i16;
        };
        move_toward(&mut self.structure[at.structure]);
        at.pieces.iter().for_each(|&at| move_toward(&mut self.pieces[at]));
        if let Some(at) = at.moved {
            move_toward(&mut self.moved[at]);
        }
    }
}

/// The bonus for a move that caused a cutoff at `depth`: `mul · depth² + add · depth`, at most
/// `max` (the search's parameters `hist_mul`, `hist_add` and `hist_max`).
#[inline(always)]
pub fn bonus(depth: i32, mul: i32, add: i32, max: i32) -> i32 {
    (mul * depth * depth + add * depth).min(max)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn corrections_are_shared_by_like_positions() {
        let index = |jps: &str, previous| {
            let position: jieqi_core::Position = jps.parse().unwrap();
            Corrections::index(position.board(), position.board().turn(), previous)
        };
        let known = index("4g4/9/9/9/4s4/4S4/9/9/4R4/3G5 r - - 0 1", None);
        let mut corrections = Corrections::new();
        for _ in 0..200 {
            corrections.learn(known, 100, 16, 32);
        }
        let get = |at, structure, pieces| {
            corrections.get(at, CorrectionWeights { structure, pieces, moved: 100 })
        };
        // It comes to what the searches kept finding, by the structure and by each side's pieces.
        assert!((95..=100).contains(&get(known, 100, 0)), "{}", get(known, 100, 0));
        assert!((190..=200).contains(&get(known, 0, 100)), "{}", get(known, 0, 100));
        // The Chariot elsewhere: the structure is the same, and so are Black's pieces.
        let moved = index("4g4/9/9/9/4s4/4S4/9/9/R8/3G5 r - - 0 1", None);
        assert_eq!(get(moved, 100, 0), get(known, 100, 0));
        assert_eq!(get(moved, 0, 100), get(known, 0, 100) / 2);
        // Another structure, the same pieces; and the same with the other side to move.
        let marched = index("4g4/9/9/4s4/9/4S4/9/9/4R4/3G5 r - - 0 1", None);
        assert_eq!((get(marched, 100, 0), get(marched, 0, 100)), (0, get(known, 0, 100)));
        let theirs = index("4g4/9/9/9/4s4/4S4/9/9/4R4/3G5 b - - 0 1", None);
        assert_eq!((get(theirs, 100, 0), get(theirs, 0, 100)), (0, 0));
        // After a move, what is known of that move counts too.
        let after = index(
            "4g4/9/9/9/4s4/4S4/9/9/4R4/3G5 r - - 0 1",
            Some((3, Point::parse("e4").unwrap())),
        );
        assert_eq!(get(after, 0, 0), 0);
        corrections.learn(after, 100, 16, 16);
        let weights = CorrectionWeights { structure: 0, pieces: 0, moved: 50 };
        assert_eq!(corrections.get(after, weights), 50);
    }
}
