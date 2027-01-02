//! What earlier searches learned: which moves tend to be good, for ordering moves, and how far
//! static evaluations tend to be off.

use jieqi_core::{Bitboard, Board, Move, Piece, PieceType, Point, Side, splitmix64};

use super::params::Params;
use crate::score::Score;

/// The largest magnitude a history entry reaches.
const MAX: i32 = 16_384;

/// How many kinds of pieces the histories tell apart: of each side the seven types, and dark ones,
/// whose role the point they stand on already gives.
const KINDS: usize = 16;

/// The kind of a piece.
#[inline(always)]
fn kind(piece: Piece) -> usize {
    match piece {
        Piece::Dark(side) => side.index() * 8 + 7,
        Piece::Revealed(side, piece_type) => side.index() * 8 + piece_type.index(),
    }
}

/// A move as the histories know it: the kind of the piece that made it, and where it went.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Played(usize);

impl Played {
    /// How many there are.
    const COUNT: usize = KINDS * Point::COUNT;

    /// A move of `piece` to `to`.
    #[inline(always)]
    pub fn new(piece: Piece, to: Point) -> Played {
        Played(kind(piece) * Point::COUNT + to.index())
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
    /// Captures by the move and the kind of the piece it takes.
    captures: Vec<i16>,
    /// Quiet moves by an earlier move and the move itself: a row for every earlier move.
    continuation: Vec<[i16; Played::COUNT]>,
    /// The rows of `continuation` that may hold anything. A search of a few thousand nodes uses
    /// one in ten, and to fade the whole table, 4 MB, would take as long as to search 300 nodes.
    rows_used: Vec<bool>,
    /// By a move, the one that refuted it last time.
    counter: Vec<Option<Move>>,
}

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
            captures: vec![0; Played::COUNT * KINDS],
            continuation: vec![[0; Played::COUNT]; Played::COUNT],
            rows_used: vec![false; Played::COUNT],
            counter: vec![None; Played::COUNT],
        }
    }

    /// Keeps this many percent of what the last search learned, for a new one.
    pub fn fade(&mut self, percent: i32) {
        // Says whether anything is left.
        let fade = |entries: &mut [i16]| {
            let rest = entries.iter_mut().fold(0, |rest, entry| {
                *entry = (i32::from(*entry) * percent / 100) as i16;
                rest | *entry
            });
            rest != 0
        };
        fade(&mut self.quiets);
        fade(&mut self.captures);
        for (row, used) in self.continuation.iter_mut().zip(&mut self.rows_used) {
            *used = *used && fade(row);
        }
    }

    /// Forgets everything.
    pub fn clear(&mut self) {
        self.quiets.fill(0);
        self.captures.fill(0);
        self.continuation.fill([0; Played::COUNT]);
        self.rows_used.fill(false);
        self.counter.fill(None);
    }

    #[inline(always)]
    fn quiet_index(side: Side, mv: Move, attacked: Bitboard) -> usize {
        let (from, to) = (mv.from(), mv.to());
        let threats = 2 * usize::from(attacked.contains(from)) + usize::from(attacked.contains(to));
        ((side.index() * 4 + threats) * Point::COUNT + from.index()) * Point::COUNT + to.index()
    }

    #[inline(always)]
    fn capture_index(capture: Played, victim: Piece) -> usize {
        capture.0 * KINDS + kind(victim)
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

    /// The history of a capture of `victim`.
    #[inline(always)]
    pub fn capture(&self, capture: Played, victim: Piece) -> i32 {
        i32::from(self.captures[Self::capture_index(capture, victim)])
    }

    /// Updates the history of a capture.
    #[inline(always)]
    pub fn update_capture(&mut self, capture: Played, victim: Piece, bonus: i32) {
        gravity(&mut self.captures[Self::capture_index(capture, victim)], bonus);
    }

    /// The history of a quiet move one or two plies after an earlier one.
    #[inline(always)]
    pub fn continuation(&self, earlier: Played, played: Played) -> i32 {
        i32::from(self.continuation[earlier.0][played.0])
    }

    /// Updates a continuation history.
    #[inline(always)]
    pub fn update_continuation(&mut self, earlier: Played, played: Played, bonus: i32) {
        gravity(&mut self.continuation[earlier.0][played.0], bonus);
        self.rows_used[earlier.0] = true;
    }

    /// The move that answered `previous` well last time.
    #[inline(always)]
    pub fn counter(&self, previous: Played) -> Option<Move> {
        self.counter[previous.0]
    }

    /// Remembers the answer to `previous`.
    #[inline(always)]
    pub fn set_counter(&mut self, previous: Played, mv: Move) {
        self.counter[previous.0] = Some(mv);
    }
}

/// How far off static evaluations have lately been, as the searches of the same positions found.
/// A position shares what is learned with those that are like it: with one side's Horses,
/// Chariots, Cannons and General on the same points, or reached by the same move.
pub struct Corrections {
    /// By whose pieces they are (the side to move's first), side to move, and a hash of where
    /// they stand.
    pieces: Vec<i16>,
    /// By the last move.
    moved: Vec<i16>,
}

/// Where a position's corrections are.
#[derive(Clone, Copy)]
pub struct CorrectionIndex {
    pieces: [usize; 2],
    moved: Option<Played>,
}

/// Hashes of sets of points have this many bits.
const HASH_BITS: u32 = 14;

/// Random odd numbers to hash sets of points with, two for each set.
static HASH_FACTORS: [[u64; 2]; 4] = {
    let mut factors = [[0; 2]; 4];
    let mut state = 0;
    let mut i = 0;
    while i < 8 {
        factors[i / 2][i % 2] = splitmix64(&mut state) | 1;
        i += 1;
    }
    factors
};

/// A hash of sets of points: a sum of independent products, which the processor works out side by
/// side.
#[inline(always)]
fn hash(sets: [Bitboard; 4]) -> usize {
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
        Corrections { pieces: vec![0; 4 << HASH_BITS], moved: vec![0; Played::COUNT] }
    }

    /// Forgets everything.
    pub fn clear(&mut self) {
        self.pieces.fill(0);
        self.moved.fill(0);
    }

    /// Where the corrections of a position are that `previous` led to, `None` after a pass.
    #[inline(always)]
    pub fn index(board: &Board, previous: Option<Played>) -> CorrectionIndex {
        use PieceType::*;
        let us = board.turn();
        let pieces = |side: Side| {
            let revealed = board.side(side).minus(board.dark());
            hash([Horse, Chariot, Cannon, General].map(|t| board.movers(t) & revealed))
        };
        let at = |table: usize, hash: usize| (table * 2 + us.index()) << HASH_BITS | hash;
        CorrectionIndex {
            pieces: [at(0, pieces(us)), at(1, pieces(us.opponent()))],
            moved: previous,
        }
    }

    /// What to add to a static evaluation: of each kind of correction, the percentage that the
    /// search's parameters say.
    #[inline(always)]
    pub fn get(&self, at: CorrectionIndex, p: &Params) -> Score {
        let pieces: i32 = at.pieces.iter().map(|&at| i32::from(self.pieces[at])).sum();
        let moved = at.moved.map_or(0, |played| i32::from(self.moved[played.0]));
        (pieces * p.corr_pieces + moved * p.corr_moved) / (100 * Self::UNIT)
    }

    /// Learns that a search of `depth` plies found the evaluation `off` too low, where it had been
    /// corrected by `own`.
    #[inline(always)]
    pub fn learn(&mut self, at: CorrectionIndex, off: Score, own: Score, depth: i32, p: &Params) {
        let found = off - own * p.corr_own / 100;
        let found = found.clamp(-Self::MOST, Self::MOST) * Self::UNIT;
        // Never past what was found.
        let slowness = p.corr_slowness.max(16);
        let move_toward = |entry: &mut i16| {
            *entry += ((found - i32::from(*entry)) * depth.min(16) / slowness) as i16;
        };
        at.pieces.iter().for_each(|&at| move_toward(&mut self.pieces[at]));
        if let Some(played) = at.moved {
            move_toward(&mut self.moved[played.0]);
        }
    }
}

/// The bonus for a move that caused a cutoff at `depth`.
#[inline(always)]
pub fn bonus(depth: i32, p: &Params) -> i32 {
    (p.hist_mul * depth * depth + p.hist_add * depth).min(p.hist_max)
}

#[cfg(test)]
mod tests {
    use jieqi_core::Position;

    use super::*;

    #[test]
    fn histories_fade_until_nothing_is_left() {
        let [horse, soldier] =
            [PieceType::Horse, PieceType::Soldier].map(|t| Piece::Revealed(Side::Red, t));
        let [from, to] = ["e4", "e5"].map(|name| Point::parse(name).unwrap());
        let (earlier, played) = (Played::new(horse, from), Played::new(soldier, to));
        let (mv, attacked) = (Move::new(from, to), Bitboard::of(to));
        let mut hist = Histories::new();
        hist.update_quiet(Side::Red, mv, attacked, 500);
        hist.update_capture(played, horse, 300);
        hist.update_continuation(earlier, played, 1000);
        hist.update_continuation(earlier, earlier, -7);
        let held = |hist: &Histories| {
            let quiet = hist.quiet(Side::Red, mv, attacked);
            let continuations = [played, earlier].map(|next| hist.continuation(earlier, next));
            (quiet, hist.capture(played, horse), continuations)
        };
        assert_eq!(held(&hist), (500, 300, [1000, -7]));
        hist.fade(50);
        assert_eq!(held(&hist), (250, 150, [500, -3]));
        hist.fade(1);
        assert_eq!(held(&hist), (2, 1, [5, 0]));
        assert_eq!(hist.rows_used.iter().filter(|used| **used).count(), 1);
        hist.fade(1);
        assert_eq!(held(&hist), (0, 0, [0, 0]));
        assert!(!hist.rows_used.contains(&true));
        // A row that was given up is taken up again.
        hist.update_continuation(earlier, played, 1000);
        hist.fade(50);
        assert_eq!(held(&hist), (0, 0, [500, 0]));
    }

    #[test]
    fn corrections_are_shared_by_like_positions() {
        let index = |jps: &str, previous| {
            let position: Position = jps.parse().unwrap();
            Corrections::index(position.board(), previous)
        };
        let known = index("4g4/9/9/9/4s4/4S4/9/9/4R4/3G5 r - - 0 1", None);
        let mut corrections = Corrections::new();
        let p = Params { corr_slowness: 32, corr_pieces: 100, ..Params::default() };
        for _ in 0..200 {
            corrections.learn(known, 100, 0, 16, &p);
        }
        // It comes to what the searches kept finding, by each side's pieces.
        let all = corrections.get(known, &p);
        assert!((190..=200).contains(&all), "{all}");
        // The Chariot elsewhere: Black's pieces are where they were.
        let moved = index("4g4/9/9/9/4s4/4S4/9/9/R8/3G5 r - - 0 1", None);
        assert_eq!(corrections.get(moved, &p), all / 2);
        // A Soldier elsewhere makes no difference, and the other side to move does.
        let marched = index("4g4/9/9/4s4/9/4S4/9/9/4R4/3G5 r - - 0 1", None);
        assert_eq!(corrections.get(marched, &p), all);
        let theirs = index("4g4/9/9/9/4s4/4S4/9/9/4R4/3G5 b - - 0 1", None);
        assert_eq!(corrections.get(theirs, &p), 0);
        // After a move, what is known of that move counts too.
        let horse = Piece::Revealed(Side::Black, PieceType::Horse);
        let after = index(
            "4g4/9/9/9/4s4/4S4/9/9/4R4/3G5 r - - 0 1",
            Some(Played::new(horse, Point::parse("e4").unwrap())),
        );
        let of_the_move = Params { corr_pieces: 0, corr_moved: 50, ..p };
        assert_eq!(corrections.get(after, &of_the_move), 0);
        corrections.learn(after, 100, 0, 16, &Params { corr_slowness: 1, ..p });
        assert_eq!(corrections.get(after, &of_the_move), 50);
    }

    #[test]
    fn corrections_do_not_feed_on_themselves() {
        // Pieces shuffle: every search rests on evaluations with the very corrections of the
        // position that it starts from, and picks one that looks 20 points better than it is.
        let position: Position = "4g4/9/9/9/4s4/4S4/9/9/4R4/3G5 r - - 0 1".parse().unwrap();
        let chariot = Piece::Revealed(Side::Black, PieceType::Chariot);
        let previous = Some(Played::new(chariot, Point::parse("e4").unwrap()));
        let at = Corrections::index(position.board(), previous);
        let after = |p: &Params| {
            let mut corrections = Corrections::new();
            for _ in 0..10_000 {
                let own = corrections.get(at, p);
                corrections.learn(at, own + 20, own, 8, p);
            }
            corrections.get(at, p)
        };
        let p = Params::default();
        assert!((20..80).contains(&after(&p)), "{}", after(&p));
        assert!(after(&Params { corr_own: 0, ..p }) > 200);
    }
}
