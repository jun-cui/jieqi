//! The inputs of the network: which features are active in a position, from each side's point
//! of view.
//!
//! Each side sees the board from its own baseline: Black's view is turned upside down so that
//! both sides' own pieces start on rows 0 to 3, and either view is mirrored left to right when
//! that side's General stands right of the middle column. What remains of the General's point,
//! one of six (columns d and e, rows 0 to 2), picks one of six sets of weights, so that the first
//! layer can tell how exposed the General is.
//!
//! Within each of those six buckets the features are:
//!
//! | features | count | meaning                                                              |
//! |----------|-------|----------------------------------------------------------------------|
//! | 0–8      | 9     | the opposing General, on one of the nine points of its palace        |
//! | 9–1088   | 1080  | a revealed Advisor, Elephant, Horse, Chariot, Cannon or Soldier, own or opposing, on any of the 90 points |
//! | 1089–1103| 15    | an own dark piece, on one of the 15 dark starting points             |
//! | 1104–1118| 15    | an opposing dark piece                                               |
//! | 1119–1133| 15    | the own pool holds at least *k* of an identity (*k* up to 2, 5 for Soldiers) |
//! | 1134–1148| 15    | the same for the opposing pool                                       |
//! | 1149–1156| 8     | how far the limit count has gone toward the natural move limit       |
//!
//! The pools are those of the view the network is asked about, so the features hold exactly
//! what that side knows: which identities it cannot yet account for, and through the difference
//! between a pool and the dark pieces on the board, how many of its captured dark pieces it was
//! not told about (spec 8). The board alone does not show a piece's identity, only whether it is
//! dark; the pools say what a dark piece might be.

use jieqi_core::{Board, Piece, PieceType, Point, Pool, Side};

/// The number of General buckets.
pub const KING_BUCKETS: usize = 6;
/// Features in each bucket.
pub const FEATURES_PER_BUCKET: usize = 1157;
/// All features.
pub const FEATURES: usize = KING_BUCKETS * FEATURES_PER_BUCKET;
/// No position has more active features than this, from either point of view.
pub const MAX_ACTIVE: usize = 64;
/// The number of limit-count steps.
pub const LIMIT_BUCKETS: usize = 8;

const OPP_GENERAL: usize = 0;
const REVEALED: usize = 9;
const OWN_DARK: usize = REVEALED + 2 * 6 * 90;
const OPP_DARK: usize = OWN_DARK + 15;
const OWN_POOL: usize = OPP_DARK + 15;
const OPP_POOL: usize = OWN_POOL + 15;
const LIMIT: usize = OPP_POOL + 15;
const _: () = assert!(LIMIT + LIMIT_BUCKETS == FEATURES_PER_BUCKET);

/// Where the counts of each identity start among the 15 pool features, in pool order.
const POOL_BASE: [usize; 6] = [0, 2, 4, 6, 8, 10];

/// The point a point becomes in each of the four orientations: turned (Black's view) or not,
/// mirrored or not.
static ORIENT: [[u8; Point::COUNT]; 4] = {
    let mut table = [[0u8; Point::COUNT]; 4];
    let mut t = 0;
    while t < 4 {
        let (flip, mirror) = (t >= 2, t % 2 == 1);
        let mut p = 0;
        while p < Point::COUNT {
            let (column, row) = (p % 9, p / 9);
            let row = if flip { 9 - row } else { row };
            let column = if mirror { 8 - column } else { column };
            table[t][p] = (row * 9 + column) as u8;
            p += 1;
        }
        t += 1;
    }
    table
};

/// The number of each dark starting point among those of its side, in order of points; 255
/// for other points.
pub(crate) static DARK_SLOT: [u8; Point::COUNT] = {
    let mut slots = [255u8; Point::COUNT];
    let mut red = 0;
    let mut black = 0;
    let mut p = 0;
    while p < Point::COUNT {
        let (column, row) = (p % 9, p / 9);
        let start = match row {
            0 | 9 => column != 4,
            2 | 7 => column == 1 || column == 7,
            3 | 6 => column % 2 == 0,
            _ => false,
        };
        if start {
            if row < 5 {
                slots[p] = red;
                red += 1;
            } else {
                slots[p] = black;
                black += 1;
            }
        }
        p += 1;
    }
    assert!(red == 15 && black == 15);
    slots
};

/// The step of the limit count (rule 8.3) the network sees.
#[inline(always)]
pub const fn limit_bucket(limit: u32) -> u8 {
    match limit {
        0..=19 => 0,
        20..=39 => 1,
        40..=59 => 2,
        60..=79 => 3,
        80..=94 => 4,
        95..=104 => 5,
        105..=112 => 6,
        _ => 7,
    }
}

/// How one side sees the board.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Orientation {
    perspective: Side,
    table: u8,
    base: u16,
}

impl Orientation {
    /// The view of `perspective`, whose General stands on `general`.
    #[inline]
    pub fn new(perspective: Side, general: Point) -> Orientation {
        let flip = perspective == Side::Black;
        let mirror = general.column() > 4;
        let table = (flip as usize) * 2 + mirror as usize;
        let g = ORIENT[table][general.index()] as usize;
        let (column, row) = (g % 9, g / 9);
        debug_assert!((3..=4).contains(&column) && row <= 2, "a General outside its palace");
        let bucket = (column.saturating_sub(3)).min(1) * 3 + row.min(2);
        Orientation { perspective, table: table as u8, base: (bucket * FEATURES_PER_BUCKET) as u16 }
    }

    /// The side whose view this is.
    #[inline(always)]
    pub const fn perspective(self) -> Side {
        self.perspective
    }

    /// The General bucket, 0 to 5.
    #[inline]
    pub const fn bucket(self) -> usize {
        self.base as usize / FEATURES_PER_BUCKET
    }

    #[inline(always)]
    fn point(self, point: Point) -> usize {
        ORIENT[self.table as usize][point.index()] as usize
    }

    /// The number a point (given by its number) has in this view.
    #[inline(always)]
    pub(crate) fn oriented(self, point: usize) -> usize {
        ORIENT[self.table as usize][point] as usize
    }

    /// Whether this view is mirrored left to right, as it is when the General stands right of
    /// the middle column.
    #[inline(always)]
    pub const fn mirrored(self) -> bool {
        self.table % 2 == 1
    }

    /// The feature of a raw fact, or `None` for the own General, which the bucket stands for.
    #[inline(always)]
    pub fn index(self, raw: Raw) -> Option<u16> {
        let own = |side: Side| side == self.perspective;
        let within = match raw {
            Raw::Piece(Piece::Revealed(side, PieceType::General), point) => {
                if own(side) {
                    return None;
                }
                let q = self.point(point);
                OPP_GENERAL
                    + (q / 9).saturating_sub(7).min(2) * 3
                    + (q % 9).saturating_sub(3).min(2)
            }
            Raw::Piece(Piece::Revealed(side, piece_type), point) => {
                let kind = if own(side) { 0 } else { 6 } + piece_type.index() - 1;
                REVEALED + kind * 90 + self.point(point)
            }
            Raw::Piece(Piece::Dark(side), point) => {
                let slot = DARK_SLOT[self.point(point)] as usize;
                debug_assert!(slot < 15, "a dark piece off its starting points");
                (if own(side) { OWN_DARK } else { OPP_DARK }) + slot.min(14)
            }
            Raw::Pool(side, identity, k) => {
                let base = if own(side) { OWN_POOL } else { OPP_POOL };
                base + POOL_BASE[identity.index() - 1] + k as usize
            }
            Raw::Limit(bucket) => LIMIT + bucket as usize,
        };
        Some(self.base + within as u16)
    }
}

/// A fact about a position that one feature from each side's point of view stands for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Raw {
    /// A piece on a point.
    Piece(Piece, Point),
    /// The pool of a side holds more than `k` of an identity.
    Pool(Side, PieceType, u8),
    /// The limit count is in this step.
    Limit(u8),
}

/// What a move changes among the raw facts.
#[derive(Clone, Copy, Debug)]
pub struct Delta {
    removed: [Raw; 5],
    added: [Raw; 2],
    n_removed: u8,
    n_added: u8,
    /// The sides whose General moved: their view has to be computed afresh.
    pub refresh: [bool; 2],
}

impl Delta {
    /// A move that changes nothing, such as passing.
    pub const NONE: Delta = Delta {
        removed: [Raw::Limit(0); 5],
        added: [Raw::Limit(0); 2],
        n_removed: 0,
        n_added: 0,
        refresh: [false; 2],
    };

    #[inline(always)]
    fn remove(&mut self, raw: Raw) {
        self.removed[self.n_removed as usize] = raw;
        self.n_removed += 1;
    }

    #[inline(always)]
    fn add(&mut self, raw: Raw) {
        self.added[self.n_added as usize] = raw;
        self.n_added += 1;
    }

    /// The facts the move ends.
    #[inline(always)]
    pub fn removed(&self) -> &[Raw] {
        &self.removed[..self.n_removed as usize]
    }

    /// The facts the move starts.
    #[inline(always)]
    pub fn added(&self) -> &[Raw] {
        &self.added[..self.n_added as usize]
    }

    /// What making `mv` on `board`, with these pools and limit count, changes. `reveal` and
    /// `told` are as for [`crate::pos::Pos::make`].
    #[inline(always)]
    pub fn of_move(
        board: &Board,
        pools: [Pool; 2],
        limit: u32,
        mv: jieqi_core::Move,
        reveal: Option<PieceType>,
        told: Option<PieceType>,
    ) -> Delta {
        let mut delta = Delta::NONE;
        let (from, to) = (mv.from(), mv.to());
        let mover = board.piece(from).expect("a piece to move");
        let us = mover.side();
        let captured = board.piece(to);
        match mover {
            Piece::Dark(_) => {
                let identity = reveal.expect("a reveal for a dark piece");
                delta.remove(Raw::Piece(mover, from));
                delta.add(Raw::Piece(Piece::Revealed(us, identity), to));
                let count = pools[us.index()].count(identity);
                debug_assert!(count > 0, "a reveal that is not in the pool");
                delta.remove(Raw::Pool(us, identity, count.saturating_sub(1) as u8));
            }
            Piece::Revealed(_, piece_type) => {
                delta.remove(Raw::Piece(mover, from));
                delta.add(Raw::Piece(mover, to));
                if piece_type == PieceType::General {
                    delta.refresh[us.index()] = true;
                }
            }
        }
        if let Some(piece) = captured {
            delta.remove(Raw::Piece(piece, to));
            if let (Piece::Dark(them), Some(identity)) = (piece, told) {
                let count = pools[them.index()].count(identity);
                debug_assert!(count > 0, "a disclosure that is not in the pool");
                delta.remove(Raw::Pool(them, identity, count.saturating_sub(1) as u8));
            }
        }
        // Only a capture resets the limit count (rule 8.3).
        let after = if captured.is_some() { 0 } else { limit + 1 };
        let (old, new) = (limit_bucket(limit), limit_bucket(after));
        if old != new {
            delta.remove(Raw::Limit(old));
            delta.add(Raw::Limit(new));
        }
        delta
    }
}

/// The pool with the counts that [`Pool::bits`] gave.
pub fn pool_from_bits(bits: u32) -> Pool {
    let mut pool = Pool::EMPTY;
    for identity in PieceType::IDENTITIES {
        let count = bits >> (identity.index() * 4) & 0xF;
        for _ in 0..count.min(u32::from(identity.owned())) {
            pool.add(identity);
        }
    }
    pool
}

/// Writes the active features of a position from `perspective`'s point of view into `out`,
/// and returns how many there are. `pieces` lists every piece on the board with its point.
pub fn active_features(
    perspective: Side,
    general: Point,
    pieces: impl Iterator<Item = (Point, Piece)>,
    pools: [Pool; 2],
    limit: u32,
    out: &mut [u16; MAX_ACTIVE],
) -> usize {
    let orientation = Orientation::new(perspective, general);
    let mut n = 0;
    let mut push = |raw: Raw| {
        if let Some(index) = orientation.index(raw)
            && n < MAX_ACTIVE
        {
            out[n] = index;
            n += 1;
        }
    };
    for (point, piece) in pieces {
        push(Raw::Piece(piece, point));
    }
    for side in Side::ALL {
        for (identity, count) in pools[side.index()].iter() {
            for k in 0..count.min(u32::from(identity.owned())) {
                push(Raw::Pool(side, identity, k as u8));
            }
        }
    }
    push(Raw::Limit(limit_bucket(limit)));
    n
}

/// The active features of the position on `board` from `perspective`'s point of view.
pub fn board_features(
    perspective: Side,
    board: &Board,
    pools: [Pool; 2],
    limit: u32,
    out: &mut [u16; MAX_ACTIVE],
) -> usize {
    let pieces = board.occupied().into_iter().filter_map(|p| Some((p, board.piece(p)?)));
    active_features(perspective, board.general(perspective), pieces, pools, limit, out)
}

/// The layer stack, and the column of material weights, that a position with this many pieces
/// on the board uses.
#[inline(always)]
pub const fn stack_bucket(pieces: u32) -> usize {
    let b = (pieces.saturating_sub(2) / 8) as usize;
    if b > 3 { 3 } else { b }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jieqi_core::Position;

    fn features(position: &Position, side: Side) -> Vec<u16> {
        let mut out = [0; MAX_ACTIVE];
        let n = board_features(
            side,
            position.board(),
            position.pools(),
            position.limit_count(),
            &mut out,
        );
        let mut list = out[..n].to_vec();
        list.sort_unstable();
        list
    }

    #[test]
    fn the_start_looks_the_same_to_both_sides() {
        let start = Position::start();
        let (red, black) = (features(&start, Side::Red), features(&start, Side::Black));
        assert_eq!(red, black);
        // 15 + 15 dark pieces, the opposing General, 15 + 15 pool counts, the limit count.
        assert_eq!(red.len(), 62);
        assert!(red.iter().all(|&f| (f as usize) < FEATURES));
        let mut unique = red.clone();
        unique.dedup();
        assert_eq!(unique.len(), red.len());
    }

    #[test]
    fn every_feature_index_is_in_range() {
        for table in &ORIENT {
            assert!(table.iter().all(|&q| (q as usize) < Point::COUNT));
        }
        for side in Side::ALL {
            for general in Point::all().filter(|p| {
                let palace = if side == Side::Red { 0..=2 } else { 7..=9 };
                palace.contains(&p.row()) && (3..=5).contains(&p.column())
            }) {
                let o = Orientation::new(side, general);
                assert!(o.bucket() < KING_BUCKETS);
                for point in Point::all() {
                    for piece_type in PieceType::ALL {
                        for owner in Side::ALL {
                            let raw = Raw::Piece(Piece::Revealed(owner, piece_type), point);
                            if piece_type == PieceType::General {
                                let palace = if owner == Side::Red { 0..=2 } else { 7..=9 };
                                if !palace.contains(&point.row())
                                    || !(3..=5).contains(&point.column())
                                {
                                    continue;
                                }
                            }
                            if let Some(i) = o.index(raw) {
                                assert!((i as usize) < FEATURES);
                                let within = i as usize % FEATURES_PER_BUCKET;
                                assert!(within < OWN_DARK, "{raw:?}");
                            }
                        }
                    }
                    for owner in Side::ALL {
                        if point.dark_role(owner).is_some() {
                            let i = o.index(Raw::Piece(Piece::Dark(owner), point)).unwrap();
                            let within = i as usize % FEATURES_PER_BUCKET;
                            assert!((OWN_DARK..OWN_POOL).contains(&within));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn deltas_agree_with_features_computed_afresh() {
        let mut position = Position::start();
        let codes = ["h2e2=C", "h7e7=S", "a3a4=R", "b9c7=H", "e0e1", "e9e8", "a4a6:S", "a9a8=R"];
        for text in codes {
            let code: jieqi_core::MoveCode = text.parse().unwrap();
            let before = position.clone();
            let delta = Delta::of_move(
                before.board(),
                before.pools(),
                before.limit_count(),
                code.mv,
                code.reveal,
                code.told(),
            );
            position.play(code).unwrap();
            for side in Side::ALL {
                if delta.refresh[side.index()] {
                    continue;
                }
                let o = Orientation::new(side, position.board().general(side));
                let mut expected = features(&before, side);
                for &raw in delta.removed() {
                    let i = o.index(raw).unwrap();
                    let at = expected.iter().position(|&f| f == i).unwrap();
                    expected.remove(at);
                }
                for &raw in delta.added() {
                    expected.push(o.index(raw).unwrap());
                }
                expected.sort_unstable();
                assert_eq!(expected, features(&position, side), "{text} {side}");
            }
        }
    }

    #[test]
    fn mirroring_follows_the_general() {
        let left: Position = "3g5/9/9/9/3S5/9/9/9/9/3G5 r - - 0 1".parse().unwrap();
        let right: Position = "5g3/9/9/9/5S3/9/9/9/9/5G3 r - - 0 1".parse().unwrap();
        assert_eq!(features(&left, Side::Red), features(&right, Side::Red));
        assert_eq!(features(&left, Side::Black), features(&right, Side::Black));
    }

    #[test]
    fn pools_round_trip_through_bits() {
        let start = Position::start();
        for side in Side::ALL {
            let pool = start.pool(side);
            assert_eq!(pool_from_bits(pool.bits()), pool);
        }
        assert_eq!(stack_bucket(32), 3);
        assert_eq!(stack_bucket(2), 0);
        assert_eq!(stack_bucket(10), 1);
    }
}
