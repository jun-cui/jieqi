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

use jieqi_core::{Bitboard, Board, MoveCode, Piece, PieceType, Point, Pool, Side};

use crate::pos::Pos;

/// The number of General buckets.
pub const GENERAL_BUCKETS: usize = 6;
/// Features in each bucket.
pub const FEATURES_PER_BUCKET: usize = 1157;
/// All features.
pub const FEATURES: usize = GENERAL_BUCKETS * FEATURES_PER_BUCKET;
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

/// The number of views there are: either side's, mirrored or not, with each General bucket.
pub(crate) const ORIENTATIONS: usize = 4 * GENERAL_BUCKETS;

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
    base: u32,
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
        Orientation { perspective, table: table as u8, base: (bucket * FEATURES_PER_BUCKET) as u32 }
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

    /// The number of this view among the [`ORIENTATIONS`]: which way the board is turned, and
    /// the General bucket.
    #[inline(always)]
    pub(crate) const fn number(self) -> usize {
        self.table as usize * GENERAL_BUCKETS + self.bucket()
    }

    /// Two points as `side` (0 Red, 1 Black) sees them, with its home at the bottom, mirrored left to
    /// right if this view is.
    #[inline(always)]
    pub(crate) fn of_side(self, side: usize, a: Point, b: Point) -> (usize, usize) {
        let table = &ORIENT[side * 2 + self.mirrored() as usize];
        (table[a.index()] as usize, table[b.index()] as usize)
    }

    /// Whether this view is mirrored left to right, as it is when the General stands right of
    /// the middle column.
    #[inline(always)]
    pub const fn mirrored(self) -> bool {
        self.table % 2 == 1
    }

    /// The feature of a raw fact, or `None` for the own General, which the bucket stands for.
    #[inline(always)]
    pub fn index(self, raw: Raw) -> Option<u32> {
        let within = WITHIN[self.table as usize][raw.0 as usize];
        (within != NO_FEATURE).then_some(self.base + u32::from(within))
    }
}

/// A fact about a position that one feature from each side's point of view stands for: that a piece
/// stands on a point, that a side's pool holds more than *k* of an identity, or the step of the
/// limit count. The facts are numbered, so that `WITHIN` can tell the feature of each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Raw(u16);

impl Raw {
    /// The kinds of pieces: the seven types, and a dark one.
    const KINDS: usize = PieceType::COUNT + 1;
    /// Where the facts about the pools and the limit count start, and the number of all facts.
    const POOLS: usize = 2 * Raw::KINDS * Point::COUNT;
    const LIMITS: usize = Raw::POOLS + 2 * 15;
    const COUNT: usize = Raw::LIMITS + LIMIT_BUCKETS;

    /// A piece stands on a point.
    #[inline(always)]
    pub fn piece(piece: Piece, point: Point) -> Raw {
        let kind = match piece {
            Piece::Revealed(_, piece_type) => piece_type.index(),
            Piece::Dark(_) => PieceType::COUNT,
        };
        let kind = piece.side().index() * Raw::KINDS + kind;
        Raw((kind * Point::COUNT + point.index()) as u16)
    }

    /// The pool of a side holds more than `k` of an identity.
    #[inline(always)]
    pub fn pool(side: Side, identity: PieceType, k: u8) -> Raw {
        let k = POOL_BASE[identity.index() - 1] + k as usize;
        Raw((Raw::POOLS + side.index() * 15 + k) as u16)
    }

    /// The limit count is in a step.
    #[inline(always)]
    pub fn limit(step: u8) -> Raw {
        Raw(Raw::LIMITS as u16 + u16::from(step))
    }
}

/// The feature within its bucket of every raw fact, for each way the board can be turned;
/// `NO_FEATURE` for those that have none.
static WITHIN: [[u16; Raw::COUNT]; 4] = {
    let mut table = [[NO_FEATURE; Raw::COUNT]; 4];
    let mut turned = 0;
    while turned < 4 {
        let mut raw = 0;
        while raw < Raw::COUNT {
            if let Some(feature) = feature_within(turned, raw) {
                table[turned][raw] = feature as u16;
            }
            raw += 1;
        }
        turned += 1;
    }
    table
};
const NO_FEATURE: u16 = u16::MAX;

const fn feature_within(turned: usize, raw: usize) -> Option<usize> {
    let perspective = turned / 2;
    if raw >= Raw::LIMITS {
        return Some(LIMIT + raw - Raw::LIMITS);
    }
    if raw >= Raw::POOLS {
        let (side, k) = ((raw - Raw::POOLS) / 15, (raw - Raw::POOLS) % 15);
        return Some(if side == perspective { OWN_POOL } else { OPP_POOL } + k);
    }
    let (kind, point) = (raw / Point::COUNT, ORIENT[turned][raw % Point::COUNT] as usize);
    let own = kind / Raw::KINDS == perspective;
    match kind % Raw::KINDS {
        // The bucket stands for the own General.
        0 if own => None,
        0 => {
            let (row, column) = (point / 9, point % 9);
            let inside = row >= 7 && column >= 3 && column <= 5;
            if inside { Some(OPP_GENERAL + (row - 7) * 3 + column - 3) } else { None }
        }
        PieceType::COUNT => match DARK_SLOT[point] {
            255 => None,
            slot => Some(if own { OWN_DARK } else { OPP_DARK } + slot as usize),
        },
        kind => Some(REVEALED + (if own { 0 } else { 6 } + kind - 1) * 90 + point),
    }
}

/// What a move changes among the raw facts. A reveal's facts come in two parts: first those that
/// every outcome shares, then those that depend on what the piece turns out to be.
#[derive(Clone, Copy, Debug)]
pub struct Delta {
    removed: [Raw; 5],
    added: [Raw; 2],
    n_removed: u8,
    n_added: u8,
    /// How many of the facts removed and added every outcome of a reveal shares.
    shared: [u8; 2],
    /// The sides whose General moved: their view has to be computed afresh.
    pub refresh: [bool; 2],
}

impl Delta {
    /// A move that changes nothing, such as passing.
    pub const NONE: Delta = Delta {
        removed: [Raw(0); 5],
        added: [Raw(0); 2],
        n_removed: 0,
        n_added: 0,
        shared: [0; 2],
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

    /// The facts the move ends, and those it starts.
    #[inline(always)]
    pub fn whole(&self) -> (&[Raw], &[Raw]) {
        (&self.removed[..self.n_removed as usize], &self.added[..self.n_added as usize])
    }

    /// The part of them that every outcome of a reveal shares.
    #[inline(always)]
    pub fn shared(&self) -> (&[Raw], &[Raw]) {
        let [removed, added] = self.shared;
        (&self.removed[..removed as usize], &self.added[..added as usize])
    }

    /// The rest: what this outcome of a reveal changes besides.
    #[inline(always)]
    pub fn own(&self) -> (&[Raw], &[Raw]) {
        let [removed, added] = self.shared;
        (
            &self.removed[removed as usize..self.n_removed as usize],
            &self.added[added as usize..self.n_added as usize],
        )
    }

    /// Becomes what making a move in `pos` changes, which is as for [`Pos::make`].
    ///
    /// It is filled in where it stays. Made elsewhere it would be copied there in larger pieces
    /// than it was written in, and each of them would wait for the writes before it.
    #[inline(always)]
    pub fn set(&mut self, pos: &Pos, code: MoveCode) {
        (self.n_removed, self.n_added, self.refresh) = (0, 0, [false; 2]);
        let (from, to) = (code.mv.from(), code.mv.to());
        let mover = pos.mover(code.mv);
        let us = mover.side();
        let captured = pos.board().piece(to);
        // The last of an identity's pool facts, which ends when one leaves the pool.
        let last = |side: Side, identity: PieceType| {
            let count = pos.pool(side).count(identity);
            debug_assert!(count > 0, "an identity that is not in the pool");
            Raw::pool(side, identity, count.saturating_sub(1) as u8)
        };
        self.remove(Raw::piece(mover, from));
        if let Some(piece) = captured {
            self.remove(Raw::piece(piece, to));
            if let (Piece::Dark(them), Some(identity)) = (piece, code.told()) {
                self.remove(last(them, identity));
            }
        }
        // Only a capture resets the limit count (rule 8.3).
        let after = if captured.is_some() { 0 } else { pos.limit() + 1 };
        let (old, new) = (limit_bucket(pos.limit()), limit_bucket(after));
        if old != new {
            self.remove(Raw::limit(old));
            self.add(Raw::limit(new));
        }
        self.shared = [self.n_removed, self.n_added];
        match mover {
            Piece::Dark(_) => {
                let identity = code.reveal.expect("a reveal for a dark piece");
                self.remove(last(us, identity));
                self.add(Raw::piece(Piece::Revealed(us, identity), to));
            }
            Piece::Revealed(_, piece_type) => {
                self.add(Raw::piece(mover, to));
                self.refresh[us.index()] = piece_type == PieceType::General;
            }
        }
    }
}

/// All the raw facts of a position, kept so that those which two positions do not share are found
/// quickly.
#[derive(Clone)]
pub struct Facts {
    /// By side: its dark pieces, then its revealed ones by type.
    pieces: [[Bitboard; 1 + PieceType::ALL.len()]; 2],
    pools: [Pool; 2],
    limit: Option<u8>,
}

impl Facts {
    /// Those of no position.
    pub const NONE: Facts = Facts {
        pieces: [[Bitboard::EMPTY; 1 + PieceType::ALL.len()]; 2],
        pools: [Pool::EMPTY; 2],
        limit: None,
    };

    /// Those of `pos`.
    #[inline(always)]
    pub fn of(pos: &Pos) -> Facts {
        let board = pos.board();
        let mut facts = Facts { pools: pos.pools(), ..Facts::NONE };
        facts.limit = Some(limit_bucket(pos.limit()));
        for (side, pieces) in Side::ALL.into_iter().zip(&mut facts.pieces) {
            let revealed = board.side(side).minus(board.dark());
            pieces[0] = board.side(side) & board.dark();
            for (points, piece_type) in pieces[1..].iter_mut().zip(PieceType::ALL) {
                *points = board.movers(piece_type) & revealed;
            }
        }
        facts
    }

    /// Calls `end` with every fact that does not hold in `now` any more and `start` with every
    /// one that is new there.
    #[inline(always)]
    pub fn compare(&self, now: &Facts, mut end: impl FnMut(Raw), mut start: impl FnMut(Raw)) {
        for (i, side) in Side::ALL.into_iter().enumerate() {
            for (kind, (&old, &new)) in self.pieces[i].iter().zip(&now.pieces[i]).enumerate() {
                if old != new {
                    let piece = match kind {
                        0 => Piece::Dark(side),
                        _ => Piece::Revealed(side, PieceType::ALL[kind - 1]),
                    };
                    old.minus(new).into_iter().for_each(|point| end(Raw::piece(piece, point)));
                    new.minus(old).into_iter().for_each(|point| start(Raw::piece(piece, point)));
                }
            }
            if self.pools[i] != now.pools[i] {
                for identity in PieceType::IDENTITIES {
                    let old = self.pools[i].count(identity) as u8;
                    let new = now.pools[i].count(identity) as u8;
                    (new..old).for_each(|k| end(Raw::pool(side, identity, k)));
                    (old..new).for_each(|k| start(Raw::pool(side, identity, k)));
                }
            }
        }
        if self.limit != now.limit {
            self.limit.into_iter().for_each(|step| end(Raw::limit(step)));
            now.limit.into_iter().for_each(|step| start(Raw::limit(step)));
        }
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
    out: &mut [u32; MAX_ACTIVE],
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
        push(Raw::piece(piece, point));
    }
    for side in Side::ALL {
        for (identity, count) in pools[side.index()].iter() {
            for k in 0..count.min(u32::from(identity.owned())) {
                push(Raw::pool(side, identity, k as u8));
            }
        }
    }
    push(Raw::limit(limit_bucket(limit)));
    n
}

/// The active features of the position on `board` from `perspective`'s point of view.
pub fn board_features(
    perspective: Side,
    board: &Board,
    pools: [Pool; 2],
    limit: u32,
    out: &mut [u32; MAX_ACTIVE],
) -> usize {
    let pieces = board.occupied().into_iter().filter_map(|p| Some((p, board.piece(p)?)));
    active_features(perspective, board.general(perspective), pieces, pools, limit, out)
}

/// The layer stack for a position with this many pieces on the board, `dark` of them dark: 2 to 9
/// pieces, 10 to 17, 18 to 25 or more, each of the three larger groups split again by its dark
/// pieces, near the middle of how many self-play positions of the group have. A position with 26
/// pieces can have 9 dark pieces or 27, and plays quite differently.
#[inline(always)]
pub const fn stack_of(pieces: u32, dark: u32) -> usize {
    match (pieces, dark) {
        (0..=9, _) => 0,
        (10..=17, 0..=1) => 1,
        (10..=17, _) => 2,
        (18..=25, 0..=4) => 3,
        (18..=25, _) => 4,
        (_, 0..=13) => 5,
        (_, 14..=21) => 6,
        _ => 7,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jieqi_core::Position;

    fn features(position: &Position, side: Side) -> Vec<u32> {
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
                assert!(o.bucket() < GENERAL_BUCKETS);
                for point in Point::all() {
                    for piece_type in PieceType::ALL {
                        for owner in Side::ALL {
                            let raw = Raw::piece(Piece::Revealed(owner, piece_type), point);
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
                            let i = o.index(Raw::piece(Piece::Dark(owner), point)).unwrap();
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
            let code: MoveCode = text.parse().unwrap();
            let before = position.clone();
            let mut delta = Delta::NONE;
            delta.set(&Pos::new(&before), code);
            position.play(code).unwrap();
            for side in Side::ALL {
                if delta.refresh[side.index()] {
                    continue;
                }
                let o = Orientation::new(side, position.board().general(side));
                // In one step, and in the two steps of a reveal.
                for steps in [vec![delta.whole()], vec![delta.shared(), delta.own()]] {
                    let mut expected = features(&before, side);
                    for (removed, added) in steps {
                        for &raw in removed {
                            let i = o.index(raw).unwrap();
                            let at = expected.iter().position(|&f| f == i).unwrap();
                            expected.remove(at);
                        }
                        expected.extend(added.iter().map(|&raw| o.index(raw).unwrap()));
                    }
                    expected.sort_unstable();
                    assert_eq!(expected, features(&position, side), "{text} {side}");
                }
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
        assert_eq!(stack_of(32, 30), 7);
        assert_eq!(stack_of(26, 10), 5);
        assert_eq!(stack_of(20, 5), 4);
        assert_eq!(stack_of(12, 1), 1);
        assert_eq!(stack_of(5, 0), 0);
    }
}
