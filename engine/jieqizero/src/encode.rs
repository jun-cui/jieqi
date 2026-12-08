//! What a position looks like to the network: encoding 1.
//!
//! The engine and the trainer's loader both call [`encode`], so the two cannot disagree on an
//! input. A position becomes 90 point tokens and the inputs that describe the position as a
//! whole, all seen from the side to move: the board is turned for Black, so that the side to
//! move always starts at the bottom, and it can be mirrored left to right, a symmetry of the
//! rules that training uses for augmentation.
//!
//! | input   | per position         | contents                                                    |
//! |---------|----------------------|-------------------------------------------------------------|
//! | `cur`   | 90 × u8              | what stands on each point now (29 kinds, see [`current`])   |
//! | `hist`  | 90 × [`HISTORY`] × u8 | what stood there in each earlier position (18 kinds)       |
//! | `feat`  | 90 × 2 × u8          | attackers of each side (16 kinds), and six flags (64 kinds) |
//! | `glob`  | [`GLOBALS`] × f32    | pools, knowledge, counters, repetition (see [`encode`])     |
//! | `mix`   | 12 × f32             | what an own or opposing dark piece may be: its pool's odds  |
//! | `edges` | [`MAX_EDGES`] × i32  | who attacks, screens and blocks whom, as indexes            |
//! | `mfrom`, `mto` | [`MAX_MOVES`] × u8 | the legal moves, as pairs of points                    |
//!
//! An edge is `type · 91² + from · 91 + to`, of six types: an own or an opposing piece
//! attacking a point (it could capture there), a Cannon's screen, and a Horse's leg or an
//! Elephant's eye that blocks it. Unused edges are [`NO_EDGE`], unused moves [`PAD_POINT`].

use jieqi_core::{Board, Layout, Move, Piece, PieceType, Point, Pool, Ruleset, Side};

/// The version of the encoding. A network records the encoding it was trained on, and the
/// engine refuses one it does not know.
pub const ENCODING: u32 = 1;
/// Points on the board.
pub const POINTS: usize = 90;
/// Tokens the network sees: the points and one for the position as a whole.
pub const TOKENS: usize = 91;
/// Earlier positions the buffers can hold for each position.
pub const HISTORY: usize = 7;
/// Inputs about the position as a whole.
pub const GLOBALS: usize = 48;
/// Kinds of edge.
pub const EDGE_TYPES: usize = 6;
/// Edges one position can have at most.
pub const MAX_EDGES: usize = 1024;
/// Legal moves one position can have at most.
pub const MAX_MOVES: usize = 256;
/// Action values per move: one for a move of a revealed piece, one per identity.
pub const VALUES: usize = 7;
/// The edge that stands for none.
pub const NO_EDGE: i32 = (EDGE_TYPES * TOKENS * TOKENS) as i32;
/// The point that stands for no move.
pub const PAD_POINT: u8 = POINTS as u8;
/// What stood on a point before the game began.
pub const ABSENT: u8 = 17;

/// Whose knowledge an input stands for, seen from the side to move.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Knowledge {
    /// The side to move's own.
    Mover = 0,
    /// Its opponent's.
    Opponent = 1,
    /// A spectator's: no capture disclosures.
    Public = 2,
    /// The arbiter's: the layout as well.
    Arbiter = 3,
}

/// What stands on every point of a board, whichever side looks: 0 empty, 1 to 7 a revealed
/// Red piece (General to Soldier), 8 to 14 a revealed Black piece, 15 a Red dark piece, 16 a
/// Black dark piece.
pub type Occupancy = [u8; POINTS];

/// The occupancy of a board.
pub fn occupancy(board: &Board) -> Occupancy {
    let mut occupancy = [0u8; POINTS];
    for point in board.occupied() {
        occupancy[point.index()] = match board.piece(point) {
            Some(Piece::Revealed(side, piece_type)) => {
                1 + 7 * side.index() as u8 + piece_type.index() as u8
            }
            Some(Piece::Dark(side)) => 15 + side.index() as u8,
            None => 0,
        };
    }
    occupancy
}

/// The repetition state of a position: how often it occurred before since the last capture or
/// reveal, how long ago that was, and for each side (Red's first) how many of its last moves in
/// a row gave jiang, and how many gave jiang or chased (rule 9.5).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Repetition {
    /// Earlier occurrences within the stretch.
    pub occurrences: u32,
    /// Moves since the last capture or reveal.
    pub stretch: u32,
    /// For each side, its last moves in a row that gave jiang.
    pub jiang: [u32; 2],
    /// For each side, its last moves in a row that gave jiang or chased.
    pub pressure: [u32; 2],
}

/// Everything the encoder reads about a position.
pub struct Snapshot<'a> {
    /// The board.
    pub board: &'a Board,
    /// The pools, Red's first, as the input's knowledge holds them.
    pub pools: [Pool; 2],
    /// The limit count.
    pub limit: u32,
    /// Whose knowledge the pools are.
    pub knowledge: Knowledge,
    /// The ruleset.
    pub rules: Ruleset,
    /// In the arbiter's knowledge, the identities of the dark pieces.
    pub layout: Option<&'a Layout>,
    /// The positions before this one, the latest first.
    pub history: &'a [Occupancy],
    /// The last move, then the one before it.
    pub last_moves: [Option<Move>; 2],
    /// The repetition state.
    pub repetition: Repetition,
    /// The legal moves, in the order the network's outputs follow.
    pub moves: &'a [Move],
}

/// A batch of inputs: one row per position, every field as one flat array the trainer can see
/// as a tensor.
pub struct Inputs {
    /// Rows the batch can hold.
    pub capacity: usize,
    /// Rows in use.
    pub len: usize,
    /// What stands on each point now.
    pub cur: Vec<u8>,
    /// What stood there before.
    pub hist: Vec<u8>,
    /// Attackers and flags of each point.
    pub feat: Vec<u8>,
    /// Inputs about the whole position.
    pub glob: Vec<f32>,
    /// The odds of an own and an opposing dark piece.
    pub mix: Vec<f32>,
    /// The edges.
    pub edges: Vec<i32>,
    /// The starting point of each legal move.
    pub mfrom: Vec<u8>,
    /// The finishing point of each legal move.
    pub mto: Vec<u8>,
    /// Edges and legal moves in each row.
    pub counts: Vec<u16>,
}

impl Inputs {
    /// An empty batch of `capacity` rows.
    pub fn new(capacity: usize) -> Inputs {
        Inputs {
            capacity,
            len: 0,
            cur: vec![0; capacity * POINTS],
            hist: vec![ABSENT; capacity * POINTS * HISTORY],
            feat: vec![0; capacity * POINTS * 2],
            glob: vec![0.0; capacity * GLOBALS],
            mix: vec![0.0; capacity * 12],
            edges: vec![NO_EDGE; capacity * MAX_EDGES],
            mfrom: vec![PAD_POINT; capacity * MAX_MOVES],
            mto: vec![PAD_POINT; capacity * MAX_MOVES],
            counts: vec![0; capacity * 2],
        }
    }

    /// Row `i`, to write into.
    pub fn row(&mut self, i: usize) -> Row<'_> {
        Row {
            cur: &mut self.cur[i * POINTS..(i + 1) * POINTS],
            hist: &mut self.hist[i * POINTS * HISTORY..(i + 1) * POINTS * HISTORY],
            feat: &mut self.feat[i * POINTS * 2..(i + 1) * POINTS * 2],
            glob: &mut self.glob[i * GLOBALS..(i + 1) * GLOBALS],
            mix: &mut self.mix[i * 12..(i + 1) * 12],
            edges: &mut self.edges[i * MAX_EDGES..(i + 1) * MAX_EDGES],
            mfrom: &mut self.mfrom[i * MAX_MOVES..(i + 1) * MAX_MOVES],
            mto: &mut self.mto[i * MAX_MOVES..(i + 1) * MAX_MOVES],
            counts: &mut self.counts[i * 2..(i + 1) * 2],
        }
    }

    /// Copies row `from` of `other` into row `to` of this batch.
    pub fn copy_row(&mut self, to: usize, other: &Inputs, from: usize) {
        fn copy<T: Copy>(dst: &mut [T], src: &[T], to: usize, from: usize, n: usize) {
            dst[to * n..(to + 1) * n].copy_from_slice(&src[from * n..(from + 1) * n]);
        }
        copy(&mut self.cur, &other.cur, to, from, POINTS);
        copy(&mut self.hist, &other.hist, to, from, POINTS * HISTORY);
        copy(&mut self.feat, &other.feat, to, from, POINTS * 2);
        copy(&mut self.glob, &other.glob, to, from, GLOBALS);
        copy(&mut self.mix, &other.mix, to, from, 12);
        copy(&mut self.edges, &other.edges, to, from, MAX_EDGES);
        copy(&mut self.mfrom, &other.mfrom, to, from, MAX_MOVES);
        copy(&mut self.mto, &other.mto, to, from, MAX_MOVES);
        copy(&mut self.counts, &other.counts, to, from, 2);
    }

    /// The most edges and moves of any row in use.
    pub fn widest(&self) -> (usize, usize) {
        let (rows, _) = self.counts[..self.len * 2].as_chunks::<2>();
        rows.iter().fold((0, 0), |(e, m), &[edges, moves]| {
            (e.max(usize::from(edges)), m.max(usize::from(moves)))
        })
    }
}

/// One row of a batch.
pub struct Row<'a> {
    /// What stands on each point now.
    pub cur: &'a mut [u8],
    /// What stood there before.
    pub hist: &'a mut [u8],
    /// Attackers and flags of each point.
    pub feat: &'a mut [u8],
    /// Inputs about the whole position.
    pub glob: &'a mut [f32],
    /// The odds of an own and an opposing dark piece.
    pub mix: &'a mut [f32],
    /// The edges.
    pub edges: &'a mut [i32],
    /// The starting point of each legal move.
    pub mfrom: &'a mut [u8],
    /// The finishing point of each legal move.
    pub mto: &'a mut [u8],
    /// Edges and legal moves.
    pub counts: &'a mut [u16],
}

/// The point a point becomes for the side to move `us`, mirrored if asked.
#[inline]
pub fn relative(point: Point, us: Side, mirror: bool) -> usize {
    let mut index = point.index();
    if us == Side::Black {
        index = POINTS - 1 - index;
    }
    if mirror {
        index = index / 9 * 9 + 8 - index % 9;
    }
    index
}

/// The kind of an occupant now: 0 empty, 1 to 7 an own revealed piece (General to Soldier), 8 to
/// 14 an opposing one, 15 an own dark piece, 16 an opposing one, 17 to 22 an own dark piece
/// known to be an Advisor to a Soldier (in the arbiter's knowledge only), 23 to 28 an opposing
/// one.
#[inline]
pub fn current(piece: Option<Piece>, known: Option<PieceType>, us: Side) -> u8 {
    match piece {
        None => 0,
        Some(Piece::Revealed(side, piece_type)) => {
            (if side == us { 1 } else { 8 }) + piece_type.index() as u8
        }
        Some(Piece::Dark(side)) => match known {
            Some(identity) => (if side == us { 17 } else { 23 }) + identity.index() as u8 - 1,
            None => {
                if side == us {
                    15
                } else {
                    16
                }
            }
        },
    }
}

/// The kind of an earlier occupant, from an [`Occupancy`] code: 0 empty, 1 to 7 own revealed,
/// 8 to 14 opposing revealed, 15 own dark, 16 opposing dark.
#[inline]
pub fn earlier(code: u8, us: Side) -> u8 {
    let own_red = us == Side::Red;
    match code {
        0 => 0,
        1..=7 => {
            if own_red {
                code
            } else {
                code + 7
            }
        }
        8..=14 => {
            if own_red {
                code
            } else {
                code - 7
            }
        }
        15 => {
            if own_red {
                15
            } else {
                16
            }
        }
        _ => {
            if own_red {
                16
            } else {
                15
            }
        }
    }
}

const ORTHOGONAL: [(i32, i32); 4] = [(0, 1), (0, -1), (1, 0), (-1, 0)];
const DIAGONAL: [(i32, i32); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];

fn offset(point: Point, dc: i32, dr: i32) -> Option<Point> {
    let (c, r) = (point.column() as i32 + dc, point.row() as i32 + dr);
    if (0..9).contains(&c) && (0..10).contains(&r) {
        Point::new(c as usize, r as usize)
    } else {
        None
    }
}

/// Writes the encoding of `snapshot` into `row`, keeping `history` earlier positions (the rest
/// are [`ABSENT`]), and returns a hash of everything written: two inputs with the same hash are
/// the same input.
pub fn encode(snapshot: &Snapshot, history: usize, mirror: bool, row: Row) -> u64 {
    let board = snapshot.board;
    let us = board.turn();
    let them = us.opponent();
    let occupied = board.occupied();
    let rel = |point: Point| relative(point, us, mirror);

    // Points: now, and before.
    row.cur.fill(0);
    for point in occupied {
        let known = match (snapshot.layout, board.piece(point)) {
            (Some(layout), Some(Piece::Dark(_))) => layout.identity(point),
            _ => None,
        };
        row.cur[rel(point)] = current(board.piece(point), known, us);
    }
    row.hist.fill(ABSENT);
    let kept = history.min(HISTORY);
    for (t, earlier_board) in snapshot.history.iter().take(kept).enumerate() {
        for (index, &code) in earlier_board.iter().enumerate() {
            let point = Point::from_index(index).expect("a point");
            row.hist[rel(point) * HISTORY + t] = earlier(code, us);
        }
    }

    // Attackers, flags and edges.
    let mut edges = 0usize;
    let mut push = |kind: usize, from: Point, to: Point, edges: &mut usize| {
        if *edges < MAX_EDGES {
            row.edges[*edges] = (kind * TOKENS * TOKENS + rel(from) * TOKENS + rel(to)) as i32;
            *edges += 1;
        }
    };
    let mut flags = [0u8; POINTS];
    for point in Point::all() {
        let own = board.attackers(point, us, occupied);
        let opposing = board.attackers(point, them, occupied);
        row.feat[rel(point) * 2] = (own.count().min(3) * 4 + opposing.count().min(3)) as u8;
        for from in own {
            push(0, from, point, &mut edges);
        }
        for from in opposing {
            push(1, from, point, &mut edges);
        }
    }
    for side in [us, them] {
        let base = if side == us { 0 } else { 1 };
        let own = board.side(side);
        for cannon in board.movers(PieceType::Cannon) & own {
            for (dc, dr) in ORTHOGONAL {
                let mut at = offset(cannon, dc, dr);
                while let Some(point) = at {
                    if occupied.contains(point) {
                        push(2 + base, cannon, point, &mut edges);
                        break;
                    }
                    at = offset(point, dc, dr);
                }
            }
        }
        for horse in board.movers(PieceType::Horse) & own {
            for (dc, dr) in ORTHOGONAL {
                if let Some(leg) = offset(horse, dc, dr).filter(|&p| occupied.contains(p)) {
                    push(4 + base, horse, leg, &mut edges);
                }
            }
        }
        for elephant in board.movers(PieceType::Elephant) & own {
            for (dc, dr) in DIAGONAL {
                let eye = offset(elephant, dc, dr).filter(|&p| occupied.contains(p));
                if let Some(eye) = eye
                    && offset(elephant, 2 * dc, 2 * dr).is_some()
                {
                    push(4 + base, elephant, eye, &mut edges);
                }
            }
        }
    }
    row.edges[edges..].fill(NO_EDGE);

    let moves = snapshot.moves.len().min(MAX_MOVES);
    for (i, mv) in snapshot.moves[..moves].iter().enumerate() {
        let (from, to) = (rel(mv.from()), rel(mv.to()));
        row.mfrom[i] = from as u8;
        row.mto[i] = to as u8;
        flags[from] |= 1;
        flags[to] |= 2;
    }
    row.mfrom[moves..].fill(PAD_POINT);
    row.mto[moves..].fill(PAD_POINT);
    for (i, mv) in snapshot.last_moves.iter().enumerate() {
        if let Some(mv) = mv {
            flags[rel(mv.from())] |= 4 << (2 * i);
            flags[rel(mv.to())] |= 8 << (2 * i);
        }
    }
    for (point, &f) in flags.iter().enumerate() {
        row.feat[point * 2 + 1] = f;
    }
    row.counts[0] = edges as u16;
    row.counts[1] = moves as u16;

    // The position as a whole.
    let g = &mut *row.glob;
    g.fill(0.0);
    let pools = [snapshot.pools[us.index()], snapshot.pools[them.index()]];
    for (k, identity) in PieceType::IDENTITIES.into_iter().enumerate() {
        let owned = f32::from(identity.owned());
        g[k] = pools[0].count(identity) as f32 / owned;
        g[6 + k] = pools[1].count(identity) as f32 / owned;
    }
    let dark = [(board.dark() & board.side(us)).count(), (board.dark() & board.side(them)).count()];
    for s in 0..2 {
        g[12 + s] = pools[s].size() as f32 / 15.0;
        g[14 + s] = dark[s] as f32 / 15.0;
        g[16 + s] = pools[s].size().saturating_sub(dark[s]) as f32 / 15.0;
    }
    g[18 + snapshot.knowledge as usize] = 1.0;
    g[22] = f32::from(u8::from(us == Side::Black));
    let limit = snapshot.limit;
    g[23] = limit as f32 / 120.0;
    g[24] = f32::from(u8::from(limit >= 100));
    g[25] = f32::from(u8::from(limit >= 110));
    g[26] = f32::from(u8::from(limit >= 116));
    g[27] = f32::from(u8::from(board.is_under_jiang(us)));
    g[28] = f32::from(u8::from(snapshot.rules.open_capture));
    g[29] = f32::from(u8::from(snapshot.rules.confined));
    let repetition = snapshot.repetition;
    g[30 + repetition.occurrences.min(2) as usize] = 1.0;
    g[33] = repetition.stretch.min(120) as f32 / 120.0;
    g[34] = repetition.jiang[us.index()].min(8) as f32 / 8.0;
    g[35] = repetition.pressure[us.index()].min(8) as f32 / 8.0;
    g[36] = repetition.jiang[them.index()].min(8) as f32 / 8.0;
    g[37] = repetition.pressure[them.index()].min(8) as f32 / 8.0;
    g[38] = moves as f32 / 64.0;

    // What a dark piece may be.
    for (pool, mix) in pools.iter().zip(row.mix.chunks_mut(6)) {
        let size = pool.size();
        for (identity, odds) in PieceType::IDENTITIES.into_iter().zip(mix) {
            *odds = if size == 0 { 0.0 } else { pool.count(identity) as f32 / size as f32 };
        }
    }

    let mut hash = Hasher::new();
    hash.bytes(row.cur);
    hash.bytes(row.hist);
    hash.bytes(row.feat);
    hash.floats(row.glob);
    hash.floats(row.mix);
    for &edge in &row.edges[..edges] {
        hash.word(edge as u64);
    }
    hash.bytes(&row.mfrom[..moves]);
    hash.bytes(&row.mto[..moves]);
    hash.finish()
}

/// A fast 64-bit hash of inputs, word by word.
struct Hasher(u64);

impl Hasher {
    fn new() -> Hasher {
        Hasher(0x243F_6A88_85A3_08D3)
    }

    #[inline]
    fn word(&mut self, word: u64) {
        self.0 = (self.0 ^ word).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29);
    }

    fn bytes(&mut self, bytes: &[u8]) {
        let (chunks, remainder) = bytes.as_chunks::<8>();
        for &chunk in chunks {
            self.word(u64::from_le_bytes(chunk));
        }
        let mut tail = [0u8; 8];
        tail[..remainder.len()].copy_from_slice(remainder);
        self.word(u64::from_le_bytes(tail) ^ (bytes.len() as u64) << 56);
    }

    fn floats(&mut self, floats: &[f32]) {
        for pair in floats.chunks(2) {
            let low = u64::from(pair[0].to_bits());
            let high = pair.get(1).map_or(0, |f| u64::from(f.to_bits()));
            self.word(low | high << 32);
        }
    }

    fn finish(&self) -> u64 {
        let mut z = self.0;
        z = (z ^ z >> 30).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ z >> 27).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ z >> 31
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jieqi_core::{Game, Position};

    fn snapshot<'a>(position: &'a Position, moves: &'a [Move]) -> Snapshot<'a> {
        Snapshot {
            board: position.board(),
            pools: position.pools(),
            limit: position.limit_count(),
            knowledge: Knowledge::Mover,
            rules: Ruleset::JIEQI,
            layout: None,
            history: &[],
            last_moves: [None, None],
            repetition: Repetition::default(),
            moves,
        }
    }

    #[test]
    fn the_start_looks_the_same_to_both_sides() {
        // The starting position with Black to move looks to Black as it looks to Red.
        let start = "xxxxgxxxx/9/1x5x1/x1x1x1x1x/9/9/X1X1X1X1X/1X5X1/9/XXXXGXXXX";
        let red: Position = format!("{start} r A2E2H2R2C2S5 a2e2h2r2c2s5 0 1").parse().unwrap();
        let black: Position = format!("{start} b A2E2H2R2C2S5 a2e2h2r2c2s5 0 1").parse().unwrap();
        let game = Game::new(red.clone(), Ruleset::JIEQI);
        let mut inputs = Inputs::new(2);
        let red_moves: Vec<Move> = game.legal_moves().iter().copied().collect();
        let h0 = encode(&snapshot(&red, &red_moves), 3, false, inputs.row(0));
        let black_moves: Vec<Move> = black.board().legal_moves().iter().copied().collect();
        let h1 = encode(&snapshot(&black, &black_moves), 3, false, inputs.row(1));
        assert_eq!(inputs.cur[..POINTS], inputs.cur[POINTS..2 * POINTS]);
        assert_eq!(inputs.feat[..2 * POINTS], inputs.feat[2 * POINTS..4 * POINTS]);
        let (e0, e1) = (inputs.counts[0], inputs.counts[2]);
        assert_eq!(e0, e1);
        let mut a: Vec<i32> = inputs.edges[..usize::from(e0)].to_vec();
        let mut b: Vec<i32> = inputs.edges[MAX_EDGES..MAX_EDGES + usize::from(e1)].to_vec();
        a.sort_unstable();
        b.sort_unstable();
        assert_eq!(a, b);
        // The same moves, from the same points to the same points.
        let (m0, m1) = (usize::from(inputs.counts[1]), usize::from(inputs.counts[3]));
        assert_eq!(m0, m1);
        let moves_of = |row: usize, n: usize| {
            let at = row * MAX_MOVES;
            let mut moves: Vec<(u8, u8)> =
                (at..at + n).map(|i| (inputs.mfrom[i], inputs.mto[i])).collect();
            moves.sort_unstable();
            moves
        };
        assert_eq!(moves_of(0, m0), moves_of(1, m1));
        assert_eq!(inputs.mix[..12], inputs.mix[12..24]);
        // Every input about the position but whose turn it is.
        for g in (0..GLOBALS).filter(|&g| g != 22) {
            assert_eq!(inputs.glob[g], inputs.glob[GLOBALS + g], "global input {g}");
        }
        // The color of the side to move differs, so the inputs are not the same.
        assert_ne!(h0, h1);
    }

    #[test]
    fn mirroring_mirrors_every_point() {
        let position = Position::start();
        let moves: Vec<Move> = position.board().legal_moves().iter().copied().collect();
        let mut inputs = Inputs::new(2);
        encode(&snapshot(&position, &moves), 3, false, inputs.row(0));
        encode(&snapshot(&position, &moves), 3, true, inputs.row(1));
        for point in 0..POINTS {
            let mirrored = point / 9 * 9 + 8 - point % 9;
            assert_eq!(inputs.cur[point], inputs.cur[POINTS + mirrored]);
        }
        for i in 0..moves.len() {
            let (f0, f1) = (usize::from(inputs.mfrom[i]), usize::from(inputs.mfrom[MAX_MOVES + i]));
            assert_eq!(f1, f0 / 9 * 9 + 8 - f0 % 9);
        }
    }

    #[test]
    fn the_start_has_the_expected_inputs() {
        let position = Position::start();
        let moves: Vec<Move> = position.board().legal_moves().iter().copied().collect();
        let mut inputs = Inputs::new(1);
        encode(&snapshot(&position, &moves), 3, false, inputs.row(0));
        // e0 holds the own General, a0 an own dark piece, e9 the opposing General.
        assert_eq!(inputs.cur[4], 1);
        assert_eq!(inputs.cur[0], 15);
        assert_eq!(inputs.cur[85], 8);
        assert_eq!(usize::from(inputs.counts[1]), 44);
        // A Soldier is a third of the pool.
        assert!((inputs.mix[5] - 1.0 / 3.0).abs() < 1e-6);
        assert!(inputs.edges[..usize::from(inputs.counts[0])].iter().all(|&e| e < NO_EDGE));
    }
}
