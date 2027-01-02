//! Training records: one position in 64 bytes, of a self-play game or from inside a search of one.
//!
//! A record holds the board, whose turn it is, four pools from which the pools of every view can
//! be put together, the counters, the search's score and best move, and, once the game is over,
//! its result; a position from inside a search has none. Files are plain sequences of records
//! (`.jqd`), so they can be appended to, concatenated and cut short without damage: a trailing
//! partial record is ignored.
//!
//! | bytes | contents                                                                    |
//! |-------|-----------------------------------------------------------------------------|
//! | 0–11  | the occupied points, a bit per point in point order                         |
//! | 12–27 | one nibble per occupied point in the same order: bit 3 Black, bits 0–2 the type, 7 for a dark piece |
//! | 28–43 | four pools ([`jieqi_core::Pool::bits`]): Red's as Red knows it, Red's as Black (and the arbiter) knows it, Black's as Black knows it, Black's as Red knows it |
//! | 44    | flags (see `FLAG_*`)                                                        |
//! | 45    | the limit count                                                             |
//! | 46–47 | the ply                                                                     |
//! | 48–49 | the search's score for the side to move, in its own view                    |
//! | 50    | the result for the side to move: 0 loss, 1 draw, 2 win, 255 not yet known   |
//! | 51    | the depth the search completed; 0 if none judged the position, whose score and best move then say nothing |
//! | 52–53 | the best move ([`jieqi_core::Move::bits`])                                  |
//! | 54–55 | the length of the game in moves                                             |
//! | 56–57 | the luck of the reveals after the position ([`crate::games::luck`]) for the side to move, in ten-thousandths of a point; 0 in older records |
//! | 58–62 | reserved                                                                    |
//! | 63    | the format version, 1                                                       |

use jieqi_core::{Board, Move, Piece, PieceType, Point, Pool, Side};

use crate::nnue::features::pool_from_bits;
use crate::score::Score;

/// The size of a record.
pub const RECORD_SIZE: usize = 64;
/// The version byte of records written now.
pub const VERSION: u8 = 1;

/// One point of luck in a record.
const LUCK_UNIT: f64 = 10_000.0;

/// Black is to move.
pub const FLAG_BLACK: u8 = 1;
/// The side to move is under jiang.
pub const FLAG_JIANG: u8 = 2;
/// The best move captures.
pub const FLAG_CAPTURE: u8 = 4;
/// The score is a proven result.
pub const FLAG_PROVEN: u8 = 8;
/// The best move is made by a dark piece.
pub const FLAG_DARK_MOVE: u8 = 16;
/// The game ended by adjudication, not by the rules.
pub const FLAG_ADJUDICATED: u8 = 32;
/// The move played was chosen at random among good ones, not the best move.
pub const FLAG_EXPLORED: u8 = 64;
/// The position comes from inside a search, not from a game: it has no result, and its pools are
/// those the searching side knows, whoever's knowledge is asked for. The score is that of a search
/// of its own, if it had one.
pub const FLAG_SAMPLE: u8 = 128;

/// Which of the four stored pools.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StoredPool {
    /// Red's pool as Red knows it: with the Red dark pieces Black captured unseen.
    RedOwn = 0,
    /// Red's pool as Black knows it, which is the true one.
    RedTrue = 1,
    /// Black's pool as Black knows it.
    BlackOwn = 2,
    /// Black's pool as Red knows it.
    BlackTrue = 3,
}

impl StoredPool {
    /// `side`'s pool as it knows it itself.
    pub const fn own(side: Side) -> StoredPool {
        match side {
            Side::Red => StoredPool::RedOwn,
            Side::Black => StoredPool::BlackOwn,
        }
    }

    /// `side`'s pool as it is, which the other side knows.
    pub const fn truth(side: Side) -> StoredPool {
        match side {
            Side::Red => StoredPool::RedTrue,
            Side::Black => StoredPool::BlackTrue,
        }
    }
}

/// Whose knowledge a training position is seen with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Knowledge {
    /// The side to move's.
    Mover,
    /// The other player's.
    Opponent,
    /// A spectator's: no capture disclosures.
    Public,
    /// Everything but the layout.
    Arbiter,
}

/// What a search said of a position.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Judgment {
    /// The best move.
    pub best: Move,
    /// Its score, for the side to move.
    pub score: Score,
    /// The depth completed.
    pub depth: i32,
}

/// One position of a game, or from inside a search.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(transparent)]
pub struct Record(pub [u8; RECORD_SIZE]);

impl Record {
    /// A record of the position on `board`, with its pools in the order of [`StoredPool`]. The
    /// result is filled in when the game ends.
    pub fn new(
        board: &Board,
        pools: [Pool; 4],
        limit: u32,
        ply: u32,
        judged: Judgment,
        flags: u8,
    ) -> Record {
        let mut b = [0u8; RECORD_SIZE];
        let occupied = board.occupied().bits();
        b[..12].copy_from_slice(&occupied.to_le_bytes()[..12]);
        for (n, point) in board.occupied().into_iter().enumerate() {
            let piece = board.piece(point).expect("an occupied point");
            let nibble = match piece {
                Piece::Dark(side) => (side.index() as u8) << 3 | 7,
                Piece::Revealed(side, t) => (side.index() as u8) << 3 | t.index() as u8,
            };
            b[12 + n / 2] |= nibble << (4 * (n % 2));
        }
        for (i, pool) in pools.iter().enumerate() {
            b[28 + 4 * i..32 + 4 * i].copy_from_slice(&pool.bits().to_le_bytes());
        }
        let black = if board.turn() == Side::Black { FLAG_BLACK } else { 0 };
        b[44] = flags | black;
        b[45] = limit.min(255) as u8;
        b[46..48].copy_from_slice(&(ply.min(65535) as u16).to_le_bytes());
        b[48..50].copy_from_slice(&(judged.score as i16).to_le_bytes());
        b[50] = 255;
        b[51] = judged.depth.clamp(0, 255) as u8;
        b[52..54].copy_from_slice(&judged.best.bits().to_le_bytes());
        b[63] = VERSION;
        Record(b)
    }

    /// Fills in the result for the side to move (1 win, 0.5 draw, 0 loss) and how much of it was
    /// the luck of later reveals.
    pub fn set_result(&mut self, score: f64, luck: f64, length: u32, adjudicated: bool) {
        self.0[50] = (score * 2.0).round().clamp(0.0, 2.0) as u8;
        self.0[54..56].copy_from_slice(&(length.min(65535) as u16).to_le_bytes());
        self.0[56..58].copy_from_slice(&((luck * LUCK_UNIT).round() as i16).to_le_bytes());
        if adjudicated {
            self.0[44] |= FLAG_ADJUDICATED;
        }
    }

    /// The side to move.
    pub fn turn(&self) -> Side {
        if self.0[44] & FLAG_BLACK != 0 { Side::Black } else { Side::Red }
    }

    /// The flags.
    pub fn flags(&self) -> u8 {
        self.0[44]
    }

    /// The limit count.
    pub fn limit(&self) -> u32 {
        u32::from(self.0[45])
    }

    /// The ply.
    pub fn ply(&self) -> u32 {
        u32::from(u16::from_le_bytes([self.0[46], self.0[47]]))
    }

    /// The search's score.
    pub fn score(&self) -> Score {
        Score::from(i16::from_le_bytes([self.0[48], self.0[49]]))
    }

    /// The result for the side to move (1, 0.5 or 0), if known.
    pub fn result(&self) -> Option<f64> {
        (self.0[50] <= 2).then(|| f64::from(self.0[50]) / 2.0)
    }

    /// The luck of the reveals after the position, for the side to move: the result less it is
    /// the same on average, with less of the deal's noise.
    pub fn luck(&self) -> f64 {
        f64::from(i16::from_le_bytes([self.0[56], self.0[57]])) / LUCK_UNIT
    }

    /// The depth the search completed.
    pub fn depth(&self) -> u32 {
        u32::from(self.0[51])
    }

    /// The best move.
    pub fn best(&self) -> Option<Move> {
        Move::from_bits(u16::from_le_bytes([self.0[52], self.0[53]]))
    }

    /// The format version.
    pub fn version(&self) -> u8 {
        self.0[63]
    }

    /// A stored pool.
    pub fn pool(&self, which: StoredPool) -> Pool {
        let i = which as usize;
        pool_from_bits(u32::from_le_bytes(self.0[28 + 4 * i..32 + 4 * i].try_into().expect("4")))
    }

    /// Both sides' pools, Red's first, as one party knows them.
    pub fn pools(&self, knowledge: Knowledge) -> [Pool; 2] {
        let mover = self.turn();
        Side::ALL.map(|side| {
            // Whether the party takes the side's pool for what the side itself does.
            let own = match knowledge {
                Knowledge::Mover => side == mover,
                Knowledge::Opponent => side != mover,
                Knowledge::Public => true,
                Knowledge::Arbiter => false,
            };
            self.pool(if own { StoredPool::own(side) } else { StoredPool::truth(side) })
        })
    }

    /// The pieces on the board with their points, in point order.
    pub fn pieces(&self) -> impl Iterator<Item = (Point, Piece)> + '_ {
        let mut bits = [0u8; 16];
        bits[..12].copy_from_slice(&self.0[..12]);
        let occupied = u128::from_le_bytes(bits);
        (0..Point::COUNT).filter(move |&i| occupied >> i & 1 != 0).enumerate().filter_map(
            move |(n, i)| {
                let nibble = self.0[12 + n / 2] >> (4 * (n % 2)) & 0xF;
                let side = if nibble & 8 != 0 { Side::Black } else { Side::Red };
                let piece = match nibble & 7 {
                    7 => Piece::Dark(side),
                    t => Piece::Revealed(side, PieceType::ALL[t as usize]),
                };
                Some((Point::from_index(i)?, piece))
            },
        )
    }

    /// The board, rebuilt.
    pub fn board(&self) -> Option<Board> {
        let mut pieces = [None; Point::COUNT];
        for (point, piece) in self.pieces() {
            pieces[point.index()] = Some(piece);
        }
        Board::new(&pieces, self.turn()).ok()
    }

    /// Records as a file holds them.
    pub fn bytes(records: &[Record]) -> Vec<u8> {
        records.iter().flat_map(|record| record.0).collect()
    }
}

impl std::fmt::Debug for Record {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.board() {
            Some(board) => write!(f, "Record({board} ply {} score {})", self.ply(), self.score()),
            None => f.write_str("Record(invalid)"),
        }
    }
}

/// Splits bytes into records, ignoring a partial one at the end.
pub fn records(bytes: &[u8]) -> impl Iterator<Item = Record> + '_ {
    bytes.as_chunks::<RECORD_SIZE>().0.iter().map(|&c| Record(c))
}

#[cfg(test)]
mod tests {
    use super::*;
    use jieqi_core::{Game, Position, Ruleset, seeded_layout};

    #[test]
    fn records_round_trip() {
        let start = Position::start();
        let layout = seeded_layout(&start, "demo").unwrap();
        let mut game = Game::with_layout(start, layout, Ruleset::JIEQI).unwrap();
        for code in ["h2h9", "b7b0", "h9g9"] {
            game.play(code.parse().unwrap()).unwrap();
        }
        let p = game.position();
        // Red took an Advisor on h9, which Black has not been told.
        let [red, black] = p.pools();
        let mut black_own = black;
        black_own.add(PieceType::Advisor);
        let pools = [red, red, black_own, black];
        let best = Move::parse("a0b0").unwrap();
        let judged = Judgment { best, score: -321, depth: 7 };
        let mut r = Record::new(p.board(), pools, p.limit_count(), 3, judged, FLAG_CAPTURE);
        assert_eq!(r.result(), None);
        r.set_result(0.5, -0.1234, 80, false);
        assert_eq!(r.board().as_ref(), Some(p.board()));
        assert_eq!(r.turn(), p.turn());
        assert_eq!((r.score(), r.ply(), r.depth(), r.best()), (-321, 3, 7, Some(best)));
        assert_eq!((r.result(), r.luck(), r.limit()), (Some(0.5), -0.1234, p.limit_count()));
        assert_eq!((r.flags(), r.version()), (FLAG_CAPTURE | FLAG_BLACK, VERSION));

        // Black is to move, and does not know what Red took.
        assert_eq!(r.pools(Knowledge::Mover), [red, black_own]);
        assert_eq!(r.pools(Knowledge::Opponent), [red, black]);
        assert_eq!(r.pools(Knowledge::Public), [red, black_own]);
        assert_eq!(r.pools(Knowledge::Arbiter), p.pools());

        // A file cut short loses only the record it was cut in.
        let bytes = Record::bytes(&[r, r]);
        assert!(records(&bytes[..2 * RECORD_SIZE - 1]).eq([r]));
    }
}
